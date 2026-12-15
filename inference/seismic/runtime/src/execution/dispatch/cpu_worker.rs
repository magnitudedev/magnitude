//! A worker already owns its thread and lends one invocation's bytes.
//! Resolve the normal opened executable, launch ABI and proofs once. Only
//! the scalar values and the borrowed addresses vary between calls.
use super::*;
use seismic_lang::registry::{dense, storage_units, units_bytes};
use seismic_schedule::planning::region_compose::ProofObligation;

/// In declaration order, omitting absent parameters. Bytes are in the
/// representation selected by the spec, including any packed group layout.
pub enum CpuWorkerArg<'a> {
    Bytes(&'a [u8]),
    F32(&'a [f32]),
    F32Mut(&'a mut [f32]),
    I32(i32),
    U32(u32),
    U64(u64),
    F32Scalar(f32),
}

enum Port {
    Buffer {
        ordinal: usize,
        repr: RepresentationId,
        writable: bool,
        bytes: usize,
        align: usize,
    },
    Word {
        dtype: DType,
        offset: usize,
        index_bound: Option<u64>,
    },
}

struct Launch {
    index: usize,
    grid: [u64; 3],
    count: u64,
    width: u32,
    check: Option<usize>,
}

struct Plan {
    device: Arc<DeviceInner>,
    formed: FormedCompiledKernel,
    frame: Frame,
}

struct Frame {
    exclusions: Vec<(usize, usize)>,
    ports: Vec<(String, Port)>,
    words: Vec<u64>,
    scratch: Vec<(usize, u64)>,
    launches: Vec<Launch>,
    bytes: usize,
}

#[derive(Clone)]
pub struct CpuWorkerPlan(Arc<Plan>);

fn unsupported(reason: &str) -> DispatchError {
    DispatchError::SymEval(format!("CPU worker requires {reason}"))
}

impl CpuWorkerPlan {
    pub fn prepare(
        device: &Arc<DeviceInner>,
        source: &str,
        entry: &str,
        mut bindings: seismic_lang::program::StagedBindings,
        precision: seismic_lang::precision::PrecisionContract,
        dims: &[(&str, u64)],
        quantized_activation: bool,
    ) -> Result<Self, DispatchError> {
        use crate::execution::compile::{form_for_device_with_options, EntryContract, RowRegime};
        if device.qualification.is_some() {
            return Err(unsupported("an optimized opening"));
        }
        for &(name, extent) in dims {
            let n = i32::try_from(extent).map_err(|_| unsupported("i32 dimensions"))? as u32;
            if bindings
                .known_dims
                .insert(name.into(), n)
                .is_some_and(|old| old != n)
            {
                return Err(unsupported("consistent dimension bindings"));
            }
        }
        let contract = EntryContract::new(source, entry, &bindings, &precision)?;
        if !contract.is_static() {
            return Err(unsupported("a concrete value for every dimension"));
        }
        // run() issues the entire grid synchronously on this caller.
        // Never select it against the process pool's measured rates.
        let caller = crate::devices::Devices::cpu_worker_device(device)
            .map_err(|e| DispatchError::SymEval(format!("CPU caller placement: {e}")))?;
        let device = &caller;
        let target = device.device_spec();
        let options = RowRegime::General
            .entry_options(target, &bindings, &precision)?
            .with_admit_quantized_act_i8(quantized_activation);
        let formed = form_for_device_with_options(
            device, source, entry, &bindings, precision, target, &options,
        )?;
        require_executable(device, &formed)?;
        let FormedCompiledRoute::Cpu {
            opened,
            launches: native,
        } = formed.route()
        else {
            return Err(DispatchError::NotFormed);
        };
        let prepared = formed.prepared();
        check_cpu_placement(opened.executor(), prepared.artifact().target())?;
        let frame = Frame::prepare(&contract, prepared)?;
        if native.len() != prepared.dispatch_layout().launches.len() {
            return Err(unsupported("one compiled CPU image per launch"));
        }
        Ok(Self(Arc::new(Plan {
            device: device.clone(),
            formed,
            frame,
        })))
    }
}

impl Frame {
    fn prepare(
        contract: &crate::execution::compile::EntryContract,
        prepared: &crate::execution::PreparedCompiledKernel,
    ) -> Result<Self, DispatchError> {
        let entry = prepared.entry_name();
        let layout = prepared.dispatch_layout();
        let target = prepared.artifact().target();
        if !layout.obligations.is_empty()
            || !layout.produced_obligations.is_empty()
            || !layout.decoded_weight_fits_f16_buffers.is_empty()
            || !layout.slab_rows_words.is_empty()
        {
            return Err(unsupported("plain views without certificate obligations"));
        }
        let mut values = HashMap::new();
        for d in layout
            .inferred_dim_params
            .iter()
            .chain(&layout.explicit_dim_params)
        {
            values.insert(
                d.val_id,
                i64::from(
                    d.specialized
                        .ok_or_else(|| unsupported("sealed dimensions"))?,
                ),
            );
        }
        values.extend(layout.elided_dim_vals.iter().map(|id| (*id, 0)));
        layout.check_domains(&values)?;
        let mut extents = HashMap::new();
        let mut slots = HashMap::new();
        let mut descriptors = layout.scratch_tensor_layouts.clone();
        let manifest = layout
            .manifest
            .as_ref()
            .ok_or_else(|| unsupported("a sealed manifest"))?;
        let mut bound = vec![false; layout.buffer_count];
        for t in &layout.tensor_params {
            let DispatchTensorSource::Parameter(access, repr) = t.source else {
                return Err(unsupported("explicit tensor parameters"));
            };
            if t.multi_plane.is_some()
                || t.is_slab
                || !t.aux_planes.is_empty()
                || !matches!(access, TensorAccess::Shared | TensorAccess::Mutable)
            {
                return Err(unsupported("single-plane borrowed views"));
            }
            let mut shape = Vec::new();
            for (axis, expr) in t.extents.iter().enumerate() {
                let n = eval_sym_expr(expr, &values, &extents)?;
                shape.push(u64::try_from(n).map_err(|_| unsupported("nonnegative extents"))?);
                extents.insert((t.tensor_id, axis), n);
            }
            let (units, width) =
                storage_units(repr, &shape).ok_or_else(|| unsupported("physical storage units"))?;
            let bytes = units_bytes(&units, width)
                .and_then(|n| isize::try_from(n).ok())
                .ok_or_else(|| unsupported("addressable storage"))?;
            let mut stride = 1i64;
            let mut strides = Vec::with_capacity(units.len());
            for n in units.iter().rev() {
                strides.push(SymExpr::Const(stride));
                stride = stride
                    .checked_mul(*n as i64)
                    .ok_or_else(|| unsupported("representable strides"))?;
            }
            strides.reverse();
            // The common manifest validator checks these canonical layouts
            // alongside the compiler's workspace. Unlike an arena allocation,
            // the caller's base alignment must be checked on every invocation.
            let mut align = match representation_info(repr).kind {
                seismic_lang::registry::RepresentationKind::Dense(dtype) => dtype.bytes() as usize,
                _ => 1,
            };
            for obligation in &manifest.proof_obligations {
                if let ProofObligation::AlignedOrigin {
                    tensor,
                    align_bytes,
                    ..
                } = obligation
                {
                    if *tensor == t.tensor_id {
                        align = align.max(*align_bytes as usize);
                    }
                }
            }
            descriptors.push(DispatchScratchTensorLayout {
                tensor_id: t.tensor_id,
                storage_id: t.storage_id,
                buffer_ordinal: Some(t.buffer_ordinal),
                elem_bytes: width,
                effective_byte_offset: SymExpr::Const(0),
                byte_len: SymExpr::Const(bytes as i64),
                strides,
            });
            bound[t.buffer_ordinal] = true;
            slots.insert(
                t.name.as_str(),
                Port::Buffer {
                    ordinal: t.buffer_ordinal,
                    repr,
                    writable: access == TensorAccess::Mutable,
                    bytes: bytes as usize,
                    align,
                },
            );
        }

        // Inputs and the per-worker arena have distinct backing, and the
        // typed caller lends each mutable slice exclusively. Enforce the
        // additional read/read exclusions in the manifest as well.
        let mut exclusions = Vec::new();
        for proof in &manifest.proof_obligations {
            if let ProofObligation::NoAlias { a, b, .. } = proof {
                let ordinal = |id| {
                    layout
                        .tensor_params
                        .iter()
                        .find(|t| t.storage_id == id)
                        .map(|t| t.buffer_ordinal)
                };
                if let (Some(a), Some(b)) = (ordinal(*a), ordinal(*b)) {
                    exclusions.push((a, b));
                }
            }
        }
        // An Index admits every value below its exclusive bound. Discharge
        // direct caps only when that full domain fits, keeping the per-call
        // Index check. Other expressions must be static at preparation.
        let mut residual = manifest.clone();
        residual.proof_obligations.retain(|ob| {
            if let ProofObligation::ExtentAtMost {
                expr: SymExpr::Param(id),
                max_cap,
                ..
            } = ob
            {
                if let Some(DispatchScalarParam {
                    source: DispatchScalarSource::Refined(ScalarRefinement::Index, bound),
                    ..
                }) = layout.scalar_params.iter().find(|s| s.val_id == *id)
                {
                    if let Ok(n) = eval_sym_expr(bound, &values, &extents) {
                        return n <= 0 || (n - 1) as u64 > *max_cap;
                    }
                }
            }
            true
        });
        // These ports have no caller-specified pitch or planes. A borrowed
        // slice has canonical strides by construction. Translate a requested
        // row alignment to the ordinary per-axis proof on that same layout.
        let mut row_alignment = Vec::new();
        residual.bind_requirements.retain(|binding| {
            use seismic_operand::BindRequirement;
            let Some(t) = layout
                .tensor_params
                .iter()
                .find(|t| t.tensor_id == binding.tensor)
            else {
                return true;
            };
            match binding.requirement {
                BindRequirement::ContiguousLayout => false,
                BindRequirement::AlignedStride {
                    plane_index: 0,
                    align_bytes,
                } if t.extents.len() >= 2 => {
                    row_alignment.push(ProofObligation::AlignedStride {
                        origin: t.name.clone(),
                        tensor: t.tensor_id,
                        axis: t.extents.len() - 2,
                        align_bytes,
                    });
                    false
                }
                _ => true,
            }
        });
        residual.proof_obligations.extend(row_alignment);
        validate_manifest_obligations_with_scratch(
            &residual,
            &BoundManifestTensors {
                by_tensor_id: HashMap::new(),
                by_storage_id: HashMap::new(),
                planes_by_tensor_id: HashMap::new(),
                ordinal_by_tensor_id: HashMap::new(),
            },
            &BoundManifestScalars {
                val_env: &values,
                tensor_extents_env: &extents,
            },
            &descriptors,
            prepared.index_cache(),
        )?;
        let mut raw = HashMap::new();
        for s in &layout.scalar_params {
            if let DispatchScalarSource::FixedU32(value) = s.source {
                raw.insert(s.val_id, u64::from(value));
                continue;
            }
            let index_bound = match &s.source {
                DispatchScalarSource::Parameter => None,
                DispatchScalarSource::Refined(ScalarRefinement::Index, bound) => Some(
                    u64::try_from(eval_sym_expr(bound, &values, &extents)?)
                        .map_err(|_| unsupported("nonnegative index bounds"))?,
                ),
                _ => return Err(unsupported("a plain scalar or bounded index")),
            };
            let offset = layout
                .param_words
                .iter()
                .find(|(v, _, _)| *v == s.val_id)
                .ok_or_else(|| unsupported("a sealed scalar ABI offset"))?
                .2;
            slots.insert(
                s.name.as_str(),
                Port::Word {
                    dtype: s.dtype,
                    offset,
                    index_bound,
                },
            );
            raw.insert(s.val_id, 0);
        }
        let mut ports = Vec::with_capacity(slots.len());
        for p in &contract.lifted().mono_entry.schema.parameters {
            if p.present {
                let port =
                    slots
                        .remove(p.name.as_str())
                        .ok_or_else(|| DispatchError::MissingArg {
                            param: p.name.clone(),
                        })?;
                ports.push((p.name.clone(), port));
            }
        }
        if !slots.is_empty() {
            return Err(unsupported("a complete external ABI"));
        }
        let words = pack_launch_words(entry, layout, &values, &extents, &raw, &HashMap::new())?;
        let (_, scratch, size) = eval_scratch_requirements(layout, &values, &extents)?;
        for &(ord, _) in &scratch {
            bound[ord] = true;
        }
        if bound.contains(&false)
            || layout
                .launches
                .iter()
                .any(|l| !matches!(l.grid, DispatchGrid::Direct(_)))
        {
            return Err(unsupported("a fully bound direct launch"));
        }
        let mut launches = Vec::new();
        for launch in resolve_launches(entry, layout, &values, &extents, &[], target)? {
            let index = launch.launch_index;
            let ResolvedGrid::Direct(grid) = launch.grid else {
                unreachable!()
            };
            let count = cpu_grid_volume(grid)?;
            if launch.block[1..] != [1, 1] {
                return Err(unsupported("a compiled one-dimensional CPU block"));
            }
            if count > 0 {
                launches.push(Launch {
                    index,
                    grid,
                    count,
                    width: launch.block[0],
                    check: launch.check_status_ordinal,
                });
            }
        }
        let bytes = layout
            .buffer_count
            .checked_add(words.len())
            .and_then(|n| n.checked_mul(8))
            .and_then(|n| n.checked_add(7 + 255))
            .and_then(|n| n.checked_add(usize::try_from(size).ok()?))
            .ok_or_else(|| unsupported("addressable worker scratch"))?;
        Ok(Self {
            ports,
            words,
            scratch,
            launches,
            bytes,
            exclusions,
        })
    }

    fn bind<'a>(
        &self,
        prepared: &crate::execution::PreparedCompiledKernel,
        scratch: &'a mut [u8],
        args: &'a mut [CpuWorkerArg<'_>],
    ) -> Result<(&'a [u64], &'a [u64]), DispatchError> {
        let layout = prepared.dispatch_layout();
        if scratch.len() < self.bytes || args.len() != self.ports.len() {
            return Err(unsupported("complete arguments and enough worker scratch"));
        }
        let pad = scratch.as_ptr().align_offset(8);
        let (tables, workspace) =
            scratch[pad..].split_at_mut((layout.buffer_count + self.words.len()) * 8);
        // SAFETY: the unique initialized table region is aligned, exactly
        // sized, and every bit pattern is valid for u64.
        let tables = unsafe { tables.align_to_mut::<u64>().1 };
        let (buffers, words) = tables.split_at_mut(layout.buffer_count);
        words.copy_from_slice(&self.words);
        let base = workspace.as_mut_ptr();
        let aligned = base.wrapping_add(base.align_offset(256));
        for &(ord, offset) in &self.scratch {
            buffers[ord] = aligned.wrapping_add(offset as usize) as u64;
        }
        use CpuWorkerArg::*;
        for ((name, port), arg) in self.ports.iter().zip(args) {
            let wrong = || DispatchError::UnexpectedArgKind {
                param: name.clone(),
                expected: "matching CPU worker argument",
            };
            match port {
                Port::Buffer {
                    ordinal,
                    repr,
                    writable,
                    bytes,
                    align,
                } => {
                    let (address, len) = match arg {
                        Bytes(v) if !*writable => (v.as_ptr() as usize, v.len()),
                        F32(v) if !*writable && *repr == dense(DType::F32) => {
                            (v.as_ptr() as usize, std::mem::size_of_val(*v))
                        }
                        F32Mut(v) if *writable && *repr == dense(DType::F32) => {
                            (v.as_mut_ptr() as usize, std::mem::size_of_val(*v))
                        }
                        _ => return Err(wrong()),
                    };
                    if len != *bytes || address % *align != 0 {
                        return Err(DispatchError::SymEval(format!(
                            "worker port {name} requires {bytes} bytes aligned to {align}, got {len} bytes"
                        )));
                    }
                    buffers[*ordinal] = address as u64;
                }
                Port::Word {
                    dtype,
                    offset,
                    index_bound,
                } => {
                    let value = match (*dtype, arg) {
                        (_, U64(v)) if index_bound.is_some() => ScalarArg::U64(*v),
                        (_, U32(v)) if index_bound.is_some() => ScalarArg::U32(*v),
                        (DType::U32, U32(v)) => ScalarArg::U32(*v),
                        (DType::U64, U64(v)) => ScalarArg::U64(*v),
                        (DType::I32, I32(v)) => ScalarArg::I32(*v),
                        (DType::F32, F32Scalar(v)) => ScalarArg::F32(*v),
                        _ => return Err(wrong()),
                    };
                    let (_, word) = shape::scalar(value, name, index_bound.is_some())?;
                    if let Some(limit) = index_bound {
                        ScalarRefinement::Index
                            .check_word(word, *limit)
                            .map_err(|error| DispatchError::CertValidation {
                                entry: prepared.entry_name().to_owned(),
                                param: name.clone(),
                                error,
                            })?;
                    }
                    words[*offset] = word;
                }
            }
        }

        for &(a, b) in &self.exclusions {
            let end = |ord| {
                self.ports
                    .iter()
                    .find_map(|(_, port)| match port {
                        Port::Buffer { ordinal, bytes, .. } if *ordinal == ord => {
                            Some(buffers[ord] + *bytes as u64)
                        }
                        _ => None,
                    })
                    .expect("external ordinal")
            };
            if buffers[a] < end(b) && buffers[b] < end(a) {
                return Err(unsupported("disjoint inputs for a no-alias selection"));
            }
        }
        Ok((buffers, words))
    }
}

impl CpuWorkerPlan {
    /// Includes ABI tables and alignment slack. Workers can reuse an arena
    /// sized to the maximum of their sequential plans.
    pub fn scratch_bytes(&self) -> usize {
        self.0.frame.bytes
    }

    pub fn run(
        &self,
        scratch: &mut [u8],
        args: &mut [CpuWorkerArg<'_>],
    ) -> Result<(), DispatchError> {
        let plan = &*self.0;
        let prepared = plan.formed.prepared();
        let layout = prepared.dispatch_layout();
        let (buffers, words) = plan.frame.bind(prepared, scratch, args)?;
        let FormedCompiledRoute::Cpu { launches, .. } = plan.formed.route() else {
            unreachable!()
        };
        seismic_cpu::on_caller_thread(|| {
            for launch in &plan.frame.launches {
                let status = launch.check.map(|o| buffers[o] as *mut u32);
                // SAFETY: a checked launch owns a dedicated, aligned header
                // inside this worker's exclusive scratch. The direct grid
                // is issued synchronously in full, so it has no other writer.
                if let Some(status) = status {
                    unsafe { status.write_bytes(0, layout.checks.header_words()) }
                }
                // SAFETY: formation validated the direct grid and positional
                // ABI. Each address was rebound to a live slice for this call,
                // with all sizes, no-alias, alignment and index proofs checked.
                unsafe {
                    crate::native::cpu::run_compiled_cpu_cta_item(
                        &launches[launch.index],
                        buffers,
                        words,
                        launch.grid,
                        launch.width,
                        0..launch.count,
                    );
                }
                plan.device.ran_work();
                if let Some(word) = status {
                    // SAFETY: the only writer has returned and scratch is still borrowed.
                    let header = unsafe { std::slice::from_raw_parts(word, layout.checks.header_words()) };
                    // SAFETY: each retiring lane initializes one whole report.
                    // The launch owns room for every lane; compact records have no tail.
                    let reports = unsafe { std::slice::from_raw_parts(
                        word.add(header.len()), header[0] as usize * layout.checks.stride() as usize) };
                    if let Some((status, coordinates)) = layout.checks.first(header, reports) {
                        let (origin, span) = layout.check_sites[&status];
                        return Err(DispatchError::CheckFailed {
                            entry: prepared.entry_name().into(),
                            launch: launch.index,
                            status,
                            coordinates,
                            origin: Some(origin),
                            span,
                        });
                    }
                }
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::compile::{compile_cached_entry, EntryContract, RowRegime};
    use seismic_lang::precision::PrecisionContract;
    use seismic_lang::program::StagedBindings;

    fn inspect(
        entry: &str,
        bindings: StagedBindings,
    ) -> (Frame, crate::execution::PreparedCompiledKernel) {
        let source = include_str!("../../../../../engine/kernels/computations/expert_site.seismic");
        let precision = PrecisionContract::Exact;
        let contract = EntryContract::new(source, entry, &bindings, &precision).unwrap();
        let spec = crate::compile_bridge::x86_64_baseline_device_spec(None);
        let options = RowRegime::General
            .entry_options(&spec, &bindings, &precision)
            .unwrap();
        let prepared = compile_cached_entry(
            source,
            entry,
            &bindings,
            precision,
            &spec,
            &options,
            Arc::new(ValidatedIndexCache::new()),
        )
        .unwrap();
        let frame = Frame::prepare(&contract, &prepared).unwrap();
        (frame, prepared)
    }

    #[test]
    fn packed_worker_checks_physical_pitch_and_window_before_issue() {
        use CpuWorkerArg::*;
        let mut bindings = StagedBindings::default();
        bindings.known_dims.extend([
            ("M".into(), 1),
            ("K".into(), 768),
            ("T".into(), 17),
            ("C".into(), 255),
        ]);
        let repr = seismic_lang::registry::representation("q8g32s@rows8").unwrap();
        bindings.reprs.insert("W".into(), repr);
        let (frame, prepared) = inspect("routed_site_project", bindings);
        let mut scratch = vec![0; frame.bytes];
        let mut out = [17.0; 17];
        let (units, width) = storage_units(repr, &[17, 768]).unwrap();
        let weights = vec![0; units_bytes(&units, width).unwrap() as usize];
        let mut call = |block, bytes| {
            let mut args = [
                F32(&[1.0; 255]),
                Bytes(&weights[..bytes]),
                U64(block),
                F32Mut(&mut out),
            ];
            frame.bind(&prepared, &mut scratch, &mut args).map(|_| ())
        };
        call(2, weights.len()).unwrap();
        assert!(call(3, weights.len()).is_err());
        assert!(call(0, weights.len() - 1).is_err());
        call(0, weights.len()).unwrap();
        assert_eq!(out, [17.0; 17]);
    }

    #[test]
    fn borrowed_cpu_worker_checks_each_frame_before_issue() {
        use CpuWorkerArg::*;
        let mut bindings = StagedBindings::default();
        bindings.known_dims.extend([
            ("M".into(), 1),
            ("K".into(), 259),
            ("T".into(), 2),
            ("C".into(), 3),
        ]);
        bindings.reprs.insert("W".into(), dense(DType::F32));
        let (frame, prepared) = inspect("routed_site_project", bindings);
        let mut scratch = vec![0; frame.bytes + 1];
        let mut out = [17.0; 2];
        let mut call = |n, selected, offset| {
            let x = [3.0; 3];
            let w = [1.0; 2 * 259];
            let mut args = [F32(&x[..n]), F32(&w), U64(selected), F32Mut(&mut out)];
            frame
                .bind(&prepared, &mut scratch[offset..], &mut args)
                .map(|(bufs, words)| {
                    assert_eq!(bufs.len(), prepared.dispatch_layout().buffer_count);
                    assert_eq!(words.len(), prepared.dispatch_layout().word_count);
                    let Port::Word { offset, .. } = frame.ports[2].1 else {
                        unreachable!()
                    };
                    assert_eq!(words[offset], selected);
                })
        };
        call(3, 1, 1).unwrap();
        assert!(call(2, 1, 1).is_err());
        assert!(call(3, 2, 1).is_err());
        assert!(call(3, 1 << 32, 1).is_err());
        assert!(call(3, 1, 2).is_err());
        call(3, 0, 0).unwrap();
        assert_eq!(out, [17.0; 2]);

        let mut bindings = StagedBindings::default();
        bindings.known_dims.insert("N".into(), 2);
        bindings.consts.insert(
            "ACT".into(),
            seismic_lang::program::ConstValue::EnumVariant {
                enum_name: "UpActivation".into(),
                ordinal: 2,
            },
        );
        bindings.optional_ports.insert("gate".into(), false);
        let (frame, prepared) = inspect("routed_site_activate", bindings);
        let mut scratch = vec![0; frame.bytes];
        let mut args = [
            F32(&[3.0, 4.0]),
            F32Scalar(0.5),
            F32Scalar(1.0),
            F32Mut(&mut out),
        ];
        frame.bind(&prepared, &mut scratch, &mut args).unwrap();
    }
}
