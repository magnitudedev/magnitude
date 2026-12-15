//! Independent numerical probes exercise individual entries. A successful
//! probe only describes its own typed inputs, fixture and generated code.
//! It neither supplies nor approves an executable for a serving step.

mod feed_forward;
mod mixer;
mod weights;

use super::{
    CatalogFailure, DiagnosticSpecs, QualificationCase, QualificationReport, TargetCatalog,
};
use crate::operators::compiled;
use crate::{ReadoutHead, TargetProgramPlan};
use magnitude_kernels::entries;
use seismic::kernel::{
    CertifiedTensor, DirectEntry, DispatchEncoder, RowRegime, record_host_tensor_shadow,
};
use seismic::{Charges, Element, Tensor};
use std::cell::RefCell;

/// Device reservation shared by the fixed-size, sequential numerical checks.
/// This is a bounded allowance including allocator overhead and scratch.
const FIXTURE_ALLOWANCE: u64 = 16 * 1024 * 1024;

/// Each fixture pool holds one absent granule and one live block. The
/// underlying store rounds both independently. For any positive request,
/// rounding overhead is at most the backing of a one-byte allocation minus
/// one. Ordinary device tensors and the unrounded pool payload fit in the
/// fixed allowance. State qualification uses one pool after the mixers.
pub(super) fn fixture_bytes(
    plan: &crate::ProgramPlan,
    allocations: seismic::NativeAllocations,
) -> Result<u64, String> {
    let least = allocations
        .least
        .max(1)
        .checked_next_multiple_of(allocations.granularity)
        .ok_or("qualification allocation granularity overflow")?;
    if least == 1 {
        return Ok(FIXTURE_ALLOWANCE);
    }
    let pools = mixer::pool_count(plan.target()).max(u64::from(!plan.state().copies().is_empty()));
    (least - 1)
        .checked_mul(2 * pools)
        .and_then(|overhead| FIXTURE_ALLOWANCE.checked_add(overhead))
        .ok_or_else(|| "qualification slab pool overhead overflows".to_owned())
}

pub(super) fn qualify_target(
    charges: &Charges,
    plan: &crate::ProgramPlan,
    catalog: &TargetCatalog,
    specs: &DiagnosticSpecs,
) -> Result<QualificationReport, CatalogFailure> {
    let probes = RefCell::new(Vec::new());
    let comparison_failed = std::cell::Cell::new(false);
    let check = Checks {
        #[cfg(test)]
        audit: None,
        comparison_failed: &comparison_failed,
        charges,
        catalog,
        specs,
        probes: &probes,
        regime: RowRegime::Decode,
    };
    let cases = exercise_target(check, plan)?;
    Ok(QualificationReport {
        cases,
        decoder_probes: probes.into_inner(),
        storage_probes: Vec::new(),
        vision_probes: Vec::new(),
    })
}

fn exercise_target(
    check: Checks<'_>,
    plan: &crate::ProgramPlan,
) -> Result<Vec<QualificationCase>, CatalogFailure> {
    let catalog = check.catalog;
    let multi = Checks {
        regime: RowRegime::Verify,
        ..check
    };
    let mut cases = Vec::new();
    // A numerical opening can diagnose the other independent fixtures
    // after a failure. No fixture continues past a failed prerequisite,
    // and no report can escape when any fixture failed.
    let mut failure: Option<CatalogFailure> = None;
    let mut observe = |result: Result<(), CatalogFailure>| {
        if let Err(error) = result {
            let independent = check.comparison_failed.replace(false)
                && catalog.device().is_qualification()
                && !catalog.device().is_lost();
            match &mut failure {
                Some(CatalogFailure::Qualification { outcome, .. }) => {
                    use std::fmt::Write;
                    write!(outcome, "\n{error:?}").expect("format into String");
                }
                Some(_) => unreachable!("only qualification failures are collected"),
                None if matches!(error, CatalogFailure::Qualification { .. }) => {
                    failure = Some(error);
                }
                None => return Err(error),
            }
            if !independent {
                return Err(failure.take().unwrap());
            }
        }
        Ok(())
    };
    observe(multi.embedding(plan.target()))?;
    cases.push(QualificationCase::TargetEmbedding);
    observe(check.streams(plan.target()))?;
    observe(check.attention_projections(WIDTH))?;
    observe(multi.projections())?;
    mixer::qualify_mixers(&check, plan.target(), &mut cases, &mut observe)?;
    observe(feed_forward::qualify_feed_forward(&check, &mut cases))?;
    observe(multi.readout(plan.target()))?;
    cases.push(QualificationCase::Readout);
    observe(multi.sampling())?;
    cases.push(QualificationCase::Sampling);
    if let Some(error) = failure {
        return Err(error);
    }
    Ok(cases)
}

struct Checks<'a> {
    #[cfg(test)]
    audit: Option<&'a BindAudit<'a>>,
    // Set only after successful dispatch, retirement and full host readback.
    comparison_failed: &'a std::cell::Cell<bool>,
    charges: &'a Charges,
    catalog: &'a TargetCatalog,
    specs: &'a DiagnosticSpecs,
    probes: &'a RefCell<Vec<(crate::KernelSpecialization, [u8; 32])>>,
    regime: RowRegime,
}

fn dense_bytes(element: Element, values: &[f32]) -> Vec<u8> {
    let dtype = element.dtype().expect("dense qualification tensor");
    let n = dtype.bytes() as usize;
    let mut bytes = Vec::with_capacity(values.len() * n);
    for &value in values {
        let bits = seismic::float_literal(dtype, f64::from(value)).bits();
        bytes.extend_from_slice(&bits.to_le_bytes()[..n]);
    }
    bytes
}

impl Checks<'_> {
    fn error(&self, entry: &'static str, message: impl std::fmt::Display) -> CatalogFailure {
        CatalogFailure::Qualification {
            entry,
            bindings: format!("{:?} {:?}", self.catalog.device().backend(), self.regime),
            outcome: message.to_string(),
        }
    }

    fn run_fixed_exact<E: DirectEntry + Send + Sync>(
        &self,
        spec: &E::Spec,
        args: &E::Args<'_>,
        dims: &[(&'static str, u64)],
    ) -> Result<(), CatalogFailure>
    where
        E::Spec: Send + Sync + 'static,
        for<'a> E::OutputArgs<'a>: Default,
    {
        let device = self.catalog.device();
        #[cfg(test)]
        if let Some(audit) = self.audit {
            E::validate_optional_ports(spec, args).map_err(|e| self.error(E::NAME, e))?;
            let mut enc = E::bind_args(args, None);
            for &(name, value) in dims {
                enc.push_dim(name, value);
            }
            let result = seismic::testing::verify_qualification_bind::<E>(
                device,
                audit.target,
                spec,
                RowRegime::General,
                &enc,
                None,
                None,
                true,
            );
            audit
                .entries
                .borrow_mut()
                .push((E::NAME, RowRegime::General, result));
            return Ok(());
        }
        let kernel = device
            .prepare_fixed_exact_kernel::<E>(spec)
            .map_err(|e| self.error(E::NAME, e))?;
        let outputs = E::OutputArgs::default();
        let (_, formed, enc) = kernel
            .encode(args, Some(&outputs), dims)
            .map_err(|e| self.error(E::NAME, e))?;
        let mut batch = device.batch();
        batch
            .enqueue_encoded(&formed, &enc)
            .and_then(|()| batch.submit_with_charges(self.charges))
            .and_then(|done| done.wait())
            .map_err(|e| self.error(E::NAME, e))?;
        Ok(())
    }

    fn run<E: DirectEntry + Send + Sync>(
        &self,
        spec: &E::Spec,
        args: &E::Args<'_>,
        dims: &[(&'static str, u64)],
    ) -> Result<(), CatalogFailure>
    where
        E::Spec: Send + Sync + 'static,
    {
        E::validate_optional_ports(spec, args).map_err(|e| self.error(E::NAME, e))?;
        let mut enc = E::bind_args(args, None);
        for &(name, value) in dims {
            enc.push_dim(name, value);
        }
        self.run_encoded::<E>(spec, enc)
    }

    fn run_with_scan_visits<E: DirectEntry + Send + Sync>(
        &self,
        spec: &E::Spec,
        args: &E::Args<'_>,
        dims: &[(&'static str, u64)],
        scan_visits: &seismic::measure::pricing::RecurrentScanVisits,
    ) -> Result<(), CatalogFailure>
    where
        E::Spec: Send + Sync + 'static,
    {
        E::validate_optional_ports(spec, args).map_err(|e| self.error(E::NAME, e))?;
        let mut enc = E::bind_args(args, None);
        for &(name, value) in dims {
            enc.push_dim(name, value);
        }
        self.run_encoded_with_workload::<E>(spec, enc, None, Some(scan_visits))
    }

    fn run_encoded<E: DirectEntry + Send + Sync>(
        &self,
        spec: &E::Spec,
        enc: DispatchEncoder<'_>,
    ) -> Result<(), CatalogFailure>
    where
        E::Spec: Send + Sync + 'static,
    {
        self.run_encoded_with_workload::<E>(spec, enc, None, None)
    }

    fn run_encoded_with_history<E: DirectEntry + Send + Sync>(
        &self,
        spec: &E::Spec,
        enc: DispatchEncoder<'_>,
        history: Option<&seismic::measure::pricing::ObservedHistory>,
    ) -> Result<(), CatalogFailure>
    where
        E::Spec: Send + Sync + 'static,
    {
        self.run_encoded_with_workload::<E>(spec, enc, history, None)
    }

    fn run_encoded_with_workload<E: DirectEntry + Send + Sync>(
        &self,
        spec: &E::Spec,
        enc: DispatchEncoder<'_>,
        history: Option<&seismic::measure::pricing::ObservedHistory>,
        scan_visits: Option<&seismic::measure::pricing::RecurrentScanVisits>,
    ) -> Result<(), CatalogFailure>
    where
        E::Spec: Send + Sync + 'static,
    {
        let device = self.catalog.device();
        #[cfg(test)]
        if let Some(audit) = self.audit {
            let result = seismic::testing::verify_qualification_bind::<E>(
                device,
                audit.target,
                spec,
                self.regime,
                &enc,
                history,
                scan_visits,
                false,
            );
            audit
                .entries
                .borrow_mut()
                .push((E::NAME, self.regime, result));
            return Ok(());
        }
        let kernel = device
            .prepare_kernel_with_regime::<E>(spec, self.regime)
            .map_err(|e| self.error(E::NAME, e))?;
        let formed = kernel
            .bind_encoded_with_workload(&enc, history, scan_visits)
            .map_err(|e| self.error(E::NAME, e))?;
        let mut batch = device.batch();
        batch
            .enqueue_encoded(&formed, &enc)
            .and_then(|()| batch.submit_with_charges(self.charges))
            .and_then(|done| done.wait())
            .map_err(|e| self.error(E::NAME, e))?;
        self.probes.borrow_mut().push(
            crate::KernelSpecialization::observation::<E>(device, &formed, &enc, self.regime)
                .map_err(|e| self.error(E::NAME, e))?,
        );
        Ok(())
    }

    fn tensor(
        &self,
        element: Element,
        shape: &[u64],
        values: &[f32],
    ) -> Result<Tensor, CatalogFailure> {
        Tensor::from_host(self.charges, element, shape, &dense_bytes(element, values))
            .map_err(|e| self.error("fixture", e))
    }

    fn zeros(&self, element: Element, shape: &[u64]) -> Result<Tensor, CatalogFailure> {
        Tensor::zeros(self.charges, element, shape).map_err(|e| self.error("fixture", e))
    }

    fn words(&self, shape: &[u64], values: &[u32]) -> Result<Tensor, CatalogFailure> {
        self.metadata(
            Element::u32(),
            shape,
            values.iter().map(|v| v.to_le_bytes()),
        )
    }

    fn signed(&self, shape: &[u64], values: &[i32]) -> Result<Tensor, CatalogFailure> {
        self.metadata(
            Element::i32(),
            shape,
            values.iter().map(|v| v.to_le_bytes()),
        )
    }

    fn metadata(
        &self,
        element: Element,
        shape: &[u64],
        values: impl Iterator<Item = [u8; 4]>,
    ) -> Result<Tensor, CatalogFailure> {
        let bytes: Vec<u8> = values.flatten().collect();
        let tensor = Tensor::from_host(self.charges, element, shape, &bytes)
            .map_err(|e| self.error("fixture", e))?;
        record_host_tensor_shadow(&tensor, &bytes);
        Ok(tensor)
    }

    /// Unit projections have a closed-form answer regardless of the
    /// registered storage layout. Construct only the physical bytes.
    fn weight(&self, element: Element, shape: &[u64]) -> Result<Tensor, CatalogFailure> {
        let bytes = if element.dtype().is_some() {
            dense_bytes(element, &[1.0]).repeat(shape.iter().product::<u64>() as usize)
        } else {
            weights::unit_weights(element, shape).ok_or_else(|| {
                self.error(
                    "fixture",
                    format!("no packed unit weights for {} {shape:?}", element.name()),
                )
            })?
        };
        Tensor::from_host(self.charges, element, shape, &bytes)
            .map_err(|e| self.error("fixture", e))
    }

    fn expect(
        &self,
        entry: &'static str,
        tensor: &Tensor,
        expected: &[f32],
    ) -> Result<(), CatalogFailure> {
        self.expect_bytes(entry, tensor, &dense_bytes(tensor.element(), expected))
    }

    fn expect_words(
        &self,
        entry: &'static str,
        tensor: &Tensor,
        expected: &[u32],
    ) -> Result<(), CatalogFailure> {
        let bytes: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.expect_bytes(entry, tensor, &bytes)
    }

    fn expect_bytes(
        &self,
        entry: &'static str,
        tensor: &Tensor,
        expected: &[u8],
    ) -> Result<(), CatalogFailure> {
        self.expect_bytes_with(entry, tensor, expected, |_, _| Ok(String::new()))
    }

    fn expect_bytes_with(
        &self,
        entry: &'static str,
        tensor: &Tensor,
        expected: &[u8],
        detail: impl FnOnce(usize, &[u8]) -> Result<String, CatalogFailure>,
    ) -> Result<(), CatalogFailure> {
        // A cold binding audit constructs the actual inputs without issuing
        // any computation. It has no output and cannot produce a report.
        #[cfg(test)]
        if self.audit.is_some() {
            return Ok(());
        }
        let got = tensor.read_to_host().map_err(|e| self.error(entry, e))?;
        if got.len() != expected.len() {
            return Err(self.error(
                entry,
                format!("read {} bytes, expected {}", got.len(), expected.len()),
            ));
        }
        if let Some(i) = got
            .iter()
            .zip(expected)
            .position(|(got, expected)| got != expected)
        {
            let detail = detail(i, &got)?;
            self.comparison_failed.set(true);
            return Err(self.error(
                entry,
                format!(
                    "{} {:?} byte {i} was {:#04x}, expected {:#04x}{}",
                    tensor.element().name(),
                    tensor.extents(),
                    got[i],
                    expected[i],
                    detail
                ),
            ));
        }
        Ok(())
    }
}

// Whole packets of every registered packed representation.
const WIDTH: u64 = 256;

impl Checks<'_> {
    fn embedding(&self, plan: &TargetProgramPlan) -> Result<(), CatalogFailure> {
        let spec = compiled::target_embedding_spec(plan, self.catalog.precision().clone());
        let table = self.weight(spec.ew, &[1, WIDTH])?;
        let tokens = self.signed(&[2], &[0, -1])?;
        let mut embedded = self.zeros(spec.a, &[2, WIDTH])?;
        let mut widened = self.zeros(Element::f32(), &[2, WIDTH])?;
        self.run::<entries::embedding_rows::Entry>(
            &spec,
            &entries::embedding_rows::Args {
                table: &table,
                tokens: CertifiedTensor::host(&tokens),
                directory: None,
                scale: 2.0,
                eps: 0.0,
                embedded: &mut embedded,
                widened: &mut widened,
            },
            &[("X", 1)],
        )?;
        let value = if spec.normalize { 1.0 } else { 2.0 };
        let expected = [[value; WIDTH as usize], [0.0; WIDTH as usize]].concat();
        self.expect("embedding_rows", &embedded, &expected)?;
        self.expect("embedding_rows", &widened, &expected)?;
        let mut out = self.zeros(Element::f32(), &[2, WIDTH])?;
        self.run::<entries::conditioning_overlay::Entry>(
            &compiled::conditioning_overlay_spec(self.catalog.precision().clone()),
            &entries::conditioning_overlay::Args {
                input: &widened,
                out: &mut out,
            },
            &[],
        )?;
        self.expect("conditioning_overlay", &out, &expected)
    }

    fn streams(&self, plan: &TargetProgramPlan) -> Result<(), CatalogFailure> {
        if !plan.blocks().iter().any(|b| b.block_streams().is_some()) {
            return Ok(());
        }
        let f = Element::f32();
        let rows = self.tensor(f, &[1, 2], &[2., -1.])?;
        let scales = self.tensor(f, &[2], &[1., 2.])?;
        let mut result = self.zeros(f, &[1, 4])?;
        self.run::<entries::repeat_rows::Entry>(
            &compiled::repeat_rows_spec(self.catalog.precision().clone()),
            &entries::repeat_rows::Args {
                rows: &rows,
                scales: &scales,
                result: &mut result,
            },
            &[],
        )?;
        self.expect("repeat_rows", &result, &[2., -1., 4., -2.])?;
        let residual = result
            .reshape(&[1, 2, 2])
            .map_err(|e| self.error("stream_join", e))?;
        let post = self.tensor(f, &[1, 2], &[2., -1.])?;
        let comb = self.tensor(f, &[1, 2, 2], &[0., 1., 1., 0.])?;
        for spec in self.specs.specs_for::<entries::stream_join::Entry>() {
            let mut result = self.zeros(f, &[1, 2, 2])?;
            self.run::<entries::stream_join::Entry>(
                spec,
                &entries::stream_join::Args {
                    residual: &residual,
                    y: &rows,
                    post: Some(&post),
                    comb: spec.has_comb.then_some(&comb),
                    result: &mut result,
                },
                &[],
            )?;
            let expected = if spec.has_comb {
                [8., -4., 0., 0.]
            } else {
                [6., -3., 2., -1.]
            };
            self.expect("stream_join", &result, &expected)?;
        }
        Ok(())
    }

    // A projection witness is computed from the same physical weight as the
    // dot product. Different ports of a single entry can have different runs.
    fn matrix_weight(
        &self,
        element: Element,
        rows: u64,
        columns: u64,
        bounded: bool,
    ) -> Result<(Tensor, Option<Tensor>), CatalogFailure> {
        use entries::packing_bound;
        let weight = self.weight(element, &[rows, columns])?;
        if !bounded {
            return Ok((weight, None));
        }
        let run = element
            .packing_run()
            .filter(|run| columns.is_multiple_of(*run))
            .ok_or_else(|| {
                self.error(
                    "packing_bound",
                    format!("invalid {element:?} width {columns}"),
                )
            })?;
        let mut bound = self.zeros(Element::f32(), &[columns / run])?;
        // Preparing a witness does not independently verify its unscaled
        // integer codes. Only the projection receives a numerical observation.
        self.run_fixed_exact::<packing_bound::Entry>(
            &packing_bound::Spec {
                w: element,
                precision: seismic::PrecisionContract::Exact,
            },
            &packing_bound::Args {
                weight: &weight,
                bound: &mut bound,
            },
            &[],
        )?;
        Ok((weight, Some(bound)))
    }

    fn attention_projections(&self, width: u64) -> Result<(), CatalogFailure> {
        use entries::attention_project::{Args, Entry, ProjectMode};
        let f = Element::f32();
        for s in self.specs.specs_for::<Entry>() {
            // 1.5 is exactly representable even with an amax/6 block scale.
            // With norm present, r=1, eps=0 and norm=1.5 give the same x.
            let norm = s
                .has_input_norm
                .then(|| self.tensor(s.nw, &[width], &vec![1.5; width as usize]))
                .transpose()?;
            let input = if norm.is_some() { 1. } else { 1.5 };
            let hidden = self.tensor(f, &[1, width], &vec![input; width as usize])?;
            let mut dims = Vec::new();
            let mut matrix = |name, present: bool, element, bounded| {
                if present {
                    let (w, b) = self.matrix_weight(element, 1, width, bounded)?;
                    Ok((Some(w), b))
                } else {
                    dims.push((name, 0));
                    Ok::<_, CatalogFailure>((None, None))
                }
            };
            let (q, qb) = matrix("Q", s.has_query_weight, s.qw, s.has_query_bound)?;
            let (g, gb) = matrix("GR", s.has_gate_weight, s.gw, s.has_gate_bound)?;
            let (k, kb) = matrix("K", s.has_key_weight, s.kw, s.has_key_bound)?;
            let (v, vb) = matrix("V", s.has_value_weight, s.vw, s.has_value_bound)?;
            let (iq, _) = matrix("IQ", s.has_indexer_query_weight, s.iqw, false)?;
            let (ik, _) = matrix("IK", s.has_indexer_key_weight, s.ikw, false)?;
            let output = |present: bool, element| {
                present
                    .then(|| self.tensor(element, &[1, 1], &[-1.]))
                    .transpose()
            };
            let mut qo = output(s.has_query_out, s.y)?;
            let mut go = output(s.has_gate_out, s.y)?;
            let mut ko = output(s.has_key_out, s.y)?;
            let mut vo = output(s.has_value_out, s.y)?;
            let mut iqo = output(s.has_indexer_query_out, s.y)?;
            let mut iko = output(s.has_indexer_key_out, s.iy)?;
            let scale = self.tensor(f, &[1], &[0.5])?;
            self.run::<Entry>(
                s,
                &Args {
                    hidden: &hidden,
                    input_norm: norm.as_ref(),
                    query_weight: q.as_ref(),
                    gate_weight: g.as_ref(),
                    key_weight: k.as_ref(),
                    value_weight: v.as_ref(),
                    indexer_query_weight: iq.as_ref(),
                    indexer_key_weight: ik.as_ref(),
                    query_scale: s.has_query_scale.then_some(&scale),
                    gate_scale: s.has_gate_scale.then_some(&scale),
                    key_scale: s.has_key_scale.then_some(&scale),
                    value_scale: s.has_value_scale.then_some(&scale),
                    query_bound: qb.as_ref(),
                    gate_bound: gb.as_ref(),
                    key_bound: kb.as_ref(),
                    value_bound: vb.as_ref(),
                    eps: 0.,
                    query_out: qo.as_mut(),
                    gate_out: go.as_mut(),
                    key_out: ko.as_mut(),
                    value_out: vo.as_mut(),
                    indexer_query_out: iqo.as_mut(),
                    indexer_key_out: iko.as_mut(),
                },
                &dims,
            )?;
            let history = matches!(s.mode, ProjectMode::DraftHistoryOnly);
            for (port, out, scaled, cleared) in [
                ("query", qo, s.has_query_scale, history),
                ("gate", go, s.has_gate_scale, history),
                ("key", ko, s.has_key_scale, false),
                ("value", vo, s.has_value_scale, false),
                ("indexer_query", iqo, false, false),
                ("indexer_key", iko, false, false),
            ] {
                if let Some(out) = out {
                    let dot = if cleared { 0. } else { 1.5 * width as f32 };
                    let expected = if scaled { dot * 0.5 } else { dot };
                    self.expect_bytes_with(
                        "attention_project",
                        &out,
                        &dense_bytes(out.element(), &[expected]),
                        |_, _| Ok(format!(" in {port}")),
                    )?;
                }
            }
        }
        Ok(())
    }

    fn projections(&self) -> Result<(), CatalogFailure> {
        let f = Element::f32();
        for spec in self.specs.specs_for::<entries::project_rows::Entry>() {
            let (matrix, bound) = self.matrix_weight(spec.w, 2, WIDTH, spec.has_weight_bound)?;
            let weight = matrix
                .reshape(&[1, 2, WIDTH])
                .map_err(|e| self.error("project_rows", e))?;
            // 1.5 = 6 * 2^-2, exactly representable by an amax/6 block scale.
            let source = self.tensor(
                spec.a,
                &[2, 1, WIDTH],
                &[[1.5; WIDTH as usize], [-1.5; WIDTH as usize]].concat(),
            )?;
            let scale = self.tensor(f, &[1], &[0.5])?;
            let mut out = self.zeros(spec.y, &[2, 1, 2])?;
            self.run::<entries::project_rows::Entry>(
                spec,
                &entries::project_rows::Args {
                    source: &source,
                    weight: &weight,
                    weight_scale: spec.has_weight_scale.then_some(&scale),
                    weight_bound: bound.as_ref(),
                    out: &mut out,
                },
                &[],
            )?;
            let sum = 1.5 * WIDTH as f32 * if spec.has_weight_scale { 0.5 } else { 1. };
            self.expect("project_rows", &out, &[sum, sum, -sum, -sum])?;
        }
        let residual = self.tensor(f, &[2, 2], &[1., 2., 3., 4.])?;
        let projected = self.tensor(f, &[1, 2], &[-2., 2.])?;
        let rows = self.words(&[1], &[1])?;
        for spec in self.specs.specs_for::<entries::post_norm_residual::Entry>() {
            let norm = self.tensor(spec.nw, &[2], &[1., 2.])?;
            let mut out = self.zeros(f, &[1, 2])?;
            self.run::<entries::post_norm_residual::Entry>(
                spec,
                &entries::post_norm_residual::Args {
                    residual: &residual,
                    projected: &projected,
                    norm: &norm,
                    out_rows: CertifiedTensor::host(&rows),
                    eps: 0.,
                    scale: 2.,
                    out: &mut out,
                },
                &[],
            )?;
            self.expect("post_norm_residual", &out, &[4., 12.])?;
        }
        for spec in self
            .specs
            .specs_for::<entries::gated_post_norm_residual::Entry>()
        {
            let norm = self.tensor(spec.nw, &[2], &[1., 2.])?;
            let gate = self.tensor(spec.gw, &[2], &[2., -1.])?;
            let mut out = self.zeros(f, &[1, 2])?;
            self.run::<entries::gated_post_norm_residual::Entry>(
                spec,
                &entries::gated_post_norm_residual::Args {
                    residual: &residual,
                    projected: &projected,
                    norm: &norm,
                    gate: &gate,
                    out_rows: CertifiedTensor::host(&rows),
                    eps: 0.,
                    out: &mut out,
                },
                &[],
            )?;
            self.expect("gated_post_norm_residual", &out, &[5., -2.])?;
        }
        Ok(())
    }

    fn readout(&self, plan: &TargetProgramPlan) -> Result<(), CatalogFailure> {
        let f = Element::f32();
        let hidden = self.tensor(
            f,
            &[2, 1, WIDTH],
            &[[1.; WIDTH as usize], [-1.; WIDTH as usize]].concat(),
        )?;
        let rows = self.words(&[2], &[1, 0])?;
        let expected = [[-1.; WIDTH as usize], [1.; WIDTH as usize]].concat();
        let readout = plan.readout();
        let has_norm = !plan
            .blocks()
            .first()
            .is_some_and(|block| block.block_streams().is_some());
        let precision = self.catalog.precision().clone();
        // The same computation serves weighted decoder entry (F32 output)
        // and readout features, potentially with distinct weight dtypes.
        for spec in self
            .specs
            .specs_for::<entries::readout_features_rows::Entry>()
        {
            let norm = self.tensor(spec.nw, &[WIDTH], &[1.; WIDTH as usize])?;
            let mut out = self.zeros(spec.a, &[2, WIDTH])?;
            self.run::<entries::readout_features_rows::Entry>(
                spec,
                &entries::readout_features_rows::Args {
                    hidden: &hidden,
                    norm: spec.has_norm.then_some(&norm),
                    out_rows: CertifiedTensor::host(&rows),
                    eps: 0.,
                    out: &mut out,
                },
                &[],
            )?;
            self.expect("readout_features_rows", &out, &expected)?;
        }
        let norm = self.tensor(readout.norm, &[WIDTH], &[1.5; WIDTH as usize])?;
        let hidden = if has_norm {
            hidden
        } else {
            self.tensor(
                f,
                &[2, 1, WIDTH],
                &[[1.5; WIDTH as usize], [-1.5; WIDTH as usize]].concat(),
            )?
        };
        match readout.head {
            ReadoutHead::Packed { .. } => {
                let mut logits = self.zeros(f, &[2, 1])?;
                let spec =
                    compiled::readout_head_spec_from_binding(&readout, has_norm, None, precision);
                let weight = self.weight(spec.ow, &[1, WIDTH])?;
                let scale = self.tensor(f, &[1], &[0.5])?;
                self.run::<entries::readout_head_rows::Entry>(
                    &spec,
                    &entries::readout_head_rows::Args {
                        hidden: &hidden,
                        norm: has_norm.then_some(&norm),
                        weight: &weight,
                        weight_scale: spec.has_weight_scale.then_some(&scale),
                        out_rows: CertifiedTensor::host(&rows),
                        eps: 0.,
                        out: &mut logits,
                    },
                    &[],
                )?;
                let sum = 1.5 * WIDTH as f32 * if spec.has_weight_scale { 0.5 } else { 1. };
                self.expect("readout_head_rows", &logits, &[-sum, sum])?;
            }
            ReadoutHead::Qualified { .. } => {
                let spec = compiled::readout_planes_spec(
                    readout.activation,
                    readout.norm,
                    has_norm,
                    None,
                    precision,
                );
                const GROUPS: u64 = WIDTH / 32;
                let scales = self.tensor(Element::f16(), &[1, GROUPS], &[1.; GROUPS as usize])?;
                let bit3 = self.zeros(Element::u32(), &[1, GROUPS])?;
                // Top code equal to the bias and only the lowest plane set
                // decodes to +1 for both four- and eight-bit planes.
                for (planes, word) in [(1, 0xaaaa_aaaau32), (3, 0x8888_8888u32)] {
                    let top = self.words(
                        &[1, GROUPS, planes + 1],
                        &vec![word; (GROUPS * (planes + 1)) as usize],
                    )?;
                    let mut low = vec![0; (GROUPS * planes) as usize];
                    for group in low.chunks_exact_mut(planes as usize) {
                        *group.last_mut().unwrap() = u32::MAX;
                    }
                    let rest = self.words(&[1, GROUPS, planes], &low)?;
                    let mut logits = self.zeros(f, &[2, 1])?;
                    self.run::<entries::readout_planes_rows::Entry>(
                        &spec,
                        &entries::readout_planes_rows::Args {
                            hidden: &hidden,
                            norm: has_norm.then_some(&norm),
                            top: &top,
                            bit3: &bit3,
                            rest: &rest,
                            scales: &scales,
                            out_rows: CertifiedTensor::host(&rows),
                            eps: 0.,
                            logits: &mut logits,
                        },
                        &[],
                    )?;
                    self.expect(
                        "readout_planes_rows",
                        &logits,
                        &[-1.5 * WIDTH as f32, 1.5 * WIDTH as f32],
                    )?;
                }
            }
        }
        Ok(())
    }

    fn sampling(&self) -> Result<(), CatalogFailure> {
        use entries::sample_rows::{Args, Entry, SampleStatus};
        let absent = f32::NEG_INFINITY;
        let logits = self.tensor(
            Element::f32(),
            &[3, 3],
            &[0., 2., 2., absent, absent, absent, 1., f32::NAN, 0.],
        )?;
        let mask = self.words(&[3, 1], &[0b101, 0b111, 0b101])?;
        let draws = self.zeros(Element::u32(), &[3, 6])?;
        for masked in [false, true] {
            let spec = compiled::sample_rows_spec(masked, self.catalog.precision().clone());
            let mut tokens = self.zeros(Element::i32(), &[3])?;
            let mut status = self.zeros(Element::u32(), &[3])?;
            self.run::<Entry>(
                &spec,
                &Args {
                    logits: &logits,
                    mask: masked.then_some(&mask),
                    draws: &draws,
                    tokens: &mut tokens,
                    status: &mut status,
                },
                &[],
            )?;
            self.expect_words(
                "sample_rows",
                &tokens,
                &[if masked { 2 } else { 1 }, u32::MAX, u32::MAX],
            )?;
            self.expect_words(
                "sample_rows",
                &status,
                &[
                    SampleStatus::Ok as u32,
                    SampleStatus::NoCompeting as u32,
                    SampleStatus::NonFinite as u32,
                ],
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
struct BindAudit<'a> {
    target: &'a seismic::DeviceSpec,
    entries: RefCell<Vec<(&'static str, RowRegime, Result<(), String>)>>,
}

/// Construct the same typed arguments as native qualification, using CPU
/// storage solely for view metadata and host-certified input values.
#[cfg(test)]
pub(crate) fn inspect_probe_bindings(
    catalog: &TargetCatalog,
    target: &seismic::DeviceSpec,
    hidden: u64,
    plan: &crate::ProgramPlan,
    specs: &DiagnosticSpecs,
) -> Result<Vec<(&'static str, RowRegime, Result<(), String>)>, CatalogFailure> {
    let audit = BindAudit {
        target,
        entries: RefCell::new(Vec::new()),
    };
    let probes = RefCell::new(Vec::new());
    let charges = Charges::tally(catalog.device());
    let comparison_failed = std::cell::Cell::new(false);
    let check = Checks {
        audit: Some(&audit),
        charges: &charges,
        comparison_failed: &comparison_failed,
        catalog,
        specs,
        probes: &probes,
        regime: RowRegime::Decode,
    };
    exercise_target(Checks { ..check }, plan)?;
    // Recheck the mixed witness geometry at the model width in addition to
    // the compact numerical fixture. No values are executed on this path.
    if hidden != WIDTH {
        check.attention_projections(hidden)?;
    }
    let decoder_calls = audit.entries.borrow().len();
    let storage = Checks {
        regime: RowRegime::General,
        ..check
    };
    use super::ImportKernels;
    use crate::programs::native_state::{StateCopyFixture, state_copy_spec};
    for &slot in plan.imports() {
        let (source, mut destination, _) = ImportKernels::fixture(&charges, slot)?;
        match ImportKernels::of(slot) {
            ImportKernels::Dense(spec) => storage.run_fixed_exact::<entries::import_dense::Entry>(
                &spec,
                &entries::import_dense::Args {
                    source: &source,
                    destination: &mut destination,
                },
                &[],
            )?,
            ImportKernels::Repack { repack, .. } => {
                storage.run_fixed_exact::<entries::repack_weight::Entry>(
                    &repack,
                    &entries::repack_weight::Args {
                        source: &source,
                        destination: &mut destination,
                    },
                    &[],
                )?
            }
        }
    }
    for &element in plan.state().copies() {
        let mut fixture = StateCopyFixture::new(&charges, element)
            .map_err(|error| storage.error("copy_rows", error))?;
        storage.run::<entries::copy_rows::Entry>(
            &state_copy_spec(element),
            &entries::copy_rows::Args {
                rows: &mut fixture.rows,
                from: CertifiedTensor::host(&fixture.from),
                to: CertifiedTensor::host(&fixture.to),
                slab_rows: 1,
            },
            &[],
        )?;
    }
    assert!(
        probes.into_inner().is_empty(),
        "offline checks must never issue a probe"
    );
    let entries = audit.entries.into_inner();
    assert_eq!(
        entries.len() - decoder_calls,
        plan.imports().len() + plan.state().copies().len()
    );
    Ok(entries)
}

#[cfg(test)]
mod tests;
