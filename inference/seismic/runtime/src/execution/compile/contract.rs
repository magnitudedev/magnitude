//! Shape projection before choosing a launch, using the same extent
//! equations and domain predicates as executable dispatch.
use super::*;
use crate::api::device::DeviceInner;
use crate::execution::dispatch::{self, BoundArg, DispatchArgs, DispatchError, ScalarArg, shape};
use seismic_lang::program::types::{ViewBacking, ViewElem, ViewType};

pub(super) fn view_shape(
    entry: &LiftedRegionEntry,
    view: &ViewType,
) -> Result<(Vec<SymExpr>, Option<DispatchMultiPlaneSpec>), CompilationError> {
    let extents = seismic_loop_ir::compute::lift::lower_view_domain_extents(
        &view.domain,
        &entry.mono_entry.arena,
        &entry.lifted.symbols,
    )
    .map_err(CompilationError::Lift)?;
    let packed = match &view.elem {
        ViewElem::Packed(repr) => multi_plane_kv_spec(*repr),
        _ => None,
    };
    Ok((extents, packed))
}

struct View {
    name: String,
    tensor: TensorId,
    extents: Vec<SymExpr>,
    packed: Option<DispatchMultiPlaneSpec>,
    is_slab: bool,
    observes_presence: bool,
}

/// A checked entry on its original value IDs. It holds no executable, device,
/// argument references, reservation or mutable selection.
pub struct EntryContract {
    entry: Arc<LiftedRegionEntry>,
    name: String,
    views: Vec<View>,
    inferred: Vec<DispatchDimParam>,
    explicit: Vec<DispatchDimParam>,
    optional: Vec<DispatchDimParam>,
    domains: Vec<DispatchDomain>,
}

impl EntryContract {
    pub fn new(
        source: &str,
        name: &str,
        bindings: &StagedBindings,
        precision: &PrecisionContract,
    ) -> Result<Self, CompilationError> {
        let entry = lift_computation_entry_for_region(source, name, bindings, precision)?;
        let mono = &entry.mono_entry;
        let ir = &entry.lifted;
        if let Some(unknown) = bindings
            .known_dims
            .keys()
            .find(|n| !mono.schema.dimensions.iter().any(|d| &d.name == *n))
        {
            return Err(CompilationError::Schedule(ScheduleError::InvalidOption {
                detail: format!("unknown dimension {unknown} for {name}"),
            }));
        }
        let mut solved: HashSet<_> = ir.param_scalars.values().copied().collect();
        solved.extend(ir.program.dim_facts.known_consts.keys().copied());
        let selectors = seismic_schedule::planning::providers::contract_map::guarded_selectors(&ir.program)
            .collect::<HashSet<_>>();
        let mut views = Vec::new();
        let mut absent = HashSet::new();
        for p in &mono.schema.parameters {
            let ParameterKind::View(view) = &p.kind else {
                continue;
            };
            if !p.present {
                collect_view_domain_params(&view.domain, &mono.arena, &ir.symbols, &mut absent);
                continue;
            }
            let tensor = ir.param_tensors[&p.id];
            let (extents, packed) = view_shape(&entry, view)?;
            views.push(View {
                name: p.name.clone(),
                tensor,
                observes_presence: selectors.contains(&tensor)
                    && matches!(&view.elem, ViewElem::Refined(seismic_lang::program::types::RefinedIndexTy::OptIndex { .. })),
                extents,
                is_slab: matches!(&view.backing,ViewBacking::Storage(storage) if storage.slab.is_some()),
                packed,
            });
        }
        close_extents(&mut solved, || views.iter().flat_map(|v| v.extents.iter()));
        let domains = project_domain(&entry, name.to_owned(), |id| id)?
            .into_iter()
            .collect::<Vec<_>>();
        let mut inferred = Vec::new();
        let mut explicit = Vec::new();
        let mut optional = Vec::new();
        for dim in &mono.schema.dimensions {
            let Some(&SymExpr::Param(id)) = ir.symbols.get(&dim.symbol) else {
                continue;
            };
            let param = DispatchDimParam {
                name: dim.name.clone(),
                val_id: id,
                specialized: ir.program.dim_facts.known_consts.get(&id).copied(),
            };
            if solved.contains(&id) {
                inferred.push(param);
            } else if !absent.contains(&id)
                || domains
                    .iter()
                    .any(|d| d.arguments.iter().any(|&(_, v)| v == id))
            {
                explicit.push(param);
            } else {
                // Only executable liveness can prove that an optional axis is
                // dead. Keep explicit arguments and leave omissions structural.
                optional.push(param);
            }
        }
        Ok(Self {
            entry,
            name: name.to_owned(),
            views,
            inferred,
            explicit,
            optional,
            domains,
        })
    }

    pub(in crate::execution) fn lifted(&self) -> &LiftedRegionEntry {
        &self.entry
    }

    pub fn bindings(&self) -> &StagedBindings {
        &self.entry.bindings
    }
    pub fn bind_obligations(&self) -> &[BindObligation] {
        &self.entry.lifted.bind_obligations
    }
    pub fn is_static(&self) -> bool {
        self.entry
            .mono_entry
            .schema
            .dimensions
            .iter()
            .all(|d| self.bindings().known_dims.contains_key(&d.name))
    }

    pub fn resolve(
        &self,
        device: &Arc<DeviceInner>,
        args: &DispatchArgs<'_>,
    ) -> Result<StagedBindings, DispatchError> {
        let (map, _) = shape::index(args)?;
        let mut values = HashMap::new();
        for p in &self.entry.mono_entry.schema.parameters {
            if !p.present {
                continue;
            }
            if let Some(&id) = self.entry.lifted.param_scalars.get(&p.id) {
                let Some(BoundArg::Scalar(s)) = map.get(p.name.as_str()) else {
                    return Err(DispatchError::UnexpectedArgKind {
                        param: p.name.clone(),
                        expected: "scalar",
                    });
                };
                if !matches!(s, ScalarArg::F32(_)) {
                    values.insert(
                        id,
                        shape::scalar(*s, &p.name, matches!(&p.kind, ParameterKind::Refined(_)))?.0,
                    );
                }
            }
        }
        let mut bindings = self.project(&map, values, |view| {
            let check = |tensor: &Arc<crate::api::tensor::TensorInner>| {
                shape::check_plane(
                    device,
                    tensor,
                    &view.name,
                    view.extents.len(),
                    view.is_slab,
                    false,
                )
            };
            let tensor = match map.get(view.name.as_str()) {
                Some(BoundArg::Tensor { tensor, .. }) => {
                    check(tensor)?;
                    *tensor
                }
                Some(BoundArg::MultiPlaneTensor { planes, .. }) => {
                    for plane in planes {
                        check(plane)?;
                    }
                    *planes.first().ok_or_else(|| DispatchError::MissingArg {
                        param: view.name.clone(),
                    })?
                }
                _ => {
                    return Err(DispatchError::MissingArg {
                        param: view.name.clone(),
                    });
                }
            };
            Ok((tensor.extents(), view.packed))
        })?;
        for view in self.views.iter().filter(|v| v.observes_presence) {
            let Some(BoundArg::Tensor { tensor, mutable: false, cert: None }) =
                map.get(view.name.as_str()) else { continue };
            if let Some(count) = dispatch::present_indices(&device_index_cache(device), tensor) {
                bindings.present_indices.insert(view.name.clone(), count);
            }
        }
        Ok(bindings)
    }

    /// Project primary-plane view shapes before physical scratch or output allocation.
    /// The selected ABI still validates the eventual physical views on issue.
    pub fn resolve_shapes(
        &self,
        shapes: &[(&str, &[u64])],
        dims: &[(&str, u64)],
    ) -> Result<StagedBindings, DispatchError> {
        let mut views = HashMap::new();
        for &(name, shape) in shapes {
            if !self.views.iter().any(|v| v.name == name) || views.insert(name, shape).is_some() {
                return Err(DispatchError::UnexpectedArgKind {
                    param: name.into(),
                    expected: "one shape per present view",
                });
            }
        }
        let args = DispatchArgs {
            params: dims
                .iter()
                .map(|&(name, n)| (name, BoundArg::Dim(n)))
                .collect(),
            outputs: Vec::new(),
        };
        let (map, _) = shape::index(&args)?;
        self.project(&map, HashMap::new(), |view| {
            let extents =
                views
                    .get(view.name.as_str())
                    .ok_or_else(|| DispatchError::MissingArg {
                        param: view.name.clone(),
                    })?;
            Ok((*extents, view.packed))
        })
    }

    fn project<'a>(
        &self,
        args: &HashMap<&str, &BoundArg<'_>>,
        mut values: HashMap<ValId, i64>,
        mut view_shape: impl FnMut(
            &View,
        )
            -> Result<(&'a [u64], Option<DispatchMultiPlaneSpec>), DispatchError>,
    ) -> Result<StagedBindings, DispatchError> {
        for (&name, arg) in args {
            if matches!(arg, BoundArg::Dim(_))
                && !self
                    .entry
                    .mono_entry
                    .schema
                    .dimensions
                    .iter()
                    .any(|d| d.name == name)
            {
                return Err(DispatchError::UnexpectedArgKind {
                    param: name.into(),
                    expected: "declared dimension",
                });
            }
        }
        shape::seed(
            &self.name,
            &self.inferred,
            &self.explicit,
            args,
            &mut values,
        )?;
        for dim in &self.optional {
            if args.contains_key(dim.name.as_str()) {
                shape::seed(
                    &self.name,
                    &[],
                    std::slice::from_ref(dim),
                    args,
                    &mut values,
                )?;
            }
        }
        let mut extents = HashMap::new();
        let mut equations = Vec::new();
        for view in &self.views {
            let (actual, packed) = view_shape(view)?;
            if actual.len() != view.extents.len() {
                return Err(DispatchError::RankMismatch {
                    param: view.name.clone(),
                    expected: view.extents.len(),
                    actual: actual.len(),
                });
            }
            for (axis, (expr, &value)) in view.extents.iter().zip(actual).enumerate() {
                let n = shape::extent(&view.name, axis, actual.len(), value, packed)?;
                extents.insert((view.tensor, axis), n);
                if let SymExpr::Param(id) = expr {
                    dispatch::bind_dimension(&mut values, *id, n)?;
                } else {
                    equations.push((expr, n, false));
                }
            }
        }
        shape::solve(
            &self.name,
            &mut values,
            &extents,
            equations,
            &self.inferred,
            &[],
            Some(args),
        )?;
        shape::check_domains(&self.domains, &values)?;
        let mut bound = self.bindings().clone();
        for dim in self.inferred.iter().chain(&self.explicit).chain(
            self.optional
                .iter()
                .filter(|d| values.contains_key(&d.val_id)),
        ) {
            let value = *values
                .get(&dim.val_id)
                .ok_or(DispatchError::UnboundSymbol(dim.val_id))?;
            let n = u32::try_from(value).map_err(|_| {
                DispatchError::SymEval(format!("dimension {}={value} exceeds u32", dim.name))
            })?;
            bound.known_dims.insert(dim.name.clone(), n);
        }
        Ok(bound)
    }
}

pub(super) fn close_extents<'a, I: Iterator<Item = &'a SymExpr>>(
    solved: &mut HashSet<ValId>,
    exprs: impl Fn() -> I,
) {
    loop {
        let before = solved.len();
        for expr in exprs() {
            if let Some(id) = try_solve_extent_param(expr, solved) {
                solved.insert(id);
            }
        }
        if before == solved.len() {
            break;
        }
    }
}

pub(super) fn project_domain(
    entry: &LiftedRegionEntry,
    name: String,
    remap: impl Fn(ValId) -> ValId,
) -> Result<Option<DispatchDomain>, CompilationError> {
    let predicate = &entry.mono_entry.domain;
    if predicate.is_unconstrained() {
        return Ok(None);
    }
    let arena = &entry.mono_entry.arena;
    let mut arguments = Vec::new();
    for symbol in predicate.free_symbols(arena) {
        let Some(SymExpr::Param(local)) = entry.lifted.symbols.get(&symbol) else {
            return Err(CompilationError::Lift(LiftError::UnboundSymbol(symbol)));
        };
        arguments.push((symbol, remap(*local)));
    }
    Ok(Some(DispatchDomain {
        entry: name,
        arena: Arc::clone(arena),
        predicate: predicate.clone(),
        arguments,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_contract_preserves_dynamic_guards_and_rejects_stale_bindings() {
        let source = "fn guarded<dim K, dim D>(
            x: &[K] f32, unused: Option<&[D] f32>, y: &mut [K] f32)
            where D == 0 || K % D == 0 {
                par for i in 0..K { y[i] = x[i] + 1.0; }
            }";
        let mut bindings = StagedBindings::default();
        bindings.optional_ports.insert("unused".into(), false);
        let request = |bindings: &StagedBindings| {
            EntryContract::new(
                source,
                "guarded",
                bindings,
                &PrecisionContract::default_fidelity_margin(),
            )
            .unwrap()
        };
        let contract = request(&bindings);
        assert!(!contract.is_static());
        let shapes: &[(&str, &[u64])] = &[("x", &[32]), ("y", &[32])];
        let bind = |dims: &[(&str, u64)]| contract.resolve_shapes(shapes, dims);
        assert!(matches!(bind(&[]), Err(DispatchError::MissingDim { .. })));
        assert!(bind(&[("D", 3)]).is_err());
        assert!(bind(&[("D", 8), ("K", 31)]).is_err());
        assert!(bind(&[("D", 8), ("missing", 2)]).is_err());
        assert!(bind(&[("D", 8), ("D", 8)]).is_err());
        let zero = bind(&[("D", 0)]).unwrap();
        assert_eq!(zero.known_dims["D"], 0);
        assert_eq!(zero.known_dims["K"], 32);
        let second = bind(&[("D", 8)]).unwrap();
        assert_ne!(zero.stable_digest(), second.stable_digest());
        let concrete = request(&second);
        assert!(concrete.is_static());
        assert_eq!(
            concrete.resolve_shapes(shapes, &[]).unwrap().known_dims,
            second.known_dims
        );
        assert!(concrete.resolve_shapes(shapes, &[("D", 0)]).is_err());
        assert!(
            concrete
                .resolve_shapes(&[("x", &[16]), ("y", &[16])], &[("D", 8)])
                .is_err()
        );
        assert!(bind(&[("D", 0)]).is_ok());
        assert!(contract.bindings().known_dims.is_empty());
    }

    #[test]
    fn entry_contract_specialized_factor_does_not_mask_a_remainder() {
        let mut bindings = StagedBindings::default();
        bindings.known_dims.insert("D".into(), 3);
        let contract = EntryContract::new(
            "fn copy<dim M, dim D>(x: &[M * D] f32, y: &mut [M * D] f32) {
                par for i in 0..(M * D) { y[i] = x[i]; }
            }",
            "copy",
            &bindings,
            &PrecisionContract::Exact,
        )
        .unwrap();
        let solve = |n| contract.resolve_shapes(&[("x", &[n]), ("y", &[n])], &[]);
        assert_eq!(solve(12).unwrap().known_dims["M"], 4);
        assert!(solve(11).is_err());
        assert_eq!(solve(0).unwrap().known_dims["M"], 0);
    }

    #[test]
    fn entry_contract_packed_widths_agree_before_formation() {
        let mut bindings = StagedBindings::default();
        for (key, name) in [("K", "AffineK8"), ("V", "AffineV4")] {
            bindings.reprs.insert(
                key.into(),
                seismic_lang::registry::representation(name).unwrap(),
            );
        }
        let contract = EntryContract::new(
            "fn kv_probe<dim T, dim KV, dim W, K: Numeric, V: Numeric>(
                history_k: &[T, KV, W] K, history_v: &[T, KV, W] V,
                out: &mut [T, KV, W] f32,
             ) {
                par for (t, kv, c) in (0..T, 0..KV, 0..W) {
                    out[t, kv, c] = f32(history_k[t, kv, c]) + f32(history_v[t, kv, c]);
                }
             }",
            "kv_probe",
            &bindings,
            &PrecisionContract::default_fidelity_margin(),
        )
        .unwrap();
        let solve = |v| {
            contract.resolve_shapes(
                &[
                    ("history_k", &[4, 2, 16]),
                    ("history_v", &[4, 2, v]),
                    ("out", &[4, 2, 64]),
                ],
                &[],
            )
        };
        assert_eq!(solve(8).unwrap().known_dims["W"], 64);
        assert!(solve(16).is_err());
    }
}
