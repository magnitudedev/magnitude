//! Shared coordinate equations for source selection and the executable ABI.
use super::*;

pub(in crate::execution) fn index<'a, 'b>(
    args: &'a DispatchArgs<'b>,
) -> Result<(HashMap<&'b str, &'a BoundArg<'b>>, bool), DispatchError> {
    // Index arguments by parameter name for O(1) lookup.
    let mut arg_map: HashMap<&str, &BoundArg<'_>> = HashMap::with_capacity(args.params.len());
    let mut supplied_dims = false;
    for (name, val) in &args.params {
        supplied_dims |= matches!(
            val,
            BoundArg::Dim(_) | BoundArg::Scalar(ScalarArg::U32(_) | ScalarArg::U64(_))
        );
        if arg_map.insert(*name, val).is_some() {
            return Err(DispatchError::UnexpectedArgKind {
                param: (*name).to_owned(),
                expected: "a single argument per parameter",
            });
        }
    }

    Ok((arg_map, supplied_dims))
}

pub(in crate::execution) fn scalar(
    sv: ScalarArg,
    name: &str,
    index: bool,
) -> Result<(i64, u64), DispatchError> {
    let (int_val, raw_word) = match sv {
        ScalarArg::F32(v) => (0i64, u64::from(v.to_bits())),
        ScalarArg::U16(v) => (i64::from(v), u64::from(v)),
        ScalarArg::I32(v) => (i64::from(v), u64::from(v as u32)),
        ScalarArg::U32(v) => (i64::from(v), u64::from(v)),
        ScalarArg::U64(v) if index && v > u64::from(u32::MAX) => {
            return Err(DispatchError::UnexpectedArgKind {
                param: name.to_owned(),
                expected: "index fitting in u32",
            });
        }
        ScalarArg::U64(v) => (v as i64, v),
        ScalarArg::Bool(v) => (i64::from(v), u64::from(v)),
        ScalarArg::Range(start, end) => {
            if start.max(end) > u64::from(u32::MAX) {
                return Err(DispatchError::UnexpectedArgKind {
                    param: name.to_owned(),
                    expected: "range with u32 endpoints",
                });
            }
            let packed = start | (end << 32);
            (packed as i64, packed)
        }
        ScalarArg::OptIndex(opt) => {
            let word =
                seismic_lang::program::types::encode_optional_index(opt).ok_or_else(|| {
                    DispatchError::UnexpectedArgKind {
                        param: name.to_owned(),
                        expected: "absent or an index below the reserved u32::MAX code",
                    }
                })?;
            (i64::from(word as i32), u64::from(word))
        }
    };
    Ok((int_val, raw_word))
}

pub(in crate::execution) fn seed(
    entry_name: &str,
    inferred: &[DispatchDimParam],
    explicit: &[DispatchDimParam],
    arg_map: &HashMap<&str, &BoundArg<'_>>,
    val_env: &mut HashMap<ValId, i64>,
) -> Result<(), DispatchError> {
    // Seed the same equations resolved by explicit and inferred arguments.
    // A specialized extent must agree before any dispatch path can use it.
    for dim in inferred.iter().chain(explicit) {
        if let Some(value) = dim.specialized {
            bind_dimension(val_env, dim.val_id, i64::from(value))?;
        }
    }

    // 1b. Bind live logical dimensions not determined by any present tensor
    // extent or explicit scalar parameter (fail-closed if omitted).
    for dp in explicit {
        let Some(arg) = arg_map.get(dp.name.as_str()) else {
            return Err(DispatchError::MissingDim {
                entry: entry_name.to_owned(),
                dim: dp.name.clone(),
            });
        };
        let dim_i64 = dimension_value(dp, arg, entry_name)?;
        bind_dimension(val_env, dp.val_id, dim_i64)?;
    }

    Ok(())
}

pub(in crate::execution) fn extent(
    name: &str,
    axis: usize,
    expected_rank: usize,
    actual_ext: u64,
    multi_plane: Option<DispatchMultiPlaneSpec>,
) -> Result<i64, DispatchError> {
    let logical_ext = if axis + 1 == expected_rank {
        if let Some(mp) = multi_plane {
            actual_ext
                .checked_mul(u64::from(mp.codes_elems_per_u32))
                .ok_or_else(|| {
                    DispatchError::SymEval(format!(
                        "multi-plane tensor `{}` axis {axis} extent {actual_ext} overflows u64",
                        name
                    ))
                })?
        } else {
            actual_ext
        }
    } else {
        actual_ext
    };
    let ext_i64 = i64::try_from(logical_ext).map_err(|_| {
        DispatchError::SymEval(format!(
            "tensor `{}` axis {axis} extent {logical_ext} overflows i64",
            name
        ))
    })?;
    Ok(ext_i64)
}

pub(in crate::execution) fn solve(
    entry_name: &str,
    val_env: &mut HashMap<ValId, i64>,
    tensor_extents_env: &HashMap<(TensorId, usize), i64>,
    extent_eqs: Vec<(&SymExpr, i64, bool)>,
    inferred: &[DispatchDimParam],
    elided: &[ValId],
    supplied: Option<&HashMap<&str, &BoundArg<'_>>>,
) -> Result<(), DispatchError> {
    loop {
        let mut progress = false;
        for &(sym_ext, target, _) in &extent_eqs {
            if try_solve_sym_extent(sym_ext, target, val_env, tensor_extents_env)? {
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }

    // 2b. Redundant dimensions are assertions. They must agree with the value
    // inferred from the actual views, including products and affine extents.
    if let Some(arg_map) = supplied {
        for dp in inferred {
            let Some(arg) = arg_map.get(dp.name.as_str()) else {
                continue;
            };
            let actual = dimension_value(dp, arg, entry_name)?;
            let expected = *val_env.get(&dp.val_id).ok_or_else(|| {
                DispatchError::SymEval(format!("cannot infer dimension `{}`", dp.name))
            })?;
            if expected != actual {
                return Err(DispatchError::DimensionMismatch {
                    val_id: dp.val_id,
                    expected,
                    actual,
                });
            }
        }
    }

    // 2c. Resolve strictly dead symbolic dimensions (belonging exclusively to
    // elided optional tensor ports and never referenced by any live obligation)
    // deterministically to `0` (empty extent).
    for &vid in elided {
        val_env.entry(vid).or_insert(0);
    }

    // Solving an extent equation does not prove it: constants and
    // non-divisible products can be left untouched. Check every result
    // equally on direct, batched and graph binds.
    for (expr, actual, lease_header) in extent_eqs {
        let expected = eval_sym_expr(expr, val_env, tensor_extents_env)?;
        if expected < 0 || (expected != actual && !(lease_header && actual > expected)) {
            return Err(DispatchError::SymEval(format!(
                "tensor extent {actual} does not match {expected} in `{entry_name}`"
            )));
        }
    }

    Ok(())
}

pub(in crate::execution) fn check_plane(
    device: &Arc<DeviceInner>,
    plane: &TensorInner,
    name: &str,
    expected_rank: usize,
    is_slab: bool,
    exclusive: bool,
) -> Result<(), DispatchError> {
    if !Arc::ptr_eq(plane.device(), device) {
        return Err(DispatchError::DeviceMismatch {
            param: name.to_owned(),
        });
    }
    if exclusive && plane.is_read_only() {
        return Err(DispatchError::UnexpectedArgKind {
            param: name.to_owned(),
            expected: "writable tensor storage",
        });
    }
    if is_slab && !plane.binds_slab_port() {
        return Err(DispatchError::UnexpectedArgKind {
            param: name.to_owned(),
            expected: "slab tensor",
        });
    }
    // A slab view binds an address table. Reading that table as
    // contiguous elements is illegal unless no element is reachable.
    if !is_slab && plane.is_slab_view() && !plane.extents().contains(&0) {
        return Err(DispatchError::UnexpectedArgKind {
            param: name.to_owned(),
            expected: "plain tensor",
        });
    }
    let plane_rank = plane.extents().len();
    if plane_rank != expected_rank {
        return Err(DispatchError::RankMismatch {
            param: name.to_owned(),
            expected: expected_rank,
            actual: plane_rank,
        });
    }
    Ok(())
}
pub(in crate::execution) fn check_domains(
    domains: &[DispatchDomain],
    values: &HashMap<ValId, i64>,
) -> Result<(), DispatchError> {
    for domain in domains {
        let mut assignment = Assignment::new();
        for &(symbol, id) in &domain.arguments {
            let n = *values.get(&id).ok_or(DispatchError::UnboundSymbol(id))?;
            let n = u64::try_from(n).map_err(|_| {
                DispatchError::SymEval(format!(
                    "negative dimension {n} in the domain of `{}`",
                    domain.entry
                ))
            })?;
            assignment.bind(symbol, SymbolValue::Nat(n.into()));
        }
        match domain.predicate.evaluate(&domain.arena, &assignment) {
            Ok(true) => {}
            Ok(false) => {
                return Err(DispatchError::SymEval(format!(
                    "arguments violate the where clause of `{}`",
                    domain.entry
                )));
            }
            Err(EvalError::Unbound(symbol)) => {
                panic!("compiled domain omitted a free symbol {symbol:?}")
            }
            Err(error) => {
                return Err(DispatchError::SymEval(format!(
                    "undefined where clause of `{}` ({error:?})",
                    domain.entry
                )));
            }
        }
    }
    Ok(())
}

fn dimension_value(
    dp: &DispatchDimParam,
    arg: &BoundArg<'_>,
    entry_name: &str,
) -> Result<i64, DispatchError> {
    let dim_val = match arg {
        BoundArg::Dim(v) => *v,
        BoundArg::Scalar(ScalarArg::U64(v)) => *v,
        BoundArg::Scalar(ScalarArg::U32(v)) => u64::from(*v),
        _ => {
            return Err(DispatchError::UnexpectedArgKind {
                param: dp.name.clone(),
                expected: "logical dim",
            });
        }
    };
    let dim_i64 = i64::try_from(dim_val).map_err(|_| {
        DispatchError::SymEval(format!(
            "logical dimension `{}` value {dim_val} overflows i64 for `{entry_name}`",
            dp.name
        ))
    })?;
    Ok(dim_i64)
}
