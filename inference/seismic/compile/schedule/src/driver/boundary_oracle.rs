//! Adversarial Boundary-Lattice Validator (Deep-Dive 44) for `seismic-schedule`.
//!
//! Systematically evaluates `launch::legalize_contract_grid` and
//! `GridSpecializationBounds::dim_proven_within_limit` across target grid caps
//! (CUDA, Vulkan, Metal, tight synthetic caps), tile sizes, and symbolic/concrete
//! extents over the boundary lattice, explicitly guarding Item 2 (MMA/MRW
//! unknown-X rejection and rank-3 MMA X-linearization parity).

use std::collections::HashMap;

use seismic_loop_ir::{SymExpr, TensorDecl, TensorId, ValId};

use super::launch::{legalize_contract_grid, LegalizedContractGrid};
use crate::{DispatchGrid, GridSpecializationBounds};

const LATTICE_U32: &[u32] = &[
    0,
    1,
    2,
    15,
    16,
    32767,
    32768,
    65535,
    65536,
    1 << 28,
    i32::MAX as u32,
    u32::MAX - 1,
    u32::MAX,
];

fn eval_sym_exact_u64(expr: &SymExpr, params: &HashMap<ValId, u64>) -> u64 {
    match expr {
        SymExpr::Const(v) => (*v).max(0) as u64,
        SymExpr::Param(vid) => *params.get(vid).unwrap_or(&1),
        SymExpr::Add(a, b) => eval_sym_exact_u64(a, params).saturating_add(eval_sym_exact_u64(b, params)),
        SymExpr::Sub(a, b) => eval_sym_exact_u64(a, params).saturating_sub(eval_sym_exact_u64(b, params)),
        SymExpr::Mul(a, b) => eval_sym_exact_u64(a, params).saturating_mul(eval_sym_exact_u64(b, params)),
        SymExpr::FloorDiv(a, b) => {
            let d = eval_sym_exact_u64(b, params);
            if d == 0 { 0 } else { eval_sym_exact_u64(a, params) / d }
        }
        SymExpr::CeilDiv(a, b) => {
            let d = eval_sym_exact_u64(b, params);
            if d == 0 { 0 } else { eval_sym_exact_u64(a, params).div_ceil(d) }
        }
        SymExpr::Min(a, b) => eval_sym_exact_u64(a, params).min(eval_sym_exact_u64(b, params)),
        SymExpr::Max(a, b) => eval_sym_exact_u64(a, params).max(eval_sym_exact_u64(b, params)),
        SymExpr::Axis(_) | SymExpr::Extent { .. } => 1,
    }
}

/// Item 2 witness + exhaustive boundary-lattice oracle for `legalize_contract_grid`
/// and `GridSpecializationBounds::dim_proven_within_limit`.
#[test]
fn boundary_oracle_launch_contract_grid_soundness() {
    let tensor_map: HashMap<TensorId, &TensorDecl> = HashMap::new();
    let bounds = GridSpecializationBounds::default();
    let m_id = ValId(0);
    let n_id = ValId(1);
    let p_m = SymExpr::Param(m_id);
    let p_n = SymExpr::Param(n_id);

    // Explicit Item 2 witness A: direct MMA/MRW MUST reject unknown `X` bound
    // on Vulkan (`max_grid_dim[0] = 65535`) even when `Y` and `Z` fit!
    assert_eq!(
        legalize_contract_grid(
            &SymExpr::Const(64),
            64,
            &p_n,
            64,
            &SymExpr::Const(1),
            [65535, 65535, 65535],
            &bounds,
            &tensor_map,
            true,
            true,
        ),
        None,
        "Item 2 regression: direct MMA/MRW must reject unknown X bound on max_grid_dim.x = 65535"
    );

    // Explicit Item 2 witness B: rank-3 MMA with batch=1 (`z_dim = 1`) and
    // overflowing `Y` (`M = 131072`, `tile_m = 1`, `N = 64`, `tile_n = 64`)
    // legalizes to `LinearizedX` cleanly with `grid = [131072, 1, 1]`.
    let rank3_plan = legalize_contract_grid(
        &SymExpr::Const(131072),
        1,
        &SymExpr::Const(64),
        64,
        &SymExpr::Const(1),
        [i32::MAX as u32, 65535, 65535],
        &bounds,
        &tensor_map,
        true,
        true,
    );
    assert!(
        matches!(
            rank3_plan,
            Some(LegalizedContractGrid::LinearizedX {
                grid: DispatchGrid::Direct([SymExpr::Const(131072), SymExpr::Const(1), SymExpr::Const(1)]),
                grid_stride_x: None,
                ..
            })
        ),
        "Item 2 witness B: expected LinearizedX([131072, 1, 1]), got {rank3_plan:?}"
    );

    // Exhaustive lattice sweep across target caps, tiles, and symbolic/concrete dims.
    let caps: &[[u32; 3]] = &[
        [4, 2, 1],
        [16, 16, 1],
        [65535, 65535, 65535],
        [i32::MAX as u32, 65535, 65535],
        [u32::MAX, u32::MAX, u32::MAX],
    ];
    let tiles: &[u32] = &[1, 2, 16, 64];
    let dim_exprs: Vec<SymExpr> = vec![
        SymExpr::Const(1),
        SymExpr::Const(64),
        SymExpr::Const(65535),
        SymExpr::Const(65536),
        SymExpr::Const(131072),
        SymExpr::Const(i32::MAX as i64),
        p_m.clone(),
        p_n.clone(),
    ];

    let mut params = HashMap::new();
    for &max_grid_dim in caps {
        for &tm in tiles {
            for &tn in tiles {
                for row_ext in &dim_exprs {
                    for col_ext in &dim_exprs {
                        for &allow_stride in &[false, true] {
                            let Some(plan) = legalize_contract_grid(
                                row_ext,
                                tm,
                                col_ext,
                                tn,
                                &SymExpr::Const(1),
                                max_grid_dim,
                                &bounds,
                                &tensor_map,
                                allow_stride,
                                true,
                            ) else {
                                continue;
                            };
                            let DispatchGrid::Direct([gx, gy, gz]) = (match &plan {
                                LegalizedContractGrid::Direct { grid } => grid,
                                LegalizedContractGrid::LinearizedX { grid, .. } => grid,
                            }) else {
                                continue;
                            };
                            // Every concrete valuation of (M, N) in the u32 lattice MUST
                            // stay within `max_grid_dim` on all 3 axes!
                            for &mv in &[0u32, 1, 65535, 65536, 1 << 28, u32::MAX] {
                                params.insert(m_id, u64::from(mv));
                                for &nv in LATTICE_U32 {
                                    params.insert(n_id, u64::from(nv));
                                    let vx = eval_sym_exact_u64(gx, &params);
                                    let vy = eval_sym_exact_u64(gy, &params);
                                    let vz = eval_sym_exact_u64(gz, &params);
                                    assert!(
                                        vx <= u64::from(max_grid_dim[0])
                                            && vy <= u64::from(max_grid_dim[1])
                                            && vz <= u64::from(max_grid_dim[2]),
                                        "legalize_contract_grid exceeded max_grid_dim={max_grid_dim:?} for row={row_ext:?}/{tm}, col={col_ext:?}/{tn}, plan={plan:?} at M={mv}, N={nv}: got [{vx}, {vy}, {vz}]"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
