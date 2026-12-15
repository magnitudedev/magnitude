//! Stable grouping, including padding, poisoned tails and partial windows.
use super::*;
use grouped::Tables;
const K: usize = 4;
struct GroupCase {
    rows: usize,
    experts: usize,
    tile: usize,
    routes: Vec<i32>,
}

impl GroupCase {
    /// Distinct experts per row, deliberately skewed so some experts fill
    /// several tiles and others none.
    fn new(rows: usize, experts: usize, tile: usize) -> Self {
        let mut routes = Vec::with_capacity(rows * K);
        for row in 0..rows {
            let mut chosen = Vec::new();
            let mut candidate = (row * 7 + row * row) % experts;
            while chosen.len() < K {
                let skewed = if row % 3 == 0 { candidate % 5 } else { candidate };
                if !chosen.contains(&(skewed as i32)) {
                    chosen.push(skewed as i32);
                }
                candidate = (candidate + 3) % experts;
            }
            routes.extend(chosen);
        }
        Self {
            rows,
            experts,
            tile,
            routes,
        }
    }

    fn blocks(&self) -> usize {
        group_blocks((self.rows * K) as u64, self.experts as u64, self.tile as u64) as usize
    }

    fn host(&self) -> Tables {
        Tables::reference(&self.routes, K, self.experts, self.tile, self.blocks())
    }

    /// The tables' contract: blocks past `used` carry none, so their `order`
    /// and `blocks` entries are dropped.
    fn contract(&self, mut tables: Tables) -> Tables {
        tables.blocks.truncate(tables.used as usize);
        tables.order.truncate(tables.used as usize * self.tile);
        tables
    }

    /// Every choice maps to a tile row of its own expert holding its row,
    /// experts own contiguous ascending block ranges, and every other slot
    /// of a used block is padding.
    fn check_round_trip(&self, tables: Tables) {
        let Tables {
            counts,
            order,
            inverse,
            blocks,
            used,
        } = &self.contract(tables);
        let tile = self.tile as i32;
        let mut claimed = vec![false; order.len()];
        for row in 0..self.rows {
            for choice in 0..K {
                let flat = row * K + choice;
                let position = inverse[flat];
                assert_eq!(order[position as usize], row as i32, "order of choice {flat}");
                assert_eq!(
                    blocks[(position / tile) as usize],
                    self.routes[flat] as u32,
                    "expert of choice {flat}"
                );
                assert!(!claimed[position as usize], "position {position} claimed twice");
                claimed[position as usize] = true;
            }
        }
        for (position, claimed) in claimed.iter().enumerate() {
            if !claimed {
                assert_eq!(order[position], -1, "padding at {position}");
            }
        }
        assert_eq!(*used as usize, blocks.len(), "used blocks");
        assert!(
            blocks.iter().all(|&b| (b as usize) < self.experts),
            "used blocks have experts"
        );
        assert!(blocks.windows(2).all(|w| w[0] <= w[1]), "experts ascend");
        for expert in 0..self.experts as i32 {
            let count = self.routes.iter().filter(|&&e| e == expert).count() as u32;
            assert_eq!(counts[expert as usize], count, "count of expert {expert}");
            let tiles = blocks.iter().filter(|&&b| b == expert as u32).count() as u32;
            assert_eq!(tiles, count.div_ceil(tile as u32), "tiles of expert {expert}");
        }
    }
}

#[test]
fn stable_expert_permutation_spans_chunks_and_partial_capacity() {
    for device in seismic_native_tests::every_device() {
        for (rows, e, tile) in [
            (1, 8, 4),
            (13, 8, 4),
            (37, 16, 8),
            (64, 32, 16),
            (200, 32, 32),
            (512, 256, 32),
            (4096, 256, 32),
            (16384, 256, 32),
        ] {
            let case = GroupCase::new(rows, e, tile);
            let tables = grouped::run(&device, &case.routes, K, e, tile, case.blocks(), 0..rows).unwrap();
            case.check_round_trip(tables.clone());
            let expected = case.contract(case.host());
            assert_eq!(
                case.contract(tables),
                expected,
                "rows {rows}, experts {e}, tile {tile}"
            );
            if rows == 512 {
                let mut large = vec![0; 16384 * K];
                let first = 17;
                large[first * K..(first + rows) * K].copy_from_slice(&case.routes);
                let mut actual = case.contract(
                    grouped::run(&device, &large, K, e, tile, case.blocks(), first..first + rows).unwrap(),
                );
                for row in &mut actual.order {
                    if *row >= 0 {
                        *row -= first as i32;
                    }
                }
                assert!(actual.inverse[..first * K]
                    .iter()
                    .chain(&actual.inverse[(first + rows) * K..])
                    .all(|&i| i == -1));
                actual.inverse = actual.inverse[first * K..(first + rows) * K].to_vec();
                assert_eq!(actual, expected);
            }
        }
    }
}
#[test]
fn absent_routes_are_distinct_from_invalid_indices() {
    for device in seismic_native_tests::every_device() {
        for e in [32, 512] {
            let mut routes = [-1, 0, 1, 2, 0, -1, 1, 3];
            let tables = grouped::run(&device, &routes, K, e, 4, 4, 0..2).unwrap();
            assert_eq!(&tables.counts[..4], &[2, 2, 1, 1]);
            assert_eq!(tables.inverse, [-1, 0, 4, 8, 1, -1, 5, 12]);
            assert_eq!(tables.used, 4);
            for bad in [-2, e as i32, e as i32 + 5] {
                routes[0] = bad;
                assert!(
                    grouped::run(&device, &routes, K, e, 4, 4, 0..2).is_err(),
                    "accepted {bad} for {e} experts"
                );
            }
        }
    }
}

#[path = "../common/formation.rs"]
mod formation;

#[test]
fn routed_group_checks_capacity_before_scatter() {
    use magnitude_kernels::entries::routed_group;
    let kernel = formation::prepare::<routed_group::Entry>(
        &formation::floor(seismic::BackendName::Cpu),
        &routed_group::Spec { precision: PrecisionContract::Exact },
    );
    let checks = kernel.artifact().step_graph().nodes().iter().filter_map(|node| {
        let seismic_schedule::StepNode::Kernel(step) = node else { return None };
        step.has_checks().then_some(step.block())
    }).collect::<Vec<_>>();
    assert!(!checks.is_empty(), "runtime block capacity must be checked");
    assert!(checks.iter().all(|block| *block == [1; 3]), "{checks:?}");
}

#[test]
fn routed_group_rejects_only_excess_live_tiles() {
    use seismic::kernel::DispatchError;
    for device in seismic_native_tests::every_device() {
        let routes = [0, 1, -1, 0];
        let error = grouped::run(&device, &routes, 2, 2, 4, 1, 0..2).unwrap_err();
        let DispatchError::CheckFailed { status, .. } = error else {
            panic!("expected a checked tile capacity failure, got {error:?}");
        };
        assert_eq!(status as u8, seismic_loop_ir::CheckReason::Index as u8);

        let sparse = grouped::run(&device, &routes, 2, 2, 4, 1, 1..2).unwrap();
        assert_eq!(sparse.used, 1);
        assert_eq!(sparse.inverse, [-1, -1, -1, 0]);
        assert_eq!(sparse.order, [1, -1, -1, -1]);
        let empty = grouped::run(&device, &routes, 2, 2, 4, 1, 0..0).unwrap();
        assert_eq!(empty.used, 0);
        assert_eq!(empty.counts, [0, 0]);
        assert_eq!(empty.inverse, [-1; 4]);
        assert_eq!(empty.order, [-1; 4]);
    }
}
