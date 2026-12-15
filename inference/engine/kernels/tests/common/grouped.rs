use super::tensors::{i32_tensor, read_i32, read_u32, u32_tensor};
use magnitude_kernels::entries::routed_group;
use seismic::{Device, PrecisionContract, kernel::CertifiedTensor};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tables {
    pub counts: Vec<u32>,
    pub order: Vec<i32>,
    pub inverse: Vec<i32>,
    pub blocks: Vec<u32>,
    pub used: u32,
}

impl Tables {
    /// Stable grouping of fully populated rows. Assign contiguous tiles by
    /// expert, then place choices in input order without the kernel's chunk scan.
    pub fn reference(
        routes: &[i32],
        choices: usize,
        experts: usize,
        tile: usize,
        blocks: usize,
    ) -> Self {
        let mut counts = vec![0; experts];
        for route in routes {
            counts[*route as usize] += 1;
        }
        let (mut order, mut inverse, mut table) = (
            vec![-1; blocks * tile],
            vec![0; routes.len()],
            vec![0; blocks],
        );
        let mut next = Vec::with_capacity(experts);
        let mut block = 0;
        for (expert, count) in counts.iter().enumerate() {
            let tiles = (*count as usize).div_ceil(tile);
            next.push(block * tile);
            table[block..block + tiles].fill(expert as u32);
            block += tiles;
        }
        for (flat, route) in routes.iter().enumerate() {
            let position = &mut next[*route as usize];
            order[*position] = (flat / choices) as i32;
            inverse[flat] = *position as i32;
            *position += 1;
        }
        Tables {
            counts,
            order,
            inverse,
            blocks: table,
            used: block as u32,
        }
    }
}

/// Return counts, order, inverse, expert table and live block count. Readback also
/// allows the fixture to certify typed indices independently at the next dispatch.
pub fn run(
    device: &Device,
    routes: &[i32],
    k: usize,
    e: usize,
    tile: usize,
    b: usize,
    active: std::ops::Range<usize>,
) -> Result<Tables, seismic::kernel::DispatchError> {
    let shape = &[(routes.len() / k) as u64, k as u64];
    let routes_t = i32_tensor(device, shape, routes);
    // Stale live counters and valid row IDs must be cleared on an empty rank.
    let mut counts = u32_tensor(device, &[e as u64], &vec![99; e]);
    let mut order = i32_tensor(device, &[b as u64, tile as u64], &vec![0; b * tile]);
    let mut inverse = i32_tensor(device, shape, &vec![0; routes.len()]);
    let mut blocks = u32_tensor(device, &[b as u64], &vec![0; b]);
    let mut used = u32_tensor(device, &[1], &[99]);
    device
        .prepare_kernel::<routed_group::Entry>(&routed_group::Spec {
            precision: PrecisionContract::Exact,
        })
        .unwrap()
        .dispatch_in_place(&routed_group::Args {
            first: active.start as u32,
            active_rows: active.len() as u32,
            routes: CertifiedTensor::host(&routes_t),
            counts: &mut counts,
            order: &mut order,
            inverse: &mut inverse,
            blocks: &mut blocks,
            used: &mut used,
        })?;
    Ok(Tables {
        counts: read_u32(&counts),
        order: read_i32(&order),
        inverse: read_i32(&inverse),
        blocks: read_u32(&blocks),
        used: read_u32(&used)[0],
    })
}
