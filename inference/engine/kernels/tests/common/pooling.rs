//! A pooled-state dispatch shared by the key-plane and end-to-end indexer tests.
//! The caller supplies the initial history so stale and untouched rows are observable.

use crate::rounding_model::Rounding;
use crate::versions_common::{Arena, ints, slab_arenas, tensor};
use magnitude_kernels::entries::pool_rows;
use seismic::{
    Charges, Device, Element, PrecisionContract, SlabTensor, Tensor, kernel::CertifiedTensor,
};

pub struct Pool<'a> {
    pub activation: Element,
    pub row: Element,
    pub width: usize,
    pub adjacent: bool,
    pub trailing: bool,
    pub rate: usize,
    pub rounding: Rounding,
    pub u: &'a [f32],
    pub g: Option<&'a [f32]>,
    pub position: Option<&'a [f32]>,
    pub norm: &'a [f32],
    pub bias: Option<&'a [f32]>,
    pub components: &'a [i32],
    pub frequencies: &'a [f32],
    pub amplitudes: &'a [f32],
    pub coordinates: &'a [i32],
    /// Pairs of half-open window offsets in logical order, including empty spans.
    pub visible: &'a [i32],
    pub window_destinations: &'a [i32],
    pub block_destinations: &'a [i32],
    pub window: &'a [f32],
    pub window_coordinates: &'a [i32],
    pub blocks: &'a [f32],
    pub win_slab: usize,
    pub blk_slab: usize,
    pub eps: f32,
}

impl Pool<'_> {
    pub fn spec(&self) -> pool_rows::Spec {
        pool_rows::Spec {
            rate: self.rate.try_into().unwrap(),
            mode: if self.g.is_some() {
                pool_rows::PoolMode::SoftmaxGated
            } else {
                pool_rows::PoolMode::Mean
            },
            norm: if self.bias.is_some() {
                pool_rows::PoolNorm::Token
            } else {
                pool_rows::PoolNorm::Pooled
            },
            layout: if self.adjacent {
                pool_rows::RotaryLayout::Adjacent
            } else {
                pool_rows::RotaryLayout::HalfSplit
            },
            placement: if self.trailing {
                pool_rows::RotaryPlacement::Trailing
            } else {
                pool_rows::RotaryPlacement::Leading
            },
            round_in_act: self.rounding.block != 0,
            a: self.activation,
            y: self.row,
            has_g: self.g.is_some(),
            has_position: self.position.is_some(),
            has_bias: self.bias.is_some(),
            precision: PrecisionContract::Exact,
        }
    }
}

pub struct Pooled {
    pub window: Tensor,
    pub window_coordinates: Tensor,
    pub blocks: Tensor,
    pub latent: Tensor,
    pub latent_rows: Tensor,
    pub latent_coordinates: Tensor,
    // Logical views may be consumed directly by a second dispatch.
    _planes: [SlabTensor; 3],
}

pub fn pool(device: &Device, p: Pool<'_>) -> Pooled {
    let charges = Charges::tally(device);
    let (m, w) = (p.window_destinations.len(), p.width);
    let (channels, pairs) = (1 + usize::from(p.g.is_some()), p.components.len());
    let tw = p.window_coordinates.len() / 4;
    let tb = p.blocks.len() / w;
    assert_eq!(p.visible.len() % (m * 2), 0);
    let spans = p.visible.len() / (m * 2);
    let plane = |n, slab, element, shape: &[u64], values: &[f32]| {
        let (store, mut views) = slab_arenas(
            device,
            n,
            slab,
            &[Arena {
                element,
                bank_shape: shape.to_vec(),
                values,
            }],
            false,
        );
        (store, views.pop().unwrap())
    };
    let (m, w, pairs) = (m as u64, w as u64, pairs as u64);
    let (ws, mut window) = plane(
        tw,
        p.win_slab as u64,
        Element::f32(),
        &[channels as u64, w],
        p.window,
    );
    let coordinate_bits = p
        .window_coordinates
        .iter()
        .map(|&coord| f32::from_bits(coord as u32))
        .collect::<Vec<_>>();
    let (cs, mut window_coordinates) = plane(
        tw,
        p.win_slab as u64,
        Element::i32(),
        &[4],
        &coordinate_bits,
    );
    let (bs, mut blocks) = plane(tb, p.blk_slab as u64, p.row, &[w], p.blocks);
    let floats = |shape: &[u64], x: &[f32]| tensor(device, Element::f32(), shape, x);
    let gate = p.g.map(|x| floats(&[m, w], x));
    let position = p.position.map(|x| floats(&[p.rate as u64, w], x));
    let bias = p.bias.map(|x| floats(&[w], x));
    let raw = |element, shape: &[u64], values: &[i32]| {
        let bytes = values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        Tensor::from_host(&charges, element, shape, &bytes).unwrap()
    };
    let components = raw(Element::u32(), &[pairs], p.components);
    let visible = raw(Element::u64(), &[m, spans as u64], p.visible);
    let dst = ints(device, &[m], p.window_destinations);
    let blk = ints(device, &[m], p.block_destinations);
    // A failed last-k read must actively clear every latent output.
    let mut latent = floats(&[m, w], &vec![7.25; (m * w) as usize]);
    let mut latent_rows = ints(device, &[m], &vec![0; m as usize]);
    let mut latent_coordinates = ints(device, &[m, 4], &vec![-7; (m * 4) as usize]);
    device
        .prepare_kernel::<pool_rows::Entry>(&p.spec())
        .expect("prepare pool_rows")
        .dispatch_in_place(&pool_rows::Args {
            u: &floats(&[m, w], p.u),
            g: gate.as_ref(),
            position: position.as_ref(),
            norm: &floats(&[w], p.norm),
            bias: bias.as_ref(),
            rotary_components: CertifiedTensor::host(&components),
            rotary_frequencies: &floats(&[pairs], p.frequencies),
            rotary_amplitudes: &floats(&[pairs], p.amplitudes),
            coordinates: &ints(device, &[m, 4], p.coordinates),
            window_visible: CertifiedTensor::host(&visible),
            window_destinations: CertifiedTensor::host(&dst),
            block_destinations: CertifiedTensor::host(&blk),
            window_rows: &mut window,
            window_coordinates: &mut window_coordinates,
            block_rows: &mut blocks,
            win_slab: p.win_slab.try_into().unwrap(),
            blk_slab: p.blk_slab.try_into().unwrap(),
            eps: p.eps,
            block: p.rounding.block,
            element: p.rounding.element,
            rounding_scale: p.rounding.scale,
            amax_floor: p.rounding.amax_floor,
            latent: &mut latent,
            latent_rows: &mut latent_rows,
            latent_coordinates: &mut latent_coordinates,
        })
        .expect("dispatch pool_rows");
    Pooled {
        window,
        window_coordinates,
        blocks,
        latent,
        latent_rows,
        latent_coordinates,
        _planes: [ws, cs, bs],
    }
}
