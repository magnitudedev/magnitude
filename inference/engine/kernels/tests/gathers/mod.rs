//! Input and output storage shared by the two gather entry tests.

use magnitude_kernels::entries::{embedding_rows, stored_rows};
use seismic::kernel::{certify_host_indices_u32, BufferCert, CertifiedTensor};
use seismic::{Charges, Device, Element, PrecisionContract, SlabRegion, SlabTensor, Tensor};

/// The logical token space is independent of the physical slot count and
/// the number of hash buckets. Only a direct read uses slots as token IDs.
pub struct Selection {
    charges: Charges,
    tokens: Tensor,
    cert: BufferCert,
    bound: u64,
    directory: Option<Tensor>,
}

impl Selection {
    pub fn new(
        device: &Device,
        tokens: &[u32],
        bound: u64,
        directory: Option<(&[i32], [u64; 2])>,
    ) -> Self {
        let charges = Charges::tally(device);
        let bytes = tokens
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect::<Vec<_>>();
        let tensor =
            Tensor::from_host(&charges, Element::i32(), &[tokens.len() as u64], &bytes).unwrap();
        let cert = certify_host_indices_u32(&tensor, tokens, bound, Some(u32::MAX.into())).unwrap();
        let directory = directory.map(|(words, shape)| {
            let bytes = words
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>();
            Tensor::from_host(&charges, Element::i32(), &shape, &bytes).unwrap()
        });
        Self {
            charges,
            tokens: tensor,
            cert,
            bound,
            directory,
        }
    }

    fn output(&self, width: u64, element: Element) -> Tensor {
        let shape = [self.tokens.extents()[0], width];
        let size = usize::try_from(element.canonical_byte_len(&shape).unwrap()).unwrap();
        // Omitted writes must be distinguishable from explicit zero fills.
        Tensor::from_host(&self.charges, element, &shape, &vec![0xff; size]).unwrap()
    }

    pub fn embedding(&self, table: &Tensor, normalize: bool, eps: f32) -> [Vec<f32>; 2] {
        let kernel = self
            .charges
            .device()
            .prepare_kernel::<embedding_rows::Entry>(&embedding_rows::Spec {
                ew: table.element(),
                a: Element::bf16(),
                has_directory: self.directory.is_some(),
                normalize,
                precision: PrecisionContract::Exact,
            })
            .unwrap();
        let width = table.extents()[1];
        let mut embedded = self.output(width, Element::bf16());
        let mut widened = self.output(width, Element::f32());
        kernel
            .dispatch_with_dims(
                &embedding_rows::Args {
                    table,
                    tokens: CertifiedTensor::certified(&self.tokens, self.cert.clone()),
                    directory: self.directory.as_ref(),
                    scale: 1.0,
                    eps,
                    embedded: &mut embedded,
                    widened: &mut widened,
                },
                &Default::default(),
                &[("X", self.bound)],
            )
            .unwrap();
        [read(&embedded), read(&widened)]
    }

    pub fn stored(&self, store: &SlabTensor) -> Vec<f32> {
        let slots = store.logical_region(0).unwrap();
        let kernel = self
            .charges
            .device()
            .prepare_kernel::<stored_rows::Entry>(&stored_rows::Spec {
                e: slots.element(),
                a: Element::bf16(),
                has_directory: self.directory.is_some(),
                precision: PrecisionContract::Exact,
            })
            .unwrap();
        let mut rows = self.output(slots.extents()[2], Element::bf16());
        kernel
            .dispatch_with_dims(
                &stored_rows::Args {
                    slots: &slots,
                    tokens: CertifiedTensor::certified(&self.tokens, self.cert.clone()),
                    directory: self.directory.as_ref(),
                    records_per_slab: u32::try_from(store.rows_per_slab()).unwrap(),
                    rows: &mut rows,
                },
                &Default::default(),
                &[("V", self.bound)],
            )
            .unwrap();
        read(&rows)
    }
}

/// Read the raw result bits so the reference decoder cannot canonicalize
/// a wrong NaN payload produced by a kernel.
fn read(tensor: &Tensor) -> Vec<f32> {
    let bytes = tensor.read_to_host().unwrap();
    if tensor.element() == Element::bf16() {
        bytes
            .chunks_exact(2)
            .map(|word| {
                f32::from_bits(u32::from(u16::from_le_bytes(word.try_into().unwrap())) << 16)
            })
            .collect()
    } else {
        assert_eq!(tensor.element(), Element::f32());
        bytes
            .chunks_exact(4)
            .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
            .collect()
    }
}

/// Both forms of stored table expose the same slab view. A whole allocation
/// lends its contiguous records. A bank claims slots from the device pool.
#[allow(dead_code)] // The non-finite scale fixture only uses whole storage.
pub enum Placement {
    Whole,
    Banked,
}

pub fn slot_store(
    device: &Device,
    element: Element,
    shape: [u64; 3],
    bytes: &[u8],
    placement: Placement,
) -> SlabTensor {
    let [records, rows, width] = shape;
    let regions = [SlabRegion {
        element,
        row_shape: vec![rows, width],
    }];
    let charges = Charges::tally(device);
    let pool = seismic_native_tests::pool(device);
    match placement {
        Placement::Whole => {
            let allocation = Tensor::from_host(&charges, element, &shape, bytes).unwrap();
            SlabTensor::in_pool_over(&charges, &pool, 1, records, &regions, vec![allocation])
                .unwrap()
        }
        Placement::Banked => {
            let store = SlabTensor::in_pool(&charges, &pool, 1, records, &regions).unwrap();
            let size = bytes.len() / records as usize;
            for (i, data) in bytes.chunks_exact(size).enumerate() {
                assert_eq!(store.add_slab(seismic::SlabFill::Unwritten).unwrap(), i);
                store
                    .slab_region(i, 0)
                    .unwrap()
                    .unwrap()
                    .write_from_host(data)
                    .unwrap();
            }
            store
        }
    }
}
