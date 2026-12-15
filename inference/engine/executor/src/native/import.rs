//! Imports are exact storage conversions. Planning and formation consume the
//! same typed specifications in the order established by the program plan.

use super::CatalogFailure;
use crate::{inventory::KernelSpecialization, ImportProgramSlot, ProgramPlan};
use magnitude_kernels::entries::{import_dense, packing_bound, repack_weight};
use seismic::{
    kernel::{FixedExactKernel, KernelEntry, RowRegime},
    Charges, DType, Device, Element, PrecisionContract, Tensor,
};
use std::{
    collections::{hash_map::Entry, HashMap, HashSet},
    sync::Arc,
};

#[derive(Clone)]
pub(crate) enum AttestedImport {
    Dense(Arc<FixedExactKernel<import_dense::Entry>>),
    Repack {
        repack: Arc<FixedExactKernel<repack_weight::Entry>>,
        bound: Option<Arc<FixedExactKernel<packing_bound::Entry>>>,
    },
}

pub(crate) enum ImportKernels {
    Dense(import_dense::Spec),
    Repack {
        repack: repack_weight::Spec,
        bound: Option<packing_bound::Spec>,
    },
}

impl ImportKernels {
    pub(super) fn of(slot: ImportProgramSlot) -> Self {
        match slot {
            ImportProgramSlot::Dense { source, resident } => Self::Dense(import_dense::Spec {
                e: Element::dense(source),
                u: Element::dense(resident),
                precision: PrecisionContract::Exact,
            }),
            ImportProgramSlot::Repack { source, resident } => Self::Repack {
                repack: repack_weight::Spec {
                    e: source,
                    u: resident,
                    precision: PrecisionContract::Exact,
                },
                bound: resident.packing_run().map(|_| packing_bound::Spec {
                    w: resident,
                    precision: PrecisionContract::Exact,
                }),
            },
        }
    }

    pub(crate) fn specializations(plan: &ProgramPlan) -> HashSet<KernelSpecialization> {
        let mut kernels = HashSet::new();
        for &slot in plan.imports() {
            match Self::of(slot) {
                Self::Dense(spec) => {
                    kernels.insert(KernelSpecialization::of::<import_dense::Entry>(
                        &spec,
                        RowRegime::General,
                    ));
                }
                Self::Repack { repack, bound } => {
                    kernels.insert(KernelSpecialization::of::<repack_weight::Entry>(
                        &repack,
                        RowRegime::General,
                    ));
                    if let Some(spec) = bound {
                        kernels.insert(KernelSpecialization::of::<packing_bound::Entry>(
                            &spec,
                            RowRegime::General,
                        ));
                    }
                }
            }
        }
        kernels
    }

    pub(super) fn prepare(
        device: &Device,
        plan: &ProgramPlan,
    ) -> Result<Vec<(ImportProgramSlot, AttestedImport)>, CatalogFailure> {
        fn compile_fixed_exact<E: KernelEntry>(
            device: &Device,
            slot: ImportProgramSlot,
            spec: &E::Spec,
        ) -> Result<Arc<FixedExactKernel<E>>, CatalogFailure> {
            device
                .prepare_fixed_exact_kernel::<E>(spec)
                .map(Arc::new)
                .map_err(|error| CatalogFailure::Preparation {
                    entry: E::ENTRY_NAME,
                    bindings: format!("{slot:?}"),
                    outcome: error.to_string(),
                })
        }

        // Import slots are unique. Several source encodings can share the
        // same packing bound because it only depends on resident storage.
        let mut bounds = HashMap::new();
        let mut imports = Vec::with_capacity(plan.imports().len());
        for &slot in plan.imports() {
            let handle = match Self::of(slot) {
                Self::Dense(spec) => {
                    AttestedImport::Dense(compile_fixed_exact(device, slot, &spec)?)
                }
                Self::Repack { repack, bound } => {
                    let bound = match bound {
                        Some(spec) => Some(match bounds.entry(spec.w) {
                            Entry::Occupied(found) => Arc::clone(found.get()),
                            Entry::Vacant(vacant) => {
                                let kernel = compile_fixed_exact::<packing_bound::Entry>(
                                    device, slot, &spec,
                                )?;
                                Arc::clone(vacant.insert(kernel))
                            }
                        }),
                        None => None,
                    };
                    AttestedImport::Repack {
                        repack: compile_fixed_exact(device, slot, &repack)?,
                        bound,
                    }
                }
            };
            imports.push((slot, handle));
        }
        Ok(imports)
    }
}

impl ImportKernels {
    pub(super) fn fixture(
        charges: &Charges,
        slot: ImportProgramSlot,
    ) -> Result<(Tensor, Tensor, Vec<u8>), CatalogFailure> {
        fn one(dtype: DType) -> Vec<u8> {
            match dtype {
                DType::F32 => 1.0_f32.to_le_bytes().to_vec(),
                DType::F16 => 0x3c00_u16.to_le_bytes().to_vec(),
                DType::BF16 => 0x3f80_u16.to_le_bytes().to_vec(),
                _ => unreachable!("dense imports bind floating dtypes"),
            }
        }

        let failure = |outcome| fixture_error(slot, outcome);

        let (source, resident, shape, bytes, expected) = match slot {
            ImportProgramSlot::Dense { source, resident } => (
                Element::dense(source),
                Element::dense(resident),
                [1, 1, 1],
                one(source),
                one(resident),
            ),
            ImportProgramSlot::Repack { source, resident } => {
                let group = source
                    .logical_group()
                    .ok_or_else(|| failure("the repack source is not packet storage".into()))?;
                let shape = [1, 17, 2 * group];
                let length = source
                    .canonical_byte_len(&shape)
                    .map_err(|error| failure(error.to_string()))?;
                let bytes = resident
                    .repack_source(
                        source,
                        &shape,
                        (0..length)
                            .map(|i| (i as u8).wrapping_mul(37).wrapping_add(11))
                            .collect(),
                    )
                    .ok_or_else(|| failure("no registered conversion for the binding".into()))?;
                let expected = resident
                    .repack_host(source, &shape, &bytes)
                    .ok_or_else(|| failure("no registered conversion for the binding".into()))?;
                (source, resident, shape, bytes, expected)
            }
        };
        let source = Tensor::from_host(charges, source, &shape, &bytes)
            .map_err(|error| failure(error.to_string()))?;
        let destination =
            Tensor::zeros(charges, resident, &shape).map_err(|error| failure(error.to_string()))?;
        Ok((source, destination, expected))
    }
}

fn fixture_error(slot: ImportProgramSlot, outcome: String) -> CatalogFailure {
    CatalogFailure::Qualification {
        entry: match slot {
            ImportProgramSlot::Dense { .. } => import_dense::Entry::ENTRY_NAME,
            ImportProgramSlot::Repack { .. } => repack_weight::Entry::ENTRY_NAME,
        },
        bindings: format!("{slot:?}"),
        outcome,
    }
}

impl AttestedImport {
    /// Exercise the same batched conversion as weight residency. A repack
    /// covers two packets per row and an incomplete 16-row tile.
    pub(super) fn qualify(
        &self,
        charges: &Charges,
        slot: ImportProgramSlot,
    ) -> Result<(KernelSpecialization, [u8; 32]), CatalogFailure> {
        let (source, destination, expected) = ImportKernels::fixture(charges, slot)?;
        let failure = |outcome| fixture_error(slot, outcome);

        let selected = crate::programs::native_import::import_into(self, charges, &source, &destination, None)
            .map_err(|error| failure(error.to_string()))?;
        let actual = destination
            .read_to_host()
            .map_err(|error| failure(error.to_string()))?;
        if actual != expected {
            return Err(failure(
                "import differs from its reference conversion".into(),
            ));
        }
        Ok(selected)
    }
}
