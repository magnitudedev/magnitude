use super::{AttestedImport, CatalogFailure};
use crate::ImportProgramSlot;
use magnitude_kernels::{import_dense, packing_bound, repack_weight};
use seismic::{DType, Element, NativeKernel};
use std::collections::HashMap;

/// Temporary import specializations used while constructing ordered slots.
#[derive(Debug, Default)]
pub struct ImportKernels {
    pub(super) import_dense: HashMap<(DType, DType), NativeKernel<import_dense::Entry>>,
    pub(super) repack_weight: HashMap<(Element, Element), NativeKernel<repack_weight::Entry>>,
    /// The packing bound's entry of each resident element that has one
    /// (`planning::packing_run`).
    pub(super) packing_bound: HashMap<Element, NativeKernel<packing_bound::Entry>>,
}

/// One formed import kernel produced by a parallel census compile worker.
pub(super) enum FormedImport {
    Dense((DType, DType), NativeKernel<import_dense::Entry>),
    Repack((Element, Element), NativeKernel<repack_weight::Entry>),
    PackingBound(Element, NativeKernel<packing_bound::Entry>),
}

/// Lazy formation of one import entry, runnable on any worker thread during
/// `Tuner::enter_census`.
pub(super) type ImportFormation<'a> =
    Box<dyn FnOnce() -> Result<FormedImport, CatalogFailure> + Send + 'a>;

/// Import kernels deferred until `Tuner::enter_census` so they compile in
/// parallel alongside canonical and untuned kernels under `TuningEvent::Compiling`
/// progress instead of serially before the count walk.
#[derive(Default)]
pub(super) struct DeferredImports<'a> {
    formations: Vec<ImportFormation<'a>>,
}

impl<'a> DeferredImports<'a> {
    pub(super) fn push(&mut self, formation: ImportFormation<'a>) {
        self.formations.push(formation);
    }

    pub(super) fn len(&self) -> usize {
        self.formations.len()
    }

    pub(super) fn into_formations(self) -> Vec<ImportFormation<'a>> {
        self.formations
    }
}

impl ImportKernels {
    pub(super) fn insert_formed(&mut self, formed: FormedImport) {
        match formed {
            FormedImport::Dense(key, kernel) => {
                self.import_dense.insert(key, kernel);
            }
            FormedImport::Repack(key, kernel) => {
                self.repack_weight.insert(key, kernel);
            }
            FormedImport::PackingBound(key, kernel) => {
                self.packing_bound.insert(key, kernel);
            }
        }
    }

    /// The import of `slot`, where its entries were prepared: a repack
    /// carries its resident element's packing bound entry, where the
    /// element has one.
    pub(crate) fn attested(&self, slot: ImportProgramSlot) -> Option<AttestedImport> {
        match slot {
            ImportProgramSlot::Dense { source, resident } => self
                .import_dense
                .get(&(source, resident))
                .cloned()
                .map(AttestedImport::Dense),
            ImportProgramSlot::Repack { source, resident } => {
                let bound = match crate::planning::packing_run(resident) {
                    Some(_) => Some(self.packing_bound.get(&resident)?.clone()),
                    None => None,
                };
                let repack = self.repack_weight.get(&(source, resident))?.clone();
                Some(AttestedImport::Repack { repack, bound })
            }
        }
    }
}
