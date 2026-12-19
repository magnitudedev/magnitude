//! An entry bound to its elements under the specialization each mapping of
//! a test gives it on a device: what the test prepares per mapping, and
//! whether the entry's declaration admits that mapping there. A mapping
//! names the parameters it sets; the rest are at the declaration's defaults.

#[path = "../declared/mod.rs"]
mod declared;

use seismic::{BoundEntry, Device, Entry, NativeKernel, NativeSpecialization};

pub struct Mapped<E, S> {
    entry: BoundEntry<E>,
    specialization: S,
}

impl<E: Entry, S> Mapped<E, S> {
    pub fn new(entry: BoundEntry<E>, specialization: S) -> Self {
        Self {
            entry,
            specialization,
        }
    }

    /// Whether the entry admits `mapping` on `device` as preparation takes
    /// it (`BoundEntry::specialization_valid`): its `where` at the bound
    /// elements.
    pub fn admits<M>(&self, device: &Device, mapping: M) -> bool
    where
        S: Fn(&Device, M) -> NativeSpecialization,
    {
        let completed = self.complete(device, (self.specialization)(device, mapping));
        self.entry.specialization_valid(device, &completed).unwrap()
    }

    pub fn kernel<M>(&self, device: &Device, mapping: M) -> NativeKernel<E>
    where
        S: Fn(&Device, M) -> NativeSpecialization,
    {
        self.entry
            .prepare(device, &self.complete(device, (self.specialization)(device, mapping)))
            .unwrap()
    }

    /// `set` completed by the entry's declaration at its statics with every
    /// parameter `set` fixes held at its value, so dependent defaults stay
    /// consistent with what the mapping fixed. Undeclared parameters or
    /// statics, or inadmissible settings, fall back to `set` so validation
    /// reports `false` without panicking.
    fn complete(&self, device: &Device, set: NativeSpecialization) -> NativeSpecialization {
        let Ok(Some(implementation)) = self.entry.offered(device) else {
            return set;
        };
        let declared = implementation.statics.iter().all(|name| set.static_value(name).is_some())
            && set.params().iter().all(|(name, _)| implementation.params.iter().any(|p| p.name == *name))
            && set.launch_params().iter().all(|((launch, name), _)| {
                implementation
                    .launches
                    .get(*launch)
                    .is_some_and(|declaration| declaration.params.iter().any(|p| p.name == *name))
            });
        if !declared {
            return set;
        }
        declared::declared_at(device, &self.entry, &set).unwrap_or(set)
    }
}

/// The candidate mappings `admits` holds for, of the entry (or entries) named
/// `entry`. A test whose entry admits none has no case to run and would pass
/// having proved nothing, so it fails here, naming the entry.
pub fn admitted<M>(entry: &str, candidates: impl IntoIterator<Item = M>, admits: impl Fn(&M) -> bool) -> Vec<M> {
    let candidates: Vec<M> = candidates.into_iter().collect();
    let total = candidates.len();
    let admitted: Vec<M> = candidates.into_iter().filter(|mapping| admits(mapping)).collect();
    assert!(
        !admitted.is_empty(),
        "`{entry}` admits none of the {total} mappings its test offers: the test would run no case"
    );
    admitted
}
