//! A catalog walk has no reuse of complete specializations. Retain one
//! checked module per worker and release each lift and emitted image at
//! the end of its inspection, without touching either global cache.
use super::*;
use seismic_lang::program::CheckedProgram;
use std::cell::RefCell;
use std::rc::Rc;

struct Module {
    checked: Rc<CheckedProgram>,
    checks: BTreeMap<StmtId, seismic_lang::Span>,
}

thread_local! {
    static ACTIVE: RefCell<Option<Module>> = const { RefCell::new(None) };
}

pub(super) fn active_lift(
    source: &str,
    entry: &str,
    spec: &StagedBindings,
    precision: &PrecisionContract,
) -> Option<Result<Arc<LiftedRegionEntry>, CompilationError>> {
    let checked = ACTIVE.with_borrow(|slot| {
        slot.as_ref()
            .filter(|m| m.checked.source() == source)
            .map(|m| m.checked.clone())
    })?;
    let lifted = lift_checked_entry(&checked, entry, spec, precision);
    if let Ok(value) = &lifted {
        ACTIVE.with_borrow_mut(|slot| {
            slot.as_mut()
                .unwrap()
                .checks
                .clone_from(&value.lifted.check_sites);
        });
    }
    Some(lifted)
}

fn report_sites(name: &str) {
    ACTIVE.with_borrow(|slot| {
        let module = slot.as_ref().unwrap();
        let source = module.checked.source();
        for (stmt, span) in &module.checks {
            let start = span.start as usize;
            let snippet = source.get(start..span.end as usize).unwrap_or("");
            let line = source.as_bytes()[..start.min(source.len())]
                .iter()
                .filter(|&&b| b == b'\n')
                .count()
                + 1;
            eprintln!(
                "CHECK {name} {stmt:?} {span:?} line={line} {:?}",
                snippet.chars().take(200).collect::<String>()
            );
        }
    });
}

struct ActiveModule;

impl Drop for ActiveModule {
    fn drop(&mut self) {
        ACTIVE.take();
    }
}

#[derive(Default)]
pub struct FormationAudit {
    module: Option<Rc<CheckedProgram>>,
}

impl FormationAudit {
    pub fn inspect(
        &mut self,
        source: &str,
        name: &str,
        bindings: &StagedBindings,
        precision: &PrecisionContract,
        device: &DeviceSpec,
        regime: RowRegime,
    ) -> Result<usize, CompilationError> {
        let options = regime.entry_options(device, bindings, precision)?;
        validate_device_spec_floor(device)?;
        if self
            .module
            .as_ref()
            .is_none_or(|module| module.source() != source)
        {
            let ast = parse_module(source).map_err(CompilationError::Parse)?;
            self.module = Some(Rc::new(
                check_module(source, &ast).map_err(CompilationError::Check)?,
            ));
        }
        ACTIVE.with_borrow_mut(|slot| {
            assert!(slot.is_none(), "nested formation audit");
            *slot = Some(Module {
                checked: self.module.clone().unwrap(),
                checks: BTreeMap::new(),
            });
        });
        let _active = ActiveModule;
        let region = super::super::step_graph::builder::compile_entry(
            EntrySource::Program(source),
            name,
            bindings,
            precision,
            device,
            &options,
        )
        .inspect_err(|_| report_sites(name))?;
        let program = region.prepare(name, bindings, device, Arc::new(ValidatedIndexCache::new()));
        crate::api::host::fixtures::formation::validate(device, name, &program);
        let launches = program.launches();
        let count = launches.len();
        assert!(count > 0, "{name} emitted no launches");
        for launch in launches {
            assert!(
                !launch
                    .resources()
                    .is_some_and(|r| r.max_feasible_ctas_per_sm == 0),
                "{name} infeasible launch {}",
                launch.ordinal()
            );
        }
        Ok(count)
    }
}
