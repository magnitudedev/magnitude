//! Stage a checked declaration once, then inspect it on a saved or opened target.

use crate::source::CapturedModule;
use crate::{DeviceSpec, Element};
use seismic_lang::program::{ConstTy, ConstValue, StagedBindings, StagedParam};
use seismic_lang::registry::representation;
use std::collections::BTreeMap;

pub use seismic_runtime::execution::dispatch::ExecutableManifest;
pub use seismic_runtime::inspection::{Inspection, Launch, LaunchPlan, Options, ResourceResidency};

/// The checked source and its arguments cannot be exchanged between staging
/// and specialization.
#[derive(Debug)]
pub struct Entry<'a> {
    source: &'a str,
    name: &'a str,
    bindings: StagedBindings,
}

impl<'a> Entry<'a> {
    pub fn bind(
        module: &'a CapturedModule,
        name: &str,
        dims: &BTreeMap<String, u64>,
        elems: &BTreeMap<String, String>,
        consts: &BTreeMap<String, String>,
        optional: &BTreeMap<String, String>,
    ) -> Result<Self, String> {
        let program = module.checked();
        let (name, entry) = program
            .entries()
            .get_key_value(name)
            .ok_or_else(|| format!("unknown entry `{name}`"))?;
        let mut spec = StagedBindings::default();
        for (name, value) in dims {
            if !entry.dimensions().iter().any(|d| &d.name == name) {
                return Err(format!("unknown dimension `{name}`"));
            }
            let value =
                u32::try_from(*value).map_err(|_| format!("dimension `{name}` exceeds u32"))?;
            spec.known_dims.insert(name.clone(), value);
        }
        for (name, value) in elems {
            if !entry
                .staged_params()
                .iter()
                .any(|p| matches!(p, StagedParam::Repr { name: n, .. } if n == name))
            {
                return Err(format!("unknown representation parameter `{name}`"));
            }
            let repr = lookup_representation(value)
                .ok_or_else(|| format!("unknown representation `{value}` for `{name}`"))?;
            spec.reprs.insert(name.clone(), repr);
        }
        for (name, value) in consts {
            let ty = entry
                .staged_params()
                .iter()
                .find_map(|param| match param {
                    StagedParam::Const { name: n, ty, .. } if n == name => Some(ty),
                    _ => None,
                })
                .ok_or_else(|| format!("unknown constant parameter `{name}`"))?;
            let val = match ty {
                ConstTy::Bool => value.parse().ok().map(ConstValue::Bool),
                ConstTy::U32 => value.parse().ok().map(ConstValue::U32),
                ConstTy::U64 => value.parse().ok().map(ConstValue::U64),
                ConstTy::I32 => value.parse().ok().map(ConstValue::I32),
                ConstTy::F32Bits => value.parse().ok().map(ConstValue::from_f32),
                ConstTy::Enum { name, variants } => variants
                    .iter()
                    .position(|v| v == value)
                    .and_then(|i| u32::try_from(i).ok())
                    .map(|ordinal| ConstValue::EnumVariant {
                        enum_name: name.clone(),
                        ordinal,
                    }),
            }
            .ok_or_else(|| format!("invalid value `{value}` for `{name}` ({ty:?})"))?;
            spec.consts.insert(name.clone(), val);
        }
        for (name, value) in optional {
            if !entry.optional_ports().contains(name) {
                return Err(format!("unknown optional port `{name}`"));
            }
            let present = value
                .parse()
                .map_err(|_| format!("expected true or false for `{name}`"))?;
            spec.optional_ports.insert(name.clone(), present);
        }

        Ok(Self {
            source: program.source(),
            name,
            bindings: spec,
        })
    }

    pub fn dimension(&self, name: &str) -> Option<u32> {
        self.bindings.known_dims.get(name).copied()
    }
    pub fn element(&self, name: &str) -> Option<Element> {
        self.bindings.reprs.get(name).copied().map(Element)
    }
    pub fn inspect(&self, target: &DeviceSpec, options: Options) -> Result<Inspection, String> {
        seismic_runtime::inspection::compile(
            self.source,
            self.name,
            &self.bindings,
            target,
            options,
        )
        .map_err(|e| format!("compilation failed: {e}"))
    }
}

fn lookup_representation(name: &str) -> Option<seismic_lang::ids::RepresentationId> {
    if let Some(id) = representation(name)
        .or_else(|| representation(&name.to_ascii_lowercase()))
        .or_else(|| representation(&name.to_ascii_uppercase()))
    {
        return Some(id);
    }
    if let Some((stor, lay)) = name.split_once('@') {
        if let Some(layout) = seismic_lang::registry::Layout::parse(&lay.to_ascii_lowercase()) {
            if let Some(id) = seismic_lang::registry::storage(&stor.to_ascii_lowercase(), layout) {
                return Some(id);
            }
        }
    }
    let lower = name.to_ascii_lowercase();
    representation(&format!("gguf_{lower}"))
}
