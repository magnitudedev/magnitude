// Optional values, protocol leases and evidence are distinct corpus inputs.
use seismic_lang::program::StagedBindings;
use seismic_lang::program::ast::{FnDecl, ParamModifier, TypeExpr};

pub struct OptionalPorts {
    pub values: bool,
    pub leases: bool,
}

impl OptionalPorts {
    pub fn bind(&self, decl: &FnDecl, bindings: &mut StagedBindings) {
        for param in &decl.params {
            let TypeExpr::Option(inner) = &param.ty else { continue };
            let present = match (param.modifier, inner.as_ref()) {
                // A requested value does not supply a packing certificate.
                // Cases exercising evidence must provide it per weight.
                (ParamModifier::Witness, _) => false,
                (_, TypeExpr::Lease { .. }) => self.leases,
                _ => self.values,
            };
            bindings.optional_ports.entry(param.name.clone()).or_insert(present);
        }
    }
}
