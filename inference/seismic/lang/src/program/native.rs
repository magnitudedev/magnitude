//! Explicit user-supplied kernels attached to checked Seismic entries.
use super::ast::{Expr, NativeDecl};
use super::check::{CheckError, CheckedKernelEntry, eval_dim_expr};
use crate::expr::{Assignment, EvalError, NatExpr};
use crate::registry::BackendName;
use crate::span::Span;
use std::collections::BTreeMap;
use std::path::{Component, Path};

pub type NativeDeclarations = BTreeMap<(String, BackendName), NativeDeclaration>;

#[derive(Debug)]
pub struct NativeDeclaration {
    pub source_path: String,
    pub launches: Vec<NativeLaunch>,
    pub span: Span,
}

#[derive(Debug)]
pub struct NativeLaunch {
    pub kernel: String,
    pub groups: [NatExpr; 3],
    pub group_extent: [u32; 3],
    pub shared_bytes: u32,
}

pub(super) fn check_native_declarations(
    declarations: Vec<&NativeDecl>,
    entries: &mut BTreeMap<String, CheckedKernelEntry>,
) -> Result<NativeDeclarations, CheckError> {
    let mut checked = NativeDeclarations::new();
    for decl in declarations {
        let error = |detail| CheckError::InvalidNative {
            detail,
            span: decl.span,
        };
        let backend = BackendName::parse(&decl.backend)
            .ok_or_else(|| error(format!("unknown backend {}", decl.backend)))?;
        let entry = entries
            .get_mut(&decl.entry)
            .ok_or_else(|| error(format!("unknown entry {}", decl.entry)))?;
        if decl.source_path.is_empty()
            || Path::new(&decl.source_path)
                .components()
                .any(|p| !matches!(p, Component::Normal(_) | Component::CurDir))
        {
            return Err(error(
                "expected a relative source path within the declaring directory".into(),
            ));
        }
        // Launch geometry belongs to the same expression arena as the entry's
        // shapes and bind obligations, before monomorphization shares that arena.
        let arena = std::sync::Arc::get_mut(&mut entry.arena)
            .expect("newly checked entry exclusively owns its dimension expressions");
        let dimensions = entry
            .dimensions
            .iter()
            .map(|d| (d.name.clone(), arena.nat_symbol(d.symbol)))
            .collect();
        let mut launches = Vec::new();
        for launch in &decl.launches {
            let mut group = |expr: &Expr| {
                let n = eval_dim_expr(expr, &dimensions, arena)?;
                match arena.eval_nat_u64(n, &Assignment::new()) {
                    Ok(0..=4294967295) | Err(EvalError::Unbound(_)) => Ok(n),
                    _ => Err(CheckError::InvalidNative {
                        detail: "invalid group count".into(),
                        span: expr.span,
                    }),
                }
            };
            let [x, y, z] = &launch.groups;
            let groups = [group(x)?, group(y)?, group(z)?];
            let mut constant = |expr: &Expr| {
                let n = eval_dim_expr(expr, &dimensions, arena)?;
                arena
                    .eval_nat_u64(n, &Assignment::new())
                    .ok()
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| CheckError::InvalidNative {
                        detail: "expected a constant u32".into(),
                        span: expr.span,
                    })
            };
            let [x, y, z] = &launch.group_extent;
            let group_extent = [constant(x)?, constant(y)?, constant(z)?];
            if group_extent.contains(&0) {
                return Err(error("threadgroup axes must be positive".into()));
            }
            let shared_bytes = launch
                .shared_bytes
                .as_ref()
                .map(constant)
                .transpose()?
                .unwrap_or(0);
            launches.push(NativeLaunch {
                kernel: launch.kernel.clone(),
                groups,
                group_extent,
                shared_bytes,
            });
        }
        let key = (decl.entry.clone(), backend);
        if checked
            .insert(
                key,
                NativeDeclaration {
                    source_path: decl.source_path.clone(),
                    launches,
                    span: decl.span,
                },
            )
            .is_some()
        {
            return Err(error(format!(
                "duplicate native declaration for {} on {}",
                decl.entry, decl.backend
            )));
        }
    }
    Ok(checked)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::SymbolValue;
    use crate::program::{CheckedProgram, check_module, parse_module};

    const ENTRY: &str = "fn copy_buf<dim N>(x: &[N] f32, out: &mut [N] f32) { par for i in 0..N { out[i] = x[i]; } }";
    const ASSET: &str = r#"
        native copy_buf for metal from "implementation.metal" {
            launch copy_kernel {
                threadgroups(ceil_div(N,32), 1, 1);
                threads_per_threadgroup(16 * 2, 1, 1);
            }
        }"#;

    fn check(declaration: &str) -> Result<CheckedProgram, CheckError> {
        let source = format!("{ENTRY}{declaration}");
        check_module(&source, &parse_module(&source).unwrap())
    }

    #[test]
    fn native_declaration_uses_entry_dimension() {
        let program = check(ASSET).unwrap();
        let entry = &program.entries["copy_buf"];
        let asset = &program.native[&("copy_buf".into(), BackendName::Metal)];
        assert_eq!(asset.source_path, "implementation.metal");
        let launch = &asset.launches[0];
        assert_eq!(launch.group_extent, [32, 1, 1]);
        assert_eq!(launch.shared_bytes, 0);
        let mut values = Assignment::new();
        values.bind(entry.dimensions[0].symbol, SymbolValue::Nat(33_u32.into()));
        assert_eq!(
            entry.arena.eval_nat_u64(launch.groups[0], &values).unwrap(),
            2
        );
    }

    #[test]
    fn native_declaration_rejects_invalid_geometry_or_owner() {
        for invalid in [
            ASSET.repeat(2),
            ASSET.replace("copy_buf", "absent"),
            ASSET.replace("for metal", "for mystery"),
            ASSET.replace("implementation.metal", "../implementation.metal"),
            ASSET.replace("ceil_div(N,32)", "M"),
            ASSET.replace("16 * 2", "0"),
            ASSET.replace("16 * 2", "N"),
            ASSET.replace("16 * 2", "32 / 0"),
        ] {
            assert!(check(&invalid).is_err(), "{invalid}");
        }
    }
}
