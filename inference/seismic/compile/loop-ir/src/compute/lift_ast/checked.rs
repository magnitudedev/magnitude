//! A failing unordered root must leave public storage at its entry version.
//! Preserve its loads, stores and checks in one private version, then commit
//! only past the host's checked-launch completion boundary.
use super::*;

#[derive(Default)]
struct Version<'a> {
    accesses: Vec<&'a mut TensorId>,
    written: bool,
    needs_input: bool,
    indirect: bool,
}

#[derive(Default)]
struct Region<'a> {
    checked: bool,
    versions: BTreeMap<TensorId, Version<'a>>,
}

impl<'a> Region<'a> {
    // Iteration descriptors also read storage. They are independently
    // certified against a public port, so never redirect that port.
    fn protect_domain(&mut self, domain: &IterationDomain) {
        match domain {
            IterationDomain::SpanList { ranges_tensor, .. } => {
                self.versions.entry(*ranges_tensor).or_default().indirect = true;
            }
            IterationDomain::Chained { segments, .. } => {
                for domain in segments {
                    self.protect_domain(domain);
                }
            }
            IterationDomain::Range { .. } | IterationDomain::RaggedRange { .. } => {}
        }
    }

    // A complete row directly covered by the enclosing unit-stride loops
    // requires no snapshot. At a join only common definitions dominate.
    fn visit(
        &mut self,
        builder: &ComputationBuilder,
        stmt: &'a mut Statement,
        loops: &mut Vec<(AxisId, SymExpr)>,
        defined: &mut BTreeSet<TensorId>,
    ) -> Option<()> {
        match stmt {
            Statement::Check { .. } => self.checked = true,
            Statement::Load {
                tensor, component, ..
            } => {
                let v = self.versions.entry(*tensor).or_default();
                v.indirect |= component.is_some();
                v.needs_input |= !defined.contains(tensor);
                v.accesses.push(tensor);
            }
            Statement::Store {
                tensor, indices, ..
            } => {
                let v = self.versions.entry(*tensor).or_default();
                v.written = true;
                if indices.len() == loops.len()
                    && builder.physical_view(*tensor).is_some_and(|view| {
                        view.extents.len() == loops.len()
                            && loops.iter().zip(indices).zip(&view.extents).all(
                                |(((axis, end), index), extent)| {
                                    *index == PureExpr::Axis(*axis) && end == extent
                                },
                            )
                    })
                {
                    defined.insert(*tensor);
                }
                v.accesses.push(tensor);
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                let mut other = defined.clone();
                for (_, stmt) in &mut then_block.stmts {
                    self.visit(builder, stmt, loops, defined)?;
                }
                for (_, stmt) in &mut else_block.stmts {
                    self.visit(builder, stmt, loops, &mut other)?;
                }
                defined.retain(|t| other.contains(t));
            }
            Statement::ParFor { axes, body, .. } | Statement::SeqFor { axes, body, .. } => {
                let depth = loops.len();
                let mut rectangular = true;
                for domain in axes {
                    self.protect_domain(domain);
                    if let IterationDomain::Range {
                        axis,
                        start: SymExpr::Const(0),
                        end,
                        step: SymExpr::Const(1),
                    } = domain
                    {
                        loops.push((*axis, end.clone()));
                    } else {
                        rectangular = false;
                    }
                }
                let previous = (!rectangular).then(|| defined.clone());
                for (_, stmt) in &mut body.stmts {
                    self.visit(builder, stmt, loops, defined)?;
                }
                if let Some(before) = previous {
                    *defined = before;
                }
                loops.truncate(depth);
            }
            Statement::While {
                cond_block, body, ..
            } => {
                // Zero iterations remain possible. Neither condition nor
                // body writes prove a complete overwrite after the loop.
                let mut local = defined.clone();
                for (_, stmt) in cond_block.stmts.iter_mut().chain(&mut body.stmts) {
                    self.visit(builder, stmt, loops, &mut local)?;
                }
            }
            Statement::Reduce {
                iter_domain,
                pre_prune_body,
                element_body,
                outputs,
                ..
            } => {
                self.protect_domain(iter_domain);
                for output in outputs {
                    if let ReduceOutput::Tensor { dst, .. } = output {
                        self.versions.entry(*dst).or_default().indirect = true;
                    }
                }
                let mut local = defined.clone();
                for block in pre_prune_body
                    .iter_mut()
                    .chain(std::iter::once(element_body))
                {
                    for (_, stmt) in &mut block.stmts {
                        self.visit(builder, stmt, loops, &mut local)?;
                    }
                }
            }
            Statement::Let { .. } | Statement::DivRem { .. } => {}
            // Leave protocols, atomics and opaque tensor effects to the
            // existing checked-launch rejection paths.
            _ => return None,
        }
        Some(())
    }
}

impl AstLifter<'_> {
    pub(super) fn isolate_checked_writes(
        &mut self,
        root: &mut ComputationBlock,
    ) -> Result<(), LiftError> {
        if self.check_sites.is_empty() {
            return Ok(());
        }
        for (sid, mut stmt) in std::mem::take(&mut root.stmts) {
            let mut commits = Vec::new();
            if matches!(stmt, Statement::ParFor { .. }) {
                let mut region = Region::default();
                let mut defined = BTreeSet::new();
                if region
                    .visit(self.builder, &mut stmt, &mut Vec::new(), &mut defined)
                    .is_some()
                    && region.checked
                {
                    for (id, v) in region.versions {
                        if !v.written || v.indirect {
                            continue;
                        }
                        let Some(view) = self.builder.isolated_mutable(id) else {
                            continue;
                        };
                        let dtype = view.decoded_dtype;
                        let shadow = self.alloc_local_scratch(view.extents.clone(), dtype, root);
                        if v.needs_input || !defined.contains(&id) {
                            self.copy_storage(id, shadow, dtype, root)?;
                        }
                        for tensor in v.accesses {
                            *tensor = shadow;
                        }
                        commits.push((shadow, id, dtype));
                    }
                }
            }
            root.stmts.push((sid, stmt));
            // An ordinary scratch RAW edge permits fusion on identical
            // coordinates. Publication has to wait for *every* verdict,
            // even if each subsequent copy only reads its own lane.
            if !commits.is_empty() {
                self.builder.push_scoped(root, |scope| Statement::Publish {
                    scope,
                    tensors: commits.iter().map(|&(shadow, _, _)| shadow).collect(),
                    publish_scope: PublishScope::BatchLocal,
                });
            }
            for (shadow, dst, dtype) in commits {
                self.copy_storage(shadow, dst, dtype, root)?;
            }
        }
        Ok(())
    }
}

#[test]
fn checked_parallel_versions_preserve_inputs_only_when_needed() {
    use seismic_lang::precision::PrecisionContract;
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module};
    for (body, copies) in [
        ("dst[i] = 42;", 0),
        ("dst[i] = 42 / d;", 1),
        ("if i < 4 { dst[i] = 42 / d; } else { dst[i] = 7; }", 1),
        ("if i < 4 { dst[i] = 42 / d; }", 2),
        ("dst[i] = dst[i] / d;", 2),
    ] {
        let src =
            format!("fn probe(dst: &mut [8] i32, d: i32) {{ par for i in 0..8 {{ {body} }} }}");
        let checked = check_module(&src, &parse_module(&src).unwrap()).unwrap();
        let mono = monomorphize_entry(
            &checked,
            "probe",
            Default::default(),
            PrecisionContract::Exact,
        )
        .unwrap();
        let lifted = lift_monomorphized_entry(&mono).unwrap();
        crate::compute::verify::verify_computation(&lifted.program).unwrap();
        assert_eq!(lifted.check_sites.is_empty(), copies == 0);
        let loops = lifted
            .program
            .body
            .stmts
            .iter()
            .filter(|(_, stmt)| matches!(stmt, Statement::ParFor { .. }))
            .count();
        assert_eq!(loops, 1 + copies, "{src}: {:?}", lifted.program.body);
    }
}
