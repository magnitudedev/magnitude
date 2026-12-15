//! Cross-site ownership within one lexical parallel transaction.
//! A common physical address must imply equal values of all common
//! parallel binders. Axes not needed for that implication may differ.
use super::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Coordinate {
    Literal(u64),
    Dimension(String),
    Binding(usize, Option<String>),
    Binary(BinaryOp, Box<Self>, Box<Self>),
    Lookup(ParameterId, Box<Self>, IndexForm),
    Opaque(Span),
}

#[derive(Debug)]
pub(super) struct Access {
    storage: Span,
    write: bool,
    participants: BTreeSet<ParVarId>,
    axes: Vec<(Coordinate, IndexForm)>,
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

impl Coordinate {
    fn multiple(&self) -> Option<(&Self, u64)> {
        if let Self::Binary(BinaryOp::Mul, lhs, rhs) = self {
            if let Self::Literal(k) = **rhs {
                return Some((lhs, k));
            }
            if let Self::Literal(k) = **lhs {
                return Some((rhs, k));
            }
        }
        None
    }

    /// Returns `(modulus, residue)` such that every integer evaluation of `self`
    /// satisfies `self ≡ residue (mod modulus)`. `modulus == 0` denotes an exact
    /// constant `residue`.
    fn residue_modulus(&self) -> Option<(u64, u64)> {
        match self {
            Self::Literal(c) => Some((0, *c)),
            Self::Binary(BinaryOp::Mul, l, r) => match (l.residue_modulus(), r.residue_modulus()) {
                (Some((0, 0)), _) | (_, Some((0, 0))) => Some((0, 0)),
                (Some((0, k)), Some((0, c))) => k.checked_mul(c).map(|v| (0, v)),
                (Some((0, k)), Some((m, c))) | (Some((m, c)), Some((0, k))) => {
                    if let Some(km) = k.checked_mul(m) {
                        let rem = ((u128::from(k) * u128::from(c % m)) % u128::from(km)) as u64;
                        Some((km, rem))
                    } else {
                        Some((k, 0))
                    }
                }
                (Some((0, k)), None) | (None, Some((0, k))) => Some((k, 0)),
                (Some((m1, r1)), Some((m2, r2))) => {
                    let d = gcd_u64(m1, m2);
                    (d > 1).then(|| {
                        let rem =
                            ((u128::from(r1 % d) * u128::from(r2 % d)) % u128::from(d)) as u64;
                        (d, rem)
                    })
                }
                _ => None,
            },
            Self::Binary(BinaryOp::Add, l, r) => match (l.residue_modulus(), r.residue_modulus()) {
                (Some((m1, r1)), Some((m2, r2))) => {
                    let d = gcd_u64(m1, m2);
                    if d == 0 {
                        r1.checked_add(r2).map(|v| (0, v))
                    } else if d > 1 {
                        let rem = ((u128::from(r1 % d) + u128::from(r2 % d)) % u128::from(d)) as u64;
                        Some((d, rem))
                    } else {
                        None
                    }
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// True when `self` and `other` are provably incongruent modulo some
    /// common positive stride `d > 1` (or are distinct exact constants).
    pub(super) fn distinct_residue(&self, other: &Self) -> bool {
        let (Some((m1, r1)), Some((m2, r2))) = (self.residue_modulus(), other.residue_modulus())
        else {
            return false;
        };
        let d = gcd_u64(m1, m2);
        if d == 0 {
            r1 != r2
        } else {
            d > 1 && r1 % d != r2 % d
        }
    }

    // p*k+c with c in one aligned packet preserves p in every
    // backing plane whose granule divides k.
    fn packet(&self, granule: u32) -> Option<(&Self,u64)> {
        if granule == 1 {
            return Some((self,1));
        }
        let (stride, offset) = match self {
            Self::Binary(BinaryOp::Add, l, r) => match (&**l, &**r) {
                (s, Self::Literal(n)) | (Self::Literal(n), s) => (s, *n),
                _ => return None,
            },
            _ => (self, 0),
        };
        let (base, k) = stride.multiple()?;
        (k % u64::from(granule) == 0 && offset < k).then_some((base,k))
    }

    pub(super) fn bound_key(&self) -> Option<String> {
        match self {
            Self::Dimension(name) => Some(name.clone()),
            Self::Literal(n) => Some(format!("lit:{n}")),
            _ => None,
        }
    }

    // Two element positions in distinct bounded subranges cannot meet.
    // i and D+i for i<D, or p*K*D+i and p*K*D+D+i for K>=2 and i<D.
    fn separate(&self, other: &Self, bound: Option<&str>) -> bool {
        let Self::Binary(BinaryOp::Add, a, b) = other else {
            return false;
        };
        if bound.is_some()
            && ((a.as_ref() == self && b.bound_key().as_deref() == bound)
                || (b.as_ref() == self && a.bound_key().as_deref() == bound))
        {
            return true;
        }
        let Self::Binary(BinaryOp::Add, stride, low) = self else {
            return false;
        };
        let Self::Binary(BinaryOp::Add, other_stride, step) = a.as_ref() else {
            return false;
        };
        let Self::Binary(BinaryOp::Mul, factor, width) = stride.as_ref() else {
            return false;
        };
        let Self::Binding(_, Some(bound)) = low.as_ref() else {
            return false;
        };
        low == b
            && stride == other_stride
            && width == step
            && step.bound_key().as_deref() == Some(bound.as_str())
            && factor.multiple().is_some_and(|(_, k)| k >= 2)
    }
}

impl FnChecker<'_> {
    pub(super) fn coordinate(&self, e: &Expr) -> Coordinate {
        use Coordinate::*;
        match &e.kind {
            ExprKind::Ident(name) => self
                .origin_scopes
                .iter()
                .rev()
                .find_map(|s| s.get(name))
                .map(|(_, coord)| coord.clone())
                .unwrap_or_else(|| {
                    if self.dim_names.contains(name) {
                        Dimension(name.clone())
                    } else {
                        Opaque(e.span)
                    }
                }),
            ExprKind::IntLit(n, _) => Literal(*n),
            ExprKind::Binary { op, lhs, rhs } => Binary(
                *op,
                Box::new(self.coordinate(lhs)),
                Box::new(self.coordinate(rhs)),
            ),
            ExprKind::Index { receiver, indices } => {
                if let [IndexArg::Expr(pos)] = indices.as_slice() {
                    if let Some(id) = root_ident(receiver)
                        .and_then(|n| self.lookup_view(&n))
                        .and_then(|v| v.param)
                    {
                        return Lookup(
                            id,
                            Box::new(self.coordinate(pos)),
                            self.expr_index_form(pos),
                        );
                    }
                }
                Opaque(e.span)
            }
            _ => Opaque(e.span),
        }
    }

    pub(super) fn register_disjoint(
        &mut self,
        condition: &Condition<WhereAtom>,
        obligations: &[BindObligation],
    ) {
        match condition {
            Condition::And(a, b) => {
                self.register_disjoint(a, obligations);
                self.register_disjoint(b, obligations);
            }
            Condition::Atom(WhereAtom::Obligation(i)) => {
                if let BindObligation::IndexValueDisjoint { lhs, rhs, .. } = &obligations[*i] {
                    self.disjoint.insert((*lhs, *rhs));
                    self.disjoint.insert((*rhs, *lhs));
                }
            }
            _ => {}
        }
    }

    pub(super) fn packet_aligned(&self, expr: &Expr, granularity: &WriteGranularity) -> bool {
        let c = self.coordinate(expr);
        [
            granularity.data_word_elems,
            granularity.scale_block_elems.unwrap_or(1),
        ]
        .into_iter()
        .all(|g| c.packet(g).is_some())
    }

    pub(super) fn record_access(
        &mut self,
        name: &str,
        indices: &[IndexArg],
        write: bool,
        span: Span,
    ) -> Result<(), CheckError> {
        let Some(view) = self.lookup_view(name) else {
            return Ok(());
        };
        if view.modifier != ViewModifier::Mut || view.decl_par_depth >= self.par_depth {
            return Ok(());
        }
        let participants = self
            .active_par_vars
            .iter()
            .filter_map(|(p, d)| (*d > view.decl_par_depth).then_some(*p))
            .collect();
        let axes = indices
            .iter()
            .map(|idx| match idx {
                IndexArg::Expr(e) => (self.coordinate(e), self.expr_index_form(e)),
                _ => (Coordinate::Opaque(span), IndexForm::Invariant),
            })
            .collect();
        let access = Access {
            storage: view.storage,
            write,
            participants,
            axes,
        };
        for prior in &self.accesses {
            if prior.storage != access.storage || !(prior.write || write) {
                continue;
            }
            let mut covered = BTreeSet::new();
            let mut halves = BTreeSet::new();
            let mut separate = false;
            for (axis, ((a, form), (b, other))) in prior.axes.iter().zip(&access.axes).enumerate() {
                let packed = view.granularity.packed_axis == Some(axis);
                let granules = if packed {
                    [
                        view.granularity.data_word_elems,
                        view.granularity.scale_block_elems.unwrap_or(1),
                    ]
                } else {
                    [1, 1]
                };
                if granules == [1, 1] {
                    // disjoint_values permits equal values at equal indices.
                    // Only the lookup's common injective projection is recovered.
                    if let (
                        Coordinate::Lookup(p, x, IndexForm::Injective { vars, .. }),
                        Coordinate::Lookup(q, y, _),
                    ) = (a, b)
                    {
                        if x == y && self.disjoint.contains(&(*p, *q)) {
                            covered.extend(vars.iter().copied());
                        }
                    }
                    if let IndexForm::Injective { bound, .. } = form {
                        separate |= a.separate(b, bound.as_deref());
                    }
                    if let IndexForm::Injective { bound, .. } = other {
                        separate |= b.separate(a, bound.as_deref());
                    }
                    // Different residues of any common positive stride (or distinct constants)
                    // cannot alias.
                    separate |= a.distinct_residue(b);
                }
                if !granules.into_iter().all(|g| {
                    if g == 1 {
                        a == b || (packed && granules != [1, 1])
                    } else {
                        a.packet(g).is_some_and(|x| Some(x) == b.packet(g))
                    }
                }) {
                    continue;
                }
                match (form, other) {
                    (
                        IndexForm::Injective { vars, .. } | IndexForm::Scaled { vars, .. },
                        IndexForm::Injective {
                            vars: other_vars, ..
                        }
                        | IndexForm::Scaled {
                            vars: other_vars, ..
                        },
                    ) => covered.extend(vars.intersection(other_vars).copied()),
                    (
                        IndexForm::DivModHalf {
                            var,
                            divisor,
                            is_rem,
                        },
                        IndexForm::DivModHalf {
                            var: other_var,
                            divisor: other_divisor,
                            is_rem: other_is_rem,
                        },
                    ) if var == other_var && divisor == other_divisor && is_rem == other_is_rem => {
                        if halves.contains(&(*var, divisor, !is_rem)) {
                            covered.insert(*var);
                        }
                        halves.insert((*var, divisor, *is_rem));
                    }
                    _ => {}
                }
            }
            if !separate
                && prior
                    .participants
                    .intersection(&access.participants)
                    .any(|id| !covered.contains(id))
            {
                return Err(CheckError::NonInjectiveParWrite {
                    view: name.to_owned(),
                    detail:
                        "different parallel iterations may access the same storage across sites"
                            .into(),
                    span,
                });
            }
        }
        self.accesses.push(access);
        Ok(())
    }
}
