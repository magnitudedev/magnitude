//! Entry declarations shared by the checker, specialization and dispatch.

use crate::expr::{Assignment, EntryPredicate, EvalError, ExprArena, SymbolId, SymbolValue};
use crate::ids::{DimensionId, ParameterId, RepresentationId};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Storage representation selected for each named element parameter.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ElementBindings {
    bindings: BTreeMap<String, RepresentationId>,
}

impl ElementBindings {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn bind(mut self, parameter: &str, representation: RepresentationId) -> Self {
        self.bindings.insert(parameter.to_owned(), representation);
        self
    }
    pub fn get(&self, parameter: &str) -> Option<RepresentationId> {
        self.bindings.get(parameter).copied()
    }
    pub fn iter(&self) -> impl Iterator<Item = (&str, RepresentationId)> + '_ {
        self.bindings.iter().map(|(k, v)| (k.as_str(), *v))
    }
}

/// A named call dimension and its symbol in the entry's expression arena.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dimension {
    pub id: DimensionId,
    pub name: String,
    pub symbol: SymbolId,
    pub(crate) admits_zero: bool,
}

/// Access granted by a tensor parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TensorAccess {
    /// The call consumes the caller's tensor.
    Owned,
    Shared,
    Mutable,
    /// Only the host accesses this buffer. Its access is ordered with the launch.
    Host {
        write: bool,
    },
}

/// The party permitted to write a tensor during a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Writer {
    Device,
    Host,
}

impl TensorAccess {
    /// If either parameter has a writer, their buffers must be disjoint.
    pub fn writer(&self) -> Option<Writer> {
        match self {
            Self::Owned | Self::Mutable => Some(Writer::Device),
            Self::Host { write: true } => Some(Writer::Host),
            Self::Shared | Self::Host { write: false } => None,
        }
    }
}

/// Aliasing permitted by a pair of parameter access declarations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AliasRule {
    /// The two parameters must not share any byte.
    Disjoint(ParameterId, ParameterId),
    /// The two parameters may overlap (neither written).
    MayOverlap(ParameterId, ParameterId),
}

/// Boolean structure survives staging. A false left conjunct or true left
/// disjunct short-circuits before any partial arithmetic in the right branch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Condition<T> {
    Constant(bool),
    Atom(T),
    And(Box<Self>, Box<Self>),
    Or(Box<Self>, Box<Self>),
    Not(Box<Self>),
}

impl<T> Condition<T> {
    /// Preserve evaluation order even when the right arm is constant. The
    /// left arm can contain a division whose definedness is itself required.
    pub(crate) fn specialize<'a, U, E>(
        &'a self,
        resolve: &mut impl FnMut(&'a T) -> Result<Condition<U>, E>,
    ) -> Result<Condition<U>, E> {
        use Condition::*;
        Ok(match self {
            Constant(b) => Constant(*b),
            Atom(atom) => return resolve(atom),
            And(l, r) => match l.specialize(resolve)? {
                Constant(false) => Constant(false),
                Constant(true) => r.specialize(resolve)?,
                left => match r.specialize(resolve)? {
                    Constant(true) => left,
                    right => And(Box::new(left), Box::new(right)),
                },
            },
            Or(l, r) => match l.specialize(resolve)? {
                Constant(true) => Constant(true),
                Constant(false) => r.specialize(resolve)?,
                left => match r.specialize(resolve)? {
                    Constant(false) => left,
                    right => Or(Box::new(left), Box::new(right)),
                },
            },
            Not(inner) => match inner.specialize(resolve)? {
                Constant(b) => Constant(!b),
                other => Not(Box::new(other)),
            },
        })
    }
}

/// The residual call domain over symbols of the checked expression arena.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryDomain {
    condition: Condition<EntryPredicate>,
    // Keep only fixed symbols still mentioned by a mixed predicate, e.g.
    // K % Q where K is a runtime extent and Q a staged u64.
    fixed: Vec<(SymbolId, u64)>,
}

impl EntryDomain {
    pub(crate) fn specialize(
        condition: Condition<EntryPredicate>, arena: &ExprArena, known: &Assignment,
    ) -> Self {
        let mut domain = Self { condition, fixed: Vec::new() };
        domain.fixed = domain.free_symbols(arena).into_iter().filter_map(|symbol| {
            let value = known.get(symbol)?.try_word64().expect("staged dimensions fit u64");
            Some((symbol, value))
        }).collect();
        domain
    }

    /// Every admitted call must satisfy at least one matching positive atom.
    /// Only facts common to both arms of a disjunction survive it.
    pub fn requires_any(&self, matches: impl Fn(EntryPredicate) -> bool) -> bool {
        fn visit(node: &Condition<EntryPredicate>, matches: &impl Fn(EntryPredicate) -> bool) -> bool {
            use Condition::*;
            match node {
                Atom(p) => matches(*p),
                And(a, b) => visit(a, matches) || visit(b, matches),
                Or(a, b) => visit(a, matches) && visit(b, matches),
                Constant(_) | Not(_) => false,
            }
        }
        visit(&self.condition, &matches)
    }

    pub fn is_unconstrained(&self) -> bool {
        matches!(self.condition, Condition::Constant(true))
    }

    pub fn free_symbols(&self, arena: &ExprArena) -> Vec<SymbolId> {
        fn collect(node: &Condition<EntryPredicate>, arena: &ExprArena, symbols: &mut Vec<SymbolId>) {
            use Condition::*;
            match node {
                Constant(_) => {}
                Atom(p) => symbols.extend(arena.free_symbols(p.node().into())),
                And(a, b) | Or(a, b) => {
                    collect(a, arena, symbols);
                    collect(b, arena, symbols);
                }
                Not(a) => collect(a, arena, symbols),
            }
        }
        let mut symbols = Vec::new();
        collect(&self.condition, arena, &mut symbols);
        symbols.sort_unstable();
        symbols.dedup();
        symbols.retain(|symbol| self.fixed.binary_search_by_key(symbol, |&(s, _)| s).is_err());
        symbols
    }

    pub fn evaluate(&self, arena: &ExprArena, values: &Assignment) -> Result<bool, EvalError> {
        fn eval(
            node: &Condition<EntryPredicate>, arena: &ExprArena, values: &Assignment,
        ) -> Result<bool, EvalError> {
            use Condition::*;
            Ok(match node {
                Constant(b) => *b,
                Atom(p) => arena.eval_bool(p.node(), values)?,
                And(a, b) => eval(a, arena, values)? && eval(b, arena, values)?,
                Or(a, b) => eval(a, arena, values)? || eval(b, arena, values)?,
                Not(a) => !eval(a, arena, values)?,
            })
        }
        if self.fixed.is_empty() {
            return eval(&self.condition, arena, values);
        }
        let mut resolved = values.clone();
        for &(symbol, value) in &self.fixed {
            resolved.bind(symbol, SymbolValue::Nat(value.into()));
        }
        eval(&self.condition, arena, &resolved)
    }
}
