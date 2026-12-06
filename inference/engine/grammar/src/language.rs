//! Emptiness questions over terminal languages, answered with derivre within
//! a per-compilation work budget. Planning and certification ask them, and
//! both treat a positive answer as the safe one, so a question may be asked
//! about a superset of the languages it names.
use crate::terminal::{has_byte, Bytes, Term, TermId, Terms};
use llguidance::derivre::{raw::RelevanceCache, ExprRef, RegexAst, RegexBuilder};
use std::collections::HashMap;

/// Derivative work allowed for one emptiness question. A whole tool call's
/// arguments can be one lexeme, and with parallel calls a question about it
/// costs several hundred thousand units (733,147 for OpenClaw's 57 tools);
/// one left unanswered peels or splits more of the plan, which asks more
/// questions, so this budget must cover them.
const FUEL: u64 = 2_000_000;
/// Derivative work allowed per compilation. A question left unanswered
/// counts as positive, which only makes the rendering finer.
const TOTAL_FUEL: u64 = 20_000_000;
/// Repetition bounds beyond this are asked about as unbounded. Derivative
/// work grows with a counted bound and multiplies across the bounds one
/// question combines (two strings of at most 200 characters exhaust it), and
/// a superset can only turn an answer positive, which is as safe as a
/// question left unanswered.
const COUNTED: u32 = 16;

/// derivre expressions for terminals and batched emptiness questions.
pub(crate) struct Regexes {
    builder: RegexBuilder,
    /// Representative `Expr::Or` node used to identify `Or` tags when flattening
    /// branches before `derivre::ExprSet::mk_or`.
    or_sample: ExprRef,
    exprs: Vec<Option<ExprRef>>,
    /// Memoized emptiness results keyed by hash-consed `ExprRef`.
    answers: HashMap<ExprRef, bool>,
    fuel: u64,
    /// Questions asked, and those the budget left unanswered.
    pub questions: usize,
    pub exhausted: usize,
}

impl Regexes {
    pub(crate) fn new() -> Self {
        Self::with_fuel(TOTAL_FUEL)
    }
    pub(crate) fn with_fuel(fuel: u64) -> Self {
        let mut builder = RegexBuilder::new();
        let or_sample = builder
            .mk(&RegexAst::Or(vec![
                RegexAst::Literal("ab".into()),
                RegexAst::Literal("cd".into()),
            ]))
            .expect("representative Or node");
        debug_assert_eq!(builder.exprset().get_args(or_sample).len(), 2);
        Self {
            builder,
            or_sample,
            exprs: Vec::new(),
            answers: HashMap::new(),
            fuel,
            questions: 0,
            exhausted: 0,
        }
    }
    /// Whether the per-compilation derivative budget is exhausted.
    pub(crate) fn exhausted(&self) -> bool {
        self.fuel == 0
    }
    #[cfg(test)]
    pub(crate) fn exprset_cost(&self) -> u64 {
        self.builder.exprset().cost()
    }
    fn byte_set(bytes: &Bytes) -> RegexAst {
        let mut words = vec![0u32; 8];
        for byte in 0..=255u8 {
            if has_byte(bytes, byte) {
                words[byte as usize / 32] |= 1 << (byte % 32);
            }
        }
        RegexAst::ByteSet(words)
    }
    fn any_bytes(min: u32) -> RegexAst {
        RegexAst::Repeat(Box::new(Self::byte_set(&[u64::MAX; 4])), min, u32::MAX)
    }
    /// Terminals are interned after their operands, so building in id
    /// order never recurses.
    fn expr(&mut self, terms: &Terms, id: TermId) -> ExprRef {
        while self.exprs.len() <= id as usize {
            self.exprs.push(None);
        }
        if let Some(expr) = self.exprs[id as usize] {
            return expr;
        }
        for current in 0..=id {
            if self.exprs[current as usize].is_some() {
                continue;
            }
            let child = |term: TermId, exprs: &[Option<ExprRef>]| {
                RegexAst::ExprRef(exprs[term as usize].expect("operands precede their terminal"))
            };
            let ast = match terms.get(current) {
                Term::Chars(set) => {
                    let mut class = String::from("[");
                    for &(start, end) in set.ranges() {
                        class.push_str(&format!("\\x{{{start:x}}}-\\x{{{end:x}}}"));
                    }
                    class.push(']');
                    RegexAst::Regex(class)
                }
                Term::Literal(text) => RegexAst::Literal(text.clone()),
                Term::Seq(parts) => {
                    let mut seq: Vec<RegexAst> =
                        parts.iter().map(|&p| child(p, &self.exprs)).collect();
                    // Trailing EmptyString forces derivre::mk_concat_vec to flatten
                    // the final operand too, preventing unmerged ByteConcat chains
                    // that trigger derivre 0.3.12's trie_rec unwrap panic.
                    seq.push(RegexAst::EmptyString);
                    RegexAst::Concat(seq)
                }
                Term::Alt(parts) => {
                    let refs = parts
                        .iter()
                        .map(|&p| self.exprs[p as usize].expect("operands precede their terminal"))
                        .collect();
                    self.or_ast(refs)
                }
                Term::Repeat(part, min, max) => RegexAst::Repeat(
                    Box::new(child(*part, &self.exprs)),
                    (*min).min(COUNTED),
                    max.filter(|&max| max <= COUNTED).unwrap_or(u32::MAX),
                ),
                Term::NonEmpty(part) => {
                    RegexAst::And(vec![child(*part, &self.exprs), Self::any_bytes(1)])
                }
            };
            let expr = self
                .builder
                .mk(&ast)
                .expect("terminal expressions are well formed");
            self.exprs[current as usize] = Some(expr);
        }
        self.exprs[id as usize].unwrap()
    }
    /// Flatten nested `Or` nodes and deduplicate branches with identical
    /// byte-concatenation streams so `derivre`'s prefix-trie optimizer never
    /// sees duplicate streams (which panics in `derivre 0.3.12`).
    fn or_ast(&self, mut pending: Vec<ExprRef>) -> RegexAst {
        let exprset = self.builder.exprset();
        let or_tag = exprset.get_tag(self.or_sample);
        let mut flat = Vec::with_capacity(pending.len());
        while let Some(expr) = pending.pop() {
            if exprset.get_tag(expr) == or_tag {
                pending.extend_from_slice(exprset.get_args(expr));
            } else {
                flat.push(expr);
            }
        }
        flat.sort_unstable_by(|&a, &b| {
            exprset
                .iter_concat_bytes(a)
                .cmp(exprset.iter_concat_bytes(b))
        });
        flat.dedup_by(|a, b| {
            exprset
                .iter_concat_bytes(*a)
                .eq(exprset.iter_concat_bytes(*b))
        });
        if flat.len() == 1 {
            RegexAst::ExprRef(flat[0])
        } else {
            RegexAst::Or(flat.into_iter().map(RegexAst::ExprRef).collect())
        }
    }
    fn union(&mut self, terms: &Terms, parts: &[TermId]) -> RegexAst {
        let refs = parts.iter().map(|&part| self.expr(terms, part)).collect();
        self.or_ast(refs)
    }
    /// Some text of `a` is also text of one of `others`, or `None` once the
    /// budget is exhausted so no further expressions are interned.
    pub(crate) fn shared(
        &mut self,
        terms: &Terms,
        a: TermId,
        others: &[TermId],
    ) -> Option<ExprRef> {
        if self.fuel == 0 {
            return None;
        }
        let ast = RegexAst::And(vec![
            RegexAst::ExprRef(self.expr(terms, a)),
            self.union(terms, others),
        ]);
        Some(self.builder.mk(&ast).expect("intersection of terminals"))
    }
    /// Some text of `ended`, then a byte of `follow`, begins text of one of
    /// `continued`, or `None` once the budget is exhausted so no further
    /// expressions are interned.
    pub(crate) fn overrun(
        &mut self,
        terms: &Terms,
        ended: TermId,
        follow: &Bytes,
        continued: &[TermId],
    ) -> Option<ExprRef> {
        if self.fuel == 0 {
            return None;
        }
        let ast = RegexAst::And(vec![
            self.union(terms, continued),
            RegexAst::Concat(vec![
                RegexAst::ExprRef(self.expr(terms, ended)),
                Self::byte_set(follow),
                Self::any_bytes(0),
                RegexAst::EmptyString,
            ]),
        ]);
        Some(self.builder.mk(&ast).expect("overrun of terminals"))
    }
    /// Non-emptiness of each expression; unanswerable questions count as
    /// non-empty. Never clones the underlying `ExprSet` when fuel is zero or
    /// every question is already cached.
    pub(crate) fn nonempty(&mut self, questions: &[Option<ExprRef>]) -> Vec<bool> {
        if questions.is_empty() {
            return Vec::new();
        }
        self.questions += questions.len();
        let needs_eval = self.fuel > 0
            && questions
                .iter()
                .any(|question| matches!(question, Some(expr) if !self.answers.contains_key(expr)));
        if !needs_eval {
            return questions
                .iter()
                .map(|question| match question {
                    Some(expr) => match self.answers.get(expr) {
                        Some(&answer) => answer,
                        None => {
                            self.exhausted += 1;
                            true
                        }
                    },
                    None => {
                        self.exhausted += 1;
                        true
                    }
                })
                .collect();
        }
        let mut exprs = self.builder.exprset().clone();
        let mut relevance = RelevanceCache::new();
        questions
            .iter()
            .map(|question| {
                let Some(expr) = *question else {
                    self.exhausted += 1;
                    return true;
                };
                if let Some(&answer) = self.answers.get(&expr) {
                    return answer;
                }
                if self.fuel == 0 {
                    self.exhausted += 1;
                    return true;
                }
                let limit = FUEL.min(self.fuel);
                let before = exprs.cost();
                // derivre 0.3.12's `simplify::trie_rec` can panic on `None.unwrap()`
                // when derivative simplification produces two `Or` branches with
                // identical byte-concatenation streams. Catching that upstream panic
                // resets the scratch caches and treats the question as unanswered
                // (soundly non-empty), allowing union questions to refine pairwise.
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    relevance.is_non_empty_limited(&mut exprs, expr, limit)
                }));
                let answer = match outcome {
                    Ok(result) => {
                        self.fuel = self.fuel.saturating_sub(exprs.cost() - before);
                        result.ok()
                    }
                    Err(_) => {
                        exprs = self.builder.exprset().clone();
                        relevance = RelevanceCache::new();
                        self.answers.insert(expr, true);
                        None
                    }
                };
                match answer {
                    Some(nonempty) => {
                        self.answers.insert(expr, nonempty);
                        nonempty
                    }
                    None => {
                        self.exhausted += 1;
                        if limit == FUEL {
                            self.answers.insert(expr, true);
                        }
                        true
                    }
                }
            })
            .collect()
    }
}
