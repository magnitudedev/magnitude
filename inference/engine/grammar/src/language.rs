//! Emptiness questions over terminal languages, answered with derivre within
//! per-compilation work and scratch-memory budgets. Planning and certification
//! ask them, and both treat a positive answer as the safe one, so a question
//! may be asked about a superset of the languages it names.
use crate::terminal::{has_byte, Bytes, Term, TermId, Terms};
use llguidance::derivre::{
    raw::{ExprSet, RelevanceCache},
    ExprRef, RegexAst, RegexBuilder,
};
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
/// Minimum fuel charged when an upstream `derivre` panic aborts a question,
/// preventing repeated panics from spinning unboundedly at zero fuel cost.
const PANIC_FUEL: u64 = 10_000;
/// Hard ceiling on the base `ExprSet` holding compiled `TermId` expressions.
/// Query ASTs are constructed only in the bounded scratch `ExprSet`, never in
/// `self.builder`, so base size stays proportional to the grammar's terminals.
const MAX_BUILDER_BYTES: usize = 16 * 1024 * 1024;
/// Maximum scratch `ExprSet` growth above the base `ExprSet` before flushing
/// the scratch `ExprSet` and `RelevanceCache` between questions. Because
/// `RelevanceCache::sym_deriv` adds roughly 4–5× overhead on top of `ExprSet`,
/// flushing at +4 MiB keeps total live scratch memory under ~25 MiB even when
/// a batch consumes the full `TOTAL_FUEL` budget.
const SCRATCH_EXPRSET_BYTES: usize = 4 * 1024 * 1024;
/// Maximum memoized question answers retained across a compilation.
const MAX_CACHED_ANSWERS: usize = 65_536;
/// Repetition bounds beyond this are asked about as unbounded. Derivative
/// work grows with a counted bound and multiplies across the bounds one
/// question combines (two strings of at most 200 characters exhaust it), and
/// a superset can only turn an answer positive, which is as safe as a
/// question left unanswered.
const COUNTED: u32 = 16;

/// An emptiness question over terminal languages.
pub(crate) enum Question<'a> {
    /// Some text of `a` is also text of one of `others`.
    Shared { a: TermId, others: &'a [TermId] },
    /// Some text of `ended`, then a byte of `follow`, begins text of one of `continued`.
    Overrun {
        ended: TermId,
        follow: Bytes,
        continued: &'a [TermId],
    },
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum QuestionKey {
    SharedPair(TermId, TermId),
    SharedUnion(TermId, Box<[TermId]>),
    OverrunPair(TermId, Bytes, TermId),
    OverrunUnion(TermId, Bytes, Box<[TermId]>),
}

impl Question<'_> {
    fn key(&self) -> QuestionKey {
        match self {
            Question::Shared { a, others } => match *others {
                [b] => QuestionKey::SharedPair(*a, *b),
                slice => QuestionKey::SharedUnion(*a, slice.into()),
            },
            Question::Overrun {
                ended,
                follow,
                continued,
            } => match *continued {
                [b] => QuestionKey::OverrunPair(*ended, *follow, *b),
                slice => QuestionKey::OverrunUnion(*ended, *follow, slice.into()),
            },
        }
    }

    fn for_each_term(&self, mut f: impl FnMut(TermId)) {
        match self {
            Question::Shared { a, others } => {
                f(*a);
                for &b in *others {
                    f(b);
                }
            }
            Question::Overrun {
                ended, continued, ..
            } => {
                f(*ended);
                for &b in *continued {
                    f(b);
                }
            }
        }
    }
}

/// derivre expressions for terminals and batched emptiness questions.
pub(crate) struct Regexes {
    builder: RegexBuilder,
    /// Representative `Expr::Or` node used to identify `Or` tags when flattening
    /// branches before `derivre::ExprSet::mk_or`.
    or_sample: ExprRef,
    exprs: Vec<Option<ExprRef>>,
    /// Memoized emptiness results keyed by canonical question identity.
    answers: HashMap<QuestionKey, bool>,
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
    #[cfg(test)]
    pub(crate) fn builder_bytes(&self) -> usize {
        self.builder.exprset().num_bytes()
    }
    fn byte_words(bytes: &Bytes) -> [u32; 8] {
        let mut words = [0u32; 8];
        for byte in 0..=255u8 {
            if has_byte(bytes, byte) {
                words[byte as usize / 32] |= 1 << (byte % 32);
            }
        }
        words
    }
    fn any_bytes(min: u32) -> RegexAst {
        RegexAst::Repeat(
            Box::new(RegexAst::ByteSet(Self::byte_words(&[u64::MAX; 4]).to_vec())),
            min,
            u32::MAX,
        )
    }
    /// Terminals are interned after their operands, so building in id
    /// order never recurses. Returns `None` and exhausts fuel if the base
    /// `ExprSet` exceeds `MAX_BUILDER_BYTES`.
    fn expr(&mut self, terms: &Terms, id: TermId) -> Option<ExprRef> {
        while self.exprs.len() <= id as usize {
            self.exprs.push(None);
        }
        if let Some(expr) = self.exprs[id as usize] {
            return Some(expr);
        }
        for current in 0..=id {
            if self.exprs[current as usize].is_some() {
                continue;
            }
            if self.builder.exprset().num_bytes() >= MAX_BUILDER_BYTES {
                self.fuel = 0;
                return None;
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
        self.exprs[id as usize]
    }
    /// Flatten nested `Or` nodes and deduplicate branches with identical
    /// byte-concatenation streams so `derivre`'s prefix-trie optimizer never
    /// sees duplicate streams (which panics in `derivre 0.3.12`).
    fn flatten_or_refs(exprset: &ExprSet, or_sample: ExprRef, mut pending: Vec<ExprRef>) -> Vec<ExprRef> {
        let or_tag = exprset.get_tag(or_sample);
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
        flat
    }
    fn or_ast(&self, pending: Vec<ExprRef>) -> RegexAst {
        let flat = Self::flatten_or_refs(self.builder.exprset(), self.or_sample, pending);
        if flat.len() == 1 {
            RegexAst::ExprRef(flat[0])
        } else {
            RegexAst::Or(flat.into_iter().map(RegexAst::ExprRef).collect())
        }
    }
    /// Build a union `Or` directly inside the scratch `ExprSet`.
    fn scratch_union(exprs: &mut ExprSet, or_sample: ExprRef, refs: Vec<ExprRef>) -> ExprRef {
        let mut flat = Self::flatten_or_refs(exprs, or_sample, refs);
        if flat.len() == 1 {
            flat[0]
        } else {
            exprs.mk_or(&mut flat)
        }
    }
    /// Build a one-shot query expression inside the scratch `ExprSet` so query
    /// ASTs never accumulate in `self.builder`.
    fn build_query(
        exprs: &mut ExprSet,
        or_sample: ExprRef,
        term_exprs: &[Option<ExprRef>],
        question: &Question<'_>,
    ) -> ExprRef {
        match question {
            Question::Shared { a, others } => {
                let ea = term_exprs[*a as usize].expect("term compiled");
                let other_refs = others
                    .iter()
                    .map(|&part| term_exprs[part as usize].expect("term compiled"))
                    .collect();
                let union = Self::scratch_union(exprs, or_sample, other_refs);
                let mut args = vec![ea, union];
                exprs.mk_and(&mut args)
            }
            Question::Overrun {
                ended,
                follow,
                continued,
            } => {
                let continued_refs = continued
                    .iter()
                    .map(|&part| term_exprs[part as usize].expect("term compiled"))
                    .collect();
                let union = Self::scratch_union(exprs, or_sample, continued_refs);
                let ended_ref = term_exprs[*ended as usize].expect("term compiled");
                let follow_ref = exprs.mk_byte_set(&Self::byte_words(follow));
                let tail = exprs.mk_concat_vec(&[
                    ended_ref,
                    follow_ref,
                    ExprRef::ANY_BYTE_STRING,
                    ExprRef::EMPTY_STRING,
                ]);
                let mut args = vec![union, tail];
                exprs.mk_and(&mut args)
            }
        }
    }
    fn cache_answer(&mut self, key: QuestionKey, answer: bool) {
        if self.answers.len() < MAX_CACHED_ANSWERS {
            self.answers.insert(key, answer);
        }
    }
    /// Evaluate a batch of emptiness questions; unanswered questions count as
    /// non-empty (`true`). Never clones the underlying `ExprSet` when fuel is
    /// zero or every question is already cached, never interns query ASTs into
    /// `self.builder`, flushes scratch caches whenever scratch growth exceeds
    /// `SCRATCH_EXPRSET_BYTES`, and charges fuel even on upstream `derivre`
    /// panics.
    pub(crate) fn ask(&mut self, terms: &Terms, questions: &[Question<'_>]) -> Vec<bool> {
        if questions.is_empty() {
            return Vec::new();
        }
        self.questions += questions.len();
        if self.fuel == 0 && self.answers.is_empty() {
            self.exhausted += questions.len();
            return vec![true; questions.len()];
        }
        let mut results = vec![None; questions.len()];
        let mut uncached = Vec::new();
        for (idx, question) in questions.iter().enumerate() {
            if !self.answers.is_empty() {
                if let Some(&answer) = self.answers.get(&question.key()) {
                    results[idx] = Some(answer);
                    continue;
                }
            }
            if self.fuel == 0 {
                self.exhausted += 1;
                results[idx] = Some(true);
            } else {
                uncached.push(idx);
            }
        }
        if uncached.is_empty() {
            return results.into_iter().map(Option::unwrap).collect();
        }
        // Compile only the `TermId`s needed by uncached questions into the base
        // `ExprSet` before cloning it for scratch evaluation.
        let mut max_term: Option<TermId> = None;
        for &idx in &uncached {
            questions[idx].for_each_term(|term| {
                max_term = Some(max_term.map_or(term, |m| m.max(term)));
            });
        }
        if let Some(max_id) = max_term {
            if self.expr(terms, max_id).is_none() {
                for idx in uncached {
                    self.exhausted += 1;
                    results[idx] = Some(true);
                }
                return results.into_iter().map(Option::unwrap).collect();
            }
        }
        let mut exprs = self.builder.exprset().clone();
        let base_bytes = exprs.num_bytes();
        let scratch_limit = base_bytes.saturating_add(SCRATCH_EXPRSET_BYTES);
        let mut relevance = RelevanceCache::new();
        let or_sample = self.or_sample;

        for idx in uncached {
            let question = &questions[idx];
            let key = question.key();
            if let Some(&answer) = self.answers.get(&key) {
                results[idx] = Some(answer);
                continue;
            }
            if self.fuel == 0 {
                self.exhausted += 1;
                results[idx] = Some(true);
                continue;
            }
            if exprs.num_bytes() > scratch_limit {
                exprs = self.builder.exprset().clone();
                relevance = RelevanceCache::new();
            }
            let limit = FUEL.min(self.fuel);
            let before = exprs.cost();
            // derivre 0.3.12's `simplify::trie_rec` can panic on `None.unwrap()`
            // when derivative simplification produces two `Or` branches with
            // identical byte-concatenation streams. Using `seismic_threads::recoverable`
            // (not raw `std::panic::catch_unwind`) ensures production threads whose
            // panic hook aborts before unwind still catch that upstream panic, charge
            // the fuel already spent (at least `PANIC_FUEL`), reset the scratch caches,
            // and treat the question as unanswered (soundly non-empty), allowing union
            // questions to refine pairwise.
            let term_exprs = &self.exprs;
            let outcome = seismic_threads::recoverable(|| {
                let expr = Self::build_query(&mut exprs, or_sample, term_exprs, question);
                relevance.is_non_empty_limited(&mut exprs, expr, limit)
            });
            let answer = match outcome {
                Ok(result) => {
                    let spent = exprs.cost().saturating_sub(before);
                    self.fuel = self.fuel.saturating_sub(spent);
                    result.ok()
                }
                Err(_) => {
                    let spent = exprs.cost().saturating_sub(before).max(PANIC_FUEL);
                    self.fuel = self.fuel.saturating_sub(spent);
                    exprs = self.builder.exprset().clone();
                    relevance = RelevanceCache::new();
                    self.cache_answer(key.clone(), true);
                    None
                }
            };
            let value = match answer {
                Some(nonempty) => {
                    self.cache_answer(key, nonempty);
                    nonempty
                }
                None => {
                    self.exhausted += 1;
                    if limit == FUEL {
                        self.cache_answer(key, true);
                    }
                    true
                }
            };
            results[idx] = Some(value);
        }
        results.into_iter().map(Option::unwrap).collect()
    }
}
