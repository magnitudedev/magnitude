//! A model vocabulary prepared for matching: the llguidance parser factory
//! over the token trie, and a cache of bound grammars.
use crate::{
    constraint::GrammarConstraint, markers::Markers, Grammar, GrammarError, TokenId,
};
use llguidance::{
    api::TopLevelGrammar,
    earley::SlicedBiasComputer,
    toktrie::{InferenceCapabilities, TokEnv, TokRxInfo, TokTrie, TokenizerEnv},
    Matcher, ParserFactory,
};
use std::{
    collections::{BTreeSet, VecDeque},
    sync::Arc,
};

/// Tokenizer facts binding needs.
pub trait TokenTable: Send + Sync {
    fn len(&self) -> usize;
    /// The bytes a token spells; `None` for tokens that are never generated.
    fn bytes(&self, token: TokenId) -> Option<&[u8]>;
    fn stop_tokens(&self) -> &BTreeSet<TokenId>;
    fn is_special(&self, token: TokenId) -> bool;
    fn encode(&self, text: &str) -> Result<Vec<TokenId>, String>;
}

struct Environment {
    table: Arc<dyn TokenTable>,
    trie: TokTrie,
}

impl TokenizerEnv for Environment {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }
    fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<u32> {
        self.trie.tokenize_with_greedy_fallback(bytes, |text| {
            self.table
                .encode(text)
                .expect("the token table encodes text it spelled")
                .into_iter()
                .map(|token| token.0)
                .collect()
        })
    }
}

/// Lexer derivatives llguidance may build for one step, ten times its default. Flattened tool
/// schemas start lexeme sets whose states need more construction than the default allows, while
/// a mask over them still takes milliseconds.
const LEXER_FUEL: u64 = 2_000_000;

/// Precomputed vocabulary slices for `llguidance`'s [`SlicedBiasComputer`].
///
/// Extends the default JSON string/whitespace slices with tag-free text slices
/// covering `<...>` chat/XML formats (Qwen4, Inkling2, Gemma4, DeepSeek, Kimi,
/// LFM2, GPT-OSS, etc.) and `[TOOL_CALLS]` (Ministral).
///
/// The tag-free slices include horizontal/vertical whitespace (`\t`, `\n`, `\r`,
/// space) so `whitespace ⊂ no_angle_or_bracket ⊂ no_angle` forms a single chain
/// under the root beside the JSON string chain. That keeps the root's fanout at
/// two and avoids `SlicedBiasComputer`'s multi-child fallback walking the entire
/// JSON-string trie whenever both whitespace and tag-free text apply.
fn slicer_regexes() -> Vec<String> {
    let mut slices = SlicedBiasComputer::general_slices();
    slices.push(r"[^<\x00-\x08\x0B\x0C\x0E-\x1F\x7F]+".to_owned());
    slices.push(r"[^<\[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]+".to_owned());
    slices
}

#[derive(Clone, Copy, Debug)]
pub struct CacheLimits {
    pub entries: usize,
    pub bytes: usize,
}

#[derive(Clone)]
pub(crate) struct Masked {
    pub(crate) bits: Arc<[u32]>,
    pub(crate) unconstrained: bool,
}

impl Masked {
    pub(crate) fn as_option(&self) -> Option<Arc<[u32]>> {
        (!self.unconstrained).then(|| self.bits.clone())
    }
}

struct Cached {
    grammar: Grammar,
    prefix: Vec<TokenId>,
    matcher: Matcher,
    markers: Arc<Markers>,
    mask: Masked,
    bytes: usize,
}

struct CompiledVocabulary {
    factory: ParserFactory,
    usable: Arc<[u32]>,
}

pub struct Vocabulary {
    table: Arc<dyn TokenTable>,
    compiled: Option<CompiledVocabulary>,
    projection: usize,
    cache: VecDeque<Cached>,
    cache_bytes: usize,
    limits: CacheLimits,
    cache_hits: u64,
}

pub(crate) fn allowed(mask: &[u32], token: TokenId) -> bool {
    mask.get(token.0 as usize / 32)
        .is_some_and(|word| word & (1 << (token.0 % 32)) != 0)
}

pub(crate) fn binding(error: impl std::fmt::Display) -> GrammarError {
    GrammarError::Binding(error.to_string())
}

pub(crate) fn check(matcher: &Matcher) -> Result<(), GrammarError> {
    match matcher.get_error() {
        Some(error) => Err(GrammarError::Binding(error)),
        None => Ok(()),
    }
}

pub(crate) fn is_unconstrained(mask: &[u32], projection: usize) -> bool {
    let full_words = projection / 32;
    let rem = projection % 32;
    mask.len() == projection.div_ceil(32)
        && mask[..full_words].iter().all(|&word| word == u32::MAX)
        && (rem == 0 || {
            let tail = (1u32 << rem) - 1;
            (mask[full_words] & tail) == tail
        })
}

/// The matcher's mask restricted to tokens the model may generate, without
/// those that would spell out a marker the grammar requires.
/// Reuses `hint`'s `Arc<[u32]>` without allocating when the masked words match.
pub(crate) fn mask(
    matcher: &mut Matcher,
    markers: &Markers,
    usable: &[u32],
    projection: usize,
    hint: Option<&Masked>,
) -> Result<Masked, GrammarError> {
    let raw = matcher.compute_mask_or_eos().map_err(binding)?;
    check(matcher)?;
    let raw_words = raw.as_slice();
    if raw_words.len() < usable.len() {
        return Err(GrammarError::Binding(
            "the matcher's mask does not cover the projection".into(),
        ));
    }
    let spelled = markers.spelled(matcher, |token| {
        allowed(raw_words, token) && allowed(usable, token)
    })?;
    if let Some(previous) = hint.filter(|_| spelled.is_empty()) {
        if previous.bits.len() == usable.len()
            && raw_words
                .iter()
                .zip(usable)
                .zip(previous.bits.iter())
                .all(|((&actual, &usable), &prev)| (actual & usable) == prev)
        {
            return Ok(previous.clone());
        }
    }
    let mut bits: Vec<u32> = raw_words
        .iter()
        .zip(usable)
        .map(|(&actual, &usable)| actual & usable)
        .collect();
    for token in spelled {
        bits[token.0 as usize / 32] &= !(1 << (token.0 % 32));
    }
    let unconstrained = is_unconstrained(&bits, projection);
    Ok(Masked {
        bits: bits.into(),
        unconstrained,
    })
}

impl Vocabulary {
    /// `projection` is the model's output width, at least the table's size;
    /// tokens beyond the table are never generated.
    ///
    /// Validates vocabulary invariants eagerly, while deferring construction of
    /// the llguidance [`TokTrie`] and [`ParserFactory`] until the first
    /// constrained [`Self::bind`] call so unconstrained serving avoids both the
    /// startup allocation spike and permanent trie heap.
    pub fn new(
        table: Arc<dyn TokenTable>,
        projection: usize,
        limits: CacheLimits,
    ) -> Result<Self, GrammarError> {
        if projection < table.len()
            || projection > u32::MAX as usize
            || table.stop_tokens().is_empty()
        {
            return Err(GrammarError::Binding(
                "a vocabulary needs a model-sized projection and explicit stop tokens".into(),
            ));
        }
        if table
            .stop_tokens()
            .iter()
            .any(|token| token.0 as usize >= table.len())
        {
            return Err(GrammarError::Binding(
                "a stop token must be within the token table".into(),
            ));
        }
        if table
            .stop_tokens()
            .iter()
            .any(|&token| table.bytes(token).is_none())
        {
            return Err(GrammarError::Binding(
                "a stop token cannot be an unusable token".into(),
            ));
        }
        Ok(Self {
            table,
            compiled: None,
            projection,
            cache: VecDeque::new(),
            cache_bytes: 0,
            limits,
            cache_hits: 0,
        })
    }

    fn compile(
        table: &Arc<dyn TokenTable>,
        projection: usize,
        slices: Option<&[String]>,
    ) -> Result<CompiledVocabulary, GrammarError> {
        let mut words = Vec::with_capacity(projection);
        let mut usable = vec![0u32; projection.div_ceil(32)];
        for id in 0..table.len() {
            let token = TokenId(id as u32);
            let stop = table.stop_tokens().contains(&token);
            match table.bytes(token) {
                None if stop => {
                    return Err(GrammarError::Binding(
                        "a stop token cannot be an unusable token".into(),
                    ))
                }
                None => words.push(Vec::new()),
                // A stop token ends generation; it never spells its text.
                // The matcher admits it only where the grammar accepts.
                Some(_) if stop => {
                    words.push(Vec::new());
                    usable[id / 32] |= 1 << (id % 32);
                }
                Some(bytes) => {
                    words.push(bytes.to_vec());
                    usable[id / 32] |= 1 << (id % 32);
                }
            }
        }
        words.resize_with(projection, Vec::new);
        let stops = table
            .stop_tokens()
            .iter()
            .map(|token| token.0)
            .collect::<Vec<_>>();
        let trie = TokTrie::from(&TokRxInfo::new(projection as u32, stops[0]), &words)
            .with_eos_tokens(&stops);
        let env: TokEnv = Arc::new(Environment {
            table: table.clone(),
            trie,
        });
        let mut factory = match slices {
            Some(slices) => ParserFactory::new(&env, InferenceCapabilities::default(), slices),
            None => ParserFactory::new_simple(&env),
        }
        .map_err(|error| GrammarError::Binding(error.to_string()))?;
        factory.quiet();
        let parser = factory.limits_mut();
        parser.verbose_errors = false;
        parser.initial_lexer_fuel = LEXER_FUEL;
        parser.step_lexer_fuel = LEXER_FUEL;
        Ok(CompiledVocabulary {
            factory,
            usable: usable.into(),
        })
    }

    #[cfg(test)]
    pub(crate) fn new_with_simple_slicer(
        table: Arc<dyn TokenTable>,
        projection: usize,
        limits: CacheLimits,
    ) -> Result<Self, GrammarError> {
        let mut vocab = Self::new(table, projection, limits)?;
        vocab.compiled = Some(Self::compile(&vocab.table, vocab.projection, None)?);
        Ok(vocab)
    }

    #[cfg(test)]
    pub(crate) fn new_with_row_limit(
        table: Arc<dyn TokenTable>,
        projection: usize,
        limits: CacheLimits,
        max_items_in_row: usize,
    ) -> Result<Self, GrammarError> {
        let mut vocab = Self::new(table, projection, limits)?;
        let slices = slicer_regexes();
        let mut compiled = Self::compile(&vocab.table, vocab.projection, Some(&slices))?;
        compiled.factory.limits_mut().max_items_in_row = max_items_in_row;
        vocab.compiled = Some(compiled);
        Ok(vocab)
    }

    pub fn projection(&self) -> usize {
        self.projection
    }
    pub fn cache_hits(&self) -> u64 {
        self.cache_hits
    }
    pub fn cached_entries(&self) -> usize {
        self.cache.len()
    }
    pub fn cached_bytes(&self) -> usize {
        self.cache_bytes
    }

    /// A matcher for `grammar` that has consumed `prefix`: the grammar's
    /// leading text the prompt already contains.
    pub fn bind(
        &mut self,
        grammar: &Grammar,
        prefix: &[TokenId],
    ) -> Result<GrammarConstraint, GrammarError> {
        if self.compiled.is_none() {
            let slices = slicer_regexes();
            self.compiled = Some(Self::compile(&self.table, self.projection, Some(&slices))?);
        }
        let usable = self.compiled.as_ref().unwrap().usable.clone();
        if let Some(index) = self
            .cache
            .iter()
            .position(|entry| &entry.grammar == grammar && entry.prefix == prefix)
        {
            let entry = self.cache.remove(index).unwrap();
            self.cache_hits += 1;
            // A private lexer per request: lexer state accumulates, and must
            // not grow across requests sharing a cached grammar.
            let state = self.constraint(
                entry.matcher.deep_clone(),
                entry.markers.clone(),
                entry.mask.clone(),
                usable,
            );
            self.cache.push_back(entry);
            return Ok(state);
        }
        if prefix
            .iter()
            .any(|token| self.table.stop_tokens().contains(token) || !allowed(&usable, *token))
        {
            return Err(GrammarError::Binding(
                "a grammar prefix must consist of usable tokens other than stop tokens".into(),
            ));
        }
        let mut matcher = Matcher::new(
            self.compiled
                .as_ref()
                .unwrap()
                .factory
                .create_parser(TopLevelGrammar::from_lark(grammar.lark().to_owned())),
        );
        check(&matcher)?;
        let warnings = matcher.grammar_warnings();
        if !warnings.is_empty() {
            return Err(GrammarError::Binding(format!(
                "grammar warnings: {}",
                warnings.join("; ")
            )));
        }
        if !prefix.is_empty() {
            let ids = prefix.iter().map(|token| token.0).collect::<Vec<_>>();
            let accepted = matcher
                .try_consume_tokens(&ids)
                .map_err(|error| GrammarError::Binding(error.to_string()))?;
            if accepted != ids.len() {
                return Err(GrammarError::Binding(
                    "the grammar rejects its prefix".into(),
                ));
            }
        }
        let markers = Arc::new(Markers::new(
            grammar.lark(),
            self.table.as_ref(),
            &matcher,
            &usable,
        )?);
        let mask = mask(&mut matcher, &markers, &usable, self.projection, None)?;
        let charged = grammar.lark().len()
            + prefix.len() * 4
            + mask.bits.len() * 4
            + markers.heap_bytes();
        if self.limits.entries > 0 && charged <= self.limits.bytes {
            while self.cache.len() >= self.limits.entries
                || self.cache_bytes + charged > self.limits.bytes
            {
                self.cache_bytes -= self.cache.pop_front().unwrap().bytes;
            }
            self.cache.push_back(Cached {
                grammar: grammar.clone(),
                prefix: prefix.to_vec(),
                matcher: matcher.deep_clone(),
                markers: markers.clone(),
                mask: mask.clone(),
                bytes: charged,
            });
            self.cache_bytes += charged;
        }
        Ok(self.constraint(matcher, markers, mask, usable))
    }

    fn constraint(
        &self,
        matcher: Matcher,
        markers: Arc<Markers>,
        mask: Masked,
        usable: Arc<[u32]>,
    ) -> GrammarConstraint {
        GrammarConstraint::new(
            matcher,
            markers,
            mask,
            self.table.clone(),
            usable,
            self.projection,
        )
    }
}
