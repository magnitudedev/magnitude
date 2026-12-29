//! The prefix cache: resumable states keyed by the input path they consumed.
//!
//! Every entry is one resume state at the end of a path: the tokens up to its
//! position and the media identities conditioned on them. The cache alone
//! decides whether a request may resume from an entry; a [`PrefixHit`] exists
//! only when the entry's path is a prefix of the request's path at an exact
//! boundary, so nothing downstream re-checks it. Entries on one path share
//! their physical prefix (the state store references rows, not copies).
//!
//! One cache belongs to one loaded model, so artifact, tokenizer and state
//! codec are fixed for every path it holds.
//!
//! The cache bounds the entry count, holds entries only while the state
//! every holder occupies stays within the state the memory plan charges its
//! workload (measured by the owner, see
//! [`PrefixCache::release_beyond_workload`]), and supplies victim identity:
//! the entry worth least, never one in submitted use. An entry is worth the
//! prefill its hits save (`PrefixCache::worth`): the tokens it holds
//! beyond the next shorter entry a hit would fall back to, times the chance a
//! request hits it, estimated from this cache's own lookups. Every entry's
//! marginal state is the same (`ResourcePlan::retained_entry_bytes`), so
//! the least valuable entry is also the least valuable per byte. What an
//! eviction releases is Seismic's charge, observed by the memory heap after
//! the entry's state drops.
use magnitude_executor::ResourcePlan;
use magnitude_family_contracts::{InputLayout, InputSpan, PromptCoordinates, TokenId};
use magnitude_generation::{Generation, MethodCheckpoint, MethodChoice};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::sync::Arc;

pub const MIN_PREFIX_HIT: usize = 64;

/// The fewest rows a planned branch point must save over a request's resume
/// position. A branch point costs a split prefill chunk and a retained
/// recurrent bank; below this the recomputed prefill is cheaper.
pub const MIN_BRANCH_GAIN: usize = 128;

/// Base token stride between periodic interior prefix checkpoints for long
/// prompts whose retained states are endpoint-only (hybrid/recurrent models,
/// sliding-window models, or drafter-coupled states where
/// [`PrefixState::forkable_at`] cannot fork arbitrary interior positions).
/// Rounded up to a multiple of the prompt-group pass token budget
/// (`chunk_rows * prompt_group_places`) so periodic checkpoints land on natural
/// prompt-group pass boundaries without splitting chunks or streamed MoE
/// passes (#532).
pub const PERIODIC_PREFIX_CHECKPOINT_STRIDE: usize = 2048;

/// Pass-aligned periodic interior checkpoint stride
/// (`>= PERIODIC_PREFIX_CHECKPOINT_STRIDE`, exact multiple of `pass_tokens.max(1)`).
///
/// For resident 1-place models (`pass_tokens = 512`), this yields `2048`; for
/// streamed MoE loads whose prompt-group pass chains `pass` chunks
/// (e.g. `8 * 512 = 4096` or `16 * 512 = 8192`), this yields the full pass
/// width (`4096` or `8192`) so periodic checkpoints never split a streamed pass.
pub const fn periodic_checkpoint_stride(pass_tokens: usize) -> usize {
    let pass = if pass_tokens == 0 { 1 } else { pass_tokens };
    let base = if PERIODIC_PREFIX_CHECKPOINT_STRIDE > pass {
        PERIODIC_PREFIX_CHECKPOINT_STRIDE
    } else {
        pass
    };
    base.next_multiple_of(pass)
}

/// Plan periodic interior branch checkpoints along `path` beyond `resumed`
/// at multiples of `stride` from each prefill segment start (`resumed` and any
/// already-planned declared branch points in `(resumed, prompt)`), skipping
/// positions already cached (`holds`), positions inside indivisible media spans
/// (`!path.exact_boundary`), and positions within [`MIN_BRANCH_GAIN`] of a
/// segment boundary (the previous checkpoint, the next declared branch, or the
/// prompt end where `CachePoint::PromptBoundary` sits) (#532).
///
/// Stepping relative to each segment start (`seg_start + k * stride`) rather
/// than absolute token `0` guarantees by construction that a periodic
/// checkpoint never splits a prompt-group pass even after resuming from a
/// non-aligned prior turn or stopping at a declared `cache_point`, while
/// placing checkpoints at `stride, 2*stride, ...` on cold prompts without
/// declared cache points.
pub fn plan_periodic_checkpoints(
    branches: &mut BTreeSet<usize>,
    path: PrefixPath,
    resumed: usize,
    stride: usize,
    holds: impl Fn(usize) -> bool,
) {
    if stride == 0 {
        return;
    }
    let prompt = path.len();
    let existing: Vec<usize> = branches
        .range(resumed.saturating_add(1)..prompt)
        .copied()
        .collect();
    let mut seg_start = resumed;
    for seg_end in existing.into_iter().chain(std::iter::once(prompt)) {
        let upper = seg_end.saturating_sub(MIN_BRANCH_GAIN);
        let Some(mut point) = seg_start.checked_add(stride) else {
            break;
        };
        let mut last = seg_start;
        while point <= upper {
            if point >= MIN_PREFIX_HIT
                && point >= last.saturating_add(MIN_BRANCH_GAIN)
                && path.exact_boundary(point)
                && !holds(point)
            {
                branches.insert(point);
                last = point;
            }
            let Some(next) = point.checked_add(stride) else {
                break;
            };
            point = next;
        }
        seg_start = seg_end;
    }
}

/// Break-even token thresholds for prefix cache hits and branch checkpoints,
/// derived from measured restore/branch overhead and prefill throughput
/// (`ceil(overhead_s * prefill_tokens_per_s)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixThresholds {
    pub min_prefix_hit: usize,
    pub min_branch_gain: usize,
}

impl PrefixThresholds {
    pub const fn default_unmeasured() -> Self {
        Self {
            min_prefix_hit: MIN_PREFIX_HIT,
            min_branch_gain: MIN_BRANCH_GAIN,
        }
    }

    /// Compute exact break-even thresholds from measured checkpoint/restore
    /// overhead seconds and prefill rate (tokens/s).
    pub fn from_measured(
        restore_overhead_s: f64,
        branch_overhead_s: f64,
        prefill_tokens_per_s: f64,
    ) -> Self {
        let to_tokens = |overhead_s: f64, fallback: usize| -> usize {
            if overhead_s.is_finite()
                && prefill_tokens_per_s.is_finite()
                && overhead_s > 0.0
                && prefill_tokens_per_s > 0.0
            {
                (overhead_s * prefill_tokens_per_s).ceil().max(1.0) as usize
            } else {
                fallback
            }
        };
        let min_prefix_hit = to_tokens(restore_overhead_s, MIN_PREFIX_HIT);
        let min_branch_gain = to_tokens(branch_overhead_s, MIN_BRANCH_GAIN).max(min_prefix_hit);
        Self {
            min_prefix_hit,
            min_branch_gain,
        }
    }
}

impl Default for PrefixThresholds {
    fn default() -> Self {
        Self::default_unmeasured()
    }
}

#[cfg(test)]
mod m10_threshold_tests {
    use super::*;

    #[test]
    fn prefix_thresholds_derive_exact_breakeven_from_prefill_rate() {
        // 2 ms restore, 5 ms branch overhead at 10,000 tok/s -> 20 and 50 tokens.
        let fast = PrefixThresholds::from_measured(0.002, 0.005, 10_000.0);
        assert_eq!(fast.min_prefix_hit, 20);
        assert_eq!(fast.min_branch_gain, 50);
        // Slow GPU (500 tok/s) -> 1 and 3 tokens.
        let slow = PrefixThresholds::from_measured(0.002, 0.005, 500.0);
        assert_eq!(slow.min_prefix_hit, 1);
        assert_eq!(slow.min_branch_gain, 3);
    }
}

/// Whether a request takes part in the prefix cache (`cache_prompt`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrefixRetention {
    /// The request neither resumes from nor contributes to the cache.
    Transient,
    /// The request resumes from the cache and contributes its caching
    /// points. `cache_points` are prompt positions, each an exact boundary
    /// below the prompt's end, where the host expects later requests to
    /// diverge (the boundary opening the last message): the request
    /// retains a state at each one, so a later request diverging there
    /// resumes from it instead of recomputing the shared prefix.
    /// `user_branch`, when set, marks the opening boundary of the latest
    /// user turn so multi-step tool loops keep that pre-loop fallback
    /// checkpoint spared within the conversation checkpoint budget.
    /// `partition`, when set, confines the request's sharing to requests of
    /// the same partition: it resumes from, waits on, and plans branch points
    /// with no other. Unpartitioned requests share with each other alone.
    Retain {
        cache_points: Vec<usize>,
        #[serde(default)]
        user_branch: Option<usize>,
        #[serde(default)]
        partition: Option<String>,
    },
}

/// Capability of a retained execution state to fork at or before its endpoint.
pub trait PrefixState {
    /// Deepest row `<= bound` at which this state can be forked.
    /// Endpoint matches (`bound >= endpoint`) return `Some(endpoint)`.
    /// Interior forks (`bound < endpoint`) return `Some(pos)` only when the
    /// underlying state supports zero-copy interior truncation at `pos`, or
    /// `None` when the state is endpoint-only (e.g. recurrent/hybrid models
    /// or drafter-coupled states).
    fn forkable_at(&self, bound: usize) -> Option<usize>;
}

impl PrefixState for magnitude_executor::ResumeState {
    fn forkable_at(&self, bound: usize) -> Option<usize> {
        magnitude_executor::ResumeState::forkable_at(self, bound)
    }
}

impl<T: PrefixState> PrefixState for std::rc::Rc<T> {
    fn forkable_at(&self, bound: usize) -> Option<usize> {
        (**self).forkable_at(bound)
    }
}

impl PrefixState for magnitude_state::MeshCheckpoint {
    fn forkable_at(&self, bound: usize) -> Option<usize> {
        let end = self.position();
        if bound >= end {
            return Some(end);
        }
        if bound == 0 {
            return None;
        }
        self.can_fork_interior_at(bound).then_some(bound)
    }
}

/// The most entries the cache holds, and the state the memory plan charges
/// its workload (one conversation at the fit depth with the checkpoints it
/// retains): entries beyond the latest conversation's
/// [`CONVERSATION_CHECKPOINTS`](magnitude_executor::CONVERSATION_CHECKPOINTS)
/// are held only while the state every holder
/// occupies stays within it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixCacheCapacity {
    pub max_entries: usize,
    pub workload_state_bytes: u64,
}

impl PrefixCacheCapacity {
    pub const fn disabled() -> Self {
        Self {
            max_entries: 0,
            workload_state_bytes: 0,
        }
    }

    pub fn from_resource_plan(plan: &ResourcePlan) -> Self {
        let capacity = plan.capacity();
        Self {
            max_entries: capacity.retention_entries,
            workload_state_bytes: capacity.workload_state_bytes,
        }
    }
}

/// The exact numerical prefix identity of a retained state: its tokens,
/// 3-axis rotary coordinates, and every positioned conditioning span before
/// the entry's boundary, within the partition that retained it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixKey {
    partition: Option<Arc<str>>,
    tokens: Vec<TokenId>,
    coordinates: Vec<[i32; 3]>,
    conditioning: Vec<InputSpan>,
}

impl PrefixKey {
    pub fn position(&self) -> usize {
        self.tokens.len()
    }

    /// Whether `self` is an exact numerical prefix of `longer`.
    fn is_prefix_of(&self, longer: &Self) -> bool {
        #[cfg(test)]
        PREFIX_KEY_COMPARISONS.with(|c| c.set(c.get() + 1));
        let position = self.tokens.len();
        self.partition == longer.partition
            && longer.tokens.starts_with(&self.tokens)
            && longer.coordinates.starts_with(&self.coordinates)
            && longer
                .conditioning
                .iter()
                .take_while(|span| span.start < position)
                .eq(self.conditioning.iter())
    }
}

/// A request's input path: its prompt, then its accepted output, with the
/// numerical rotary coordinates and positioned media conditioning spans owned
/// by its prepared input, the method it generates under, and the partition it
/// shares prefixes within. Derived from the generation that owns them, never
/// stored.
#[derive(Clone, Copy)]
pub struct PrefixPath<'a> {
    partition: Option<&'a Arc<str>>,
    prompt: &'a [TokenId],
    generated: &'a [TokenId],
    layout: &'a InputLayout,
    coordinates: &'a PromptCoordinates,
    method: MethodChoice,
}

impl<'a> PrefixPath<'a> {
    pub fn new(
        partition: Option<&'a Arc<str>>,
        prompt: &'a [TokenId],
        generated: &'a [TokenId],
        layout: &'a InputLayout,
        coordinates: &'a PromptCoordinates,
        method: MethodChoice,
    ) -> Self {
        Self {
            partition,
            prompt,
            generated,
            layout,
            coordinates,
            method,
        }
    }

    pub fn of(generation: &'a Generation) -> Self {
        Self::new(
            generation.prefix_partition(),
            generation.prompt(),
            generation.generated(),
            generation.layout(),
            generation.coordinates(),
            generation.method_choice(),
        )
    }

    pub fn len(&self) -> usize {
        self.prompt.len() + self.generated.len()
    }

    pub fn method(&self) -> MethodChoice {
        self.method
    }

    fn tokens(&self) -> impl Iterator<Item = &'a TokenId> {
        self.prompt.iter().chain(self.generated)
    }

    fn coordinates(&self) -> impl Iterator<Item = [i32; 3]> + 'a {
        let len = self.len();
        let coords = self.coordinates;
        (0..len).map(move |index| {
            coords
                .coordinate_at(index)
                .expect("generation path position lies within logical coordinate range")
        })
    }

    /// Whether `position` is a legal resume point: at most the path length
    /// and not inside an indivisible media span.
    pub fn exact_boundary(&self, position: usize) -> bool {
        position <= self.len() && self.layout.boundary(position)
    }

    /// The positioned conditioning spans before an exact boundary.
    fn conditioning_at(&self, position: usize) -> impl Iterator<Item = &'a InputSpan> {
        self.layout
            .spans()
            .iter()
            .take_while(move |span| span.start < position)
    }

    /// Snapshot the exact numerical prefix identity ending at `position`.
    fn key(&self, position: usize) -> PrefixKey {
        PrefixKey {
            partition: self.partition.cloned(),
            tokens: self.tokens().take(position).copied().collect(),
            coordinates: self.coordinates().take(position).collect(),
            conditioning: self.conditioning_at(position).cloned().collect(),
        }
    }

    /// The deepest exact boundary of this path up to which a retained prefix
    /// key (its tokens, rotary coordinates, and positioned conditioning spans)
    /// is the exact same numerical input, or zero in another partition.
    pub fn shared_boundary(&self, key: &PrefixKey) -> usize {
        self.shared(
            key.partition.as_ref(),
            key.tokens.iter(),
            key.coordinates.iter().copied(),
            &key.conditioning,
            |position| {
                !key.conditioning.iter().any(|span| {
                    span.boundaries == magnitude_family_contracts::BoundaryRule::Indivisible
                        && span.start < position
                        && position < span.end
                })
            },
        )
    }

    /// [`Self::shared_boundary`] with a live request's prompt, the part of
    /// its path it can cache at a branch point.
    pub fn shared_with_prompt_of(&self, live: PrefixPath) -> usize {
        self.shared(
            live.partition,
            live.prompt.iter(),
            live.coordinates.coordinates().iter().copied(),
            live.layout.spans(),
            |position| live.layout.boundary(position),
        )
    }

    fn shared<'b>(
        &self,
        other_partition: Option<&Arc<str>>,
        tokens: impl Iterator<Item = &'b TokenId>,
        coordinates: impl Iterator<Item = [i32; 3]>,
        other_spans: &[InputSpan],
        other_boundary: impl Fn(usize) -> bool,
    ) -> usize {
        #[cfg(test)]
        PREFIX_SHARED_CALLS.with(|c| c.set(c.get() + 1));
        // Lookup, branch planning and a live peer's in-flight prefill read the
        // shared prefix from here; retention's deduplication (key equality)
        // and valuation (`PrefixKey::is_prefix_of`) compare the partition
        // themselves.
        if self.partition != other_partition {
            return 0;
        }
        // Conditioning spans are ordered by `start`, so `conditioning_at(p) ==
        // other_conditioning(p)` holds iff `p <= cond_limit`, where `cond_limit`
        // is the start of the first diverging span (or unbounded when identical).
        let mut cond_limit = usize::MAX;
        let mut left_spans = self.layout.spans().iter();
        let mut right_spans = other_spans.iter();
        loop {
            match (left_spans.next(), right_spans.next()) {
                (Some(left), Some(right)) if left == right => {}
                (Some(left), Some(right)) => {
                    cond_limit = left.start.min(right.start);
                    break;
                }
                (Some(left), None) => {
                    cond_limit = left.start;
                    break;
                }
                (None, Some(right)) => {
                    cond_limit = right.start;
                    break;
                }
                (None, None) => break,
            }
        }
        let common = self
            .tokens()
            .zip(self.coordinates())
            .zip(tokens.zip(coordinates))
            .take(cond_limit)
            .take_while(|((left_tok, left_coord), (right_tok, right_coord))| {
                left_tok == right_tok && left_coord == right_coord
            })
            .count();
        (0..=common)
            .rev()
            .find(|&position| self.exact_boundary(position) && other_boundary(position))
            .unwrap_or(0)
    }
}

/// Which caching point an entry was retained at (scheduler policy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CachePoint {
    /// A planned branch point or declared cache point inside the prompt.
    Branch,
    /// The opening boundary of the latest user turn, spared across
    /// multi-step tool loops within the conversation checkpoint budget.
    UserBranch,
    /// The prompt one row before its end.
    PromptBoundary,
    /// A finished request's whole path, or a cancelled one's as far as its
    /// state was computed: the conversation's latest state.
    Terminal,
}

/// A match produced by [`PrefixCache::lookup`]: the entry's path is a prefix
/// A matched cached prefix entry and the position on the queried path at which
/// the caller resumes. Borrows the entry directly from [`PrefixCache`], making
/// it impossible to hold a hit across a cache mutation or eviction.
pub struct PrefixHit<'a, S> {
    entry: &'a CachedPrefix<S>,
    position: usize,
}

impl<'a, S> PrefixHit<'a, S> {
    pub const fn id(&self) -> u64 {
        self.entry.id
    }

    pub const fn position(&self) -> usize {
        self.position
    }

    pub const fn state(&self) -> &'a S {
        &self.entry.state
    }

    pub const fn method(&self) -> &'a MethodCheckpoint {
        &self.entry.method
    }
}

/// Result of [`PrefixCache::retain`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetainOutcome {
    /// The cache is disabled or full of submitted entries; nothing was cached.
    Skipped,
    /// An identical subsuming entry was already cached and its recency was refreshed.
    Refreshed(u64),
    /// A new entry was inserted with this identity.
    Inserted(u64),
}

impl RetainOutcome {
    pub const fn inserted(self) -> bool {
        matches!(self, Self::Inserted(_))
    }

    pub const fn id(self) -> Option<u64> {
        match self {
            Self::Skipped => None,
            Self::Refreshed(id) | Self::Inserted(id) => Some(id),
        }
    }
}

pub struct CachedPrefix<S> {
    id: u64,
    point: CachePoint,
    state: S,
    method: MethodCheckpoint,
    key: PrefixKey,
    /// Entry ID of the deepest shorter prefix entry under the same method at
    /// depth >= [`MIN_PREFIX_HIT`] that a hit on this path would fall back to.
    fallback_id: Option<u64>,
    /// Cached tokens this entry saves beyond its fallback entry. Maintained on
    /// every insertion and removal in [`PrefixCache::entries`].
    saved_tokens: usize,
    last_use: u64,
    submitted: usize,
    /// The cache's lookups when the entry was retained, and the lookups
    /// since that hit it: what its hit chance is estimated from.
    lookups_at_retain: u64,
    hits: u64,
    /// Set when a failed request invalidated this entry while another flight
    /// still held a submitted reference (`submitted > 0`). Tainted entries are
    /// invisible to lookups/checkpoints and removed as soon as `submitted`
    /// reaches zero.
    tainted: bool,
}

impl<S> CachedPrefix<S> {
    pub const fn id(&self) -> u64 {
        self.id
    }

    pub const fn state(&self) -> &S {
        &self.state
    }

    pub const fn method(&self) -> &MethodCheckpoint {
        &self.method
    }

    pub fn position(&self) -> usize {
        self.key.position()
    }
}

/// Thread-confined prefix cache. States are owned by the cache; a hit only
/// borrows the entry while the executor forks its numerical state and the
/// generation restores the owned method checkpoint.
pub struct PrefixCache<S> {
    capacity: PrefixCacheCapacity,
    thresholds: PrefixThresholds,
    clock: u64,
    next_id: u64,
    /// Every lookup the cache answered, hit or miss.
    lookups: u64,
    entries: Vec<CachedPrefix<S>>,
    /// Cached IDs of [`Self::conversation_checkpoints`] (at most 3),
    /// recomputed only on `push_entry`, `remove_entry`, and `evict_all`.
    checkpoints: [u64; 3],
    checkpoints_len: usize,
}

impl<S> PrefixCache<S> {
    pub const fn new(capacity: PrefixCacheCapacity) -> Self {
        Self::with_thresholds(capacity, PrefixThresholds::default_unmeasured())
    }

    pub const fn with_thresholds(capacity: PrefixCacheCapacity, thresholds: PrefixThresholds) -> Self {
        Self {
            capacity,
            thresholds,
            clock: 0,
            next_id: 1,
            lookups: 0,
            entries: Vec::new(),
            checkpoints: [0; 3],
            checkpoints_len: 0,
        }
    }

    pub const fn thresholds(&self) -> PrefixThresholds {
        self.thresholds
    }

    pub fn set_thresholds(&mut self, thresholds: PrefixThresholds) {
        self.thresholds = thresholds;
    }

    pub const fn max_entries(&self) -> usize {
        self.capacity.max_entries
    }

    pub const fn workload_state_bytes(&self) -> u64 {
        self.capacity.workload_state_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

impl<S: PrefixState> PrefixCache<S> {
    /// The deepest entry whose path shares a forkable prefix with `path`,
    /// retained under the method `path` generates under (a request drafting
    /// without media and one generating plainly beside it never share a
    /// drafter history), whose drafter entered no successor of its rows but
    /// `path`'s own (`MethodCheckpoint::resumes`). For pure causal KV models
    /// running `Plain`, an entry deeper than the LCP may also be forked at
    /// the deepest interior boundary `<= LCP` its state supports
    /// (`PrefixState::forkable_at`). Entries in submitted use are hits too:
    /// every hit forks shared claims. Only positions below `bound` qualify:
    /// a resumed request must still compute the row it samples from.
    pub fn lookup(&mut self, path: PrefixPath, bound: usize) -> Result<Option<PrefixHit<'_, S>>, String> {
        self.lookups = self
            .lookups
            .checked_add(1)
            .ok_or("prefix cache lookup count exhausted")?;
        let Some((index, position)) = self.best(path, bound) else {
            return Ok(None);
        };
        let last_use = self.tick()?;
        let entry = &mut self.entries[index];
        entry.last_use = last_use;
        entry.hits += 1;
        Ok(Some(PrefixHit {
            entry: &self.entries[index],
            position,
        }))
    }

    /// Non-mutating lookup returning the best cached entry and resume position
    /// that [`Self::lookup`] would choose, without incrementing `lookups`/`hits`
    /// or refreshing LRU `last_use`.
    pub fn peek(&self, path: PrefixPath, bound: usize) -> Option<(&CachedPrefix<S>, usize)> {
        let (index, position) = self.best(path, bound)?;
        Some((&self.entries[index], position))
    }

    /// The position [`Self::lookup`] would resume `path` at, or zero,
    /// without counting as a use.
    pub fn deepest(&self, path: PrefixPath, bound: usize) -> usize {
        self.best(path, bound).map_or(0, |(_, position)| position)
    }

    /// The entries a live request holds the rows of: the one it resumed
    /// from (`source`) and the deepest one within the `resident` rows of
    /// `path` it holds, which is the entry it retained last once its prefill
    /// passes one. Each costs the cache only a bank while the request lives.
    /// The resumed entry is the prefix the next request sharing it resumes
    /// from, and the deepest is where the request's own continuation (a
    /// conversation's next turn) resumes.
    pub fn held(&self, source: Option<u64>, path: PrefixPath, resident: usize) -> impl Iterator<Item = u64> {
        let deepest = self.best(path, resident + 1).map(|(index, _)| self.entries[index].id);
        source.into_iter().chain(deepest)
    }

    fn best(&self, path: PrefixPath, bound: usize) -> Option<(usize, usize)> {
        let Some(limit) = bound.checked_sub(1) else {
            return None;
        };
        let min_hit = self.thresholds.min_prefix_hit;
        let mut best: Option<(usize, usize, u64)> = None;
        for (index, entry) in self.entries.iter().enumerate() {
            if entry.tainted {
                continue;
            }
            let entry_pos = entry.position();
            if entry_pos < min_hit {
                continue;
            }
            if let Some((_, best_position, best_last_use)) = best {
                if entry_pos < best_position
                    || (entry_pos == best_position && entry.last_use <= best_last_use)
                {
                    continue;
                }
            }
            let lcp = path.shared_boundary(&entry.key);
            let max_pos = lcp.min(limit);
            if max_pos < min_hit {
                continue;
            }
            let position = if entry_pos <= max_pos {
                if !entry
                    .method
                    .resumes(path.method, entry_pos, path.tokens().nth(entry_pos).copied())
                {
                    continue;
                }
                entry_pos
            } else {
                // Interior LCP fork: strictly Plain target-only states whose
                // retained KV/window history supports truncation to `max_pos`.
                // Never clone/relabel a deeper MTP/DFlash checkpoint as Plain.
                if path.method != MethodChoice::Plain || entry.method != MethodCheckpoint::Plain {
                    continue;
                }
                let Some(fork_pos) = entry.state.forkable_at(max_pos) else {
                    continue;
                };
                if fork_pos < min_hit || fork_pos > max_pos || !path.exact_boundary(fork_pos)
                {
                    continue;
                }
                fork_pos
            };
            if best.is_none_or(|(_, best_position, last_use)| {
                position > best_position || (position == best_position && entry.last_use > last_use)
            }) {
                best = Some((index, position, entry.last_use));
            }
        }
        best.map(|(index, position, _)| (index, position))
    }

    /// Whether an entry ends exactly at `position` on `path`, without
    /// counting as a use.
    pub fn holds(&self, path: PrefixPath, position: usize) -> bool {
        self.entries.iter().any(|entry| {
            !entry.tainted
                && entry.position() == position
                && entry.key.partition.as_ref() == path.partition
                && entry
                    .method
                    .resumes(path.method, position, path.tokens().nth(position).copied())
                && path.shared_boundary(&entry.key) == position
        })
    }
}

impl<S> PrefixCache<S> {

    /// The deepest boundary to which `path` shares any cached path, whether
    /// or not an entry ends there.
    pub fn shared_boundary(&self, path: PrefixPath) -> usize {
        self.entries
            .iter()
            .filter(|entry| !entry.tainted)
            .map(|entry| path.shared_boundary(&entry.key))
            .max()
            .unwrap_or(0)
    }

    /// Cache `state` as the prefix of `path` ending at `position`, an exact
    /// boundary. An identical path already cached with a subsuming method
    /// compatibility key is refreshed instead.
    /// Least-recently-used entries without submitted uses are evicted until
    /// the entry count fits its bound; returns whether the state was cached.
    pub fn retain(
        &mut self,
        path: PrefixPath,
        position: usize,
        point: CachePoint,
        state: S,
        method: MethodCheckpoint,
    ) -> Result<RetainOutcome, String> {
        if position == 0 || !path.exact_boundary(position) {
            return Err("a cached prefix must end at an exact boundary of its path".into());
        }
        if self.capacity.max_entries == 0 {
            return Ok(RetainOutcome::Skipped);
        }
        let key = path.key(position);
        let compatibility = method.compatibility();
        if let Some(existing) = self
            .entries
            .iter()
            .position(|entry| {
                !entry.tainted
                    && entry.key == key
                    && entry.method.compatibility().subsumes(compatibility)
            })
        {
            let last_use = self.tick()?;
            let existing_id = self.entries[existing].id;
            self.entries[existing].last_use = last_use;
            if point == CachePoint::UserBranch && self.entries[existing].point == CachePoint::Branch {
                self.entries[existing].point = CachePoint::UserBranch;
                self.refresh_checkpoints();
            }
            return Ok(RetainOutcome::Refreshed(existing_id));
        }
        let last_use = self.tick()?;
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or("prefix cache entry identity exhausted")?;
        self.push_entry(CachedPrefix {
            id,
            point,
            state,
            method,
            key,
            fallback_id: None,
            saved_tokens: 0,
            last_use,
            submitted: 0,
            lookups_at_retain: self.lookups,
            hits: 0,
            tainted: false,
        });
        while self.entries.len() > self.capacity.max_entries {
            if !self.evict_one_except(id) {
                if let Some(index) = self.entries.iter().position(|entry| entry.id == id) {
                    self.remove_entry(index);
                }
                return Ok(RetainOutcome::Skipped);
            }
        }
        Ok(RetainOutcome::Inserted(id))
    }

    pub fn begin_submitted(&mut self, id: u64) -> Result<(), String> {
        let entry = self
            .entries
            .iter_mut()
            .find(|entry| entry.id == id)
            .ok_or("prefix cache entry is no longer cached")?;
        entry.submitted = entry
            .submitted
            .checked_add(1)
            .ok_or("prefix cache submitted-use count exhausted")?;
        Ok(())
    }

    pub fn begin_submitted_if_cached(&mut self, id: u64) -> Result<bool, String> {
        if self.entries.iter().all(|entry| entry.id != id) {
            return Ok(false);
        }
        self.begin_submitted(id)?;
        Ok(true)
    }

    pub fn end_submitted(&mut self, id: u64) -> Result<(), String> {
        let index = self
            .entries
            .iter()
            .position(|entry| entry.id == id)
            .ok_or("prefix cache entry is no longer cached")?;
        let entry = &mut self.entries[index];
        entry.submitted = entry
            .submitted
            .checked_sub(1)
            .ok_or("prefix cache entry has no outstanding submitted use")?;
        if entry.submitted == 0 && entry.tainted {
            self.remove_entry(index);
        }
        Ok(())
    }

    /// Invalidate cached entry `id` after a request that produced or resumed
    /// from it failed (for example, non-finite sampling). Unsubmitted entries
    /// are removed immediately; entries with an active flight are marked
    /// tainted so they become invisible immediately and are removed as soon as
    /// `end_submitted` releases the last flight.
    pub fn invalidate(&mut self, id: u64) -> bool {
        let Some(index) = self.entries.iter().position(|entry| entry.id == id) else {
            return false;
        };
        if self.entries[index].submitted == 0 {
            self.remove_entry(index);
        } else if !self.entries[index].tainted {
            self.entries[index].tainted = true;
            self.refresh_checkpoints();
        }
        true
    }

    /// The entry worth least without submitted uses ([`Self::worth`]): the
    /// prefill tokens a hit on it saves and its hits since it was retained,
    /// what the ledger values the prefixes' cache by, since it is the entry
    /// their holder evicts first ([`Self::evict_one`]). None with no such
    /// entry.
    pub fn least_value(&self) -> Option<(u64, u64)> {
        self.victim(|_| true)
            .map(|index| (self.entries[index].saved_tokens as u64, self.entries[index].hits))
    }

    /// Expected prefill tokens saved on the next lookup by the least-valuable
    /// retained entry ([`Self::worth`]): decays unhit entries as subsequent
    /// lookups miss them so stale prefixes yield to `CacheKind::Bank`.
    pub fn least_expected_tokens(&self) -> Option<f64> {
        self.victim(|_| true).map(|index| self.worth(index))
    }

    /// Live per-pool valuation summary of all unsubmitted retained entries:
    /// - `entry_expected_tokens`: minimum marginal expected worth
    ///   `saved_tokens * chance` across unsubmitted entries (prices one
    ///   `RecurrentState` bank).
    /// - `min_history_chance`: minimum subtree-propagated hit probability
    ///   `max_{d in subtree(e)} chance(d)` across unsubmitted entries (prices
    ///   shared `HistoryState` KV rows without diluting them behind short leaf
    ///   checkpoints or stale ancestor checkpoints on an active conversation).
    /// - `total_history_tokens`: sum of `saved_tokens` across unsubmitted entries.
    /// - `min_history_path_tokens`: smallest total `saved_tokens` across
    ///   disjoint unsubmitted root paths (used as the minimum `HistoryState`
    ///   release unit in marginal bank counterfactuals).
    pub fn valuation(&self) -> Option<magnitude_executor::PrefixValuation> {
        let mut nodes: Vec<(u64, usize, Option<u64>, u64, f64)> = self
            .entries
            .iter()
            .filter(|entry| entry.submitted == 0)
            .map(|entry| {
                let lookups = self.lookups - entry.lookups_at_retain;
                let chance = (entry.hits + 1) as f64 / (lookups + 2) as f64;
                (entry.id, entry.position(), entry.fallback_id, entry.saved_tokens as u64, chance)
            })
            .collect();
        if nodes.is_empty() {
            return None;
        }
        // `fallback_id` strictly decreases `position()`, so descending position
        // is a topological order for propagating subtree hit probability upward.
        nodes.sort_by(|a, b| b.1.cmp(&a.1));
        let mut eff_chance: Vec<f64> = nodes.iter().map(|n| n.4).collect();
        let mut entry_expected_tokens = f64::INFINITY;
        let mut total_history_tokens = 0u64;
        for i in 0..nodes.len() {
            let (_, _, fallback_id, saved, chance) = nodes[i];
            entry_expected_tokens = entry_expected_tokens.min(saved as f64 * chance);
            total_history_tokens = total_history_tokens.saturating_add(saved);
            if let Some(fb_id) = fallback_id {
                if let Some(p) = nodes.iter().position(|n| n.0 == fb_id) {
                    if eff_chance[i] > eff_chance[p] {
                        eff_chance[p] = eff_chance[i];
                    }
                }
            }
        }
        let min_history_chance = eff_chance.iter().copied().fold(f64::INFINITY, f64::min);

        let mut root_tokens: Vec<(u64, u64)> = Vec::new();
        for i in 0..nodes.len() {
            let mut cur = i;
            while let Some(fb_id) = nodes[cur].2 {
                if let Some(parent) = nodes.iter().position(|n| n.0 == fb_id) {
                    cur = parent;
                } else {
                    break;
                }
            }
            let root_id = nodes[cur].0;
            let saved = nodes[i].3;
            if let Some((_, sum)) = root_tokens.iter_mut().find(|(id, _)| *id == root_id) {
                *sum = sum.saturating_add(saved);
            } else {
                root_tokens.push((root_id, saved));
            }
        }
        let min_history_path_tokens = root_tokens
            .iter()
            .map(|&(_, sum)| sum)
            .min()
            .unwrap_or(total_history_tokens);

        Some(magnitude_executor::PrefixValuation {
            entry_expected_tokens,
            min_history_chance,
            total_history_tokens,
            min_history_path_tokens,
            entries: nodes.len(),
        })
    }

    /// The ledger took the retained prefixes' cache: drop the entry worth
    /// least without submitted uses, preferring one no live request holds
    /// (`held`, see [`Self::held`]): such an entry's rows are the holders'
    /// own, so dropping it releases only its bank and loses the prefix they
    /// resume from. Returns whether an entry was eligible; the slabs settle
    /// with what the drop released.
    pub fn evict_one(&mut self, held: &BTreeSet<u64>) -> bool {
        self.evict_one_excluding(held, None)
    }

    /// Like [`Self::evict_one`], additionally excluding `protected` from
    /// eviction even as a last-resort fallback. Used while an entry's `Rc`
    /// state is actively pinned on the caller's stack during admission
    /// (`open_state_at`), where removing the entry from the cache cannot
    /// release any physical rows or banks until the caller exits.
    pub fn evict_one_excluding(&mut self, held: &BTreeSet<u64>, protected: Option<u64>) -> bool {
        let eligible = |entry: &CachedPrefix<S>| protected != Some(entry.id);
        let unused = self.victim(|entry| eligible(entry) && !held.contains(&entry.id));
        match unused.or_else(|| self.victim(eligible)) {
            Some(index) => {
                self.remove_entry(index);
                true
            }
            None => false,
        }
    }

    /// Hold cached prefixes within the state the memory plan charges: while
    /// `occupied` (the state every holder occupies, these entries included)
    /// exceeds it, drop the entry worth least without submitted uses,
    /// sparing the
    /// [`CONVERSATION_CHECKPOINTS`](magnitude_executor::CONVERSATION_CHECKPOINTS)
    /// the plan charges the latest
    /// conversation (see [`Self::conversation_checkpoints`]). Returns how
    /// many entries were dropped.
    pub fn release_beyond_workload(&mut self, held: &BTreeSet<u64>, occupied: impl Fn() -> u64) -> usize {
        let mut released = 0;
        while occupied() > self.capacity.workload_state_bytes && self.release_unspared(held) {
            released += 1;
        }
        released
    }

    /// Whether an entry beyond the latest conversation's checkpoints, in no
    /// submitted use and held by no live request, could be released.
    pub fn holds_unspared(&self, held: &BTreeSet<u64>) -> bool {
        self.unspared(held).is_some()
    }

    /// Drop the entry worth least beyond the latest conversation's
    /// checkpoints and in no submitted use: what retained state gives back
    /// before it would make the stores grow past the workload the plan
    /// charges. An entry a live request holds (`held`, see [`Self::held`])
    /// is spared too: its rows are that request's own, so dropping it gives
    /// back only a bank while losing where the request's continuation, or
    /// the next request sharing its prefix, resumes. Returns whether one was
    /// dropped.
    pub fn release_unspared(&mut self, held: &BTreeSet<u64>) -> bool {
        let Some(index) = self.unspared(held) else {
            return false;
        };
        self.remove_entry(index);
        true
    }

    fn unspared(&self, held: &BTreeSet<u64>) -> Option<usize> {
        let spared = self.conversation_checkpoints();
        self.victim(|entry| !spared.contains(&entry.id) && !held.contains(&entry.id))
    }

    /// The entry worth least ([`Self::worth`]) without submitted uses that
    /// `eligible` admits; of equal worth, the least recently used.
    fn victim(&self, eligible: impl Fn(&CachedPrefix<S>) -> bool) -> Option<usize> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.submitted == 0 && eligible(entry))
            .map(|(index, entry)| (index, self.worth(index), entry.last_use))
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.2.cmp(&b.2)))
            .map(|(index, _, _)| index)
    }

    /// The prefill tokens entry `index` saves a request, in expectation:
    /// the tokens it holds beyond the deepest shorter entry on its path that
    /// a hit would fall back to (`entry.saved_tokens`), times its chance of
    /// a hit per lookup. The chance is Laplace's estimate from the lookups
    /// since it was retained, `(hits + 1) / (lookups + 2)`: an entry no
    /// lookup has seen yet is as likely hit as not, and each lookup that
    /// misses it lowers it.
    fn worth(&self, index: usize) -> f64 {
        let entry = &self.entries[index];
        let lookups = self.lookups - entry.lookups_at_retain;
        let chance = (entry.hits + 1) as f64 / (lookups + 2) as f64;
        entry.saved_tokens as f64 * chance
    }

    /// Compute the fallback entry ID and exact tokens `target` holds beyond
    /// the deepest other entry in `entries` a hit on its path would resume
    /// from instead: one retained under the same method, at least
    /// [`MIN_PREFIX_HIT`] deep, whose path is a prefix of its own.
    fn compute_fallback(entries: &[CachedPrefix<S>], target: &CachedPrefix<S>, min_hit: usize) -> (Option<u64>, usize) {
        let target_pos = target.position();
        let target_method = std::mem::discriminant(&target.method);
        let mut best_id = None;
        let mut best_pos = 0usize;
        for other in entries {
            let pos = other.position();
            if other.id == target.id
                || pos < min_hit
                || pos >= target_pos
                || pos <= best_pos
                || std::mem::discriminant(&other.method) != target_method
            {
                continue;
            }
            if other.key.is_prefix_of(&target.key) {
                best_id = Some(other.id);
                best_pos = pos;
            }
        }
        (best_id, target_pos - best_pos)
    }

    /// Push `entry` into `self.entries`, initializing its fallback and
    /// `saved_tokens` and tightening any deeper existing entries it becomes
    /// the new fallback for.
    fn push_entry(&mut self, mut entry: CachedPrefix<S>) {
        let min_hit = self.thresholds.min_prefix_hit;
        let (fallback_id, saved_tokens) = Self::compute_fallback(&self.entries, &entry, min_hit);
        entry.fallback_id = fallback_id;
        entry.saved_tokens = saved_tokens;
        let new_pos = entry.position();
        let new_id = entry.id;
        if new_pos >= min_hit {
            let new_method = std::mem::discriminant(&entry.method);
            for existing in &mut self.entries {
                let candidate = existing.position().saturating_sub(new_pos);
                if existing.position() > new_pos
                    && candidate < existing.saved_tokens
                    && std::mem::discriminant(&existing.method) == new_method
                    && entry.key.is_prefix_of(&existing.key)
                {
                    existing.saved_tokens = candidate;
                    existing.fallback_id = Some(new_id);
                }
            }
        }
        self.entries.push(entry);
        self.refresh_checkpoints();
    }

    /// Remove `self.entries[index]` and re-parent any remaining entry whose
    /// `fallback_id` was the removed entry directly to its equal-key sibling
    /// or its own fallback (zero prefix rescans because prefixes form a tree).
    fn remove_entry(&mut self, index: usize) {
        let min_hit = self.thresholds.min_prefix_hit;
        let removed = self.entries.remove(index);
        // When a deeper checkpoint is evicted, future lookups that would have
        // resumed from it fall back to `removed.fallback_id`: transfer recency
        // so the surviving parent never appears artificially stale (#632).
        if let Some(fb_id) = removed.fallback_id {
            if let Some(fb) = self.entries.iter_mut().find(|entry| entry.id == fb_id) {
                fb.lookups_at_retain = fb.lookups_at_retain.max(removed.lookups_at_retain);
                fb.last_use = fb.last_use.max(removed.last_use);
            }
        }
        let removed_pos = removed.position();
        if removed_pos >= min_hit {
            let removed_method = std::mem::discriminant(&removed.method);
            let removed_fallback_pos = removed_pos - removed.saved_tokens;
            let sibling = self
                .entries
                .iter()
                .find(|other| {
                    other.position() == removed_pos
                        && std::mem::discriminant(&other.method) == removed_method
                        && other.key == removed.key
                })
                .map(|other| other.id);
            for entry in &mut self.entries {
                if entry.fallback_id == Some(removed.id) {
                    if let Some(sibling_id) = sibling {
                        entry.fallback_id = Some(sibling_id);
                    } else {
                        entry.fallback_id = removed.fallback_id;
                        entry.saved_tokens = entry.position() - removed_fallback_pos;
                    }
                }
            }
        }
        self.refresh_checkpoints();
    }

    /// The checkpoints the plan charges the most recently cached
    /// conversation: its latest finished turn, which its next turn extends;
    /// its latest prompt boundary, which a repeat of the prompt resumes from;
    /// and the user-turn branch on the latest entry's path (falling back to
    /// the deepest regular branch when no user-turn branch is marked), so
    /// multi-step tool loops keep their pre-loop fallback checkpoint spared
    /// within the conversation checkpoint budget.
    fn conversation_checkpoints(&self) -> &[u64] {
        &self.checkpoints[..self.checkpoints_len]
    }

    fn refresh_checkpoints(&mut self) {
        let latest = |point: CachePoint| {
            self.entries
                .iter()
                .filter(|entry| !entry.tainted && entry.point == point)
                .max_by_key(|entry| entry.id)
        };
        let terminal = latest(CachePoint::Terminal);
        let boundary = latest(CachePoint::PromptBoundary);
        let path = self.entries.iter().filter(|entry| !entry.tainted).max_by_key(|entry| entry.id);
        let branch = path.and_then(|path| {
            self.entries
                .iter()
                .filter(|entry| {
                    !entry.tainted
                        && entry.point == CachePoint::UserBranch
                        && entry.key.is_prefix_of(&path.key)
                })
                .max_by_key(|entry| (entry.position(), entry.id))
                .or_else(|| {
                    self.entries
                        .iter()
                        .filter(|entry| {
                            !entry.tainted
                                && entry.point == CachePoint::Branch
                                && entry.key.is_prefix_of(&path.key)
                        })
                        .max_by_key(|entry| (entry.position(), entry.id))
                })
        });
        let mut len = 0;
        for entry in [terminal, boundary, branch].into_iter().flatten() {
            self.checkpoints[len] = entry.id;
            len += 1;
        }
        self.checkpoints_len = len;
    }

    /// Drop every entry without submitted uses.
    pub fn evict_all(&mut self) {
        let before = self.entries.len();
        self.entries.retain(|entry| entry.submitted != 0);
        if self.entries.len() != before {
            let min_hit = self.thresholds.min_prefix_hit;
            for i in 0..self.entries.len() {
                let (fallback_id, saved_tokens) =
                    Self::compute_fallback(&self.entries, &self.entries[i], min_hit);
                self.entries[i].fallback_id = fallback_id;
                self.entries[i].saved_tokens = saved_tokens;
            }
            self.refresh_checkpoints();
        }
    }

    fn evict_one_except(&mut self, keep: u64) -> bool {
        let Some(index) = self.victim(|entry| entry.id != keep) else {
            return false;
        };
        self.remove_entry(index);
        true
    }

    fn tick(&mut self) -> Result<u64, String> {
        self.clock = self
            .clock
            .checked_add(1)
            .ok_or("prefix cache LRU clock exhausted")?;
        Ok(self.clock)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_executor::CONVERSATION_CHECKPOINTS;
    use magnitude_family_contracts::{BoundaryRule, InputSpan};
    use std::collections::{BTreeMap, BTreeSet};

    const fn capacity(max_entries: usize) -> PrefixCacheCapacity {
        PrefixCacheCapacity {
            max_entries,
            workload_state_bytes: u64::MAX,
        }
    }

    thread_local! {
        /// References on each abstract row by every live `Rows` value.
        static REFERENCES: std::cell::RefCell<BTreeMap<u32, usize>> =
            const { std::cell::RefCell::new(BTreeMap::new()) };
    }

    /// A test state referencing abstract rows, like a resume state
    /// referencing arena rows. Endpoint-only by default (matching hybrid/SSM
    /// or drafter-coupled states); tests exercising interior LCP fork wrap it
    /// in [`ForkableRows`].
    #[derive(Debug, PartialEq, Eq)]
    struct Rows(BTreeSet<u32>);

    impl PrefixState for Rows {
        fn forkable_at(&self, _bound: usize) -> Option<usize> {
            None
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    struct ForkableRows {
        rows: Rows,
        /// Minimum row required to exist (0 for full causal KV; >0 simulates
        /// a sliding window whose earlier rows were trimmed).
        min_forkable: usize,
    }

    impl PrefixState for ForkableRows {
        fn forkable_at(&self, bound: usize) -> Option<usize> {
            (bound >= self.min_forkable && bound > 0).then_some(bound)
        }
    }

    impl Clone for Rows {
        fn clone(&self) -> Self {
            Rows::new(self.0.clone())
        }
    }

    impl Rows {
        fn new(rows: BTreeSet<u32>) -> Self {
            REFERENCES.with_borrow_mut(|references| {
                for row in &rows {
                    *references.entry(*row).or_default() += 1;
                }
            });
            Self(rows)
        }
    }

    impl Drop for Rows {
        fn drop(&mut self) {
            REFERENCES.with_borrow_mut(|references| {
                for row in &self.0 {
                    *references.get_mut(row).unwrap() -= 1;
                }
            });
        }
    }

    fn rows(range: std::ops::Range<u32>) -> Rows {
        Rows::new(range.collect())
    }

    /// Whether a live state still references `row`: an evicted entry's state
    /// is dropped, which is the release the heap observes.
    fn referenced(row: u32) -> bool {
        REFERENCES.with_borrow(|references| references.get(&row).is_some_and(|count| *count > 0))
    }

    /// An owned request path: prompt, accepted output, layout, and numerical
    /// prompt coordinates.
    struct Owned {
        prompt: Vec<TokenId>,
        generated: Vec<TokenId>,
        layout: InputLayout,
        coordinates: PromptCoordinates,
    }

    impl Owned {
        fn path(&self) -> PrefixPath<'_> {
            self.under(MethodChoice::Plain)
        }

        fn under(&self, method: MethodChoice) -> PrefixPath<'_> {
            PrefixPath::new(
                None,
                &self.prompt,
                &self.generated,
                &self.layout,
                &self.coordinates,
                method,
            )
        }

        /// [`Self::path`] within `partition`.
        fn within<'a>(&'a self, partition: &'a Arc<str>) -> PrefixPath<'a> {
            PrefixPath::new(
                Some(partition),
                &self.prompt,
                &self.generated,
                &self.layout,
                &self.coordinates,
                MethodChoice::Plain,
            )
        }
    }

    fn tokens(tokens: Vec<u32>) -> Owned {
        let count = tokens.len();
        Owned {
            prompt: tokens.into_iter().map(TokenId).collect(),
            generated: Vec::new(),
            layout: InputLayout::new(count, vec![]).unwrap(),
            coordinates: PromptCoordinates::linear(count).unwrap(),
        }
    }

    /// A text prompt of `count` tokens; distinct `name`s are distinct paths.
    fn text(count: usize, name: &str) -> Owned {
        let base = u32::from(name.as_bytes()[0]) * 10_000;
        tokens((base..base + count as u32).collect())
    }

    /// `system` shared tokens, then a question distinguished by `question`.
    fn chat(system: u32, question: u32, length: u32) -> Owned {
        tokens(
            (0..system)
                .chain((system..length).map(|token| token + 1000 * question))
                .collect(),
        )
    }

    fn retain(cache: &mut PrefixCache<Rows>, owned: &Owned, position: usize, state: Rows) -> bool {
        cache
            .retain(owned.path(), position, CachePoint::Branch, state, MethodCheckpoint::Plain)
            .unwrap()
            .inserted()
    }

    fn lookup_any<'a>(cache: &'a mut PrefixCache<Rows>, owned: &Owned) -> Option<PrefixHit<'a, Rows>> {
        cache.lookup(owned.path(), usize::MAX).unwrap()
    }

    /// What state growth releases instead of growing: the oldest
    /// conversations' entries, least recently used first, never the latest
    /// conversation's checkpoints.
    #[test]
    fn growth_releases_older_conversations_before_the_latest_checkpoints() {
        let mut cache = PrefixCache::new(capacity(16));
        let conversation = |cache: &mut PrefixCache<Rows>, name: &str, first: u32| {
            let prompt = text(100, name);
            let mut finished = text(120, name);
            finished.prompt[100..].iter_mut().for_each(|token| token.0 += 500);
            for (owned, position, point, state) in [
                (&prompt, 99, CachePoint::PromptBoundary, rows(first..first + 99)),
                (&finished, 120, CachePoint::Terminal, rows(first..first + 120)),
            ] {
                assert!(cache
                    .retain(owned.path(), position, point, state, MethodCheckpoint::Plain)
                    .unwrap()
                    .inserted());
            }
        };
        conversation(&mut cache, "a", 0);
        assert!(!cache.holds_unspared(&BTreeSet::new()), "the only conversation is the latest");
        conversation(&mut cache, "b", 1000);
        conversation(&mut cache, "c", 2000);
        assert!(cache.holds_unspared(&BTreeSet::new()));
        while cache.release_unspared(&BTreeSet::new()) {}
        assert_eq!(cache.len(), 2);
        assert!(!referenced(0) && !referenced(1000), "the older conversations were released");
        assert!(referenced(2000), "the latest conversation's checkpoints remain");
    }

    /// cc237 round 1: requests resume from the branch at the end of their
    /// shared system prompt, then each retains its own deeper points. The
    /// shared branch is now the least recently used and on no latest
    /// checkpoint, but live requests resumed from it: state growth releases
    /// the deeper points no live request holds instead, and the next request
    /// sharing the system prompt still resumes there.
    #[test]
    fn growth_spares_an_entry_live_requests_resumed_from() {
        let mut cache = PrefixCache::new(capacity(16));
        let first = chat(100, 1, 130);
        assert!(retain(&mut cache, &first, 100, rows(0..100)));
        let shared = lookup_any(&mut cache, &chat(100, 2, 130)).unwrap();
        assert_eq!(shared.position(), 100);
        let shared_id = shared.id();
        for question in 2..6 {
            assert!(retain(&mut cache, &chat(100, question, 130), 120, rows(0..120)));
        }
        let resumed = BTreeSet::from([shared_id]);
        while cache.release_unspared(&resumed) {}
        assert!(cache.holds(chat(100, 9, 130).path(), 100));
        // With no request resuming from it, it is the first released.
        assert!(cache.release_unspared(&BTreeSet::new()));
        assert!(!cache.holds(chat(100, 9, 130).path(), 100));
        // A capacity deficit prefers any other entry, and takes it last.
        let mut cache = PrefixCache::new(capacity(16));
        assert!(retain(&mut cache, &first, 100, rows(0..100)));
        let shared_id = lookup_any(&mut cache, &chat(100, 2, 130)).unwrap().id();
        assert!(retain(&mut cache, &chat(100, 2, 130), 120, rows(0..120)));
        let resumed = BTreeSet::from([shared_id]);
        assert!(cache.evict_one(&resumed));
        assert!(cache.holds(chat(100, 9, 130).path(), 100));
        assert!(cache.evict_one(&resumed));
        assert_eq!(cache.len(), 0);
    }

    /// win-cuda run C: a conversation's live turn resumed from its previous
    /// turn's entry and retained its own deeper one, while another
    /// conversation retained last. Sparing only the entry the turn resumed
    /// from releases the deeper one, so the next turn resumes a turn back
    /// again and recomputes it, turn after turn. The turn holds both: growth
    /// releases the other conversation's older entry, and the next turn
    /// resumes from the deepest.
    #[test]
    fn growth_spares_the_deepest_entry_a_live_turn_holds() {
        let build = || {
            let mut cache = PrefixCache::new(capacity(16));
            assert!(retain(&mut cache, &text(100, "x"), 99, rows(0..99)));
            let turn = text(130, "x");
            let resumed_id = {
                let resumed = lookup_any(&mut cache, &turn).unwrap();
                assert_eq!(resumed.position(), 99);
                resumed.id()
            };
            assert!(retain(&mut cache, &turn, 129, rows(0..129)));
            assert!(retain(&mut cache, &text(100, "y"), 99, rows(500..599)));
            assert!(retain(&mut cache, &text(120, "y"), 119, rows(600..719)));
            (cache, turn, resumed_id)
        };
        let next_turn = text(160, "x");
        let (mut cache, turn, source) = build();
        let held = cache.held(Some(source), turn.path(), 129).collect::<BTreeSet<_>>();
        assert_eq!(held.len(), 2);
        while cache.release_unspared(&held) {}
        assert_eq!(cache.deepest(next_turn.path(), usize::MAX), 129);
        assert!(!referenced(598) && referenced(700), "the other conversation's older entry went");
        // Before the turn retains its own entry, it holds only its source.
        let (cache, turn, source) = build();
        assert_eq!(cache.held(Some(source), turn.path(), 120).collect::<BTreeSet<_>>(), BTreeSet::from([source]));
        // Sparing only the source drops the turn's own entry.
        let (mut cache, ..) = build();
        while cache.release_unspared(&BTreeSet::from([source])) {}
        assert_eq!(cache.deepest(next_turn.path(), usize::MAX), 99);
    }

    #[test]
    fn path_conditioning_follows_exact_boundaries() {
        let owned = Owned {
            prompt: (0..10).map(TokenId).collect(),
            generated: vec![TokenId(99)],
            layout: InputLayout::new(
                10,
                vec![
                    InputSpan {
                        start: 2,
                        end: 5,
                        identity: "first".into(),
                        boundaries: BoundaryRule::Causal,
                        language_history: false,
                    },
                    InputSpan {
                        start: 7,
                        end: 9,
                        identity: "second".into(),
                        boundaries: BoundaryRule::Indivisible,
                        language_history: false,
                    },
                ],
            )
            .unwrap(),
            coordinates: PromptCoordinates::linear(10).unwrap(),
        };
        let path = owned.path();
        assert_eq!(path.len(), 11);
        assert_eq!(path.conditioning_at(2).count(), 0);
        assert_eq!(
            path.conditioning_at(3)
                .map(|span| span.identity.as_str())
                .collect::<Vec<_>>(),
            ["first"]
        );
        assert_eq!(
            path.conditioning_at(11)
                .map(|span| span.identity.as_str())
                .collect::<Vec<_>>(),
            ["first", "second"]
        );
        assert!(!path.exact_boundary(8));
        assert!(path.exact_boundary(11));
        assert!(!path.exact_boundary(12));
    }

    /// A request generating plainly beside a drafting load (one with media
    /// its drafter cannot enter) retains a state without drafter history; a
    /// drafting request never resumes it, nor refreshes it away.
    #[test]
    fn hits_follow_the_method_the_entry_was_retained_under() {
        let mut cache = PrefixCache::new(capacity(8));
        let target = text(96, "artifact");
        assert!(retain(&mut cache, &target, 80, rows(0..80)));
        let drafting = MethodChoice::Mtp { proposals: 2 };
        assert!(cache.lookup(target.under(drafting), usize::MAX).unwrap().is_none());
        assert_eq!(cache.deepest(target.under(drafting), usize::MAX), 0);
        assert!(!cache.holds(target.under(drafting), 80));
        assert_eq!(lookup_any(&mut cache, &target).unwrap().position(), 80);
        assert!(cache
            .lookup(target.under(MethodChoice::DFlash { proposals: 2 }), usize::MAX)
            .unwrap()
            .is_none());
    }

    #[test]
    fn index_selects_the_deepest_prefix_entry_and_enforces_minimum_hit() {
        let mut cache = PrefixCache::new(capacity(8));
        let target = text(96, "artifact");
        assert!(retain(&mut cache, &target, 63, rows(0..63)));
        assert!(retain(&mut cache, &target, 64, rows(0..64)));
        assert!(retain(&mut cache, &target, 80, rows(0..80)));

        let hit = lookup_any(&mut cache, &target).unwrap();
        assert_eq!(hit.position(), 80);
        assert_eq!(hit.state(), &rows(0..80));
        assert!(lookup_any(&mut cache, &text(63, "artifact")).is_none());
        assert!(lookup_any(&mut cache, &text(96, "other")).is_none());
        // A resumed request must compute the row it samples from: only
        // entries below the bound are hits.
        let below = |cache: &mut PrefixCache<_>, bound| {
            cache
                .lookup(target.path(), bound)
                .unwrap()
                .map(|hit| hit.position())
        };
        assert_eq!(below(&mut cache, 81), Some(80));
        assert_eq!(below(&mut cache, 80), Some(64));
        assert_eq!(below(&mut cache, 64), None);
    }

    /// A finished turn's prefix covers its prompt and its reply; the next
    /// turn's prompt extends that path and resumes at its end.
    #[test]
    fn a_terminal_prefix_seeds_the_next_turn() {
        let mut turn = text(64, "artifact");
        turn.generated = (100_000..100_008).map(TokenId).collect();
        let mut cache = PrefixCache::new(capacity(8));
        assert!(retain(&mut cache, &turn, 72, rows(0..72)));

        let mut next = turn.prompt.clone();
        next.extend(&turn.generated);
        next.extend((200_000..200_010).map(TokenId));
        let next = tokens(next.into_iter().map(|token| token.0).collect());
        let hit = lookup_any(&mut cache, &next).unwrap();
        assert_eq!(hit.position(), 72);
        assert_eq!(hit.state(), &rows(0..72));
    }

    /// Shared system prompt, divergent questions: a state at the end of the
    /// system prompt serves every question, and the cache reports how far a
    /// path shares a cached path that has no entry at the divergence.
    #[test]
    fn divergent_requests_share_the_deepest_common_prefix() {
        let mut cache = PrefixCache::new(capacity(8));
        let first = chat(200, 1, 260);
        assert!(retain(&mut cache, &first, 260, rows(0..260)));
        let second = chat(200, 2, 250);
        assert!(lookup_any(&mut cache, &second).is_none());
        assert_eq!(cache.shared_boundary(second.path()), 200);
        // A branch state at the divergence serves the next question.
        assert!(retain(&mut cache, &second, 200, rows(0..200)));
        let third = chat(200, 3, 300);
        let hit = lookup_any(&mut cache, &third).unwrap();
        assert_eq!(hit.position(), 200);
        assert_eq!(cache.len(), 2);
    }

    /// A state retained where the last message begins (a declared cache
    /// point) serves every later question, whatever it shares with earlier
    /// ones beyond that point; `holds` reports it without counting a use.
    #[test]
    fn a_state_at_the_last_message_serves_every_changed_message() {
        let mut cache = PrefixCache::new(capacity(8));
        let first = chat(200, 1, 260);
        assert!(!cache.holds(first.path(), 200));
        assert!(retain(&mut cache, &first, 200, rows(0..200)));
        assert!(retain(&mut cache, &first, 260, rows(0..260)));
        assert!(cache.holds(first.path(), 200));
        assert!(cache.holds(first.path(), 260));
        assert!(!cache.holds(first.path(), 230));
        for question in 2..5 {
            let next = chat(200, question, 240 + question);
            assert!(cache.holds(next.path(), 200));
            assert!(!cache.holds(next.path(), 260));
            assert_eq!(lookup_any(&mut cache, &next).unwrap().position(), 200);
        }
        assert!(!cache.holds(text(260, "other").path(), 200));
    }

    /// Two callers sending the same prompt under different partitions share
    /// nothing: neither resumes from, holds, branches against, or values its
    /// entries by the other's, and an identical path is cached once per
    /// partition. Within a partition, and among unpartitioned requests,
    /// sharing is unchanged.
    #[test]
    fn partitions_share_no_prefix_state() {
        let mut cache = PrefixCache::new(capacity(8));
        let (a, b): (Arc<str>, Arc<str>) = ("salt-a".into(), "salt-b".into());
        let first = chat(200, 1, 260);
        let point = CachePoint::Branch;
        let plain = || MethodCheckpoint::Plain;
        assert!(
            cache
                .retain(first.within(&a), 200, point, rows(0..200), plain())
                .unwrap()
                .inserted()
        );
        assert!(
            cache
                .retain(first.within(&a), 260, point, rows(0..260), plain())
                .unwrap()
                .inserted()
        );

        // The same prompt in another partition, and unpartitioned.
        for path in [first.within(&b), first.path()] {
            assert!(cache.lookup(path, usize::MAX).unwrap().is_none());
            assert_eq!(cache.deepest(path, usize::MAX), 0);
            assert!(!cache.holds(path, 200) && !cache.holds(path, 260));
            assert_eq!(cache.shared_boundary(path), 0);
            assert_eq!(path.shared_with_prompt_of(first.within(&a)), 0);
            assert_eq!(first.within(&a).shared_with_prompt_of(path), 0);
        }
        // Its own partition resumes as before, and branches with a live peer.
        let second = chat(200, 2, 250);
        let hit = cache.lookup(second.within(&a), usize::MAX).unwrap();
        assert_eq!(hit.map(|h| h.position()), Some(200));
        assert_eq!(
            second.within(&a).shared_with_prompt_of(first.within(&a)),
            200
        );
        // An equal salt held in another allocation is the same partition.
        let again: Arc<str> = "salt-a".into();
        assert_eq!(cache.deepest(first.within(&again), usize::MAX), 260);

        // The identical path retains under `b` rather than refreshing `a`'s,
        // and `a`'s shallower entry is no fallback in `b`'s valuation.
        assert!(
            cache
                .retain(first.within(&b), 260, point, rows(1000..1260), plain())
                .unwrap()
                .inserted()
        );
        assert_eq!(cache.len(), 3);
        let in_b = |entry: &&CachedPrefix<Rows>| entry.key.partition.as_ref() == Some(&b);
        assert_eq!(cache.entries.iter().find(in_b).unwrap().saved_tokens, 260);
        let hit = cache.lookup(first.within(&b), usize::MAX).unwrap();
        assert_eq!(hit.map(|h| h.position()), Some(260));
        assert!(lookup_any(&mut cache, &first).is_none());

        // Unpartitioned requests share with each other alone.
        assert!(retain(&mut cache, &first, 200, rows(2000..2200)));
        assert_eq!(lookup_any(&mut cache, &second).unwrap().position(), 200);
        assert_eq!(second.path().shared_with_prompt_of(first.path()), 200);
        assert_eq!(cache.deepest(second.within(&b), usize::MAX), 0);
    }

    /// On a long prompt cached under two partitions, an entry's fallback,
    /// its re-parenting when the fallback is evicted, an interior fork of a
    /// deeper entry, and a user-branch refresh each stay within the
    /// entry's own partition, even past an identical path in another.
    #[test]
    fn partitions_stay_apart_in_fallbacks_forks_and_user_branches() {
        let (a, b): (Arc<str>, Arc<str>) = ("salt-a".into(), "salt-b".into());
        let long = text(4096, "long");
        let forkable = || ForkableRows {
            rows: rows(0..1),
            min_forkable: 0,
        };
        let mut cache: PrefixCache<ForkableRows> = PrefixCache::new(capacity(16));
        let mut keep = |path, position, point| {
            cache
                .retain(path, position, point, forkable(), MethodCheckpoint::Plain)
                .unwrap()
        };
        for position in [64, 1024, 4096] {
            assert!(keep(long.within(&a), position, CachePoint::Branch).inserted());
        }
        // Inserted after `a`'s deeper entry: no `a` entry takes it as fallback.
        assert!(keep(long.within(&b), 1024, CachePoint::Branch).inserted());
        let find = |cache: &PrefixCache<ForkableRows>, partition: &Arc<str>, position| {
            let entry = cache.entries.iter().find(|entry| {
                entry.key.partition.as_ref() == Some(partition) && entry.position() == position
            });
            let entry = entry.expect("an entry at that position");
            (entry.id, entry.fallback_id, entry.saved_tokens)
        };
        let (a_64, ..) = find(&cache, &a, 64);
        let (a_1024, ..) = find(&cache, &a, 1024);
        assert_eq!(find(&cache, &a, 4096).1, Some(a_1024));
        assert_eq!(find(&cache, &b, 1024).1, None);
        assert_eq!(find(&cache, &b, 1024).2, 1024);

        // Evicting `a`'s 1024 re-parents its 4096 to `a`'s 64, not to `b`'s
        // entry at the same tokens.
        let index = cache
            .entries
            .iter()
            .position(|entry| entry.id == a_1024)
            .unwrap();
        cache.remove_entry(index);
        assert_eq!(find(&cache, &a, 4096).1, Some(a_64));
        assert_eq!(find(&cache, &a, 4096).2, 4096 - 64);
        for entry in &cache.entries {
            let (fallback_id, saved_tokens) = PrefixCache::compute_fallback(&cache.entries, entry, cache.thresholds().min_prefix_hit);
            assert_eq!(
                (entry.fallback_id, entry.saved_tokens),
                (fallback_id, saved_tokens)
            );
        }

        // A request diverging at 3000 forks the deeper entry of its own
        // partition only; `b` resumes from its own shallower entry, and an
        // unpartitioned request from nothing.
        let mut diverged = text(4096, "long");
        diverged.prompt[3000] = TokenId(99_999);
        let at = |cache: &mut PrefixCache<ForkableRows>, path| {
            cache
                .lookup(path, usize::MAX)
                .unwrap()
                .map(|h| h.position())
        };
        assert_eq!(at(&mut cache, diverged.within(&a)), Some(3000));
        assert_eq!(at(&mut cache, diverged.within(&b)), Some(1024));
        assert_eq!(at(&mut cache, diverged.path()), None);

        // A user branch on `a`'s path in `b` is a new entry: `a`'s branch is
        // neither refreshed nor promoted. In `b`, its own entry is.
        let (a_4096, ..) = find(&cache, &a, 4096);
        let (b_1024, ..) = find(&cache, &b, 1024);
        let mut keep = |path, position, point| {
            cache
                .retain(path, position, point, forkable(), MethodCheckpoint::Plain)
                .unwrap()
        };
        let user = keep(long.within(&b), 4096, CachePoint::UserBranch);
        assert!(user.inserted());
        assert_ne!(user.id(), Some(a_4096));
        let refreshed = keep(long.within(&b), 1024, CachePoint::UserBranch);
        assert_eq!(refreshed, RetainOutcome::Refreshed(b_1024));
        let point = |partition: &Arc<str>, position| {
            let entry = cache.entries.iter().find(|entry| {
                entry.key.partition.as_ref() == Some(partition) && entry.position() == position
            });
            entry.unwrap().point
        };
        assert_eq!(point(&a, 4096), CachePoint::Branch);
        assert_eq!(point(&b, 1024), CachePoint::UserBranch);
    }

    #[test]
    fn identical_paths_are_cached_once() {
        let mut cache = PrefixCache::new(capacity(8));
        let owned = text(100, "artifact");
        assert!(retain(&mut cache, &owned, 100, rows(0..100)));
        assert!(!retain(&mut cache, &owned, 100, rows(500..600)));
        assert_eq!(cache.len(), 1);
        // The duplicate's state is dropped; the first one is kept.
        assert!(referenced(0));
        assert!(!referenced(500));
    }

    #[test]
    fn a_prefix_must_end_at_an_exact_boundary() {
        let mut cache = PrefixCache::new(capacity(8));
        let owned = text(100, "artifact");
        assert!(cache
            .retain(owned.path(), 0, CachePoint::Branch, rows(0..0), MethodCheckpoint::Plain)
            .is_err());
        assert!(cache
            .retain(owned.path(), 101, CachePoint::Branch, rows(0..101), MethodCheckpoint::Plain)
            .is_err());
    }

    #[test]
    fn index_rejects_conditioning_identity_mismatch() {
        let conditioned = |identity: &str| Owned {
            prompt: (0..80).map(TokenId).collect(),
            generated: Vec::new(),
            layout: InputLayout::new(
                80,
                vec![InputSpan {
                    start: 2,
                    end: 5,
                    identity: identity.into(),
                    boundaries: BoundaryRule::Indivisible,
                    language_history: false,
                }],
            )
            .unwrap(),
            coordinates: PromptCoordinates::linear(80).unwrap(),
        };
        let source = conditioned("source");
        let mut cache = PrefixCache::new(capacity(8));
        assert!(retain(&mut cache, &source, 80, rows(0..80)));

        let changed = conditioned("changed");
        assert!(lookup_any(&mut cache, &changed).is_none());
        // The same tokens with another image diverge before the image.
        assert_eq!(cache.shared_boundary(changed.path()), 2);
        assert_eq!(cache.shared_boundary(conditioned("source").path()), 80);
    }

    /// Two inputs with identical tokens and identical positioned media spans
    /// (e.g. a MiniCPM overview crop) but different 3-axis RoPE coordinates
    /// (from different detail tilings) must not hit each other's prefix cache
    /// or share a peer branch point past the diverging coordinate.
    #[test]
    fn prefix_cache_rejects_rope_coordinate_mismatch_with_identical_tokens_and_spans() {
        let with_coords = |coords: Vec<[i32; 3]>| Owned {
            prompt: (0..80).map(TokenId).collect(),
            generated: Vec::new(),
            layout: InputLayout::new(
                80,
                vec![InputSpan {
                    start: 64,
                    end: 68,
                    identity: "overview-crop".into(),
                    boundaries: BoundaryRule::Causal,
                    language_history: false,
                }],
            )
            .unwrap(),
            coordinates: PromptCoordinates::new(coords, 80).unwrap(),
        };
        let mut unsliced_coords: Vec<[i32; 3]> = (0..80).map(|i| [i as i32; 3]).collect();
        let mut sliced_coords = unsliced_coords.clone();
        // Overview rows 64..68: unsliced maps [0..2, 0..2], sliced maps [0..4, 0..4].
        for (i, &(y, x)) in [(0, 0), (0, 1), (1, 0), (1, 1)].iter().enumerate() {
            unsliced_coords[64 + i] = [64, 64 + y, 64 + x];
        }
        for (i, &(y, x)) in [(0, 0), (0, 3), (3, 0), (3, 3)].iter().enumerate() {
            sliced_coords[64 + i] = [64, 64 + y, 64 + x];
        }
        let unsliced = with_coords(unsliced_coords);
        let sliced = with_coords(sliced_coords);

        let mut cache = PrefixCache::new(capacity(8));
        assert!(retain(&mut cache, &unsliced, 68, rows(0..68)));
        // Row 65 is the first diverging coordinate, so no hit at 68.
        assert!(lookup_any(&mut cache, &sliced).is_none());
        assert_eq!(cache.shared_boundary(sliced.path()), 65);
        assert_eq!(unsliced.path().shared_with_prompt_of(sliced.path()), 65);
    }

    /// Conditioning comparison is two-sided and offset-sensitive: a text-only
    /// path cannot hit a conditioned entry with the same placeholder tokens
    /// (nor vice versa), and identical image identities at different span
    /// offsets or lengths diverge at the earlier span.
    #[test]
    fn prefix_cache_enforces_two_sided_and_positioned_conditioning() {
        let span_at = |start: usize, end: usize| Owned {
            prompt: (0..80).map(TokenId).collect(),
            generated: Vec::new(),
            layout: InputLayout::new(
                80,
                vec![InputSpan {
                    start,
                    end,
                    identity: "same-image".into(),
                    boundaries: BoundaryRule::Causal,
                    language_history: false,
                }],
            )
            .unwrap(),
            coordinates: PromptCoordinates::linear(80).unwrap(),
        };
        let plain = tokens((0..80).collect());
        let at_5_9 = span_at(5, 9);
        let at_6_10 = span_at(6, 10);
        let at_5_11 = span_at(5, 11);

        let mut cache = PrefixCache::new(capacity(8));
        assert!(retain(&mut cache, &at_5_9, 80, rows(0..80)));
        // Text-only path must NOT hit conditioned entry (was one-sided bug).
        assert!(lookup_any(&mut cache, &plain).is_none());
        assert_eq!(cache.shared_boundary(plain.path()), 5);
        // Same image identity at different offset or length must NOT hit.
        assert!(lookup_any(&mut cache, &at_6_10).is_none());
        assert_eq!(cache.shared_boundary(at_6_10.path()), 5);
        assert!(lookup_any(&mut cache, &at_5_11).is_none());
        assert_eq!(cache.shared_boundary(at_5_11.path()), 5);

        // Reverse direction: conditioned path must NOT hit text-only entry.
        let mut text_cache = PrefixCache::new(capacity(8));
        assert!(retain(&mut text_cache, &plain, 80, rows(0..80)));
        assert!(lookup_any(&mut text_cache, &at_5_9).is_none());
        assert_eq!(text_cache.shared_boundary(at_5_9.path()), 5);
    }

    /// Identical prompt tokens and layout with different continuation origins
    /// share up to the prompt end but diverge on generated rows.
    #[test]
    fn prefix_cache_distinguishes_continuation_coordinates() {
        let with_continuation = |continuation: usize| Owned {
            prompt: (0..70).map(TokenId).collect(),
            generated: (70..80).map(TokenId).collect(),
            layout: InputLayout::new(70, vec![]).unwrap(),
            coordinates: PromptCoordinates::new(
                (0..70).map(|i| [i as i32; 3]).collect(),
                continuation,
            )
            .unwrap(),
        };
        let a = with_continuation(70);
        let b = with_continuation(90);
        let mut cache = PrefixCache::new(capacity(8));
        assert!(retain(&mut cache, &a, 80, rows(0..80)));
        assert!(lookup_any(&mut cache, &b).is_none());
        assert_eq!(cache.shared_boundary(b.path()), 70);
    }

    /// Retention deduplication shares the method compatibility key with lookup:
    /// an entered checkpoint for successor A does not suppress retaining an
    /// entered checkpoint for B or a trailing checkpoint that serves every
    /// branch, while a trailing checkpoint subsumes incoming entered ones.
    #[test]
    fn retain_deduplicates_by_method_compatibility_not_discriminant_alone() {
        use magnitude_generation::DraftCheckpoint;

        let mut cache = PrefixCache::new(capacity(8));
        let branch_a = tokens((0..80).chain([1000]).collect());
        let branch_b = tokens((0..80).chain([2000]).collect());
        let mtp = MethodChoice::Mtp { proposals: 2 };

        let entered_a = MethodCheckpoint::Mtp(DraftCheckpoint::entered_at(80, TokenId(1000)));
        let entered_b = MethodCheckpoint::Mtp(DraftCheckpoint::entered_at(80, TokenId(2000)));
        let trailing = MethodCheckpoint::Mtp(DraftCheckpoint::trailing_at(80));

        assert!(cache
            .retain(branch_a.under(mtp), 80, CachePoint::Branch, rows(0..80), entered_a.clone())
            .unwrap()
            .inserted());
        // Different entered successor must NOT be suppressed by entered_a.
        assert!(cache
            .retain(branch_b.under(mtp), 80, CachePoint::Branch, rows(0..80), entered_b)
            .unwrap()
            .inserted());
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.lookup(branch_a.under(mtp), usize::MAX).unwrap().unwrap().position(), 80);
        assert_eq!(cache.lookup(branch_b.under(mtp), usize::MAX).unwrap().unwrap().position(), 80);

        // A trailing checkpoint serves all branches and must NOT be suppressed
        // by entered_a or entered_b.
        assert!(cache
            .retain(branch_a.under(mtp), 80, CachePoint::Branch, rows(0..80), trailing)
            .unwrap()
            .inserted());
        assert_eq!(cache.len(), 3);
        let branch_c = tokens((0..80).chain([3000]).collect());
        assert_eq!(cache.lookup(branch_c.under(mtp), usize::MAX).unwrap().unwrap().position(), 80);

        // Once trailing is cached, an incoming entered_a is subsumed and
        // refreshes instead of adding a duplicate.
        assert!(!cache
            .retain(branch_a.under(mtp), 80, CachePoint::Branch, rows(0..80), entered_a)
            .unwrap()
            .inserted());
        assert_eq!(cache.len(), 3);
    }

    #[test]
    fn entry_limit_evicts_oldest_use_and_never_evicts_submitted_entries() {
        let mut cache = PrefixCache::new(capacity(2));
        let first = text(64, "first");
        let second = text(64, "second");
        let third = text(64, "third");
        assert!(retain(&mut cache, &first, 64, rows(0..64)));
        assert!(retain(&mut cache, &second, 64, rows(100..164)));
        let first_hit = lookup_any(&mut cache, &first).unwrap();
        let (first_id, first_pos) = (first_hit.id(), first_hit.position());
        cache.begin_submitted(first_id).unwrap();
        // Concurrent requests share an entry in submitted use.
        let again = lookup_any(&mut cache, &first).unwrap();
        assert_eq!((again.id(), again.position()), (first_id, first_pos));
        assert!(retain(&mut cache, &third, 64, rows(200..264)));
        assert_eq!(cache.len(), 2);
        assert!(!referenced(100));
        assert!(lookup_any(&mut cache, &second).is_none());
        assert!(lookup_any(&mut cache, &third).is_some());
        cache.end_submitted(first_id).unwrap();
        assert!(lookup_any(&mut cache, &first).is_some());
    }

    /// Nested entries on one path: the shallowest saves its whole prefix,
    /// each deeper one only its tokens beyond the one below, so the deeper
    /// one saving least goes first, not the oldest.
    #[test]
    fn eviction_drops_the_least_valuable_states_and_keeps_submitted_ones() {
        let mut cache = PrefixCache::new(capacity(8));
        let owned = text(100, "artifact");
        for position in [64, 80, 100] {
            assert!(retain(
                &mut cache,
                &owned,
                position,
                rows(1000 + position as u32..1001 + position as u32)
            ));
        }
        assert_eq!(cache.len(), 3);
        assert!(cache.evict_one(&BTreeSet::new()));
        assert_eq!(cache.len(), 2);
        assert!(!referenced(1080), "80 saves 16 tokens beyond 64; 100 saves 20, 64 saves 64");
        assert!(referenced(1064) && referenced(1100));
        let hit_id = {
            let hit = lookup_any(&mut cache, &owned).unwrap();
            assert_eq!(hit.position(), 100);
            hit.id()
        };
        cache.begin_submitted(hit_id).unwrap();
        cache.evict_all();
        assert_eq!(cache.len(), 1);
        assert!(!referenced(1064) && referenced(1100));
        assert!(!cache.evict_one(&BTreeSet::new()));
    }

    /// An entry requests keep hitting outlasts a newer one lookups keep
    /// missing: the cache keeps what saves prefill, not what was used last.
    #[test]
    fn eviction_follows_what_hits_save_not_recency() {
        let mut cache = PrefixCache::new(capacity(2));
        let hit = text(64, "hit");
        let missed = text(64, "missed");
        assert!(retain(&mut cache, &hit, 64, rows(0..64)));
        for _ in 0..3 {
            assert!(lookup_any(&mut cache, &hit).is_some());
        }
        assert!(retain(&mut cache, &missed, 64, rows(100..164)));
        for _ in 0..4 {
            assert!(lookup_any(&mut cache, &text(64, "other")).is_none());
        }
        assert!(retain(&mut cache, &text(64, "new"), 64, rows(200..264)));
        assert!(!referenced(100), "the newer entry no lookup hit went");
        assert!(referenced(0) && referenced(200));
    }

    #[test]
    fn numerical_entry_capacity_evicts() {
        let mut cache = PrefixCache::new(capacity(2));
        let first = text(64, "first");
        let second = text(64, "second");
        let third = text(64, "third");
        assert!(retain(&mut cache, &first, 64, rows(0..1)));
        assert!(retain(&mut cache, &second, 64, rows(1..2)));
        assert!(retain(&mut cache, &third, 64, rows(2..3)));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.max_entries(), 2);
        assert!(lookup_any(&mut cache, &first).is_none());
        assert!(lookup_any(&mut cache, &second).is_some());
        assert!(lookup_any(&mut cache, &third).is_some());
    }

    /// An agent conversation of growing user turns, each a tool call and an
    /// answer, under a template that renders the previous user turn's
    /// replies anew once a new user message arrives (as Qwen3.5's does): each
    /// request retains its prompt boundary and finished turn, and the first
    /// of a user turn also the declared point opening its user message.
    /// Cached prefixes never take the stores past the workload the plan
    /// charges, and every request still resumes where it would without a
    /// bound: a tool result at the previous reply, a new user turn at the
    /// point opening the previous user message, even far beyond the depth.
    #[test]
    fn a_growing_conversation_stays_within_the_charged_workload() {
        // Rows are history rows named by the token they hold; a bank is one
        // id from `BANK` on, weighing `BANK_ROWS` rows.
        const BANK: u32 = 1_000_000;
        const BANK_ROWS: u64 = 50;
        const DEPTH: u64 = 2000;
        const THINK: usize = 4;
        let workload = DEPTH + 6 * BANK_ROWS;
        let occupied = || -> u64 {
            REFERENCES.with_borrow(|references| {
                references
                    .iter()
                    .filter(|(_, count)| **count > 0)
                    .map(|(&row, _)| if row >= BANK { BANK_ROWS } else { 1 })
                    .sum()
            })
        };
        let mut cache = PrefixCache::new(PrefixCacheCapacity {
            max_entries: 1024,
            workload_state_bytes: workload,
        });
        let next_token = std::cell::Cell::new(1u32);
        let fresh = |count: usize| {
            let first = next_token.get();
            next_token.set(first + count as u32);
            (first..first + count as u32).collect::<Vec<_>>()
        };
        let banks = std::cell::Cell::new(BANK);
        let cache_at = |cache: &mut PrefixCache<Rows>, path: &[u32], position: usize, point| {
            banks.set(banks.get() + 1);
            let state = Rows::new(path[..position].iter().copied().chain([banks.get()]).collect());
            let owned = tokens(path.to_vec());
            assert!(cache
                .retain(owned.path(), position, point, state, MethodCheckpoint::Plain)
                .unwrap()
                .inserted());
            cache.release_beyond_workload(&BTreeSet::new(), occupied);
        };
        // Each request's prompt, what it resumed at, and its reply.
        let request = |cache: &mut PrefixCache<Rows>, prompt: &[u32], declared: Option<usize>| {
            let resumed = lookup_any(cache, &tokens(prompt.to_vec())).map(|hit| hit.position());
            if let Some(point) = declared {
                cache_at(cache, prompt, point, CachePoint::Branch);
            }
            cache_at(cache, prompt, prompt.len() - 1, CachePoint::PromptBoundary);
            let mut finished = prompt.to_vec();
            finished.extend(fresh(20));
            cache_at(cache, &finished, finished.len(), CachePoint::Terminal);
            (resumed, finished)
        };
        let mut history = fresh(100);
        // Where the previous user turn's message and replies begin.
        let mut previous: Option<(usize, usize)> = None;
        for turn in 0..30 {
            if let Some((_, replies)) = previous {
                // The previous replies render anew from their first one on.
                let rendered = history.len() - replies;
                history.truncate(replies);
                history.extend(fresh(rendered));
            }
            let user = history.len();
            history.extend(fresh(150));
            // The generation prompt ends with an empty reasoning block, which
            // earlier replies render without.
            history.extend(fresh(THINK));
            let (resumed, finished) = request(&mut cache, &history, Some(user));
            assert_eq!(
                resumed,
                previous.map(|(user, _)| user),
                "turn {turn} resumes where the previous user message opens"
            );
            let replies = user + 150;
            let mut prompt = finished.clone();
            prompt.extend(fresh(300));
            let (resumed, finished) = request(&mut cache, &prompt, None);
            assert_eq!(resumed, Some(prompt.len() - 300), "turn {turn}'s tool result resumes at the call");
            let held = occupied();
            assert!(
                held <= workload || cache.len() <= CONVERSATION_CHECKPOINTS,
                "turn {turn}: {} entries occupy {held} of {workload}",
                cache.len()
            );
            history = finished;
            previous = Some((user, replies));
        }
        assert!(history.len() as u64 > 4 * DEPTH);
        assert_eq!(cache.len(), CONVERSATION_CHECKPOINTS);
    }

    #[test]
    fn submitted_entries_can_block_count_capacity_without_overcommit() {
        let mut cache = PrefixCache::new(capacity(1));
        let first = text(64, "first");
        let second = text(64, "second");
        assert!(retain(&mut cache, &first, 64, rows(0..1)));
        let hit_id = lookup_any(&mut cache, &first).unwrap().id();
        cache.begin_submitted(hit_id).unwrap();
        assert!(!retain(&mut cache, &second, 64, rows(1..2)));
        assert_eq!(cache.len(), 1);
        assert!(lookup_any(&mut cache, &second).is_none());
    }

    #[test]
    fn cached_saved_tokens_matches_exact_overlap_across_retain_and_remove() {
        let assert_invariants = |cache: &PrefixCache<Rows>| {
            for entry in &cache.entries {
                assert_eq!(
                    entry.saved_tokens,
                    PrefixCache::compute_fallback(&cache.entries, entry, cache.thresholds().min_prefix_hit).1,
                    "cached saved_tokens drifted for entry id={} at position={}",
                    entry.id,
                    entry.position(),
                );
            }
        };

        let mut cache = PrefixCache::new(capacity(16));
        let owned = text(200, "nested");
        // Insert out of order (deepest first, then middle, then shallow, then below MIN_PREFIX_HIT).
        assert!(retain(&mut cache, &owned, 160, rows(0..1)));
        assert_invariants(&cache);
        assert_eq!(cache.least_value(), Some((160, 0)));

        assert!(retain(&mut cache, &owned, 80, rows(1..2)));
        assert_invariants(&cache);
        // 80 saves 80, 160 now saves 80 beyond 80.
        assert_eq!(cache.least_value(), Some((80, 0)));

        assert!(retain(&mut cache, &owned, 110, rows(2..3)));
        assert_invariants(&cache);
        // 110 saves 30 beyond 80, 160 saves 50 beyond 110.
        assert_eq!(cache.least_value(), Some((30, 0)));

        assert!(retain(&mut cache, &owned, 64, rows(3..4)));
        assert_invariants(&cache);
        // 80 now saves 16 beyond 64.
        assert_eq!(cache.least_value(), Some((16, 0)));

        // Below MIN_PREFIX_HIT: never acts as a fallback for deeper entries.
        assert!(retain(&mut cache, &owned, 40, rows(4..5)));
        assert_invariants(&cache);

        // Separate method on the same path does not share fallbacks.
        let mtp = MethodChoice::Mtp { proposals: 2 };
        assert!(cache
            .retain(
                owned.under(mtp),
                120,
                CachePoint::Branch,
                rows(5..6),
                MethodCheckpoint::Mtp(magnitude_generation::DraftCheckpoint::trailing_at(120)),
            )
            .unwrap()
            .inserted());
        assert_invariants(&cache);

        // Evict one by one and verify saved_tokens updates as fallbacks disappear.
        // First victim: 80 (saves 16). After removing 80, 110 falls back to 64 (saves 46).
        assert!(cache.evict_one(&BTreeSet::new()));
        assert_invariants(&cache);
        // Next victim: 40 (saves 40).
        assert!(cache.evict_one(&BTreeSet::new()));
        assert_invariants(&cache);
        // Next victim: 110 (saves 46 beyond 64). After removing 110, 160 falls back to 64 (saves 96).
        assert!(cache.evict_one(&BTreeSet::new()));
        assert_invariants(&cache);
        assert_eq!(cache.least_value(), Some((64, 0)));

        // Rollback when capacity is full of submitted entries must restore saved_tokens.
        let mut bounded = PrefixCache::new(capacity(1));
        assert!(retain(&mut bounded, &owned, 160, rows(10..11)));
        let hit_id = lookup_any(&mut bounded, &owned).unwrap().id();
        bounded.begin_submitted(hit_id).unwrap();
        assert!(!retain(&mut bounded, &owned, 100, rows(11..12)));
        assert_invariants(&bounded);
        assert_eq!(bounded.entries[0].saved_tokens, 160);

        // evict_all recomputes saved_tokens for surviving submitted entries.
        let hit_id = {
            let hit = lookup_any(&mut cache, &owned).unwrap();
            assert_eq!(hit.position(), 160);
            hit.id()
        };
        cache.begin_submitted(hit_id).unwrap();
        cache.evict_all();
        assert_invariants(&cache);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.entries[0].saved_tokens, 160);
    }

    #[test]
    fn shared_bounds_early_conditioning_divergence() {
        let build = |spans: Vec<InputSpan>| Owned {
            prompt: (0..1024).map(TokenId).collect(),
            generated: Vec::new(),
            layout: InputLayout::new(1024, spans).unwrap(),
            coordinates: PromptCoordinates::linear(1024).unwrap(),
        };
        let span = |start, end, id: &str, boundaries| InputSpan {
            start,
            end,
            identity: id.into(),
            boundaries,
            language_history: false,
        };
        let a = build(vec![
            span(4, 10, "shared", BoundaryRule::Indivisible),
            span(20, 30, "img-a", BoundaryRule::Indivisible),
        ]);
        let b = build(vec![
            span(4, 10, "shared", BoundaryRule::Indivisible),
            span(20, 30, "img-b", BoundaryRule::Indivisible),
        ]);
        let shorter_spans = build(vec![span(4, 10, "shared", BoundaryRule::Indivisible)]);
        let shifted = build(vec![
            span(4, 10, "shared", BoundaryRule::Indivisible),
            span(25, 35, "img-a", BoundaryRule::Indivisible),
        ]);

        // Divergence at the second span (position 20) despite 1024 identical tokens.
        assert_eq!(a.path().shared_with_prompt_of(b.path()), 20);
        assert_eq!(a.path().shared_with_prompt_of(shorter_spans.path()), 20);
        assert_eq!(shorter_spans.path().shared_with_prompt_of(a.path()), 20);
        assert_eq!(a.path().shared_with_prompt_of(shifted.path()), 20);

        // Same behavior through PrefixKey::shared_boundary.
        let mut cache = PrefixCache::new(capacity(4));
        assert!(retain(&mut cache, &a, 1024, rows(0..1)));
        assert_eq!(cache.shared_boundary(b.path()), 20);
        assert_eq!(cache.shared_boundary(shorter_spans.path()), 20);
        assert_eq!(cache.shared_boundary(shifted.path()), 20);

        // Token divergence inside a shared indivisible span rolls back to span.start.
        let mut inside_indivisible = build(vec![span(4, 10, "shared", BoundaryRule::Indivisible)]);
        inside_indivisible.prompt[7] = TokenId(99_999);
        assert_eq!(a.path().shared_with_prompt_of(inside_indivisible.path()), 4);
        assert_eq!(cache.shared_boundary(inside_indivisible.path()), 4);
    }

    #[test]
    fn user_branch_is_spared_across_multi_step_tool_loops() {
        let mut cache = PrefixCache::new(PrefixCacheCapacity {
            max_entries: 16,
            workload_state_bytes: 0,
        });
        let path = tokens((0..500).collect());
        // Turn 1 user branch at 100, tool step 1 branch at 200, tool step 2 branch at 300,
        // prompt boundary at 400, terminal at 500.
        assert!(cache.retain(path.path(), 100, CachePoint::UserBranch, rows(0..10), MethodCheckpoint::Plain).unwrap().inserted());
        assert!(cache.retain(path.path(), 200, CachePoint::Branch, rows(10..20), MethodCheckpoint::Plain).unwrap().inserted());
        assert!(cache.retain(path.path(), 300, CachePoint::Branch, rows(20..30), MethodCheckpoint::Plain).unwrap().inserted());
        assert!(cache.retain(path.path(), 400, CachePoint::PromptBoundary, rows(30..40), MethodCheckpoint::Plain).unwrap().inserted());
        assert!(cache.retain(path.path(), 500, CachePoint::Terminal, rows(40..50), MethodCheckpoint::Plain).unwrap().inserted());

        let held = BTreeSet::new();
        let released = cache.release_beyond_workload(&held, || 1);
        assert_eq!(released, 2, "intermediate tool-step branches are released first");
        assert_eq!(cache.len(), CONVERSATION_CHECKPOINTS);
        assert!(cache.holds(path.path(), 100), "user-turn branch must stay spared across tool loop");
        assert!(cache.holds(path.path(), 400), "prompt boundary stays spared");
        assert!(cache.holds(path.path(), 500), "terminal stays spared");
    }

    #[test]
    fn pure_causal_kv_supports_interior_lcp_fork_for_plain_only() {
        let base = tokens((0..300).collect());
        let mut diverged = tokens((0..300).collect());
        diverged.prompt[180] = TokenId(99_999);

        let mut cache: PrefixCache<ForkableRows> = PrefixCache::new(capacity(4));
        assert!(
            cache
                .retain(
                    base.path(),
                    260,
                    CachePoint::Terminal,
                    ForkableRows {
                        rows: rows(0..26),
                        min_forkable: 0,
                    },
                    MethodCheckpoint::Plain,
                )
                .unwrap()
                .inserted()
        );

        // Plain request diverging at 180 forks the deeper Plain KV entry at 180.
        let hit = cache.lookup(diverged.path(), diverged.prompt.len()).unwrap();
        assert_eq!(hit.map(|h| h.position()), Some(180));

        // MTP request must NEVER interior-fork a Plain entry or vice versa.
        let mtp = MethodChoice::Mtp { proposals: 2 };
        assert!(cache.lookup(diverged.under(mtp), diverged.prompt.len()).unwrap().is_none());

        // An MTP entry deeper than LCP must NEVER be cloned/relabeled as Plain.
        let mut mtp_cache: PrefixCache<ForkableRows> = PrefixCache::new(capacity(4));
        assert!(
            mtp_cache
                .retain(
                    base.path(),
                    260,
                    CachePoint::Terminal,
                    ForkableRows {
                        rows: rows(0..26),
                        min_forkable: 0,
                    },
                    MethodCheckpoint::Mtp(magnitude_generation::DraftCheckpoint::trailing_at(260)),
                )
                .unwrap()
                .inserted()
        );
        assert!(mtp_cache.lookup(diverged.path(), diverged.prompt.len()).unwrap().is_none());
        assert!(mtp_cache.lookup(diverged.under(mtp), diverged.prompt.len()).unwrap().is_none());

        // Endpoint-only deeper entry beyond LCP is a miss, falling back to an older shorter entry.
        let mut hybrid_cache: PrefixCache<Rows> = PrefixCache::new(capacity(4));
        assert!(hybrid_cache.retain(base.path(), 120, CachePoint::Branch, rows(0..12), MethodCheckpoint::Plain).unwrap().inserted());
        assert!(hybrid_cache.retain(base.path(), 260, CachePoint::Terminal, rows(0..26), MethodCheckpoint::Plain).unwrap().inserted());
        let hit = hybrid_cache.lookup(diverged.path(), diverged.prompt.len()).unwrap();
        assert_eq!(hit.map(|h| h.position()), Some(120));
    }

    #[test]
    fn work_bound_prefix_cache_cached_checkpoints_reparenting_and_best_pruning() {
        let run_case = |unrelated_count: usize| {
            let mut cache = PrefixCache::new(capacity(64));
            // Seed `unrelated_count` independent conversations (Terminal entries).
            for i in 0..unrelated_count {
                let base = (i as u32 + 1) * 10_000;
                let conv = tokens((base..base + 256).collect());
                assert!(cache
                    .retain(
                        conv.path(),
                        256,
                        CachePoint::Terminal,
                        rows(0..1),
                        MethodCheckpoint::Plain,
                    )
                    .unwrap()
                    .inserted());
            }
            // Seed a 4-level chain (deepest inserted FIRST so best() sees it first).
            let chain = text(512, "chain");
            for pos in [512, 256, 128, 64] {
                assert!(cache
                    .retain(
                        chain.path(),
                        pos,
                        CachePoint::PromptBoundary,
                        rows(1..2),
                        MethodCheckpoint::Plain,
                    )
                    .unwrap()
                    .inserted());
            }

            // 1. `holds_unspared` must perform 0 prefix key comparisons (checkpoints cached).
            PREFIX_KEY_COMPARISONS.with(|c| c.set(0));
            assert!(cache.holds_unspared(&BTreeSet::new()));
            assert_eq!(
                PREFIX_KEY_COMPARISONS.with(|c| c.get()),
                0,
                "holds_unspared must not rescan prefixes"
            );

            // 2. `best()` must prune shorter entries before calling `shared_boundary`:
            //    512 matches first, so 256, 128, 64 are skipped without `shared` calls.
            //    (Unrelated entries have position 256 < 512, so they are skipped too
            //    once 512 is matched; note unrelated entries appear before 512 in `entries`,
            //    so test with a cache where deepest is first!)
            let mut ordered = PrefixCache::new(capacity(64));
            assert!(ordered
                .retain(
                    chain.path(),
                    512,
                    CachePoint::PromptBoundary,
                    rows(1..2),
                    MethodCheckpoint::Plain,
                )
                .unwrap()
                .inserted());
            for pos in (64..=64 + unrelated_count * 8).step_by(8) {
                assert!(ordered
                    .retain(
                        chain.path(),
                        pos,
                        CachePoint::PromptBoundary,
                        rows(1..2),
                        MethodCheckpoint::Plain,
                    )
                    .unwrap()
                    .inserted());
            }
            PREFIX_SHARED_CALLS.with(|c| c.set(0));
            assert_eq!(ordered.deepest(chain.path(), usize::MAX), 512);
            assert_eq!(
                PREFIX_SHARED_CALLS.with(|c| c.get()),
                1,
                "best() must skip all shorter entries before calling shared_boundary"
            );

            // 3. Removing an internal fallback entry (128) re-parents 256 -> 64
            //    with 0 prefix key comparisons (tree re-parenting, independent of
            //    unrelated_count).
            let idx_128 = cache
                .entries
                .iter()
                .position(|e| e.position() == 128)
                .expect("128 entry");
            PREFIX_KEY_COMPARISONS.with(|c| c.set(0));
            cache.remove_entry(idx_128);
            assert_eq!(
                PREFIX_KEY_COMPARISONS.with(|c| c.get()),
                0,
                "remove_entry must re-parent dependents with 0 prefix comparisons"
            );
            let entry_256 = cache
                .entries
                .iter()
                .find(|e| e.position() == 256 && e.key.tokens[0] == chain.prompt[0])
                .expect("256 entry");
            assert_eq!(entry_256.saved_tokens, 256 - 64);
        };

        run_case(1);
        run_case(16);
    }

    #[test]
    fn peek_matches_lookup_without_mutating_stats_lru_or_worth() {
        let mut cache = PrefixCache::new(capacity(16));
        let prompt = text(128, "peek-test");
        assert!(retain(&mut cache, &prompt, 64, rows(1..65)));
        let retained_id = cache.entries[0].id;

        let lookups_before = cache.lookups;
        let hits_before = cache.entries[0].hits;
        let last_use_before = cache.entries[0].last_use;
        let worth_before = cache.worth(0);

        for _ in 0..5 {
            let (entry, pos) = cache
                .peek(prompt.path(), prompt.prompt.len())
                .expect("peek must find retained entry");
            assert_eq!(entry.id, retained_id);
            assert_eq!(pos, 64);
        }

        assert_eq!(cache.lookups, lookups_before, "peek must not increment lookups");
        assert_eq!(cache.entries[0].hits, hits_before, "peek must not increment hits");
        assert_eq!(cache.entries[0].last_use, last_use_before, "peek must not refresh LRU");
        assert_eq!(cache.worth(0), worth_before, "peek must not change worth()");

        let hit = cache
            .lookup(prompt.path(), prompt.prompt.len())
            .unwrap()
            .expect("lookup must match peek");
        assert_eq!(hit.id(), retained_id);
        assert_eq!(hit.position(), 64);
        assert_eq!(cache.lookups, lookups_before + 1);
        assert_eq!(cache.entries[0].hits, hits_before + 1);
    }

    #[test]
    fn invalidate_removes_unsubmitted_and_hides_submitted_until_release() {
        let mut cache = PrefixCache::new(capacity(4));
        let prompt_a = chat(128, 1, 128);
        let id_a = cache
            .retain(
                prompt_a.path(),
                127,
                CachePoint::PromptBoundary,
                rows(0..127),
                MethodCheckpoint::Plain,
            )
            .unwrap()
            .id()
            .expect("retained");
        assert!(cache.holds(prompt_a.path(), 127));
        assert!(cache.invalidate(id_a));
        assert_eq!(cache.len(), 0);
        assert!(cache.lookup(prompt_a.path(), 128).unwrap().is_none());

        // Submitted entry becomes invisible immediately on invalidate and is
        // removed as soon as the final flight calls end_submitted.
        let id_b = cache
            .retain(
                prompt_a.path(),
                127,
                CachePoint::PromptBoundary,
                rows(0..127),
                MethodCheckpoint::Plain,
            )
            .unwrap()
            .id()
            .expect("retained");
        cache.begin_submitted(id_b).unwrap();
        assert!(cache.invalidate(id_b));
        assert_eq!(cache.len(), 1, "submitted entry stays allocated until flight finishes");
        assert!(!cache.holds(prompt_a.path(), 127));
        assert!(cache.lookup(prompt_a.path(), 128).unwrap().is_none());
        assert!(cache.peek(prompt_a.path(), 128).is_none());
        assert_eq!(cache.deepest(prompt_a.path(), 128), 0);
        cache.end_submitted(id_b).unwrap();
        assert_eq!(cache.len(), 0, "tainted entry is removed on final end_submitted");
    }

    #[test]
    fn least_expected_tokens_decays_unhit_entries_across_missed_lookups() {
        let mut cache = PrefixCache::new(capacity(4));
        let prompt_a = text(100, "a");
        let prompt_b = text(100, "b");
        assert!(retain(&mut cache, &prompt_a, 100, rows(0..1)));
        // Freshly retained: 0 hits / 0 lookups -> chance = 1/2 -> 50 expected tokens.
        assert!((cache.least_expected_tokens().unwrap() - 50.0).abs() < 1e-9);
        // After 8 missed lookups on unrelated prompts: chance = 1/10 -> 10 expected tokens.
        for _ in 0..8 {
            assert!(lookup_any(&mut cache, &prompt_b).is_none());
        }
        assert!((cache.least_expected_tokens().unwrap() - 10.0).abs() < 1e-9);
    }

    #[test]
    fn valuation_propagates_subtree_chance_and_transfers_recency_on_leaf_eviction() {
        let mut cache = PrefixCache::new(capacity(8));
        // Build one active conversation chain: U (1000) -> P (1100) -> T (1150).
        let conv = text(1200, "conv");
        let other = text(200, "other");
        assert!(retain(&mut cache, &conv, 1000, rows(0..1000)));
        // Age U across 10 unrelated lookups so U alone would look stale (1/12).
        for _ in 0..10 {
            let _ = lookup_any(&mut cache, &other);
        }
        assert!(retain(&mut cache, &conv, 1100, rows(0..1100)));
        assert!(retain(&mut cache, &conv, 1150, rows(0..1150)));

        let val = cache.valuation().expect("valuation present");
        // Single-entry leaf worth is only 50 * 0.5 = 25 tokens,
        // while shared HistoryState inherits T's fresh 0.5 chance across all 1150 tokens!
        assert!((val.entry_expected_tokens - 25.0).abs() < 1e-9);
        assert!((val.min_history_chance - 0.5).abs() < 1e-9);
        assert_eq!(val.total_history_tokens, 1150);
        assert_eq!(val.min_history_path_tokens, 1150);

        // Add an older disjoint cold session: min_history_chance drops to the
        // cold session's decayed probability while min_history_path_tokens reflects
        // the cold session's smaller root path.
        let mut mixed = PrefixCache::new(capacity(8));
        let cold = text(200, "stale-session");
        assert!(retain(&mut mixed, &cold, 200, rows(0..200)));
        for _ in 0..20 {
            let _ = lookup_any(&mut mixed, &other);
        }
        assert!(retain(&mut mixed, &conv, 1000, rows(0..1000)));
        let v_mixed = mixed.valuation().expect("mixed valuation");
        assert!((v_mixed.min_history_chance - (1.0 / 22.0)).abs() < 1e-9);
        assert_eq!(v_mixed.min_history_path_tokens, 200);
        // Evicting Cold Session immediately restores min_history_chance to 0.5!
        assert!(mixed.evict_one(&BTreeSet::new()));
        let v_after = mixed.valuation().expect("after cold eviction");
        assert!((v_after.min_history_chance - 0.5).abs() < 1e-9);
        assert_eq!(v_after.total_history_tokens, 1000);

        // Evicting fresh leaves T and P transfers recency back to U so U
        // keeps chance == 0.5 instead of reverting to 1/12!
        assert!(cache.evict_one(&BTreeSet::new())); // drops T (50 tokens)
        assert!(cache.evict_one(&BTreeSet::new())); // drops P (100 tokens)
        assert_eq!(cache.len(), 1);
        let v_u = cache.valuation().expect("surviving U valuation");
        assert!((v_u.min_history_chance - 0.5).abs() < 1e-9);
        assert!((v_u.entry_expected_tokens - 500.0).abs() < 1e-9);
    }

    #[test]
    fn evict_one_excluding_protects_opening_entry_while_evicting_unheld_then_other_held() {
        let mut cache = PrefixCache::new(capacity(8));
        let opening = text(80, "opening");
        let other_held = text(200, "other-held");
        let unheld = text(300, "unheld");
        assert!(retain(&mut cache, &opening, 80, rows(0..80)));
        assert!(retain(&mut cache, &other_held, 200, rows(1000..1200)));
        assert!(retain(&mut cache, &unheld, 300, rows(2000..2300)));

        let opening_id = lookup_any(&mut cache, &opening).unwrap().id();
        let other_held_id = lookup_any(&mut cache, &other_held).unwrap().id();
        let held = BTreeSet::from([other_held_id]);

        // 1. Prefers unheld entry first even though `opening` has fewer tokens.
        assert!(cache.evict_one_excluding(&held, Some(opening_id)));
        assert_eq!(cache.len(), 2);
        assert!(cache.holds(opening.path(), 80));
        assert!(cache.holds(other_held.path(), 200));
        assert!(!cache.holds(unheld.path(), 300));

        // 2. Falls back to other `held` entry next, still protecting `opening_id`.
        assert!(cache.evict_one_excluding(&held, Some(opening_id)));
        assert_eq!(cache.len(), 1);
        assert!(cache.holds(opening.path(), 80));
        assert!(!cache.holds(other_held.path(), 200));

        // 3. Refuses to evict `opening_id` while it is protected.
        assert!(!cache.evict_one_excluding(&held, Some(opening_id)));
        assert_eq!(cache.len(), 1);

        // 4. Once unprotected (`None`), `evict_one` evicts it cleanly.
        assert!(cache.evict_one(&BTreeSet::from([opening_id])));
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn periodic_checkpoint_stride_aligns_to_prefill_pass() {
        assert_eq!(periodic_checkpoint_stride(0), PERIODIC_PREFIX_CHECKPOINT_STRIDE);
        assert_eq!(periodic_checkpoint_stride(1), PERIODIC_PREFIX_CHECKPOINT_STRIDE);
        // Resident 1-place chunks stay responsive at 2048.
        assert_eq!(periodic_checkpoint_stride(512), 2048);
        assert_eq!(periodic_checkpoint_stride(768), 2304);
        assert_eq!(periodic_checkpoint_stride(1024), 2048);
        assert_eq!(periodic_checkpoint_stride(1536), 3072);
        assert_eq!(periodic_checkpoint_stride(2048), 2048);
        assert_eq!(periodic_checkpoint_stride(3072), 3072);
        // Streamed MoE prompt-group passes (pass=8 -> 4096, pass=16 -> 8192).
        assert_eq!(periodic_checkpoint_stride(4096), 4096);
        assert_eq!(periodic_checkpoint_stride(8192), 8192);
    }

    #[test]
    fn plan_periodic_checkpoints_places_stride_points_and_respects_boundaries() {
        // 8192-token prompt with stride 2048 plans {2048, 4096, 6144}.
        let long = text(8192, "doc");
        let mut branches = BTreeSet::new();
        plan_periodic_checkpoints(&mut branches, long.path(), 0, 2048, |_| false);
        assert_eq!(branches, BTreeSet::from([2048, 4096, 6144]));

        // Prompt ending within MIN_BRANCH_GAIN of 6144 skips 6144.
        let near_end = text(6144 + MIN_BRANCH_GAIN - 1, "doc");
        let mut branches = BTreeSet::new();
        plan_periodic_checkpoints(&mut branches, near_end.path(), 0, 2048, |_| false);
        assert_eq!(branches, BTreeSet::from([2048, 4096]));

        // Streamed MoE pass=16 (stride=8192): 6.7K prompt fits in a single pass
        // with zero interior checkpoints; 27K prompt checkpoints at exact pass
        // boundaries {8192, 16384, 24576}.
        let short_streamed = text(6700, "qwen4");
        let mut branches = BTreeSet::new();
        plan_periodic_checkpoints(&mut branches, short_streamed.path(), 0, 8192, |_| false);
        assert!(branches.is_empty());

        let long_streamed = text(27_000, "qwen4");
        let mut branches = BTreeSet::new();
        plan_periodic_checkpoints(&mut branches, long_streamed.path(), 0, 8192, |_| false);
        assert_eq!(branches, BTreeSet::from([8192, 16384, 24576]));

        // Segment-relative stepping from `resumed` never splits a streamed pass:
        // resuming at 1500 with a 9500-token prompt (8000 remaining < 8192) plans
        // zero interior checkpoints; a 20000-token prompt checkpoints at
        // 1500 + 8192 = 9692 and 1500 + 16384 = 17884.
        let resumed_single = text(9500, "turn2");
        let mut branches = BTreeSet::new();
        plan_periodic_checkpoints(&mut branches, resumed_single.path(), 1500, 8192, |_| false);
        assert!(branches.is_empty());

        let resumed_multi = text(20_000, "turn2");
        let mut branches = BTreeSet::new();
        plan_periodic_checkpoints(&mut branches, resumed_multi.path(), 1500, 8192, |_| false);
        assert_eq!(branches, BTreeSet::from([9692, 17884]));

        // Segment-relative stepping across declared `cache_points` never splits a
        // pass after a system-prompt boundary (e.g. declared 500 -> 8692, 16884)
        // and respects `holds` and `MIN_BRANCH_GAIN`.
        let with_sys = text(20_500, "chat");
        let mut branches = BTreeSet::from([500]);
        plan_periodic_checkpoints(&mut branches, with_sys.path(), 0, 8192, |_| false);
        assert_eq!(branches, BTreeSet::from([500, 8692, 16884]));

        // Respects `resumed`, already-held checkpoints, and segment bounds:
        // segment [2048, 4050] has length 2002 < 2048 (skipped); segment
        // [4050, 8192] steps to 4050 + 2048 = 6098, which is skipped when held.
        let mut branches = BTreeSet::from([4050]);
        plan_periodic_checkpoints(&mut branches, long.path(), 2048, 2048, |p| p == 6098);
        assert_eq!(branches, BTreeSet::from([4050]));

        // Skips points inside an indivisible media span (`!exact_boundary`).
        let with_media = Owned {
            prompt: (0..6000).map(TokenId).collect(),
            generated: Vec::new(),
            layout: InputLayout::new(
                6000,
                vec![InputSpan {
                    start: 2000,
                    end: 2100,
                    identity: "img".into(),
                    boundaries: BoundaryRule::Indivisible,
                    language_history: false,
                }],
            )
            .unwrap(),
            coordinates: PromptCoordinates::linear(6000).unwrap(),
        };
        let mut branches = BTreeSet::new();
        plan_periodic_checkpoints(&mut branches, with_media.path(), 0, 2048, |_| false);
        assert_eq!(branches, BTreeSet::from([4096]));
    }

    #[test]
    fn mongrelkv_prefix_cache_isolation_blocks_standard_and_spoofed_salt_hits() {
        let mut cache: PrefixCache<Rows> = PrefixCache::new(PrefixCacheCapacity {
            max_entries: 16,
            workload_state_bytes: u64::MAX,
        });
        let prompt = text(256, "shared-prompt");
        let salt_tenant_a: Arc<str> = Arc::from(
            "mongrelkv:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        );
        let salt_tenant_b: Arc<str> = Arc::from(
            "mongrelkv:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        );
        let escaped_spoof: Arc<str> = Arc::from(
            magnitude_state::mongrelkv::sanitize_standard_cache_salt(Some(
                salt_tenant_a.to_string(),
            ))
            .unwrap(),
        );
        assert!(escaped_spoof.starts_with("standard:mongrelkv:"));

        assert!(
            cache
                .retain(
                    prompt.within(&salt_tenant_a),
                    128,
                    CachePoint::Branch,
                    rows(0..128),
                    MethodCheckpoint::Plain,
                )
                .unwrap()
                .inserted()
        );

        // 1. Same tenant/page salt hits cleanly.
        let hit = cache
            .lookup(prompt.within(&salt_tenant_a), 256)
            .unwrap()
            .expect("identical MongrelKV isolation salt must hit");
        assert_eq!(hit.position(), 128);

        // 2. Standard unpartitioned request MUST NOT hit MongrelKV-isolated blocks.
        assert!(cache.lookup(prompt.path(), 256).unwrap().is_none());

        // 3. Standard caller trying to spoof `mongrelkv:<sha256>` (escaped to `standard:...`)
        //    MUST NOT hit MongrelKV-isolated blocks.
        assert!(
            cache
                .lookup(prompt.within(&escaped_spoof), 256)
                .unwrap()
                .is_none()
        );

        // 4. Different tenant/page salt MUST NOT hit tenant A's blocks.
        assert!(
            cache
                .lookup(prompt.within(&salt_tenant_b), 256)
                .unwrap()
                .is_none()
        );
    }
}

#[cfg(test)]
thread_local! {
    static PREFIX_KEY_COMPARISONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PREFIX_SHARED_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
