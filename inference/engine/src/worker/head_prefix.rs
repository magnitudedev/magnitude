//! Exact text-MTP checkpoints owned by the existing mesh PrefixCache.
//! The target, head and method are inserted, forked and evicted together.
//! Only completed target rounds are shareable; no output or sampling state
//! is shared. A parked request always keeps its original independent leases.
use super::{CachePoint, Generation, MethodCheckpoint, PrefixCache, PrefixPath, RequestId, ShardedRequest};
use magnitude_generation::MethodChoice;
use magnitude_scheduler::prefix_cache::PrefixState;
use magnitude_state::{MeshCheckpoint, MeshSequenceState, SequenceState, StateCheckpoint};
use std::cell::Cell;
use std::collections::{BTreeSet, VecDeque};
use std::rc::Rc;
use std::sync::OnceLock;

pub(super) fn long_text(prompt_tokens: usize) -> bool {
    prompt_tokens >= 1024
}

pub(super) fn minimum_shared(limit: usize) -> usize {
    limit.max(512)
}

#[test]
fn mesh_r35_prefix_limits_are_inclusive_and_respect_the_native_floor() {
    assert!(!long_text(126));
    assert!(!long_text(1023));
    assert!(long_text(1024));
    assert!(long_text(131072));
    assert_eq!(minimum_shared(16), 512);
    assert_eq!(minimum_shared(512), 512);
    assert_eq!(minimum_shared(1024), 1024);
}

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MAGNITUDE_MESH_HEAD_PREFIX")
        .as_deref() == Some(std::ffi::OsStr::new("1")))
}

// Deferred priming can have a substantial pending host tail. Bound what
// the cache itself pins, including an allowance for token and coordinate
// keys, committed-token history and pending token IDs. The same charges
// count towards release_beyond_workload. No second prefix index or LRU.
const HOST_LIMIT: u64 = 256 * 1024 * 1024;

#[derive(Default)]
pub(super) struct Budget(Rc<Cell<u64>>);

struct Charge {
    ledger: Rc<Cell<u64>>,
    bytes: u64,
}

impl Drop for Charge {
    fn drop(&mut self) {
        self.ledger.set(self.ledger.get() - self.bytes);
    }
}

impl Budget {
    fn reserve(&self, bytes: u64, limit: u64) -> Option<Charge> {
        let total = self.0.get().checked_add(bytes)?;
        if total > HOST_LIMIT.min(limit) { return None; }
        self.0.set(total);
        Some(Charge { ledger: self.0.clone(), bytes })
    }
}

pub(super) struct Checkpoint {
    target: MeshCheckpoint,
    head: Option<(StateCheckpoint, Charge)>,
}

impl PrefixState for Checkpoint {
    fn forkable_at(&self, bound: usize) -> Option<usize> {
        if self.head.is_some() {
            let end = self.target.position();
            return (bound >= end).then_some(end);
        }
        self.target.forkable_at(bound)
    }
}

// A deferred MTP head may trail the target. Its physical position must
// match the method's entered rows, NOT target length. The tail and skipped
// rows must account for the exact remaining distance.
fn aligned(method: &MethodCheckpoint, target: usize, head: usize) -> bool {
    matches!(method, MethodCheckpoint::Mtp(draft) if draft.position() == head)
        && method.accounts_for(target)
}

impl Checkpoint {
    pub(super) fn plain(target: MeshCheckpoint) -> Self {
        Self { target, head: None }
    }

    pub(super) fn restore(
        &self, rows: usize, method: &MethodCheckpoint, generation: &mut Generation,
    ) -> Result<(MeshSequenceState, Option<SequenceState>), String> {
        let (target, head) = match (&self.head, method) {
            (None, MethodCheckpoint::Plain) => (self.target.fork_at(rows)?, None),
            (Some((head, _)), MethodCheckpoint::Mtp(_))
                if rows == self.target.position() && self.target.rank_count() == 2
                    && aligned(method, rows, head.position()) => {
                (self.target.fork(), Some(head.fork()))
            }
            _ => return Err("incompatible mesh and head prefix positions".into()),
        };
        // Last fallible step. resume_at validates this request's method,
        // successor, replay bound and layout before changing any counters.
        generation.resume_at(Some((rows, method)))?;
        Ok((target, head))
    }
}

struct Pair {
    target: MeshCheckpoint,
    head: StateCheckpoint,
    method: MethodCheckpoint,
}

fn snapshot(req: &ShardedRequest) -> Result<Pair, String> {
    let target = req.seq.as_ref().ok_or("missing target")?;
    let head = req.head_seq.as_ref().ok_or("missing head")?;
    let g = req.generation.as_ref().ok_or("generation in flight")?;
    if !req.retain || target.rank_count() != 2 || target.position() != g.resident_position()
        || !matches!(g.method_choice(), MethodChoice::Mtp { .. }) || !g.layout().spans().is_empty()
        || !PrefixPath::of(g).exact_boundary(target.position())
    {
        return Err("invalid MTP retention boundary".into());
    }
    let method = g.method_checkpoint()?;
    if !aligned(&method, target.position(), head.position()) {
        return Err("MTP checkpoint does not account for target and head".into());
    }
    Ok(Pair { target: target.checkpoint(), head: head.checkpoint(), method })
}

// A branch carries all the recurrent states on both ranks, even when
// counting pending host bytes suggests that it is cheap. Retaining every
// answer and its almost-identical prompt evicts hot experts from both GPUs.
fn sparse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MAGNITUDE_MESH_SPARSE_PREFIX")
        .as_deref() == Some(std::ffi::OsStr::new("1")))
}

fn useful(point: CachePoint, rows: usize, prompt_len: usize) -> bool {
    match point {
        CachePoint::Terminal => false,
        CachePoint::PromptBoundary => rows >= 512 && prompt_len.saturating_sub(rows)==1,
        CachePoint::Branch => rows >= 256,
        CachePoint::UserBranch => rows >= 256,
    }
}

#[test]
fn mesh_r26_sparse_prefix_ignores_short_lived_recurrent_snapshots() {
    assert!(!useful(CachePoint::Terminal, 4700, 4400));
    assert!(!useful(CachePoint::PromptBoundary, 125, 126));
    assert!(!useful(CachePoint::UserBranch, 73, 4652));
    assert!(useful(CachePoint::Branch, 4613, 4652));
    assert!(useful(CachePoint::UserBranch, 867, 1176));
    assert!(useful(CachePoint::PromptBoundary, 4608, 4609));
}

pub(super) fn retain(
    cache: &mut PrefixCache<Checkpoint>, budget: &Budget, req: &ShardedRequest, point: CachePoint,
    held: impl Fn(&PrefixCache<Checkpoint>) -> BTreeSet<u64>,
    occupied: impl Fn() -> u64,
) -> Result<usize, String> {
    static ON: OnceLock<bool> = OnceLock::new();
    let replace = *ON.get_or_init(|| std::env::var_os("MAGNITUDE_MESH_PREFIX_REPLACE")
        .as_deref() == Some(std::ffi::OsStr::new("1")));
    retain_with_policy(cache, budget, req, point, held, occupied, replace)
}

fn retain_with_policy(
    cache: &mut PrefixCache<Checkpoint>, budget: &Budget, req: &ShardedRequest, point: CachePoint,
    held: impl Fn(&PrefixCache<Checkpoint>) -> BTreeSet<u64>,
    occupied: impl Fn() -> u64,
    replace: bool,
) -> Result<usize, String> {
    let g = req.generation();
    let rows = g.resident_position();
    if rows < cache.thresholds().min_prefix_hit || cache.max_entries() == 0 { return Ok(0); }
    // A known peer has already established a reusable branch. Avoid
    // pinning four extra end-of-prompt copies for a few differing tokens.
    if sparse() && (!useful(point,rows,g.prompt().len())
        || (point == CachePoint::PromptBoundary && req.last_head_checkpoint.get().is_some())) {
        return Ok(0);
    }
    let Pair { target, head, method } = snapshot(req)?;
    let bytes = method.retained_bytes().saturating_add((rows as u64).saturating_mul(32));
    let limit = HOST_LIMIT.min(cache.workload_state_bytes());
    let mut charge = budget.reserve(bytes, limit);
    let mut replaced = 0;
    if replace && charge.is_none() && point == CachePoint::Branch && rows >= 512
        && bytes <= limit && !cache.holds(PrefixPath::of(g), rows)
    {
        let mut protected = held(cache);
        protected.extend(req.source);
        protected.extend(req.last_head_checkpoint.get());
        let deficit = budget.0.get().saturating_sub(limit - bytes);
        replaced = cache.release_idle_for_charge(PrefixPath::of(g), &protected, deficit, |s| {
            s.head.as_ref().filter(|(_, c)| Rc::ptr_eq(&c.ledger, &budget.0))
                .map_or(0, |(_, c)| c.bytes)
        });
        if replaced > 0 {
            charge = budget.reserve(bytes, limit);
            tracing::info!(action = "replace_idle", request = req.id.0, rows, bytes,
                deficit, replaced, "mesh-head-prefix");
        }
    }
    let Some(charge) = charge else {
        tracing::info!(action = "host_limit", request = req.id.0, rows, bytes, "mesh-head-prefix");
        return Ok(replaced);
    };
    let head_store = head.store().clone();
    let head_rows = head.position();
    let state = Checkpoint { target, head: Some((head, charge)) };
    let result = cache.retain(PrefixPath::of(g), rows, point, state, method)?;
    if let Some(id) = result.id() {
        req.last_head_checkpoint.set(Some(id));
    }
    let released = if result.inserted() {
        let mut held = held(cache);
        let mut removed = cache.release_beyond_workload(&held, || occupied()
            .saturating_add(head_store.occupied_bytes()).saturating_add(budget.0.get()));
        if sparse() {
            if let Some(id) = result.id() { held.insert(id); }
            while cache.len() > 6 && cache.release_unspared(&held) { removed+=1; }
        }
        removed
    } else { 0 };
    tracing::info!(action = "retain", request = req.id.0, rows, head_rows, ?point, ?result, released,
        charged_host_bytes = budget.0.get(), "mesh-head-prefix");
    Ok(released + replaced)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Follow {
    leader: RequestId,
    end: usize,
}

type Queue = VecDeque<Box<ShardedRequest>>;

fn eligible(req: &ShardedRequest) -> bool {
    req.retain && req.head_seq.is_some() && req.sender.receiver_open()
        && req.output.is_empty() && !req.output.has_pending_finish()
        && req.generation.as_ref().is_some_and(|g| {
            g.is_resident() && matches!(g.method_choice(), MethodChoice::Mtp { .. })
                && !g.chains() && g.finish_reason().is_none() && g.generated().is_empty()
                && g.resident_position() < g.prompt().len().saturating_sub(1)
                && g.layout().spans().is_empty()
                && req.seq.as_ref().is_some_and(|s|
                    s.rank_count() == 2 && s.position() == g.resident_position())
        })
}

// Scan the full numerical identity once, at admission. No prefix matching
// in the scheduler's per-16-row loop. Only roots can accept followers.
pub(super) fn admit(req: &mut ShardedRequest, queue: &Queue, threshold: usize) {
    let g = req.generation();
    let start = g.resident_position();
    tracing::info!(action = if req.source.is_some() { "hit" } else { "miss" },
        request = req.id.0, rows = start, prompt = g.prompt().len(),
        head_rows = req.head_seq.as_ref().map_or(0, SequenceState::position), "mesh-head-prefix");
    if !eligible(req) { return; }
    let path = PrefixPath::of(g);
    let best = queue.iter().filter_map(|leader| {
        if leader.follow.is_some() || !eligible(leader) || leader.id == req.id { return None; }
        let peer = leader.generation();
        if g.method_choice() != peer.method_choice() || g.method_identity() != peer.method_identity() {
            return None;
        }
        let end = path.shared_with_prompt_of(PrefixPath::of(peer))
            .min(g.prompt().len() - 1).min(peer.prompt().len() - 1);
        let first = req.branches.first().copied().unwrap_or(end).min(end);
        if end < threshold || end <= start || first <= peer.resident_position()
            || !path.exact_boundary(end) || !PrefixPath::of(peer).exact_boundary(end)
        {
            return None;
        }
        Some((Follow { leader: leader.id, end }, peer.resident_position()))
    }).max_by_key(|(f, done)| (f.end, *done));
    if let Some((follow, _)) = best {
        tracing::info!(action = "follow", request = req.id.0, leader = follow.leader.0,
            from = start, rows = follow.end, "mesh-head-prefix");
        req.follow = Some(follow);
    }
}

// A follower's own branch point stops the leader as well. Repeat until
// reaching its individual divergence. No prompt's final row is skipped.
fn next(req: &ShardedRequest, leader: RequestId) -> Option<usize> {
    let Follow { leader: id, end } = req.follow?;
    if id != leader || !eligible(req) { return None; }
    Some(req.branches.first().copied().unwrap_or(end).min(end))
}

pub(super) fn waiting(req: &ShardedRequest, queue: &Queue) -> bool {
    let Some(follow) = req.follow else { return false; };
    let Some(stop) = next(req, follow.leader) else { return false; };
    queue.iter().any(|owner| owner.id == follow.leader && owner.follow.is_none()
        && eligible(owner) && owner.generation().resident_position() < stop)
}

pub(super) fn cap(req: &ShardedRequest, queue: &Queue, allowance: usize) -> usize {
    if !req.retain || req.head_seq.is_none() || !eligible(req) { return allowance; }
    let start = req.generation().resident_position();
    queue.iter().filter_map(|other| next(other, req.id))
        .filter(|&pos| pos > start).map(|pos| pos - start)
        .fold(allowance, usize::min)
}

pub(super) fn branch(req: &ShardedRequest, queue: &Queue, rows: usize) -> Option<CachePoint> {
    if !req.retain || req.head_seq.is_none() { return None; }
    let mut due = None;
    for other in queue {
        if next(other, req.id) != Some(rows) { continue; }
        if other.user_branch == Some(rows) { return Some(CachePoint::UserBranch); }
        due = Some(CachePoint::Branch);
    }
    due
}

pub(super) fn publish(req: &ShardedRequest, queue: &mut Queue) {
    let pos = req.generation().resident_position();
    if !queue.iter().any(|other| next(other, req.id) == Some(pos)) { return; }
    let state = snapshot(req);
    for other in queue {
        if next(other, req.id) != Some(pos) { continue; }
        // Never leave a failed or cancelled adoption waiting on a passed boundary.
        let Some(follow) = other.follow.take() else { continue; };
        let Ok(pair) = &state else { continue; };
        if !other.head_seq.as_ref().is_some_and(|head| head.belongs_to(pair.head.store())) {
            continue;
        }
        let g = other.generation.as_mut().expect("eligible follower");
        let before = g.resident_position();
        let target = pair.target.fork();
        let head = pair.head.fork();
        if !g.adopt_mesh_mtp_prefix(req.generation(), &pair.method) {
            tracing::info!(action = "fallback", request = other.id.0, rows = pos, "mesh-head-prefix");
            continue;
        }
        other.seq = Some(target);
        other.head_seq = Some(head);
        other.branches.retain(|&p| p > pos);
        other.prompt_boundary_retained = pos + 1 == g.prompt().len();
        other.last_head_checkpoint.set(req.last_head_checkpoint.get());
        if follow.end > pos { other.follow = Some(follow); }
        tracing::info!(action = "shared", request = other.id.0, leader = req.id.0, from = before,
            rows = pos, saved = pos - before, cached = g.detailed_usage().cached_tokens, "mesh-head-prefix");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{admit_sharded_prefix, PrefixCacheCapacity, PrefixRetention, PublicationQueue, TokenId};
    use magnitude_family_contracts::PreparedModelInput;
    use magnitude_generation::{DraftCheckpoint, EndOfGeneration, InputLayout, Mtp, Options,
        PrefixReuse, Sampling, Shaping};
    use magnitude_scheduler::publication::PublicationReceiver;
    use magnitude_state::{BankCapacity, MeshAdvanceResolution, MeshStateStore, OwnedAdvanceResolution,
        OwnedStateAdvance, StateStore, StoreBindings};
    use std::sync::Arc;

    #[test]
    fn mesh_r24_head_prefix_checks_both_positions_and_host_lifetime() {
        let method = MethodCheckpoint::Mtp(DraftCheckpoint::trailing_at(80));
        assert!(aligned(&method, 80, 80));
        assert!(!aligned(&method, 81, 80));
        assert!(!aligned(&method, 80, 79));
        assert!(!aligned(&MethodCheckpoint::Plain, 80, 80));
        let b = Budget::default();
        let a = b.reserve(19, 20).unwrap();
        assert!(b.reserve(2, 20).is_none());
        assert!(b.reserve(u64::MAX, u64::MAX).is_none());
        drop(a);
        assert_eq!(b.0.get(), 0);
        assert!(b.reserve(HOST_LIMIT + 1, u64::MAX).is_none());
    }

    // Real CPU state handles; no graph, model or CUDA is needed.
    fn store() -> (Rc<StateStore>, StoreBindings) {
        store_for(512)
    }

    fn store_for(limit: usize) -> (Rc<StateStore>, StoreBindings) {
        let devices = seismic::Devices::discover(&[]).unwrap();
        let (cpu, _) = seismic::testing::open_backend_tallied(
            &devices, seismic::BackendName::Cpu, Default::default()).unwrap();
        let charges = seismic::Charges::tally(&cpu);
        let pool = seismic::Pool::open(&seismic::PoolCharges::one(&charges),
            seismic::Contract::DeviceOnly, 65536, 1048576).unwrap();
        StateStore::new(&charges, pool, limit, limit, Vec::new(), Vec::new(),
            BankCapacity { active: 8, in_flight: 8, retained: 8 }).unwrap()
    }

    fn generation(split: usize) -> Generation {
        generation_for(129, split, 512)
    }

    fn generation_for(rows: usize, split: usize, limit: usize) -> Generation {
        let mut tokens = vec![TokenId(1); rows];
        tokens[split] = TokenId(2);
        let options = Options {
            vocabulary: 128, max_tokens: 8, context_limit: limit, output_capacity: 16,
            sampling: Sampling::Greedy, shaping: Shaping { temperature: 0.0, ..Shaping::default() },
            suppressed_tokens: BTreeSet::new(), stop_tokens: BTreeSet::new(),
            seed: 0, forced_quantum: 0, method: MethodChoice::Mtp { proposals: 3 },
            end_of_generation: EndOfGeneration::Stop, reasoning_budget: None,
        };
        Generation::new_with_method(tokens, InputLayout::new(rows, vec![]).unwrap(), options,
            None, Arc::new(Mtp::new("r24", 3).unwrap().with_deferred_prefill_priming(16))).unwrap()
    }

    fn request(mesh: &mut MeshStateStore, heads: &Rc<StateStore>, id: u64, split: usize,
        rows: usize, partition: &str) -> (Box<ShardedRequest>, PublicationReceiver)
    {
        request_for(mesh, heads, id, generation(split), rows, partition)
    }

    fn request_for(mesh: &mut MeshStateStore, heads: &Rc<StateStore>, id: u64, mut g: Generation,
        rows: usize, partition: &str) -> (Box<ShardedRequest>, PublicationReceiver)
    {
        g.set_prefix_reuse(PrefixReuse::Reusable { partition: Some(Arc::from(partition)) }).unwrap();
        let mut seq = mesh.create().unwrap();
        let mut head = heads.create().unwrap();
        if rows != 0 {
            let method = MethodCheckpoint::Mtp(DraftCheckpoint::trailing_at(rows));
            g.resume_at(Some((rows, &method))).unwrap();
            mesh.provision(&seq.demands(rows), 0).unwrap();
            let adv = mesh.prepare_advance(seq, rows).ok().unwrap();
            let MeshAdvanceResolution::Committed(next) = mesh.commit_all(adv).ok().unwrap()
                else { panic!("target advance") };
            seq = next;
            let adv = OwnedStateAdvance::begin(head, rows).ok().unwrap();
            let OwnedAdvanceResolution::Committed(next) = adv.commit(rows).ok().unwrap()
                else { panic!("head advance") };
            head = next;
        } else { g.resume_at(None).unwrap(); }
        let (mut sender, receiver) = PublicationQueue::bounded(16, |_| {}).unwrap();
        sender.began();
        let req = Box::new(ShardedRequest {
            id: RequestId(id), depth_history: Default::default(), generation: Some(g),
            input: PreparedModelInput::continuation_only(), encoded_vision: Default::default(),
            seq: Some(seq), head_seq: Some(head), sender, retirement: Some(receiver.retirement()),
            output: Default::default(), started_at: std::time::Instant::now(), first_token_at: None,
            retain: true, source: None, follow: None, last_head_checkpoint: Cell::new(None),
            branches: vec![], user_branch: None, prompt_boundary_retained: false,
        });
        (req, receiver)
    }

    #[test]
    fn mesh_r40_branch_replaces_idle_state_without_displacing_active_or_foreign_entries() {
        let mut mesh = MeshStateStore::new(vec![store_for(2048).1, store_for(2048).1]).unwrap();
        let (heads, _bindings) = store_for(2048);
        let mut cache = PrefixCache::new(PrefixCacheCapacity { max_entries: 4, workload_state_bytes: 70000 });
        let budget = Budget::default();
        let (old, _a) = request_for(&mut mesh, &heads, 1, generation_for(1484,1483,2048),1445,"docs");
        let (new, _b) = request_for(&mut mesh, &heads, 2, generation_for(1484,511,2048),1445,"docs");
        let (other, _c) = request_for(&mut mesh, &heads, 3, generation_for(1484,511,2048),1445,"other");
        let empty = |_: &PrefixCache<Checkpoint>| BTreeSet::new();
        let branch = CachePoint::Branch;
        let add = |cache: &mut PrefixCache<Checkpoint>, req: &ShardedRequest, point, enabled|
            retain_with_policy(cache,&budget,req,point,empty,|| 0,enabled).unwrap();
        assert_eq!(add(&mut cache,&old,branch,true),0);
        let used = budget.0.get();
        assert!(used > 35000 && used <= 70000);
        let id = old.last_head_checkpoint.get().unwrap();
        assert_eq!(add(&mut cache,&new,branch,false),0);
        assert_eq!(add(&mut cache,&new,CachePoint::PromptBoundary,true),0);
        assert_eq!(add(&mut cache,&other,branch,true),0);
        assert_eq!(add(&mut cache,&old,branch,true),0);
        assert_eq!(retain_with_policy(&mut cache,&budget,&new,branch,
            |_| BTreeSet::from([id]),|| 0,true).unwrap(),0);
        cache.begin_submitted(id).unwrap();
        assert_eq!(add(&mut cache,&new,branch,true),0);
        cache.end_submitted(id).unwrap();
        assert!(cache.holds(PrefixPath::of(old.generation()),1445));
        assert!(!cache.holds(PrefixPath::of(new.generation()),1445));
        assert_eq!(add(&mut cache,&new,branch,true),1);
        assert_eq!(cache.len(),1);
        assert_eq!(budget.0.get(),used);
        assert!(!cache.holds(PrefixPath::of(old.generation()),1445));
        assert!(cache.holds(PrefixPath::of(new.generation()),1445));
        assert_eq!(cache.deepest(PrefixPath::of(new.generation()),1484),1445);
        drop(cache);
        assert_eq!(budget.0.get(),0);
    }

    #[test]
    fn mesh_r40_incomplete_charge_plan_does_not_erase_an_idle_prefix() {
        let mut mesh = MeshStateStore::new(vec![store_for(2048).1, store_for(2048).1]).unwrap();
        let (heads, _bindings) = store_for(2048);
        let mut cache = PrefixCache::new(PrefixCacheCapacity { max_entries: 4, workload_state_bytes: 70000 });
        let budget = Budget::default();
        let (old, _a) = request_for(&mut mesh,&heads,1,generation_for(1484,1483,2048),600,"docs");
        let (new, _b) = request_for(&mut mesh,&heads,2,generation_for(1484,511,2048),1445,"docs");
        let _busy = budget.reserve(30000,70000).unwrap();
        for req in [&old, &new] {
            assert_eq!(retain_with_policy(&mut cache,&budget,req,CachePoint::Branch,
                |_| BTreeSet::new(),|| 0,true).unwrap(),0);
        }
        assert_eq!(cache.len(),1);
        assert!(cache.holds(PrefixPath::of(old.generation()),600));
        assert!(!cache.holds(PrefixPath::of(new.generation()),1445));
    }

    #[test]
    fn mesh_r24_head_prefix_forks_target_method_and_head_only_at_exact_compatible_boundary() {
        let mut mesh = MeshStateStore::new(vec![store().1, store().1]).unwrap();
        let (heads, _bindings) = store();
        let mut cache = PrefixCache::new(PrefixCacheCapacity { max_entries: 4, workload_state_bytes: 1 << 24 });
        let budget = Budget::default();
        let (first, _receiver) = request(&mut mesh, &heads, 1, 128, 80, "docs");
        retain(&mut cache, &budget, &first, CachePoint::Branch, |_| BTreeSet::new(), || 0).unwrap();
        assert_eq!(cache.len(), 1);
        let bytes = budget.0.get();
        assert!(bytes > 0);
        retain(&mut cache, &budget, &first, CachePoint::Branch, |_| BTreeSet::new(), || 0).unwrap();
        assert_eq!(budget.0.get(), bytes);
        for (split, salt, expected) in [(80, "docs", 80), (79, "docs", 0), (80, "other", 0)] {
            let mut g = generation(split);
            let plan = admit_sharded_prefix(&mut cache, &mut g,
                PrefixRetention::Retain { cache_points: vec![], user_branch: None, partition: Some(salt.into()) },
                4096, |_| BTreeSet::new(), || mesh.create().map_err(|e| e.to_string())).unwrap();
            assert_eq!(g.detailed_usage().cached_tokens, expected);
            assert_eq!(plan.seq.position(), expected);
            assert_eq!(plan.head.as_ref().map(SequenceState::position), (expected != 0).then_some(expected));
            if let Some(head) = plan.head {
                assert!(head.belongs_to(&heads));
                assert!(aligned(&g.method_checkpoint().unwrap(), expected, head.position()));
            }
        }
        assert!(cache.evict_one(&BTreeSet::new()));
        assert_eq!(budget.0.get(), 0);
    }

    #[test]
    fn mesh_r24_head_prefix_one_leader_multiple_splits_and_cancelled_leader_fallback() {
        let mut mesh = MeshStateStore::new(vec![store().1, store().1]).unwrap();
        let (heads, _bindings) = store();
        let (leader, _a) = request(&mut mesh, &heads, 1, 128, 70, "docs");
        let (mut b, _b) = request(&mut mesh, &heads, 2, 90, 64, "docs");
        let (mut c, _c) = request(&mut mesh, &heads, 3, 111, 0, "docs");
        let (mut d, _d) = request(&mut mesh, &heads, 4, 124, 0, "private");
        let mut owners = Queue::from([leader]);
        b.branches.push(75);
        for peer in [&mut b, &mut c, &mut d] { admit(peer, &owners, 64); }
        assert!(waiting(&b, &owners) && waiting(&c, &owners));
        assert!(!waiting(&d, &owners));
        let mut peers = Queue::from([b, c, d]);
        let leader = owners.pop_front().unwrap();
        assert_eq!(cap(&leader, &peers, 16), 5);
        assert!(!waiting(&peers[0], &owners));
        for (pos, expected) in [(75, [75, 0, 0]), (90, [90, 0, 0]), (111, [90, 111, 0])] {
            let (producer, _receiver) = request(&mut mesh, &heads, 1, 128, pos, "docs");
            publish(&producer, &mut peers);
            publish(&producer, &mut peers);
            for (r, want) in peers.iter().zip(expected) {
                assert_eq!(r.generation().detailed_usage().cached_tokens, want);
                assert_eq!(r.seq.as_ref().unwrap().position(), want);
                assert_eq!(r.head_seq.as_ref().unwrap().position(), want);
            }
        }
        assert!(peers.iter().all(|r| r.follow.is_none()));
    }

    #[test]
    fn mesh_r36_short_handbooks_bypass_prefix_retention() {
        let mut mesh = MeshStateStore::new(vec![store().1, store().1]).unwrap();
        let mut cache = PrefixCache::new(PrefixCacheCapacity { max_entries: 4, workload_state_bytes: 1 << 24 });
        for rows in 124..=126 {
            let mut g = generation_for(rows, rows - 1, 512);
            assert!(!long_text(g.prompt().len()));
            assert!(!useful(CachePoint::PromptBoundary, rows - 1, rows));
            let plan = admit_sharded_prefix(&mut cache, &mut g, PrefixRetention::Transient,
                4096, |_| BTreeSet::new(), || mesh.create().map_err(|e| e.to_string())).unwrap();
            assert!(!plan.retain && plan.source.is_none() && plan.head.is_none());
            assert_eq!(g.detailed_usage().cached_tokens, 0);
        }
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn mesh_r36_archive_followup_restores_target_and_draft_only_on_exact_prefix() {
        let mut mesh = MeshStateStore::new(vec![store_for(2048).1, store_for(2048).1]).unwrap();
        let (heads, _bindings) = store_for(2048);
        let mut cache = PrefixCache::new(PrefixCacheCapacity { max_entries: 4, workload_state_bytes: 1 << 24 });
        let budget = Budget::default();
        let (first, _receiver) = request_for(&mut mesh, &heads, 1,
            generation_for(1484, 1483, 2048), 1445, "archive");
        assert!(long_text(first.generation().prompt().len()));
        assert!(useful(CachePoint::Branch, 1445, 1484));
        retain(&mut cache, &budget, &first, CachePoint::Branch, |_| BTreeSet::new(), || 0).unwrap();
        assert_eq!(cache.len(), 1);
        for (split, partition, expected) in [(1445, "archive", 1445), (1444, "archive", 0), (1445, "other", 0)] {
            let mut g = generation_for(1502, split, 2048);
            let plan = admit_sharded_prefix(&mut cache, &mut g,
                PrefixRetention::Retain { cache_points: vec![], user_branch: None, partition: Some(partition.into()) },
                4096, |_| BTreeSet::new(), || mesh.create().map_err(|e| e.to_string())).unwrap();
            assert_eq!(g.detailed_usage().cached_tokens, expected);
            assert_eq!(plan.seq.position(), expected);
            assert_eq!(plan.head.as_ref().map(SequenceState::position), (expected != 0).then_some(expected));
            if let Some(head) = plan.head {
                assert_eq!(g.prompt().len() - expected, 57);
                assert!(head.belongs_to(&heads));
                assert!(aligned(&g.method_checkpoint().unwrap(), expected, head.position()));
            }
        }
        assert!(cache.evict_one(&BTreeSet::new()));
        assert_eq!(budget.0.get(), 0);
    }
}
