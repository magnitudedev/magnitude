//! Pending (successor token, predecessor feature) pairs for a speculative head.
//!
//! A generation forks its method before every target transition. A single
//! growing contiguous buffer therefore cannot be mutated exclusively, even
//! when no client has retained a checkpoint. Store the pending rows as a
//! forest of immutable power-of-two groups of short blocks. Appending joins
//! equal-height neighbours by reference. A fork copies only the roots;
//! splitting descends one boundary path and copies at most one short block.
//! Only the head transaction's entered rows are made contiguous.
use super::{FeatureRows, TokenId};
use std::mem::size_of;
use std::sync::{Arc, OnceLock};

const MAX_BLOCK_BYTES: usize = 256 * 1024;
const MAX_BLOCK_ROWS: usize = 64;

#[cfg(test)]
std::thread_local! {
    static FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCE.with(|f| f.get()) { return on; }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MAGNITUDE_MESH_SEGMENTED_PRIMING")
        .as_deref() == Some(std::ffi::OsStr::new("1")))
}

#[derive(Clone)]
struct Leaf {
    tokens: Vec<TokenId>,
    features: FeatureRows,
}

impl Leaf {
    fn part(&self, start: usize, rows: usize) -> Result<Self, String> {
        let features = self.features.slice(start, rows).map_err(|e| e.to_string())?;
        Ok(Self { tokens: self.tokens[start..start + rows].to_vec(), features })
    }

    fn bytes(&self) -> usize {
        self.features.bytes().len()
            .saturating_add(self.tokens.capacity().saturating_mul(size_of::<TokenId>()))
    }
}

type Link = Arc<Block>;

struct Block {
    rows: usize,
    height: usize,
    bytes: usize,
    content: Content,
}

enum Content {
    Leaf(Leaf),
    Pair(Link, Link),
}

// FeatureRows stores exactly one Arc<[u8]> in this build. Charge strong
// and weak counters and conservative tail padding on both Arc allocations,
// and count each shared subtree in full for each retained checkpoint.
const ARC_OVERHEAD: usize = 2 * size_of::<usize>() + size_of::<usize>() - 1;
const BLOCK_COST: usize = size_of::<Block>() + ARC_OVERHEAD;

impl Block {
    fn leaf(leaf: Leaf) -> Link {
        // Include the feature Arc counters as well as the block's own
        // header and the actual vector capacities. Count shared allocations
        // in every checkpoint conservatively, never by visible suffix alone.
        let bytes = leaf.bytes().saturating_add(BLOCK_COST + ARC_OVERHEAD);
        Arc::new(Self { rows: leaf.tokens.len(), height: 0, bytes, content: Content::Leaf(leaf) })
    }

    fn join(left: Link, right: Link) -> Link {
        debug_assert_eq!(left.height, right.height);
        Arc::new(Self {
            rows: left.rows + right.rows,
            height: left.height + 1,
            bytes: left.bytes.saturating_add(right.bytes).saturating_add(BLOCK_COST),
            content: Content::Pair(left, right),
        })
    }

    fn last(&self) -> Option<&TokenId> {
        match &self.content {
            Content::Leaf(leaf) => leaf.tokens.last(),
            Content::Pair(_, right) => right.last(),
        }
    }

    fn visit<'a>(&'a self, f: &mut impl FnMut(&'a Leaf)) {
        match &self.content {
            Content::Leaf(leaf) => f(leaf),
            Content::Pair(left, right) => { left.visit(f); right.visit(f); }
        }
    }

    fn split(root: Link, count: usize, head: &mut Forest, tail: &mut Forest) -> Result<(), String> {
        if count == 0 { tail.push(root); return Ok(()); }
        if count == root.rows { head.push(root); return Ok(()); }
        match &root.content {
            Content::Leaf(rows) => {
                head.push(Self::leaf(rows.part(0, count)?));
                tail.push(Self::leaf(rows.part(count, root.rows - count)?));
            }
            Content::Pair(left, right) if count < left.rows => {
                Self::split(left.clone(), count, head, tail)?;
                tail.push(right.clone());
            }
            Content::Pair(left, right) => {
                head.push(left.clone());
                Self::split(right.clone(), count - left.rows, head, tail)?;
            }
        }
        Ok(())
    }
}

#[derive(Clone)]
struct Forest {
    roots: Vec<Link>,
    width: usize,
    rows: usize,
}

impl Forest {
    fn new(width: usize) -> Self { Self { roots: Vec::new(), width, rows: 0 } }

    fn push(&mut self, mut root: Link) {
        self.rows += root.rows;
        while self.roots.last().is_some_and(|last| last.height == root.height) {
            root = Block::join(self.roots.pop().expect("matching root"), root);
        }
        self.roots.push(root);
    }

    fn append(&mut self, leaf: Leaf) -> Result<(), String> {
        if self.width != leaf.features.row_bytes() {
            return Err("drafter feature row widths differ".into());
        }
        let count = leaf.tokens.len();
        let total = self.rows.checked_add(count).ok_or("drafter row count overflow")?;
        total.checked_mul(self.width).ok_or("drafter feature size overflow")?;
        let limit = (MAX_BLOCK_BYTES / self.width).clamp(1, MAX_BLOCK_ROWS);
        // An arbitrary small view of a much larger buffer or vector should
        // not extend the lifetime of that entire allocation.
        if count <= limit && leaf.tokens.capacity() <= MAX_BLOCK_ROWS
        {
            self.push(Block::leaf(leaf));
        } else {
            for first in (0..count).step_by(limit) {
                self.push(Block::leaf(leaf.part(first, (count - first).min(limit))?));
            }
        }
        Ok(())
    }

    fn split(self, mut count: usize) -> Result<(Self, Self), String> {
        let mut head = Self::new(self.width);
        let mut tail = Self::new(self.width);
        for root in self.roots {
            let take = count.min(root.rows);
            Block::split(root, take, &mut head, &mut tail)?;
            count -= take;
        }
        Ok((head, tail))
    }

    fn bytes(&self) -> usize {
        self.roots.iter().fold(self.roots.capacity().saturating_mul(size_of::<Link>()),
            |sum, root| sum.saturating_add(root.bytes))
    }

    fn into_parts(self) -> Result<(Vec<TokenId>, FeatureRows), String> {
        if let [root] = self.roots.as_slice() {
            if let Content::Leaf(leaf) = &root.content {
                return Ok((leaf.tokens.clone(), leaf.features.clone()));
            }
        }
        let mut tokens = Vec::with_capacity(self.rows);
        let mut bytes = Vec::with_capacity(self.rows * self.width);
        for root in self.roots {
            root.visit(&mut |leaf| {
                tokens.extend_from_slice(&leaf.tokens);
                bytes.extend_from_slice(leaf.features.bytes());
            });
        }
        let features = FeatureRows::new(bytes.into(), self.rows).map_err(|e| e.to_string())?;
        Ok((tokens, features))
    }
}

#[derive(Clone)]
enum Storage {
    Flat(Leaf),
    Blocks(Forest),
}

#[derive(Clone)]
pub(crate) struct PendingRows(Storage);

impl PendingRows {
    pub(crate) fn len(&self) -> usize {
        match &self.0 {
            Storage::Flat(leaf) => leaf.tokens.len(),
            Storage::Blocks(blocks) => blocks.rows,
        }
    }

    pub(crate) fn last(&self) -> Option<&TokenId> {
        match &self.0 {
            Storage::Flat(leaf) => leaf.tokens.last(),
            Storage::Blocks(blocks) => blocks.roots.last()?.last(),
        }
    }

    pub(crate) fn host_bytes(&self) -> usize {
        match &self.0 {
            Storage::Flat(leaf) => leaf.features.bytes().len(),
            // Includes the in-place forest, root vector capacity, Arc nodes,
            // feature buffers, token capacities and allocation metadata.
            Storage::Blocks(blocks) => blocks.bytes().saturating_add(size_of::<Self>()),
        }
    }

    pub(crate) fn joined(pending: Option<Self>, tokens: Vec<TokenId>, features: FeatureRows) -> Result<Self, String> {
        Self::append(pending, tokens, features, false)
    }

    pub(crate) fn joined_for_prefill(pending: Option<Self>, tokens: Vec<TokenId>, features: FeatureRows) -> Result<Self, String> {
        Self::append(pending, tokens, features, enabled())
    }

    fn append(pending: Option<Self>, tokens: Vec<TokenId>, features: FeatureRows, segmented: bool) -> Result<Self, String> {
        if tokens.len() != features.rows() {
            return Err("drafter pairs differ from their feature rows".into());
        }
        let leaf = Leaf { tokens, features };
        if segmented || matches!(&pending, Some(Self(Storage::Blocks(_)))) {
            let mut blocks = match pending {
                Some(Self(Storage::Blocks(blocks))) => blocks,
                Some(Self(Storage::Flat(first))) => {
                    let mut blocks = Forest::new(first.features.row_bytes());
                    blocks.append(first)?;
                    blocks
                }
                None => Forest::new(leaf.features.row_bytes()),
            };
            blocks.append(leaf)?;
            return Ok(Self(Storage::Blocks(blocks)));
        }
        // The original contiguous representation remains the default.
        let Some(Self(Storage::Flat(mut rows))) = pending else { return Ok(Self(Storage::Flat(leaf))); };
        rows.features = rows.features.concat(&leaf.features).map_err(|error| error.to_string())?;
        rows.tokens.extend(leaf.tokens);
        Ok(Self(Storage::Flat(rows)))
    }

    pub(crate) fn into_parts(self) -> Result<(Vec<TokenId>, FeatureRows), String> {
        match self.0 {
            Storage::Flat(leaf) => Ok((leaf.tokens, leaf.features)),
            Storage::Blocks(blocks) => blocks.into_parts(),
        }
    }

    pub(crate) fn opened(self) -> (Option<Self>, FeatureRows) {
        let last = self.len() - 1;
        let (rest, anchor) = if last == 0 { (None, self) } else {
            let (rest, tail) = self.split_prefix(last).expect("pending row shape");
            (Some(rest), tail.expect("one remaining anchor"))
        };
        let (_, open) = anchor.into_parts().expect("single pending anchor");
        (rest, open)
    }

    pub(crate) fn split_prefix(self, count: usize) -> Result<(Self, Option<Self>), String> {
        if count == 0 || count > self.len() {
            return Err("invalid pending-row split boundary".into());
        }
        if count == self.len() { return Ok((self, None)); }
        match self.0 {
            Storage::Flat(rows) => {
                let head = rows.part(0, count)?;
                let rest = rows.tokens.len() - count;
                let tail = rows.part(count, rest)?;
                Ok((Self(Storage::Flat(head)), Some(Self(Storage::Flat(tail)))))
            }
            Storage::Blocks(blocks) => {
                let (head, tail) = blocks.split(count)?;
                Ok((Self(Storage::Blocks(head)), Some(Self(Storage::Blocks(tail)))))
            }
        }
    }

    fn leaves(&self) -> Vec<&Leaf> {
        match &self.0 {
            Storage::Flat(leaf) => vec![leaf],
            Storage::Blocks(blocks) => {
                let mut leaves = Vec::new();
                for root in &blocks.roots { root.visit(&mut |leaf| leaves.push(leaf)); }
                leaves
            }
        }
    }
}

impl PartialEq for PendingRows {
    fn eq(&self, other: &Self) -> bool {
        if self.len() != other.len() { return false; }
        match (&self.0, &other.0) {
            (Storage::Flat(a), Storage::Flat(b)) => return a.tokens == b.tokens && a.features == b.features,
            (Storage::Blocks(a), Storage::Blocks(b)) if a.roots.len() == b.roots.len()
                && a.roots.iter().zip(&b.roots).all(|(x,y)| Arc::ptr_eq(x,y)) => return true,
            _ => {}
        }
        let left = self.leaves();
        let right = other.leaves();
        left.iter().flat_map(|l| l.tokens.iter()).eq(right.iter().flat_map(|l| l.tokens.iter()))
            && left.iter().flat_map(|l| l.features.bytes().iter())
                .eq(right.iter().flat_map(|l| l.features.bytes().iter()))
    }
}

impl Eq for PendingRows {}

impl std::fmt::Debug for PendingRows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingRows").field("rows", &self.len()).finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FeatureReader, FeatureRef, Method, MethodCheckpoint, Mtp, Operation, RequestId};
    use crate::method::DraftTail;
    use magnitude_executor::{FeatureSpan, ResourceDomainId};

    // No process-global environment mutation, including in parallel test runs.
    struct Forced(Option<bool>);
    impl Drop for Forced {
        fn drop(&mut self) { FORCE.with(|f| f.set(self.0)); }
    }
    fn force(on: bool) -> Forced { Forced(FORCE.with(|f| f.replace(Some(on)))) }

    fn part(start: usize, count: usize, width: usize) -> (Vec<TokenId>, FeatureRows) {
        let tokens: Vec<_> = (start..start+count).map(|i| TokenId(i as u32)).collect();
        let bytes: Vec<_> = (0..count*width).map(|i| ((start * width + i) % 251) as u8).collect();
        (tokens, FeatureRows::new(bytes.into(), count).unwrap())
    }

    // Exercise the real method clone taken by Generation before each
    // transition. A prior state AND a retained checkpoint are still live.
    fn run_method(segmented: bool) -> (MethodCheckpoint, Operation) {
        let _guard = force(segmented);
        struct Reader(usize);
        impl FeatureReader for Reader {
            fn read(&mut self, span: &FeatureSpan) -> Result<FeatureRows, String> {
                Ok(part(self.0 + span.start, span.count, 8).1)
            }
        }
        let domain = ResourceDomainId::new("r40-priming").unwrap();
        let method = Mtp::new("r40-priming", 3).unwrap().with_deferred_prefill_priming(19);
        let mut state = method.create(None).unwrap();
        let mut saved = None;
        for i in 0..128 {
            let before = state.checkpoint().unwrap();
            let mut next = state.fork_transition();
            let tokens = part(16*i, 16, 8).0;
            let features = FeatureRef::logical(domain.clone(), 16, 2).unwrap();
            let effects = next.prime(RequestId(8), &tokens, None, Some(features),
                16*(i+1), None, &mut Reader(16*i)).unwrap();
            assert!(effects.operations.is_empty());
            assert_eq!(state.checkpoint().unwrap(), before);
            state = next;
            if i == 43 {
                let cp = state.checkpoint().unwrap();
                state = method.create(Some(&cp)).unwrap();
                saved = Some(cp);
            }
        }
        let early = saved.unwrap();
        assert!(early.accounts_for(44 * 16));
        let cp = state.checkpoint().unwrap();
        assert!(cp.accounts_for(2048));
        if segmented {
            let pending = |x: &MethodCheckpoint| {
                let MethodCheckpoint::Mtp(d) = x else { panic!("MTP checkpoint") };
                let DraftTail::Trailing { pending: Some(rows), .. } = &d.tail else { panic!("pending") };
                let Storage::Blocks(f) = &rows.0 else { panic!("expected segmented checkpoint") };
                assert!(f.roots.len() <= 9);
                rows.leaves()[0].features.bytes().as_ptr()
            };
            assert_eq!(pending(&early), pending(&cp));
        }
        let mut restored = method.create(Some(&cp)).unwrap();
        assert_eq!(restored.checkpoint().unwrap(), cp);
        let effects = restored.prime(RequestId(8), &[TokenId(2048)], Some(TokenId(2049)),
            Some(FeatureRef::logical(domain, 1, 2).unwrap()), 2049, None, &mut Reader(2048)).unwrap();
        assert_eq!(effects.operations.len(), 1);
        let op = effects.operations.into_iter().next().unwrap();
        let Operation::Head { tokens, conditioning, position, .. } = &op else { panic!("priming head") };
        assert_eq!(*position, 0);
        assert_eq!(*tokens, part(1, 19, 8).0);
        assert_eq!(conditioning.host(), Some(&part(0, 19, 8).1));
        assert_eq!(state.checkpoint().unwrap(), cp);
        (cp, op)
    }

    #[test]
    fn mesh_r40_segmented_fork_transition_restores_same_pending_and_head_operation() {
        assert_eq!(run_method(true), run_method(false));
    }

    #[test]
    fn mesh_r40_segmented_splits_cross_blocks_and_drop_consumed_backing() {
        let _guard = force(true);
        let mut rows = None;
        for (start, count) in [(0, 23), (23, 177), (200, 1), (201, 617)] {
            let (tokens, features) = part(start, count, 2048);
            rows = Some(PendingRows::joined_for_prefill(rows, tokens, features).unwrap());
        }
        let all = rows.unwrap();
        let mut rest = all.clone();
        let mut done = 0;
        for count in [1, 15, 7, 100, 74, 4, 314, 302] {
            let (head, tail) = rest.split_prefix(count).unwrap();
            assert_eq!(head.into_parts().unwrap(), part(done, count, 2048));
            done += count;
            rest = tail.unwrap();
            assert_eq!(rest.len(), 818 - done);
        }
        assert_eq!(rest.len(), 1);
        assert!(rest.host_bytes() < 4096);
        assert_eq!(rest.last(), Some(&TokenId(817)));
        assert_eq!(rest.into_parts().unwrap(), part(817, 1, 2048));
        let (prefix, open) = all.clone().opened();
        assert_eq!(prefix.unwrap().into_parts().unwrap(), part(0, 817, 2048));
        assert_eq!(open, part(817, 1, 2048).1);
        assert_eq!(all.into_parts().unwrap(), part(0, 818, 2048));
    }

    #[test]
    fn mesh_r40_segmented_rejects_invalid_width_and_does_not_pin_overallocated_buffers() {
        let _guard = force(true);
        let mut tokens = Vec::with_capacity(1 << 18);
        tokens.resize(8, TokenId(3));
        let features = FeatureRows::new(vec![3u8; 8 * 64].into(), 8).unwrap();
        let rows = PendingRows::joined_for_prefill(None, tokens, features).unwrap();
        assert!(rows.host_bytes() >= 8 * 64 + 8 * size_of::<TokenId>());
        assert!(rows.host_bytes() < 4096);
        assert!(rows.clone().split_prefix(0).is_err());
        assert!(rows.clone().split_prefix(9).is_err());
        let (tokens, wrong_width) = part(0, 2, 32);
        assert!(PendingRows::joined_for_prefill(Some(rows.clone()), tokens, wrong_width).is_err());
        let one = part(0, 1, 64);
        assert!(PendingRows::joined_for_prefill(Some(rows.clone()), vec![], one.1).is_err());
        assert!(rows.split_prefix(8).unwrap().1.is_none());
        assert!(FeatureRows::new(Vec::<u8>::new().into(), 0).is_err());
        assert!(FeatureRows::new(vec![1u8, 2, 3].into(), 2).is_err());
    }

    #[test]
    fn mesh_r40_opt_in_is_limited_to_deferred_prefill_and_shared_continuations() {
        let make = |start: usize| part(start, 16, 32);
        let _guard = force(false);
        let (tokens, rows) = make(0);
        let flat = PendingRows::joined_for_prefill(None, tokens, rows).unwrap();
        assert!(matches!(&flat.0, Storage::Flat(_)));
        let _on = force(true);
        let (tokens, rows) = make(16);
        let plain = PendingRows::joined(Some(flat.clone()), tokens.clone(), rows.clone()).unwrap();
        assert!(matches!(&plain.0, Storage::Flat(_)));
        let split = PendingRows::joined_for_prefill(Some(flat), tokens, rows).unwrap();
        assert!(matches!(&split.0, Storage::Blocks(_)));
        assert_eq!(split, plain);
        let (tokens, rows) = make(32);
        let more = PendingRows::joined(Some(split.clone()), tokens, rows).unwrap();
        assert!(matches!(&more.0, Storage::Blocks(_)));
        assert_eq!(more.into_parts().unwrap(), part(0, 48, 32));
        assert_eq!(split.into_parts().unwrap(), part(0, 32, 32));
    }

    #[test]
    fn mesh_r40_long_prefix_fork_drain_and_divergent_successor_are_exact() {
        let _guard = force(true);
        // Model-length row count, narrow synthetic features for a CPU unit test.
        const N: usize = 131_072;
        let mut tail = None;
        for first in (0..N).step_by(16) {
            let (tokens, features) = part(first, 16, 3);
            tail = Some(PendingRows::joined_for_prefill(tail, tokens, features).unwrap());
        }
        let frozen = tail.unwrap();
        let Storage::Blocks(forest) = &frozen.0 else { panic!("expected blocks") };
        assert_eq!(forest.roots.len(), 1);
        let mut rest = frozen.clone();
        let mut start = 0;
        for count in [1, 15, 16, 17, 511, 4096, 65535, 60880] {
            let (head, next) = rest.split_prefix(count).unwrap();
            assert_eq!(head.into_parts().unwrap(), part(start, count, 3));
            start += count;
            rest = next.unwrap();
            assert_eq!(rest.len(), N - start);
        }
        assert_eq!(rest.into_parts().unwrap(), part(start, N-start, 3));
        let (prefix, open) = frozen.clone().opened();
        let prefix = prefix.unwrap();
        let old = PendingRows::joined_for_prefill(Some(prefix.clone()), vec![TokenId((N-1) as u32)], open.clone()).unwrap();
        let other = PendingRows::joined_for_prefill(Some(prefix), vec![TokenId(7)], open).unwrap();
        assert_eq!(old, frozen);
        assert_ne!(other, frozen);
        assert_eq!(other.last(), Some(&TokenId(7)));
        assert_eq!(frozen.into_parts().unwrap(), part(0, N, 3));
    }

    #[test]
    fn mesh_r40_qwen_row_width_and_checkpoint_metadata_are_charged() {
        let _guard = force(true);
        let width = 40_960;
        let (tokens, features) = part(0, 33, width);
        let rows = PendingRows::joined_for_prefill(None, tokens, features).unwrap();
        let Storage::Blocks(tree) = &rows.0 else { panic!("expected blocks") };
        let leaves = rows.leaves();
        // 256 KiB permits six Qwen feature rows per leaf.
        assert_eq!(leaves.len(), 6);
        assert!(leaves.iter().all(|l| l.features.bytes().len() <= MAX_BLOCK_BYTES));
        let nodes = 2 * leaves.len() - tree.roots.len();
        let min_charge = 33 * width
            + leaves.iter().map(|leaf| leaf.tokens.capacity() * size_of::<TokenId>()).sum::<usize>()
            + tree.roots.capacity() * size_of::<Link>()
            + nodes * size_of::<Block>()
            + (nodes + leaves.len()) * 2 * size_of::<usize>()
            + size_of::<PendingRows>();
        assert!(rows.host_bytes() >= min_charge);
        let snapshot = MethodCheckpoint::Mtp(crate::method::DraftCheckpoint {
            position: 0, skipped: 0,
            tail: DraftTail::Trailing { pending: Some(rows.clone()), open: None },
        });
        assert_eq!(snapshot.retained_bytes(), rows.clone().host_bytes() as u64);
        // Cloning the roots may shrink a Vec's spare capacity.
        let slack = (tree.roots.capacity() - tree.roots.len()) * size_of::<Link>();
        assert!(snapshot.retained_bytes() >= (min_charge - slack) as u64);
        for split in [1, 5, 6, 7, 16, 31, 32] {
            let (head, tail) = rows.clone().split_prefix(split).unwrap();
            assert_eq!(head.into_parts().unwrap(), part(0, split, width));
            assert_eq!(tail.unwrap().into_parts().unwrap(), part(split, 33 - split, width));
        }
        assert_eq!(rows.into_parts().unwrap(), part(0, 33, width));
    }
}
