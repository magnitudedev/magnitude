//! Per-layer expert membership. This stores no ranks or reuse scores.
//! All iterators yield increasing local expert IDs, including at word boundaries.
use std::collections::BTreeSet;

#[derive(Debug)]
pub(super) enum Membership {
    Tree(BTreeSet<usize>),
    Bits { words: Box<[u64]>, count: usize },
}

impl Membership {
    pub(super) fn new(experts: usize, indexed: bool) -> Self {
        // Bound dense storage to 8 KiB per set even for sparse or synthetic models.
        if indexed && experts <= 65536 {
            Self::Bits { words: vec![0; experts.div_ceil(64)].into_boxed_slice(), count: 0 }
        } else {
            Self::Tree(BTreeSet::new())
        }
    }

    #[inline]
    pub(super) fn contains(&self, &id: &usize) -> bool {
        match self {
            Self::Bits { words, .. } => words.get(id / 64).is_some_and(|w| w & (1u64 << (id % 64)) != 0),
            Self::Tree(tree) => tree.contains(&id),
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        match self {
            Self::Bits { count, .. } => *count == 0,
            Self::Tree(tree) => tree.is_empty(),
        }
    }

    /// Directory::settle stirs only on a *gain*, even when removal succeeds.
    #[inline]
    pub(super) fn keep(&mut self, id: usize, member: bool) -> bool {
        match self {
            Self::Bits { words, count } => {
                // IDs originate in this layer's bank, validated against its expert count.
                let word = &mut words[id / 64];
                let mask = 1u64 << (id % 64);
                let old = (*word & mask) != 0;
                if old == member {
                    return false;
                }
                *word ^= mask;
                if member { *count += 1; } else { *count -= 1; }
                member
            }
            Self::Tree(tree) if member => tree.insert(id),
            Self::Tree(tree) => { tree.remove(&id); false }
        }
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        let (words, tree): (&[u64], _) = match self {
            Self::Bits { words, .. } => (words.as_ref(), None),
            Self::Tree(tree) => (&[], Some(tree)),
        };
        let bits = words.iter().enumerate().flat_map(|(i, &word)| {
            let mut rest = word;
            std::iter::from_fn(move || {
                if rest == 0 { return None; }
                let id = 64 * i + rest.trailing_zeros() as usize;
                rest &= rest - 1;
                Some(id)
            })
        });
        bits.chain(tree.into_iter().flatten().copied())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_r45_membership_boundaries_match_sorted_tree() {
        for n in [0, 1, 63, 64, 65, 129, 512, 65536, 65537] {
            let mut q = Membership::new(n, true);
            let mut reference = BTreeSet::new();
            assert_eq!(matches!(q, Membership::Bits { .. }), n <= 65536);
            assert!(q.is_empty() && !q.contains(&n));
            for id in (0..n).rev().step_by(3) {
                assert!(q.keep(id, true));
                assert!(!q.keep(id, true));
                reference.insert(id);
            }
            assert_eq!(q.iter().collect::<Vec<_>>(), reference.iter().copied().collect::<Vec<_>>());
            for id in 0..n {
                assert_eq!(q.contains(&id), reference.contains(&id));
                assert!(!q.keep(id, false));
                assert!(!q.keep(id, false));
            }
            assert!(q.is_empty() && q.iter().next().is_none());
        }
    }

    #[test]
    fn mesh_r45_membership_stir_and_order_after_mixed_updates() {
        let mut a = Membership::new(512, false);
        let mut b = Membership::new(512, true);
        let mut state = 17u64;
        for step in 0..20000 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let id = ((state >> 32) % 512) as usize;
            let keep = state >> 62 != 0;
            assert_eq!(a.keep(id, keep), b.keep(id, keep));
            assert_eq!(a.contains(&id), b.contains(&id));
            assert_eq!(a.is_empty(), b.is_empty());
            if step % 47 == 0 { assert!(a.iter().eq(b.iter())); }
        }
        assert!(a.iter().eq(b.iter()));
    }
}
