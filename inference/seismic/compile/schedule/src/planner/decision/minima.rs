//! Equal launch transitions can be substituted independently at every
//! occurrence. Store the admitted choices, never their Cartesian cardinality.
use crate::planning::partition::AlternativeId;
use std::sync::Arc;

/// A local class can combine equal offers from more than one provider.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Choices {
    One(AlternativeId),
}
impl Choices {
    fn len(&self) -> usize {
        match self {
            Self::One(_) => 1,
        }
    }
    fn at(&self, _i: usize) -> AlternativeId {
        match self {
            Self::One(id) => *id,
        }
    }
    fn contains(&self, id: AlternativeId) -> bool {
        match self {
            Self::One(i) => *i == id,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Axis(pub(crate) Arc<[Choices]>);
impl Axis {
    // Disjoint subsets of one allocated alternative-ID domain.
    fn len(&self) -> usize {
        self.0.iter().map(Choices::len).sum()
    }
    fn at(&self, mut i: usize) -> usize {
        for c in self.0.iter() {
            if i < c.len() {
                return c.at(i).0;
            }
            i -= c.len();
        }
        unreachable!("within the admission domain")
    }
    fn contains(&self, id: usize) -> bool {
        self.0.iter().any(|c| c.contains(AlternativeId(id)))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Family {
    representative: String,
    axes: Vec<Axis>,
}

/// Exact IDs of all nominal minima, in disjoint Cartesian classes. An axis
/// stores the actual alternative IDs from one admission, not a hash or rank.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlanMinima(Vec<Family>);

impl PlanMinima {
    pub(super) fn clear(&mut self) {
        self.0.clear();
    }
    pub(super) fn push(&mut self, representative: String) {
        self.0.push(Family {
            representative,
            axes: Vec::new(),
        });
    }
    pub(super) fn take_first(&mut self) -> String {
        self.0.swap_remove(0).representative
    }
    pub(super) fn annotate(&mut self, id: &str, axes: Vec<Axis>) {
        let last = self.0.last_mut().expect("observed minimum");
        assert_eq!(id, last.representative);
        last.axes = axes;
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn unique(&self) -> Option<&str> {
        match self.0.as_slice() {
            [only] if only.axes.is_empty() => Some(&only.representative),
            _ => None,
        }
    }
    /// None denotes a larger finite set than the platform can index.
    pub fn checked_len(&self) -> Option<usize> {
        self.0.iter().try_fold(0usize, |n, f| {
            n.checked_add(
                f.axes
                    .iter()
                    .try_fold(1usize, |p, a| p.checked_mul(a.len()))?,
            )
        })
    }
    pub fn contains(&self, id: &str) -> bool {
        let Some((root, tuple)) = id.split_once('~') else {
            return self.0.iter().any(|f| f.representative == id);
        };
        self.0.iter().any(|f| {
            if f.representative != root {
                return false;
            }
            let mut parts = tuple.split('.');
            let mut different = false;
            for axis in &f.axes {
                let Some(s) = parts.next() else {
                    return false;
                };
                if s.len() > 1 && s.starts_with('0') || !s.bytes().all(|b| b.is_ascii_digit()) {
                    return false;
                }
                let Ok(i) = s.parse::<usize>() else {
                    return false;
                };
                if !axis.contains(i) {
                    return false;
                }
                different |= i != axis.at(0);
            }
            different && parts.next().is_none()
        })
    }
    pub fn iter(&self) -> impl Iterator<Item = String> + '_ {
        self.0.iter().flat_map(|f| {
            let mut next = vec![0; f.axes.len()];
            let mut first = true;
            std::iter::from_fn(move || {
                if first {
                    first = false;
                    return Some(f.representative.clone());
                }
                for (i, a) in f.axes.iter().enumerate().rev() {
                    next[i] += 1;
                    if next[i] < a.len() {
                        let tuple = f
                            .axes
                            .iter()
                            .zip(&next)
                            .map(|(axis, &j)| axis.at(j).to_string())
                            .collect::<Vec<_>>();
                        return Some(format!("{}~{}", f.representative, tuple.join(".")));
                    }
                    next[i] = 0;
                }
                None
            })
            .fuse()
        })
    }
}

// Every edge appends one independent admission axis. Dominated prefixes
// share the suffix and the plan's precise missing-service mask. There is
// no scalar product rank; the iterator walks only requested coordinates.
#[derive(Clone)]
pub(crate) struct Paths(pub(crate) Arc<[(Option<Paths>, Choices, Arc<[(bool, bool)]>)]>);

impl PartialEq for Paths {
    fn eq(&self, other: &Self) -> bool {
        // Compare the shared graphs, never the expanded path products.
        // Pointers only identify previously compared pairs during this walk.
        let mut compared = std::collections::HashSet::new();
        let mut todo = vec![(self, other)];
        while let Some((a, b)) = todo.pop() {
            if Arc::ptr_eq(&a.0, &b.0) || !compared.insert((Arc::as_ptr(&a.0), Arc::as_ptr(&b.0))) {
                continue;
            }
            if a.0.len() != b.0.len() {
                return false;
            }
            for ((parent, axis, flags), (other_parent, other_axis, other_flags)) in
                a.0.iter().zip(b.0.iter())
            {
                if axis != other_axis || flags != other_flags {
                    return false;
                }
                match (parent, other_parent) {
                    (Some(x), Some(y)) => todo.push((x, y)),
                    (None, None) => {}
                    _ => return false,
                }
            }
        }
        true
    }
}
impl Eq for Paths {}

impl Paths {
    pub(super) fn observations(&self) -> impl Iterator<Item = super::PlanObservation> + '_ {
        let mut frames = Vec::new();
        let descend = |frames: &mut Vec<(Self, usize, usize)>, mut node: Self| loop {
            let next = node.0[0].0.clone();
            frames.push((node, 0, 0));
            if let Some(parent) = next {
                node = parent
            } else {
                break;
            }
        };
        descend(&mut frames, self.clone());
        std::iter::from_fn(move || {
            if frames.is_empty() {
                return None;
            }
            let mut result = super::PlanObservation::default();
            let mut pos = 0;
            for (node, branch, digit) in frames.iter().rev() {
                use std::fmt::Write;
                let (_, choice, flags) = &node.0[*branch];
                let id = choice.at(*digit).0;
                result.admissions.push(id);
                write!(result.id, "_d{id}").unwrap();
                for &(formation, matrix) in flags.iter() {
                    if formation {
                        result.formation.push(pos);
                    }
                    if matrix {
                        result.matrix_identity.push(pos);
                    }
                    pos += 1;
                }
            }
            while let Some((node, branch, digit)) = frames.last_mut() {
                *digit += 1;
                if *digit == node.0[*branch].1.len() {
                    *digit = 0;
                    *branch += 1;
                }
                if *branch == node.0.len() {
                    frames.pop();
                    continue;
                }
                if let Some(next) = node.0[*branch].0.clone() {
                    descend(&mut frames, next);
                }
                break;
            }
            Some(result)
        })
    }
}

impl std::fmt::Debug for Paths {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Paths")
            .field("branches", &self.0.len())
            .finish_non_exhaustive()
    }
}
