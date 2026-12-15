//! Independent direct grids whose shaders read absolute WorkgroupId but
//! never NumWorkgroups. Internal softmax state stays in one workgroup.
//! Dimensions here are counts of whole workgroups, never tokens.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Rect {
    pub base: [u32; 3],
    pub groups: [u32; 3],
}

impl Rect {
    fn split(self) -> Option<[Self; 2]> {
        // Vulkan's per-axis limits are checked on the unsliced grid.
        // Bisect the longer axis, retaining both odd tails and absolute IDs.
        let d = usize::from(self.groups[1] > self.groups[0]);
        let half = self.groups[d] / 2;
        if half == 0 {
            return None;
        }
        let [mut left, mut right] = [self; 2];
        left.groups[d] = half;
        right.base[d] += half;
        right.groups[d] -= half;
        Some([left, right])
    }

    /// Emit disjoint, complete rectangular slices. A cold rectangle probes
    /// at most one CTA per reported unit. Without a unit count the first
    /// observation is the indivisible workgroup. A wave is an initial sample
    /// size, not a residency guarantee or a time limit.
    ///
    /// Promote one level at a time from positive observations for *both*
    /// children. The new size gets its own timing. The monotone high water
    /// mark prevents recrossing a failed cut after a shorter context.
    pub fn visit(
        self,
        reported_units: Option<u64>,
        seconds: f64,
        observe: &impl Fn(Self) -> Option<f64>,
        emit: &mut impl FnMut(Self),
    ) {
        let Some(children) = self.split() else {
            emit(self);
            return;
        };
        let volume = u64::from(self.groups[0]) * u64::from(self.groups[1]);
        let fits = match observe(self) {
            Some(elapsed) => elapsed <= seconds,
            None if reported_units.is_some_and(|n| volume <= n) => true,
            None => match children.map(observe) {
                [Some(a), Some(b)] => a > 0. && b > 0. && a + b <= seconds,
                _ => false,
            },
        };
        if fits {
            emit(self);
        } else {
            for child in children {
                child.visit(reported_units, seconds, observe, emit);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn divide(grid: [u32; 3], units: Option<u64>, costs: &HashMap<Rect, f64>) -> Vec<Rect> {
        let mut parts = Vec::new();
        Rect { base: [0; 3], groups: grid }.visit(
            units, 1., &|part| costs.get(&part).copied(), &mut |part| parts.push(part),
        );
        let mut covered = vec![false; (grid[0] * grid[1]) as usize];
        for part in &parts {
            assert_eq!((part.base[2], part.groups[2]), (0, 1));
            for axis in 0..2 {
                assert!(part.groups[axis] > 0);
                assert!(part.base[axis] + part.groups[axis] <= grid[axis]);
            }
            for y in part.base[1]..part.base[1] + part.groups[1] {
                for x in part.base[0]..part.base[0] + part.groups[0] {
                    assert!(!std::mem::replace(&mut covered[(y * grid[0] + x) as usize], true));
                }
            }
        }
        assert!(covered.into_iter().all(|v| v));
        parts
    }

    #[test]
    fn watchdog_preserves_odd_attention_tails_and_learns_whole_rectangles() {
        let mut costs = HashMap::new();
        let grid = [13, 7, 1];
        let cold = divide(grid, Some(12), &costs);
        assert!(cold.iter().all(|p| p.groups[0] * p.groups[1] <= 12));
        assert_eq!(divide(grid, Some(91), &costs).len(), 1);
        let grid = [4, 2, 1];
        let mut parts = divide(grid, None, &costs);
        assert_eq!(parts.len(), 8);
        costs.insert(parts[0], 0.);
        costs.insert(parts[1], 0.01);
        assert_eq!(divide(grid, None, &costs), parts);
        for count in [4, 2, 1] {
            costs.extend(parts.iter().copied().map(|p| (p, 0.1)));
            parts = divide(grid, None, &costs);
            assert_eq!(parts.len(), count);
        }
        let root = parts[0];
        costs.insert(root, 1.1);
        let smaller = divide(grid, None, &costs);
        assert_eq!(smaller.len(), 2);
        costs.insert(smaller[0], 1.1);
        assert_eq!(divide(grid, None, &costs).len(), 3);
        // Even a single slow CTA cannot be split along its serial history.
        let singleton = Rect { base: [0; 3], groups: [1; 3] };
        costs.insert(singleton, 1.2);
        assert_eq!(divide([1; 3], None, &costs), [singleton]);
    }
}
