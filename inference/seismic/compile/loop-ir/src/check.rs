//! A zero status means completion. For failures the high 24 bits identify a
//! lowered statement in this artifact's origin table. The reason occupies
//! the low byte and stays the same across instantiation and lowering.
use crate::StmtId;
use seismic_lang::reference_math::ScalarFailure;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CheckReason {
    MissingValue = 1,
    Index = 2,
    Range = 3,
    DivisionByZero = 4,
    SignedOverflow = 5,
    ShiftCount = 6,
}

impl CheckReason {
    pub(crate) fn at(self, site: StmtId) -> Option<u32> {
        site.0.checked_mul(256).map(|base| base | self as u32)
    }

    fn message(self) -> &'static str {
        match self {
            Self::MissingValue => "missing optional value",
            Self::Index => "index out of bounds",
            Self::Range => "invalid range",
            Self::DivisionByZero => ScalarFailure::IntegerDivisionByZero.message(),
            Self::SignedOverflow => ScalarFailure::SignedDivisionOverflow.message(),
            Self::ShiftCount => ScalarFailure::ShiftCount.message(),
        }
    }
}

pub fn check_failure_site(status: u32) -> StmtId {
    StmtId(status >> 8)
}

pub fn check_failure_message(status: u32) -> &'static str {
    use CheckReason::*;
    [
        MissingValue,
        Index,
        Range,
        DivisionByZero,
        SignedOverflow,
        ShiftCount,
    ]
    .into_iter()
    .find(|reason| *reason as u8 == status as u8)
    .expect("unknown failure reason in checked invocation")
    .message()
}

/// Device-to-host reduction ABI. A lane retires on its first reached
/// failure. The site is payload only; participants compare in source
/// axis order, independently of thread assignment and issue order.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CheckLayout {
    sites: Vec<Site>,
    stride: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct Site {
    code: u32,
    /// Deterministic source execution rank used to break ties when two sites
    /// fail at the same coordinate tuple.
    order: u32,
    axes: Vec<(u32, u32)>,
}

impl CheckLayout {
    /// Each axis carries its exclusive upper bound when statically known.
    /// A single u32 axis always has room for the success sentinel since
    /// all loop ranges are half open. Never truncate or hash larger keys.
    ///
    /// Sites may be supplied in arbitrary iterator order (e.g. from a `HashMap`);
    /// ties on identical coordinate tuples are broken deterministically by `code`
    /// (which encodes monotonic source `StmtId` order). Use [`Self::from_source_order`]
    /// or [`Self::from_program`] when explicit source execution order can diverge
    /// from `code` order.
    pub fn new(sites: impl Iterator<Item = (u32, Vec<(u32, Option<u32>)>)>) -> Self {
        let mut layout = Self::build(sites, false);
        for (i, site) in layout.sites.iter_mut().enumerate() {
            site.order = u32::try_from(i).unwrap();
        }
        layout
    }

    /// Construct a `CheckLayout` where `sites` are supplied in deterministic
    /// source execution order. Ties on identical coordinate tuples are broken
    /// by this source order even when `code` / `StmtId` ordering diverges.
    pub fn from_source_order(sites: impl Iterator<Item = (u32, Vec<(u32, Option<u32>)>)>) -> Self {
        Self::build(sites, true)
    }

    /// Construct a `CheckLayout` by walking `program.body` in source execution
    /// order so ties on identical coordinate tuples always follow program order.
    pub fn from_program(program: &crate::LoopProgram) -> Self {
        fn walk(
            block: &crate::Block,
            par_axes: &mut Vec<(u32, Option<u32>)>,
            out: &mut Vec<(u32, Vec<(u32, Option<u32>)>)>,
        ) {
            for (_, stmt) in &block.stmts {
                match stmt {
                    crate::Stmt::Check { code, .. } => {
                        out.push((*code, par_axes.clone()));
                    }
                    crate::Stmt::If {
                        then_block,
                        else_block,
                        ..
                    } => {
                        walk(then_block, par_axes, out);
                        walk(else_block, par_axes, out);
                    }
                    crate::Stmt::For {
                        axis,
                        end,
                        parallel,
                        body,
                        ..
                    } => {
                        if *parallel {
                            let bound = match end {
                                crate::SymExpr::Const(n) => u32::try_from(*n).ok(),
                                _ => None,
                            };
                            par_axes.push((axis.0, bound));
                        }
                        walk(body, par_axes, out);
                        if *parallel {
                            par_axes.pop();
                        }
                    }
                    crate::Stmt::While {
                        cond_block, body, ..
                    } => {
                        walk(cond_block, par_axes, out);
                        walk(body, par_axes, out);
                    }
                    _ => {}
                }
            }
        }
        let mut par_axes = Vec::new();
        let mut sites = Vec::new();
        walk(&program.body, &mut par_axes, &mut sites);
        Self::from_source_order(sites.into_iter())
    }

    fn build(
        sites: impl Iterator<Item = (u32, Vec<(u32, Option<u32>)>)>,
        preserve_input_order: bool,
    ) -> Self {
        let mut compact = true;
        let mut width = 0;
        let mut sites: Vec<_> = sites
            .enumerate()
            .map(|(i, (code, path))| {
                width = width.max(path.len());
                let axes: Vec<_> = path
                    .into_iter()
                    .map(|(id, end)| (id, end.unwrap_or(u32::MAX).max(1)))
                    .collect();
                compact &= axes
                    .iter()
                    .try_fold(1u32, |n, (_, radix)| n.checked_mul(*radix))
                    .is_some();
                Site {
                    code,
                    order: if preserve_input_order {
                        u32::try_from(i).unwrap()
                    } else {
                        0
                    },
                    axes,
                }
            })
            .collect();
        sites.sort_unstable_by_key(|site| site.code);
        Self {
            sites,
            stride: if compact {
                0
            } else {
                u32::try_from(width + 1).unwrap()
            },
        }
    }

    pub fn site(&self, code: u32) -> (u32, &[(u32, u32)]) {
        let i = self
            .sites
            .binary_search_by_key(&code, |site| site.code)
            .expect("unindexed check");
        (u32::try_from(i).unwrap(), &self.sites[i].axes)
    }

    /// Zero means one inverted rank per site. Otherwise a count followed
    /// by fixed-width (site, coordinates...) reports, one per retired lane.
    pub fn stride(&self) -> u32 {
        self.stride
    }

    pub fn header_words(&self) -> usize {
        if self.stride == 0 {
            self.sites.len()
        } else {
            1
        }
    }

    pub fn bytes(&self, grid: [u64; 3], block: [u32; 3]) -> Option<u64> {
        let mut words = u64::from(self.stride);
        for n in grid.into_iter().chain(block.map(u64::from)) {
            words = words.checked_mul(n)?;
        }
        let bytes = words
            .checked_add(self.header_words() as u64)?
            .checked_mul(4)?;
        (bytes > 0 && bytes <= u64::from(u32::MAX)).then_some(bytes)
    }

    pub fn first(&self, header: &[u32], reports: &[u32]) -> Option<(u32, Vec<u32>)> {
        assert_eq!(header.len(), self.header_words());
        if self.stride == 0 {
            header
                .iter()
                .zip(&self.sites)
                .filter(|(word, _)| **word != 0)
                .map(|(&word, site)| {
                    let mut rank = !word;
                    let mut path = vec![0; site.axes.len()];
                    for (out, (_, radix)) in path.iter_mut().zip(&site.axes).rev() {
                        *out = rank % radix;
                        rank /= radix;
                    }
                    assert_eq!(rank, 0);
                    (site.code, site.order, path)
                })
                .min_by(|a, b| {
                    a.2.cmp(&b.2)
                        .then_with(|| a.1.cmp(&b.1))
                        .then_with(|| a.0.cmp(&b.0))
                })
                .map(|(code, _, path)| (code, path))
        } else {
            assert_eq!(reports.len(), header[0] as usize * self.stride as usize);
            reports
                .chunks_exact(self.stride as usize)
                .map(|record| {
                    let (idx, axes) = self.site(record[0]);
                    let order = self.sites[idx as usize].order;
                    (record[0], order, &record[1..1 + axes.len()])
                })
                .min_by(|a, b| {
                    a.2.cmp(b.2)
                        .then_with(|| a.1.cmp(&b.1))
                        .then_with(|| a.0.cmp(&b.0))
                })
                .map(|(code, _, path)| (code, path.to_vec()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_failure_follows_iteration_before_site_in_every_arrival_order() {
        let sites = |end| {
            [7, 17]
                .into_iter()
                .map(move |code| (code, vec![(5, end), (2, Some(4))]))
        };
        let packed = CheckLayout::new(sites(Some(4)));
        let wide = CheckLayout::new(sites(None));
        assert_eq!(packed.bytes([3, 1, 1], [1; 3]), Some(8));
        assert_eq!(wide.bytes([3, 1, 1], [1; 3]), Some(40));
        let reached = [(17, 1, 0), (7, 0, 3), (7, 2, 2)];
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let mut header = [0u32; 2];
            let mut reports = vec![];
            for (code, i, j) in order.map(|k| reached[k]) {
                let slot = &mut header[packed.site(code).0 as usize];
                *slot = (*slot).max(!(i * 4 + j));
                reports.extend([code, i, j]);
            }
            let expected = Some((7, vec![0, 3]));
            assert_eq!(packed.first(&header, &[]), expected);
            assert_eq!(wide.first(&[3], &reports), expected);
        }
    }

    #[test]
    fn identical_coordinate_ties_follow_source_execution_order_not_stmt_id() {
        // Source execution order: code 17 runs BEFORE code 7 (diverging from StmtId order).
        let sites = |end| {
            [17u32, 7u32]
                .into_iter()
                .map(move |code| (code, vec![(5, end), (2, Some(4))]))
        };
        let packed = CheckLayout::from_source_order(sites(Some(4)));
        let wide = CheckLayout::from_source_order(sites(None));
        let tied = [(7, 1, 2), (17, 1, 2), (7, 2, 0)];
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let mut header = [0u32; 2];
            let mut reports = vec![];
            for (code, i, j) in order.map(|k| tied[k]) {
                let slot = &mut header[packed.site(code).0 as usize];
                *slot = (*slot).max(!(i * 4 + j));
                reports.extend([code, i, j]);
            }
            // At identical coordinate (1, 2), site 17 precedes site 7 in source order.
            let expected = Some((17, vec![1, 2]));
            assert_eq!(packed.first(&header, &[]), expected);
            assert_eq!(wide.first(&[3], &reports), expected);
        }
    }
}
