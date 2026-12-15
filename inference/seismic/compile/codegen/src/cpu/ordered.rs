//! Portable AOT lowering for ordered, discontiguous host rows. A row can
//! start at any byte address. Its storage codec and the inner fold are
//! specialized by rustc. No deployment compiler or intermediate buffer is
//! required. The source schema fixes the identity and tie order. A NaN in
//! an extrema pair poisons the result (unlike an atomic min or max).

use seismic_lang::intrinsics::{ReduceIdentity, ReduceOp, TieRule, reduce_schema};
use seismic_lang::types::DType;

/// A scalar-valued ordered reduction. Argmax needs an index result.
#[derive(Clone, Copy)]
pub enum OrderedFold {
    Sum,
    Maximum,
    Minimum,
}

pub enum HostRows<'a> {
    Reduce(OrderedFold, &'a [&'a [u8]]),
    Map {
        source: &'a [u8],
        add_destination: bool,
    },
}

impl HostRows<'_> {
    /// Lower a same-storage row transform. The map is applied to the
    /// source before the optional destination add, never to the residual.
    pub fn emit<const N: usize>(
        self,
        output: &mut [u8],
        load: impl Fn([u8; N]) -> f32,
        store: impl Fn(f32) -> [u8; N],
        map: impl Fn(f32) -> f32,
    ) {
        let bytes = output.len();
        let (dst, tail) = output.as_chunks_mut::<N>();
        assert!(tail.is_empty());
        let (fold, rows) = match self {
            Self::Map {
                source,
                add_destination,
            } => {
                assert_eq!(source.len(), bytes);
                let (src, _) = source.as_chunks::<N>();
                if add_destination {
                    for (d, s) in dst.iter_mut().zip(src) {
                        *d = store(load(*d) + map(load(*s)));
                    }
                } else {
                    for (d, s) in dst.iter_mut().zip(src) {
                        *d = store(map(load(*s)));
                    }
                }
                return;
            }
            Self::Reduce(fold, rows) => (fold, rows),
        };
        assert!(!rows.is_empty() && rows.iter().all(|row| row.len() == bytes));
        let op = match fold {
            OrderedFold::Sum => ReduceOp::Sum,
            OrderedFold::Maximum => ReduceOp::Max,
            OrderedFold::Minimum => ReduceOp::Min,
        };
        let schema = reduce_schema(op, DType::F32);
        let TieRule::SmallerCoordinateIndex = schema.ties;
        let source = |row: &[u8], i: usize| map(load(row.as_chunks::<N>().0[i]));
        fn lower<const N: usize>(
            rows: &[&[u8]],
            dst: &mut [[u8; N]],
            source: impl Fn(&[u8], usize) -> f32,
            store: impl Fn(f32) -> [u8; N],
            identity: ReduceIdentity,
            combine: impl Fn(f32, f32) -> f32 + Copy,
        ) {
            for (i, d) in dst.iter_mut().enumerate() {
                let mut values = rows.iter().map(|row| source(row, i));
                let initial = match identity {
                    ReduceIdentity::Zero => 0.0,
                    ReduceIdentity::FirstElement => values.next().expect("nonempty ordered input"),
                    ReduceIdentity::FirstElementNonEmpty => unreachable!("coordinate result"),
                };
                *d = store(values.fold(initial, combine));
            }
        }
        match fold {
            OrderedFold::Sum => lower(
                rows,
                dst,
                source,
                store,
                schema.identity,
                std::ops::Add::add,
            ),
            OrderedFold::Maximum => lower(rows, dst, source, store, schema.identity, |x, y| {
                extrema(x, y, f32::ge)
            }),
            OrderedFold::Minimum => lower(rows, dst, source, store, schema.identity, |x, y| {
                extrema(x, y, f32::le)
            }),
        }
    }
}

fn extrema(x: f32, y: f32, keep: impl Fn(&f32, &f32) -> bool) -> f32 {
    if x.is_nan() || y.is_nan() {
        f32::NAN
    } else if keep(&x, &y) {
        x
    } else {
        y
    }
}
