//! Readout and selection for draft programs. The selection and the measured
//! probability always consume the same logits on the device.

use super::draft::{
    Arg::{Absent, Dim, F32, Read, Update, Write},
    DraftBindings, DraftGraph, Port,
};
use crate::{ResourceLimits, operators::compiled};
use magnitude_batching::{HISTORY_WIDTH, SHAPING_WIDTH, TargetBatchUpload};
use magnitude_kernels::entries;
use seismic::Element;

pub(crate) use crate::programs::decoder::{
    shaping_is_active as shapes, shaping_is_certifiable as certifies,
};

/// Whether the load's projecting readout classes export their logits: only
/// a diagnostic load, which declares rows to export, does. A served load's
/// logits are graph locals its selection consumes.
pub(crate) fn exports_logits(limits: ResourceLimits) -> bool {
    limits.exported_logits_rows > 0
}

/// Normalize the indexed rows once and reuse the features for all downstream projections.
#[allow(clippy::too_many_arguments)]
pub(crate) fn features(
    g: &mut DraftGraph<'_>,
    hidden: Port,
    norm: Option<(Port, Element)>,
    out_rows: Port,
    m: u64,
    o: u64,
    d: u64,
    pt: u64,
    a: Element,
    eps: f32,
) -> Result<Port, String> {
    let out = g.local(a, &[o, d]);
    features_into(g, hidden, norm, out_rows, m, o, d, pt, a, eps, out)?;
    Ok(out)
}

/// A draft anchor can publish normalized rows directly into the block's
/// embedding table alongside its separately learned mask.
#[allow(clippy::too_many_arguments)]
pub(crate) fn features_into(
    g: &mut DraftGraph<'_>,
    hidden: Port,
    norm: Option<(Port, Element)>,
    out_rows: Port,
    m: u64,
    o: u64,
    d: u64,
    pt: u64,
    a: Element,
    eps: f32,
    out: Port,
) -> Result<(), String> {
    let spec = compiled::readout_features_spec(
        a,
        norm.map_or(Element::f32(), |(_, nw)| nw),
        norm.is_some(),
        g.precision(),
    );
    g.call::<entries::readout_features_rows::Entry>(
        &spec,
        &[
            ("M", Dim(m)),
            ("O", Dim(o)),
            ("D", Dim(d)),
            ("PT", Dim(pt)),
            ("hidden", Read(hidden)),
            ("norm", norm.map_or(Absent, |(port, _)| Read(port))),
            ("out_rows", Read(out_rows)),
            ("eps", F32(eps)),
            ("out", Write(out)),
        ],
    )
}

/// The ordered selector uses exact tie breaking. A recurrent chain can
/// write the winning tokens directly into its published output slice.
pub(crate) fn top(
    g: &mut DraftGraph,
    logits: Port,
    m: u64,
    v: u64,
    k: u64,
    destination: Option<Port>,
) -> Result<(Port, Port), String> {
    let candidates = destination.unwrap_or_else(|| g.local(Element::i32(), &[m, k]));
    let unary = g.local(Element::f32(), &[m, k]);
    let spec = entries::draft_top_k::Spec {
        k: k.try_into().map_err(|_| "candidate width exceeds u32")?,
        precision: seismic::PrecisionContract::Exact,
    };
    g.call::<entries::draft_top_k::Entry>(
        &spec,
        &[
            ("M", Dim(m)),
            ("V", Dim(v)),
            ("logits", Read(logits)),
            ("candidates", Write(candidates)),
            ("unary", Write(unary)),
        ],
    )?;
    Ok((candidates, unary))
}

/// Restore vocabulary order when shaping needs the full score vector.
pub(crate) fn place(
    g: &mut DraftGraph,
    scores: Port,
    candidates: Port,
    o: u64,
    v: u64,
    k: u64,
) -> Result<Port, String> {
    let logits = g.local(Element::f32(), &[o, v]);
    g.call::<entries::place_logits_rows::Entry>(
        &entries::place_logits_rows::Spec {
            precision: g.precision(),
        },
        &[
            ("M", Dim(o)),
            ("V", Dim(v)),
            ("S", Dim(k)),
            ("scores", Read(scores)),
            ("token_rows", Read(candidates)),
            ("logits", Write(logits)),
        ],
    )?;
    Ok(logits)
}

/// Project prepared features against either a contiguous table or a per-row shortlist.
#[allow(clippy::too_many_arguments)]
pub(crate) fn project(
    g: &mut DraftGraph<'_>,
    features: Port,
    weight: Port,
    scale: Option<Port>,
    token_rows: Option<Port>,
    o: u64,
    v: u64,
    d: u64,
    s: u64,
    a: Element,
    ow: Element,
    softcap: f32,
) -> Result<Port, String> {
    // Physical storage may include padding beyond the active vocabulary.
    let weight = g.view(weight, ow, &[v, d], 0);
    let spec = entries::readout_project_rows::Spec {
        a,
        ow,
        has_token_rows: token_rows.is_some(),
        has_weight_scale: scale.is_some(),
        precision: g.precision(),
    };
    let logits = g.local(Element::f32(), &[o, s]);
    g.call::<entries::readout_project_rows::Entry>(
        &spec,
        &[
            ("O", Dim(o)),
            ("V", Dim(v)),
            ("D", Dim(d)),
            ("S", Dim(s)),
            ("features", Read(features)),
            ("weight", Read(weight)),
            ("token_rows", token_rows.map_or(Absent, Read)),
            ("weight_scale", scale.map_or(Absent, Read)),
            ("softcap", F32(softcap)),
            ("logits", Write(logits)),
        ],
    )?;
    Ok(logits)
}

#[derive(Clone, Copy)]
pub(crate) struct Planes {
    pub top: Port,
    pub bit3: Port,
    pub rest: Port,
    pub scales: Port,
    /// Remaining bits after the coarse level and one refinement.
    pub depth: u64,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn planes(
    g: &mut DraftGraph<'_>,
    hidden: Port,
    norm: Option<(Port, Element)>,
    out_rows: Port,
    m: u64,
    o: u64,
    v: u64,
    d: u64,
    pt: u64,
    a: Element,
    eps: f32,
    softcap: f32,
    planes: Planes,
) -> Result<Port, String> {
    let spec = compiled::readout_planes_spec(
        a,
        norm.map_or(Element::f32(), |(_, nw)| nw),
        norm.is_some(),
        (softcap > 0.).then_some(softcap),
        g.precision(),
    );
    let logits = g.local(Element::f32(), &[o, v]);
    g.call::<entries::readout_planes_rows::Entry>(
        &spec,
        &[
            ("M", Dim(m)),
            ("O", Dim(o)),
            ("V", Dim(v)),
            ("D", Dim(d)),
            ("PT", Dim(pt)),
            ("P", Dim(planes.depth)),
            ("hidden", Read(hidden)),
            ("norm", norm.map_or(Absent, |(port, _)| Read(port))),
            ("top", Read(planes.top)),
            ("bit3", Read(planes.bit3)),
            ("rest", Read(planes.rest)),
            ("scales", Read(planes.scales)),
            ("out_rows", Read(out_rows)),
            ("eps", F32(eps)),
            ("logits", Write(logits)),
        ],
    )?;
    Ok(logits)
}

enum Shaping {
    Identity,
    Full { parameters: Port, history: Port },
    Certified { divisor: Port },
}

pub(crate) struct SelectionPorts {
    draws: Port,
    mask: Port,
    shaping: Shaping,
    count: usize,
    vocabulary: u64,
}

impl SelectionPorts {
    fn new(g: &mut DraftGraph<'_>, count: u64, vocabulary: u64, shaping: Shaping) -> Self {
        Self {
            draws: g.input(Element::u32(), &[count, 6]),
            mask: g.input(Element::u32(), &[count, vocabulary.div_ceil(32)]),
            shaping,
            count: count as usize,
            vocabulary,
        }
    }

    /// Map each padded graph row to its actual request, including the request's
    /// Philox counter. Unconstrained rows admit every token when a batch mixes masks.
    pub(crate) fn write(
        &self,
        bindings: &mut DraftBindings,
        batch: &TargetBatchUpload<'_>,
        sources: &[usize],
    ) -> Result<(), String> {
        if sources.len() != self.count || sources.iter().any(|&s| s >= batch.select_rows.len()) {
            return Err("selection source mapping differs from the batch".into());
        }
        let draws = sources
            .iter()
            .flat_map(|&s| batch.draws[s])
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        bindings.write(self.draws, &draws)?;
        let words = self.vocabulary.div_ceil(32) as usize;
        let mask = masks(
            sources,
            batch.mask_rows,
            batch.masks,
            words,
            batch.mask_words,
        )?;
        bindings.write(self.mask, &mask)?;
        match self.shaping {
            Shaping::Identity => {
                if sources.iter().any(|&s| shapes(&batch.shaping[s])) {
                    return Err("an unshaped selection received shaping controls".into());
                }
            }
            Shaping::Full {
                parameters,
                history,
            } => {
                let params = sources
                    .iter()
                    .flat_map(|&s| batch.shaping[s])
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<_>>();
                bindings.write(parameters, &params)?;
                let tokens = sources
                    .iter()
                    .flat_map(|&s| batch.history[s])
                    .map(|t| {
                        let token = t as u32;
                        if u64::from(token) < self.vocabulary {
                            token
                        } else {
                            u32::MAX
                        }
                    })
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>();
                bindings.write(history, &tokens)?;
            }
            Shaping::Certified { divisor } => {
                if sources.iter().any(|&s| !certifies(&batch.shaping[s])) {
                    return Err(
                        "a certified projection cannot apply penalties or sampling cuts".into(),
                    );
                }
                let divisors = sources
                    .iter()
                    .flat_map(|&s| {
                        let t = batch.shaping[s][0];
                        (if t == 0. { 1. } else { t }).to_le_bytes()
                    })
                    .collect::<Vec<_>>();
                bindings.write(divisor, &divisors)?;
            }
        }
        Ok(())
    }

    fn sample(
        self,
        g: &mut DraftGraph<'_>,
        logits: Port,
        tokens: Port,
        status: Port,
        confidence: Option<(Port, Port)>,
    ) -> Result<Self, String> {
        let count = self.count as u64;
        let vocabulary = self.vocabulary;
        let sample = compiled::sample_rows_spec(true, g.precision());
        g.call::<entries::sample_rows::Entry>(
            &sample,
            &[
                ("SX", Dim(count)),
                ("V", Dim(vocabulary)),
                ("logits", Read(logits)),
                ("mask", Read(self.mask)),
                ("draws", Read(self.draws)),
                ("tokens", Write(tokens)),
                ("status", Write(status)),
            ],
        )?;
        if let Some((rows, out)) = confidence {
            // Feature gathering uses Index, while probability gathering accepts absent rows.
            let rows = g.view(rows, Element::i32(), &[count], 0);
            let spec = entries::token_confidence::Spec {
                precision: g.precision(),
            };
            g.call::<entries::token_confidence::Entry>(
                &spec,
                &[
                    ("M", Dim(count)),
                    ("N", Dim(count)),
                    ("V", Dim(vocabulary)),
                    ("logits", Read(logits)),
                    ("rows", Read(rows)),
                    ("selected", Read(tokens)),
                    ("confidence", Write(out)),
                ],
            )?;
        }
        Ok(self)
    }
}

fn masks(
    sources: &[usize],
    mask_rows: &[i32],
    masks: &[std::sync::Arc<[u32]>],
    words: usize,
    mask_words: usize,
) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::with_capacity(sources.len() * words * 4);
    for &s in sources {
        let &index = mask_rows.get(s).ok_or("missing mask row")?;
        if index < 0 {
            bytes.resize(bytes.len() + words * 4, u8::MAX);
        } else {
            let mask = masks
                .get(index as usize)
                .ok_or("selection mask is absent")?;
            if mask.len() != mask_words || mask_words < words {
                return Err("selection mask width differs from the vocabulary".into());
            }
            bytes.extend(mask[..words].iter().copied().flat_map(u32::to_le_bytes));
        }
    }
    Ok(bytes)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn select(
    g: &mut DraftGraph<'_>,
    logits: Port,
    rows: Port,
    tokens: Port,
    status: Port,
    confidence: Option<Port>,
    count: u64,
    vocabulary: u64,
    shaped: bool,
) -> Result<SelectionPorts, String> {
    let shaping = if shaped {
        Shaping::Full {
            parameters: g.input(Element::f32(), &[count, SHAPING_WIDTH as u64]),
            history: g.input(Element::i32(), &[count, HISTORY_WIDTH as u64]),
        }
    } else {
        Shaping::Identity
    };
    let ports = SelectionPorts::new(g, count, vocabulary, shaping);
    if let Shaping::Full {
        parameters,
        history,
    } = ports.shaping
    {
        let spec = entries::shape_rows::Spec {
            has_mask: true,
            precision: g.precision(),
        };
        g.call::<entries::shape_rows::Entry>(
            &spec,
            &[
                ("SX", Dim(count)),
                ("V", Dim(vocabulary)),
                ("HN", Dim(HISTORY_WIDTH as u64)),
                ("logits", Update(logits)),
                ("mask", Read(ports.mask)),
                ("params", Read(parameters)),
                ("history", Read(history)),
            ],
        )?;
    }
    ports.sample(g, logits, tokens, status, confidence.map(|out| (rows, out)))
}

/// The compact entry uses canonical token IDs for masks, tie-breaking and random draws.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compact_select(
    g: &mut DraftGraph<'_>,
    scores: Port,
    token_rows: Port,
    tokens: Port,
    status: Port,
    confidence: Port,
    count: u64,
    v: u64,
    k: u64,
) -> Result<SelectionPorts, String> {
    let ports = SelectionPorts::new(g, count, v, Shaping::Identity);
    let spec = entries::select_compact_rows::Spec {
        has_mask: true,
        precision: g.precision(),
    };
    g.call::<entries::select_compact_rows::Entry>(
        &spec,
        &[
            ("M", Dim(count)),
            ("V", Dim(v)),
            ("S", Dim(k)),
            ("scores", Read(scores)),
            ("token_rows", Read(token_rows)),
            ("mask", Read(ports.mask)),
            ("draws", Read(ports.draws)),
            ("tokens", Write(tokens)),
            ("status", Write(status)),
            ("confidence", Write(confidence)),
        ],
    )?;
    Ok(ports)
}

/// Only the winning token is observable here. Pruned scores do not
/// contribute to the winner, but they would change a softmax denominator.
/// Callers that observe confidence or apply cuts use all projection planes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn certified_select(
    g: &mut DraftGraph<'_>,
    hidden: Port,
    norm: Option<(Port, Element)>,
    out_rows: Port,
    m: u64,
    o: u64,
    v: u64,
    d: u64,
    pt: u64,
    a: Element,
    eps: f32,
    softcap: f32,
    stored: Planes,
    radius: Port,
    tokens: Port,
    status: Port,
) -> Result<SelectionPorts, String> {
    let divisor = g.input(Element::f32(), &[o]);
    let controls = SelectionPorts::new(g, o, v, Shaping::Certified { divisor });
    let softcap = (softcap > 0.).then_some(softcap);
    let top = compiled::readout_top_spec(
        a,
        norm.map_or(Element::f32(), |(_, nw)| nw),
        norm.is_some(),
        true,
        softcap,
        g.precision(),
    );
    let coarse = g.local(Element::f32(), &[o, v]);
    let floor = g.local(Element::f32(), &[o]);
    let features = g.local(a, &[o, d]);
    let length = g.local(Element::f32(), &[o]);
    g.call::<entries::readout_top_rows::Entry>(
        &top,
        &[
            ("M", Dim(m)),
            ("O", Dim(o)),
            ("V", Dim(v)),
            ("D", Dim(d)),
            ("PT", Dim(pt)),
            ("P", Dim(stored.depth)),
            ("hidden", Read(hidden)),
            ("norm", norm.map_or(Absent, |(port, _)| Read(port))),
            ("top", Read(stored.top)),
            ("scales", Read(stored.scales)),
            ("radius", Read(radius)),
            ("out_rows", Read(out_rows)),
            ("draws", Read(controls.draws)),
            ("temperature", Read(divisor)),
            ("mask", Read(controls.mask)),
            ("eps", F32(eps)),
            ("logits", Write(coarse)),
            ("threshold", Write(floor)),
            ("features", Write(features)),
            ("length", Write(length)),
        ],
    )?;
    let refine = compiled::readout_refine_spec(a, true, softcap, g.precision());
    let fine = g.local(Element::f32(), &[o, v]);
    let threshold = g.local(Element::f32(), &[o]);
    let common = || {
        [
            ("O", Dim(o)),
            ("V", Dim(v)),
            ("D", Dim(d)),
            ("P", Dim(stored.depth)),
            ("features", Read(features)),
            ("top", Read(stored.top)),
            ("bit3", Read(stored.bit3)),
            ("scales", Read(stored.scales)),
            ("radius", Read(radius)),
            ("length", Read(length)),
            ("draws", Read(controls.draws)),
            ("temperature", Read(divisor)),
            ("mask", Read(controls.mask)),
        ]
    };
    let mut refining = Vec::from(common());
    refining.extend([
        ("coarse", Read(coarse)),
        ("floor", Read(floor)),
        ("finer", Write(fine)),
        ("threshold", Write(threshold)),
    ]);
    g.call::<entries::readout_refine_rows::Entry>(&refine, &refining)?;
    let exact = compiled::readout_exact_spec(a, true, softcap, g.precision());
    let logits = g.local(Element::f32(), &[o, v]);
    let mut exact_args = Vec::from(common());
    exact_args.extend([
        ("rest", Read(stored.rest)),
        ("fine", Read(fine)),
        ("floor", Read(threshold)),
        ("logits", Write(logits)),
    ]);
    g.call::<entries::readout_exact_rows::Entry>(&exact, &exact_args)?;
    controls.sample(g, logits, tokens, status, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shaping_requires_previously_produced_logits() {
        use crate::programs::graph::{attention::identity, draft::DraftCensus};
        let mut census = DraftCensus::new(seismic::PrecisionContract::Exact);
        let mut g = DraftGraph::new(&mut census);
        let rows = identity(&mut g, 1);
        let logits = g.local(Element::f32(), &[1, 64]);
        let tokens = g.output(Element::i32(), &[1]);
        let status = g.output(Element::u32(), &[1]);
        let result = select(&mut g, logits, rows, tokens, status, None, 1, 64, true);
        assert!(
            matches!(result, Err(error) if error.contains("shape_rows reads uninitialized scratch"))
        );
    }

    #[test]
    fn shaping_precedes_both_sampling_and_probability() {
        use crate::programs::graph::{attention::identity, draft::DraftCensus};
        let mut census = DraftCensus::new(seismic::PrecisionContract::Exact);
        let mut g = DraftGraph::new(&mut census);
        let rows = identity(&mut g, 2);
        let features = g.input(Element::f32(), &[2, 32]);
        let weight = g.external();
        let logits = project(
            &mut g,
            features,
            weight,
            None,
            None,
            2,
            64,
            32,
            64,
            Element::f32(),
            Element::f32(),
            0.,
        )
        .unwrap();
        let tokens = g.output(Element::i32(), &[2]);
        let status = g.output(Element::u32(), &[2]);
        let confidence = g.output(Element::f32(), &[2]);
        select(
            &mut g,
            logits,
            rows,
            tokens,
            status,
            Some(confidence),
            2,
            64,
            true,
        )
        .unwrap();
        let storage = g.storage().unwrap();
        assert!(storage.workspace >= 2 * 64 * 4);
        let entries = census
            .calls
            .iter()
            .map(|(kernel, _)| kernel.entry())
            .collect::<Vec<_>>();
        assert_eq!(
            entries,
            [
                "readout_project_rows",
                "shape_rows",
                "sample_rows",
                "token_confidence"
            ]
        );
    }

    #[test]
    fn selection_mask_gathers_each_row_and_admits_unconstrained_padding() {
        let fragments = vec![std::sync::Arc::<[u32]>::from([0x80, 7, 1])];
        let encoded = masks(&[1, 0, 1], &[0, -1], &fragments, 2, 3).unwrap();
        let expected = [u32::MAX, u32::MAX, 0x80, 7, u32::MAX, u32::MAX];
        assert_eq!(
            encoded,
            expected
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        );
        assert!(masks(&[0], &[0], &fragments, 4, 3).is_err());
        assert!(masks(&[0], &[1], &fragments, 1, 3).is_err());
    }
}
