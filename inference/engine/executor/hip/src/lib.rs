//! Native Radeon inference and its header-only resident memory plan.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod model;
use magnitude_artifacts::gguf::{Encoding, TensorDescriptor};
use magnitude_family_contracts::{ModelDefinition, Operator};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use model::{MixedStreams, Model, Qwen4Mix, Qwen4Model, Qwen4Operators, Qwen4Ple};

#[derive(Clone, Debug)]
pub struct MemoryPlan {
    pub weights: u64,
    pub streaming: Option<StreamingPlan>,
    recurrent: u64,
    kv_per_token: u64,
    scratch: u64,
    scores_per_token: u64,
}

impl MemoryPlan {
    pub fn from_headers(
        definition: &ModelDefinition,
        tensors: &[TensorDescriptor],
    ) -> Result<Self, String> {
        if definition.family.0 == "qwen4exp" {
            return Self::qwen(definition, tensors);
        }
        if definition.family.0 != "lfm2" {
            return Err(format!(
                "native HIP supports dense LFM2 and routed Qwen4, found {}",
                definition.family.0
            ));
        }
        let mut weights = 0u128;
        for t in tensors {
            if !matches!(
                t.encoding,
                Encoding::F32 | Encoding::F16 | Encoding::Q4K | Encoding::Q6K
            ) {
                return Err(format!(
                    "HIP cannot import {} encoded as {:?}",
                    t.name, t.encoding
                ));
            }
            weights += u128::from(t.nbytes);
        }
        let d = &definition.decoder;
        let mut recurrent = 0u128;
        let mut kv_per_token = 0u128;
        let mut heads = 1;
        let mut intermediate = 0;
        for block in &d.blocks {
            for sub in &block.sublayers {
                match &sub.op {
                    Operator::ShortConv(op) => {
                        recurrent += 4 * u128::from(op.channels) * u128::from(op.width)
                    }
                    Operator::Attention(op) => {
                        heads = heads.max(op.heads);
                        weights += 2 * u128::from(op.width);
                        kv_per_token += 8 * u128::from(op.width) * u128::from(op.kv_heads);
                    }
                    Operator::DenseFfn(op) => intermediate = intermediate.max(op.intermediate),
                    _ => {
                        return Err("HIP requires attention, short convolution and dense FFN".into())
                    }
                }
            }
        }
        let narrow = |n: u128| u64::try_from(n).map_err(|_| "HIP memory plan overflows u64");
        Ok(Self {
            weights: narrow(weights)?,
            streaming: None,
            recurrent: narrow(recurrent)?,
            kv_per_token: narrow(kv_per_token)?,
            scratch: narrow(
                4 * (6 * u128::from(d.hidden)
                    + 2 * u128::from(intermediate)
                    + u128::from(d.vocabulary)),
            )?,
            scores_per_token: narrow(4 * u128::from(heads))?,
        })
    }

    /// (Total GPU bytes, context state bytes) at this served context.
    pub fn at_context(&self, tokens: u64) -> Result<(u64, u64), String> {
        let state = u128::from(self.recurrent) + u128::from(self.kv_per_token) * u128::from(tokens);
        let total = state
            + u128::from(self.weights)
            + u128::from(self.streaming.as_ref().map_or(0, |s| s.stride))
            + u128::from(self.scratch)
            + u128::from(self.scores_per_token) * u128::from(tokens);
        Ok((
            total
                .try_into()
                .map_err(|_| "HIP memory plan overflows u64")?,
            state.try_into().map_err(|_| "HIP state overflows u64")?,
        ))
    }
}
pub fn required_bytes(d: &ModelDefinition, tensors: &[TensorDescriptor]) -> Result<u64, String> {
    Ok(MemoryPlan::from_headers(d, tensors)?
        .at_context(d.decoder.context_limit)?
        .0)
}

fn qwen_encoding(e: Encoding) -> bool {
    matches!(
        e,
        Encoding::F32
            | Encoding::F16
            | Encoding::BF16
            | Encoding::Q4K
            | Encoding::Q5K
            | Encoding::Q6K
            | Encoding::Iq2Xxs
            | Encoding::Iq2Xs
            | Encoding::Iq2S
            | Encoding::Iq3Xxs
            | Encoding::Iq3S
            | Encoding::Iq4Nl
            | Encoding::Iq4Xs
            | Encoding::Q2_0
    )
}

#[derive(Clone, Debug)]
pub struct StreamingPlan {
    pub stride: u64,
    pub expert_bytes: u64,
    pub lookup_bytes: u64,
    pub entries: u64,
    working_set: u64,
}
impl MemoryPlan {
    /// Capacity covers context and workspace; a user weight bound covers immutable GPU bytes.
    pub fn bank_slots(
        &self,
        context: u64,
        available: u64,
        weight_limit: Option<u64>,
    ) -> Result<usize, String> {
        let Some(s) = &self.streaming else {
            return Ok(0);
        };
        let floor = self.at_context(context)?.0;
        let fixed = floor - s.stride;
        let bytes = available.saturating_sub(fixed).min(
            weight_limit
                .unwrap_or(u64::MAX)
                .saturating_sub(self.weights),
        );
        let count = (bytes / s.stride).min(s.working_set).min(s.entries);
        if count == 0 {
            return Err(format!("native HIP expert bank needs at least {} device bytes including one {}-byte slot, available {available}, weight limit {weight_limit:?}",floor,s.stride));
        }
        usize::try_from(count).map_err(|_| "expert bank capacity exceeds host domain".into())
    }

    /// Required device bytes, resident weight allocation and expert slots at this budget.
    pub fn placement(
        &self,
        context: u64,
        available: u64,
        limit: Option<u64>,
    ) -> Result<(u64, u64, u64), String> {
        let floor = self.at_context(context)?.0;
        let Some(bank) = &self.streaming else {
            return Ok((floor, self.weights, 0));
        };
        let slots = self.bank_slots(context, available, limit)? as u64;
        let allocated = slots * bank.stride;
        Ok((
            floor - bank.stride + allocated,
            self.weights + allocated,
            slots,
        ))
    }

    fn qwen(def: &ModelDefinition, tensors: &[TensorDescriptor]) -> Result<Self, String> {
        use magnitude_family_contracts::*;
        let d = &def.decoder;
        let ResidualForm::HyperConnections(hc) = &d.residual else {
            return Err("expected Qwen4 residual streams".into());
        };
        let mut fixed = 0u128;
        let mut experts = 0;
        let mut lookup = 0;
        for t in tensors {
            if !qwen_encoding(t.encoding) {
                return Err(format!(
                    "unsupported HIP encoding {:?} on {}",
                    t.encoding, t.name
                ));
            }
            if t.name == "per_layer_token_embd.weight" {
                lookup = t.nbytes;
            } else if t.name.ends_with("_exps.weight") {
                experts += t.nbytes;
            } else {
                fixed += u128::from(t.nbytes);
            }
        }
        let wide = hc.streams * d.hidden;
        let mut state = 0u128;
        let mut kv = 0u128;
        let mut score = 0u128;
        let mut scratch = u128::from(wide + d.hidden + d.vocabulary) * 4;
        let mut stride = 0;
        let mut entries = 0;
        let mut selected = 0;
        let mix = |site: &LowRankGatedSite| -> u128 {
            4 * u128::from(
                2 * wide
                    + site.down.shape[0]
                    + d.hidden
                    + if site.inject.is_some() { hc.streams } else { 0 },
            )
        };
        for b in &d.blocks {
            for sub in &b.sublayers {
                if let InputNorm::HyperConnectionMix(HyperConnectionInput {
                    site: HyperConnectionWeights::LowRankGated(site),
                    ..
                }) = &sub.input
                {
                    scratch += mix(site)
                }
                match &sub.op {
                    Operator::GatedDelta(g) => {
                        let ch = g.channels().map_err(|e| e.to_string())?;
                        let inner = g.value_heads * g.width;
                        state += 4 * u128::from(ch * g.convolution_width + inner * g.width);
                        scratch += 4 * u128::from(ch + 2 * inner + 2 * g.value_heads);
                    }
                    Operator::Attention(a) => {
                        let [HistorySource {
                            reads: HistoryReads::Selected(Selection::Own(ix)),
                            ..
                        }] = a.history.as_slice()
                        else {
                            return Err("expected Qwen4 indexed attention".into());
                        };
                        let IndexerKeys::Pooled(pool) = &ix.keys else {
                            return Err("expected pooled index keys".into());
                        };
                        let Rotary::Interleaved { width, .. } = &a.rotary else {
                            return Err("expected partial Qwen4 rotary".into());
                        };
                        fixed += u128::from(width * 2);
                        let q = a.heads * a.width;
                        let k = a.kv_heads * a.width;
                        let iq = ix.heads * ix.width;
                        // Round the per-row share upward, and allow a partial final compressed block.
                        kv += 4 * u128::from(2 * k + ix.width.div_ceil(pool.rate));
                        state += 4 * u128::from(ix.width);
                        score += 4 * u128::from(a.heads) + 8u128.div_ceil(u128::from(pool.rate));
                        scratch += 8;
                        scratch += 4 * u128::from(4 * q + k.max(iq) + iq + ix.width);
                    }
                    Operator::RoutedFfn(f) => {
                        let Some(shared) = &f.shared else {
                            return Err("expected shared Qwen4 expert".into());
                        };
                        let FeedForwardUp::Gated { gate, up, .. } = &f.expert_up else {
                            return Err("expected gated Qwen4 experts".into());
                        };
                        let mut bytes = 0u64;
                        for desc in [gate, up, &f.expert_down] {
                            let t = tensors
                                .iter()
                                .find(|t| t.name == desc.name)
                                .ok_or("missing expert matrix")?;
                            bytes = bytes
                                .next_multiple_of(16)
                                .checked_add(t.nbytes / f.experts)
                                .ok_or("expert slot overflow")?;
                        }
                        stride = stride.max(bytes.next_multiple_of(16));
                        entries += f.experts;
                        selected += f.selected;
                        scratch += 4 * u128::from(
                            f.experts
                                + 2 * f.selected
                                + 2 * shared.intermediate.max(f.intermediate)
                                + d.hidden,
                        );
                    }
                    Operator::NGramInput(p) => {
                        let taps = p.mixing.as_ref().ok_or("missing PLE convolution")?;
                        state += 4 * u128::from(wide * (1 + (taps.kernel - 1) * taps.dilation));
                        let h = p.hash.heads().map_err(|e| e.to_string())?;
                        let table = tensors
                            .iter()
                            .find(|t| t.name == p.table.name)
                            .ok_or("missing PLE table")?;
                        scratch += u128::from(
                            h * p.width / table.encoding.block_elements()
                                * table.encoding.block_bytes()
                                + 4 * (h * p.width + wide + d.hidden),
                        );
                        fixed += 16;
                    }
                    _ => return Err("HIP Qwen4 supports routed text decoders".into()),
                }
            }
        }
        let ExitNorm::HyperConnectionHead(HyperConnectionExit {
            site: ExitSite::Own(exit),
            ..
        }) = &d.exit.norm
        else {
            return Err("expected Qwen4 output mix".into());
        };
        scratch += mix(exit);
        if stride == 0 {
            return Err("missing Qwen4 expert bank".into());
        }
        let n = |v| u64::try_from(v).map_err(|_| "HIP memory estimate overflow");
        Ok(Self {
            weights: n(fixed)?,
            recurrent: n(state)?,
            kv_per_token: n(kv)?,
            scratch: n(scratch)?,
            scores_per_token: n(score)?,
            streaming: Some(StreamingPlan {
                stride,
                expert_bytes: experts,
                lookup_bytes: lookup,
                entries,
                working_set: 2 * selected,
            }),
        })
    }
}
