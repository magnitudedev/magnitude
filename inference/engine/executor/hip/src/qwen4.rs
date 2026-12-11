//! Bind HIP operators from the same admitted GGUF decoder used by the graph executor.
use super::*;

#[path = "ple.rs"]
mod ple;
pub use ple::Qwen4Ple;

pub struct Qwen4Operators<'a> {
    queue: &'a Rc<Queue>,
    module: Rc<Module>,
    import: Import<'a>,
    definition: ModelDefinition,
}

impl<'a> Qwen4Operators<'a> {
    /// Inspect once per package. Sites share the compiled module and the
    /// importer's copy of each source tensor (including merged projections).
    pub fn new(
        queue: &'a Rc<Queue>,
        package: &'a Package,
        cache: Option<&dyn ArtifactStore>,
    ) -> Result<Self> {
        let definition =
            magnitude_family_qwen4exp::inspect_package(package).map_err(|e| e.to_string())?;
        let mut import = Import::new(queue, package.target())?;
        import.enable_qwen();
        let module = compile_module(
            queue,
            "qwen4.hip",
            concat!(
                include_str!(concat!(env!("OUT_DIR"), "/quant_tables.hip")),
                include_str!("quant.hip"),
                include_str!("projection.hip"),
                include_str!("sequence.hip"),
                include_str!("ple.hip"),
                include_str!("mix.hip")
            ),
            cache,
        )?;
        Ok(Self {
            queue,
            module: Rc::new(module),
            import,
            definition,
        })
    }

    pub fn decoder(&self) -> &Decoder {
        &self.definition.decoder
    }

    pub fn ple(&mut self, index: SublayerIndex) -> Result<Qwen4Ple> {
        let layer = self
            .definition
            .decoder
            .sublayer(index)
            .ok_or("unknown Qwen4 sublayer")?;
        let Operator::NGramInput(op) = &layer.op else {
            return Err("expected a Qwen4 PLE sublayer".into());
        };
        let table = self.import.tensor(&op.table.name)?;
        Qwen4Ple::bind(
            self.queue,
            &self.module,
            &mut self.import,
            table,
            op,
            self.definition.decoder.vocabulary,
        )
    }

    pub fn input_mix(&mut self, index: SublayerIndex) -> Result<Qwen4Mix> {
        let decoder = &self.definition.decoder;
        let layer = decoder.sublayer(index).ok_or("unknown Qwen4 sublayer")?;
        let InputNorm::HyperConnectionMix(HyperConnectionInput {
            site: HyperConnectionWeights::LowRankGated(site),
            norm: None,
        }) = &layer.input
        else {
            return Err("expected a low-rank Qwen4 input mix".into());
        };
        Qwen4Mix::bind(
            self.queue,
            &self.module,
            &mut self.import,
            site,
            decoder.hidden,
        )
    }

    pub fn output_mix(&mut self) -> Result<Qwen4Mix> {
        let decoder = &self.definition.decoder;
        let ExitNorm::HyperConnectionHead(HyperConnectionExit {
            site: ExitSite::Own(site),
            norm: None,
        }) = &decoder.exit.norm
        else {
            return Err("expected a low-rank Qwen4 output mix".into());
        };
        Qwen4Mix::bind(
            self.queue,
            &self.module,
            &mut self.import,
            site,
            decoder.hidden,
        )
    }
}

pub struct Qwen4Mix {
    queue: Rc<Queue>,
    module: Rc<Module>,
    hidden: u32,
    streams: u32,
    norm: Weight,
    epsilon: f32,
    down: Weight,
    up: Weight,
    inject: Option<(Weight, Buffer)>,
    normalized: Buffer,
    rank: Buffer,
    gates: Buffer,
    mixed: Buffer,
}

impl Qwen4Mix {
    fn bind(
        queue: &Rc<Queue>,
        module: &Rc<Module>,
        imp: &mut Import,
        site: &LowRankGatedSite,
        hidden: u64,
    ) -> Result<Self> {
        let norm = imp.f32(&site.norm.weight)?;
        let down = imp.weight(&site.down)?;
        let up = imp.weight(&site.up)?;
        let hidden = size(hidden)?;
        let wide = up.rows;
        if hidden == 0
            || wide == 0
            || wide % hidden != 0
            || norm.cols != wide
            || down.cols != wide
            || up.cols != down.rows
        {
            return Err("inconsistent HIP hyper-connection dimensions".into());
        }
        let streams = wide / hidden;
        let mut scratch = 0;
        let inject = if let Some(descriptor) = &site.inject {
            let weight = imp.weight(descriptor)?;
            if weight.rows != streams || weight.cols != wide {
                return Err("inconsistent HIP hyper-connection injection dimensions".into());
            }
            Some((weight, floats(queue, streams.into(), &mut scratch)?))
        } else {
            None
        };
        Ok(Self {
            queue: queue.clone(),
            module: module.clone(),
            hidden,
            streams,
            norm,
            epsilon: site.norm.epsilon as f32,
            normalized: floats(queue, wide.into(), &mut scratch)?,
            rank: floats(queue, down.rows.into(), &mut scratch)?,
            gates: floats(queue, wide.into(), &mut scratch)?,
            mixed: floats(queue, hidden.into(), &mut scratch)?,
            down,
            up,
            inject,
        })
    }

    /// The returned row and its scatter coefficients belong to the same input
    /// streams until the caller finishes this sublayer.
    pub fn mix<'m>(&'m mut self, streams: &'m mut Buffer) -> Result<MixedStreams<'m>> {
        let residual = streams.address_on(&self.queue, self.up.rows as usize * 4)?;
        let normalized = self.normalized.address();
        launch!(
            self.module,
            c"stream_norm",
            rows(self.streams),
            residual,
            self.norm.ptr(),
            self.hidden,
            self.epsilon,
            normalized
        )?;
        self.down
            .project(&self.module, normalized, self.rank.address(), false)?;
        launch!(
            self.module,
            c"stream_silu",
            blocks(self.down.rows),
            self.rank.address(),
            self.down.rows,
            self.streams
        )?;
        self.up.project(
            &self.module,
            self.rank.address(),
            self.gates.address(),
            false,
        )?;
        launch!(
            self.module,
            c"stream_mix",
            blocks(self.hidden),
            normalized,
            self.gates.address(),
            self.hidden,
            self.streams,
            self.mixed.address()
        )?;
        if let Some((weight, coefficients)) = &self.inject {
            weight.project(&self.module, normalized, coefficients.address(), false)?;
        }
        Ok(MixedStreams {
            site: self,
            streams,
        })
    }
}

pub struct MixedStreams<'a> {
    site: &'a Qwen4Mix,
    streams: &'a mut Buffer,
}

impl MixedStreams<'_> {
    /// FP32 activation consumed by the sublayer or output head.
    pub fn input(&self) -> &Buffer {
        &self.site.mixed
    }

    pub fn scatter(self, output: &Buffer) -> Result<()> {
        let site = self.site;
        let (_, coeff) = site.inject.as_ref().ok_or("an output mix has no scatter")?;
        let source = output.address_on(&site.queue, site.hidden as usize * 4)?;
        launch!(
            site.module,
            c"stream_scatter",
            blocks(site.up.rows),
            self.streams.address(),
            source,
            coeff.address(),
            site.hidden,
            site.streams
        )
    }
}

#[path = "expert.rs"]
mod expert;
#[path = "gdn.rs"]
mod gdn;
#[path = "qsa.rs"]
mod qsa;

enum Mixer {
    Delta(gdn::Delta),
    Attention(qsa::AttentionSite),
}
struct BlockStep {
    mix: Qwen4Mix,
    mixer: Mixer,
    ffn_mix: Qwen4Mix,
    ffn: expert::Experts,
    ple: Option<Qwen4Ple>,
}

/// A complete routed Qwen4 text decoder. All arithmetic, including routing,
/// runs on one native HIP stream. The host supplies the selected weight bytes.
pub struct Qwen4Model {
    module: Rc<Module>,
    blocks: Vec<BlockStep>,
    bank: expert::Bank,
    embedding: Weight,
    head: Weight,
    exit: Qwen4Mix,
    streams: Buffer,
    tmp: Buffer,
    logits: Buffer,
    wide: u32,
    position: u32,
    context: u32,
    pub weight_bytes: u64,
    pub state_bytes: u64,
    pub scratch_bytes: u64,
}

impl Qwen4Model {
    pub fn load(
        queue: &Rc<Queue>,
        package: &Package,
        context: u32,
        plan: &crate::MemoryPlan,
        slots: usize,
        cache: Option<&dyn ArtifactStore>,
    ) -> Result<Self> {
        let mut ops = Qwen4Operators::new(queue, package, cache)?;
        let decoder = &ops.definition.decoder;
        if context == 0 || context as u64 > decoder.context_limit {
            return Err("invalid Qwen4 context".into());
        }
        let ResidualForm::HyperConnections(hc) = &decoder.residual else {
            return Err("expected Qwen4 hyper-connections".into());
        };
        let hidden = decoder.hidden;
        let wide = size(hidden * hc.streams)?;
        let embedding = ops.import.weight(&decoder.entry.embedding)?;
        let head = ops.import.weight(&decoder.exit.output)?;
        let mut layers = Vec::with_capacity(decoder.blocks.len());
        for i in 0..decoder.blocks.len() {
            let at = |sublayer| SublayerIndex {
                block: i as u32,
                sublayer,
            };
            let mix = ops.input_mix(at(0))?;
            let ffn_mix = ops.input_mix(at(1))?;
            let block = &ops.definition.decoder.blocks[i];
            let mixer = match &block.sublayers[0].op {
                Operator::GatedDelta(op) => {
                    Mixer::Delta(gdn::Delta::bind(&mut ops.import, queue, op)?)
                }
                Operator::Attention(op) => Mixer::Attention(qsa::AttentionSite::bind(
                    &mut ops.import,
                    queue,
                    op,
                    context,
                )?),
                _ => return Err("unsupported Qwen4 mixer".into()),
            };
            let Operator::RoutedFfn(ff) = &block.sublayers[1].op else {
                return Err("expected routed Qwen4 FFN".into());
            };
            let ffn = expert::Experts::bind(&mut ops.import, queue, ff, hidden)?;
            let ple = if block.sublayers.len() == 3 {
                Some(ops.ple(at(2))?)
            } else {
                None
            };
            layers.push(BlockStep {
                mix,
                mixer,
                ffn_mix,
                ffn,
                ple,
            });
        }
        let exit = ops.output_mix()?;
        let stream = plan.streaming.as_ref().ok_or("missing HIP expert plan")?;
        let mut alloc = 0;
        let streams = floats(queue, wide.into(), &mut alloc)?;
        let tmp = floats(queue, hidden, &mut alloc)?;
        let logits = floats(queue, head.rows.into(), &mut alloc)?;
        let records =
            magnitude_executor::ExpertRecordMap::new(layers.iter().map(|b| (0, b.ffn.count())));
        let bank = expert::Bank::new(queue, stream.stride as usize, slots, records)?;
        let (required, state_bytes) = plan.at_context(context as u64)?;
        let scratch_bytes = required - state_bytes - plan.weights - stream.stride;
        let weight_bytes = ops.import.bytes + bank.allocated_bytes();
        Ok(Self {
            module: ops.module,
            blocks: layers,
            bank,
            streams,
            tmp,
            logits,
            embedding,
            head,
            exit,
            wide,
            position: 0,
            context,
            weight_bytes,
            state_bytes,
            scratch_bytes,
        })
    }
    pub fn reset(&mut self) {
        self.position = 0;
        for b in &mut self.blocks {
            if let Some(p) = &mut b.ple {
                p.reset()
            }
        }
    }
    pub fn bank_stats(&self) -> (u64, u64, u64) {
        (self.bank.hits, self.bank.misses, self.bank.transferred)
    }

    pub fn step(&mut self, token: u32, readout: bool) -> Result<Option<Vec<f32>>> {
        if token >= self.embedding.rows || self.position >= self.context {
            return Err("Qwen4 token or position out of range".into());
        }
        launch!(
            self.module,
            c"token_streams",
            blocks(self.wide),
            self.embedding.ptr(),
            self.embedding.kind,
            token,
            self.embedding.cols,
            self.wide,
            self.streams.address()
        )?;
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let mix = b.mix.mix(&mut self.streams)?;
            match &b.mixer {
                Mixer::Delta(d) => d.step(
                    &self.module,
                    mix.input().address(),
                    self.tmp.address(),
                    self.position,
                )?,
                Mixer::Attention(a) => a.step(
                    &self.module,
                    mix.input().address(),
                    self.tmp.address(),
                    self.position,
                )?,
            }
            mix.scatter(&self.tmp)?;
            let mix = b.ffn_mix.mix(&mut self.streams)?;
            b.ffn.step(
                &self.module,
                i,
                &mut self.bank,
                mix.input().address(),
                self.tmp.address(),
            )?;
            mix.scatter(&self.tmp)?;
            if let Some(ple) = &mut b.ple {
                ple.apply(token, &mut self.streams)?
            }
        }
        self.position += 1;
        if !readout {
            return Ok(None);
        }
        let mix = self.exit.mix(&mut self.streams)?;
        self.head.project(
            &self.module,
            mix.input().address(),
            self.logits.address(),
            false,
        )?;
        let mut bytes = vec![0; self.head.rows as usize * 4];
        self.logits.read(0, &mut bytes)?;
        Ok(Some(
            bytes
                .chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                .collect(),
        ))
    }
}

#[cfg(test)]
#[path = "qwen4_boundaries.rs"]
mod boundaries;
