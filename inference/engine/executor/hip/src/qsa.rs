use super::*;

pub(super) struct AttentionSite {
    q: Weight,
    k: Weight,
    v: Weight,
    output: Weight,
    qn: Weight,
    kn: Weight,
    iq: Weight,
    ik: Weight,
    iqn: Weight,
    ikn: Weight,
    frequencies: Buffer,
    pairs: u32,
    heads: u32,
    kv: u32,
    width: u32,
    index_heads: u32,
    index_width: u32,
    pub(super) rate: u32,
    pub(super) top: u32,
    eps: f32,
    scale: f32,
    index_scale: f32,
    qg: Buffer,
    query: Buffer,
    raw: Buffer,
    keys: Buffer,
    values: Buffer,
    index_query: Buffer,
    pool: Buffer,
    index_keys: Buffer,
    index_scores: Buffer,
    pub(super) keep: Buffer,
    scores: Buffer,
    mixed: Buffer,
}
impl AttentionSite {
    pub fn bind(imp: &mut Import, queue: &Rc<Queue>, op: &Attention, context: u32) -> Result<Self> {
        let (
            QueryProjection::Full(q),
            OutputProjection::Full(o),
            HeadNorm::Rms(qn),
            [HistorySource {
                rows: HistoryRows::Own(RowProducer::Projected(kv)),
                reads: HistoryReads::Selected(Selection::Own(ix)),
                ..
            }],
        ) = (&op.query, &op.output, &op.query_norm, op.history.as_slice())
        else {
            return Err("unsupported Qwen4 attention layout".into());
        };
        let (
            ValueSource::Projected(v),
            HeadNorm::Rms(kn),
            IndexerKeys::Pooled(pool),
            HeadNorm::Rms(iqn),
        ) = (&kv.value, &kv.key_norm, &ix.keys, &ix.query.norm)
        else {
            return Err("unsupported Qwen4 indexer".into());
        };
        let PoolNorm::Pooled(ikn) = &pool.norm else {
            return Err("unsupported Qwen4 pooled key norm".into());
        };
        let Rotary::Interleaved {
            width: rot, base, ..
        } = &op.rotary
        else {
            return Err("expected Qwen text rotary configuration".into());
        };
        let frequencies: Vec<u8> = (0..rot / 2)
            .flat_map(|i| (base.powf(-2. * i as f64 / *rot as f64) as f32).to_ne_bytes())
            .collect();
        let rate = size(pool.rate)?;
        let count = context.div_ceil(rate) as u64;
        let qsize = op.heads * op.width;
        let kvsize = op.kv_heads * op.width;
        let isize = ix.heads * ix.width;
        if *rot > op.width || *rot > ix.width || *rot == 0 || !op.heads.is_multiple_of(op.kv_heads)
        {
            return Err("inconsistent Qwen4 rotary geometry".into());
        }
        let mut total = 0;
        let mut buf = |n| floats(queue, n, &mut total);
        Ok(Self {
            q: imp.weight(q)?,
            k: imp.weight(&kv.key)?,
            v: imp.weight(v)?,
            output: imp.weight(o)?,
            qn: imp.f32(&qn.weight)?,
            kn: imp.f32(&kn.weight)?,
            iq: imp.weight(&ix.query.projection)?,
            ik: imp.weight(&pool.projection)?,
            iqn: imp.f32(&iqn.weight)?,
            ikn: imp.f32(&ikn.weight)?,
            frequencies: imp.constant(&frequencies)?,
            pairs: size(rot / 2)?,
            heads: size(op.heads)?,
            kv: size(op.kv_heads)?,
            width: size(op.width)?,
            index_heads: size(ix.heads)?,
            index_width: size(ix.width)?,
            rate,
            top: size(ix.top)?,
            eps: qn.epsilon as f32,
            scale: op.scale as f32,
            index_scale: ix.scale as f32,
            qg: buf(2 * qsize)?,
            query: buf(qsize)?,
            raw: buf(kvsize.max(isize))?,
            keys: buf(kvsize * context as u64)?,
            values: buf(kvsize * context as u64)?,
            index_query: buf(isize)?,
            pool: buf(ix.width)?,
            index_keys: buf(count * ix.width)?,
            index_scores: buf(count)?,
            keep: buf(count)?,
            scores: buf(context as u64 * op.heads)?,
            mixed: buf(qsize)?,
        })
    }
    fn rotate(
        &self,
        m: &Module,
        input: Address,
        norm: &Weight,
        heads: u32,
        stride: u32,
        pos: u32,
        out: Address,
    ) -> Result<()> {
        launch!(
            m,
            c"qsa_norm_rope",
            rows(heads),
            input,
            norm.ptr(),
            self.frequencies.address(),
            self.pairs,
            norm.cols,
            stride,
            pos,
            self.eps,
            out
        )
    }
    pub fn step(&self, m: &Module, x: Address, out: Address, pos: u32) -> Result<()> {
        let length = pos + 1;
        let complete = length / self.rate;
        let phase = pos % self.rate;
        let raw = self.raw.address();
        let kv_width = self.kv * self.width;
        let shift = pos as usize * kv_width as usize * 4;
        self.q.project(m, x, self.qg.address(), false)?;
        self.rotate(
            m,
            self.qg.address(),
            &self.qn,
            self.heads,
            2 * self.width,
            pos,
            self.query.address(),
        )?;
        self.k.project(m, x, raw, false)?;
        self.rotate(
            m,
            raw,
            &self.kn,
            self.kv,
            self.width,
            pos,
            self.keys.address().wrapping_byte_add(shift),
        )?;
        self.v
            .project(m, x, self.values.address().wrapping_byte_add(shift), false)?;
        self.ik.project(m, x, raw, false)?;
        launch!(
            m,
            c"qsa_pool",
            blocks(self.index_width),
            raw,
            self.pool.address(),
            self.index_width,
            phase
        )?;
        if phase + 1 == self.rate {
            launch!(
                m,
                c"qsa_mean",
                blocks(self.index_width),
                self.pool.address(),
                self.index_width,
                self.rate
            )?;
            self.rotate(
                m,
                self.pool.address(),
                &self.ikn,
                1,
                self.index_width,
                pos - phase,
                self.index_keys
                    .address()
                    .wrapping_byte_add((pos / self.rate) as usize * self.index_width as usize * 4),
            )?;
        }
        let sparse = complete > self.top;
        if sparse {
            self.iq.project(m, x, raw, false)?;
            self.rotate(
                m,
                raw,
                &self.iqn,
                self.index_heads,
                self.index_width,
                pos,
                self.index_query.address(),
            )?;
            launch!(
                m,
                c"qsa_index_score",
                rows(complete),
                self.index_query.address(),
                self.index_keys.address(),
                self.index_heads,
                self.index_width,
                self.index_scale,
                self.index_scores.address()
            )?;
            launch!(
                m,
                c"qsa_select",
                blocks(complete),
                self.index_scores.address(),
                complete,
                self.top,
                self.keep.address()
            )?;
        }
        launch!(
            m,
            c"qsa_scores",
            [length, self.heads, 1],
            self.query.address(),
            self.keys.address(),
            self.keep.address(),
            u32::from(sparse),
            self.rate,
            complete,
            self.width,
            self.kv,
            self.heads / self.kv,
            length,
            self.scale,
            self.scores.address()
        )?;
        launch!(
            m,
            c"qsa_values",
            rows(self.heads),
            self.scores.address(),
            self.values.address(),
            self.qg.address(),
            self.width,
            self.heads / self.kv,
            kv_width,
            length,
            self.mixed.address()
        )?;
        self.output.project(m, self.mixed.address(), out, false)
    }
}
