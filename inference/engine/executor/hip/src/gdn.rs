use super::*;

pub(super) struct Delta {
    pub(super) qkv: Weight,
    pub(super) conv: Weight,
    alpha: Weight,
    beta: Weight,
    a: Weight,
    bias: Weight,
    z: Weight,
    norm: Weight,
    output: Weight,
    heads: u32,
    width: u32,
    eps: f32,
    key_eps: f32,
    pub(super) history: Buffer,
    pub(super) state: Buffer,
    packed: Buffer,
    av: Buffer,
    bv: Buffer,
    zv: Buffer,
    out: Buffer,
}
impl Delta {
    pub fn bind(imp: &mut Import, queue: &Rc<Queue>, op: &GatedDelta) -> Result<Self> {
        let RecurrentDecay::PerHead {
            alpha,
            time_bias,
            decay,
        } = &op.decay
        else {
            return Err("Qwen4 requires per-head decay".into());
        };
        let GateProjection::Full(z) = &op.output_gate.projection else {
            return Err("Qwen4 requires a full gate projection".into());
        };
        let heads = size(op.key_heads)?;
        let width = size(op.width)?;
        let inner = size(op.width * op.value_heads)?;
        let channels = size(op.channels().map_err(|e| e.to_string())?)?;
        let mut total = 0;
        let mut buf = |n| floats(queue, n, &mut total);
        Ok(Self {
            qkv: imp.weight(&op.query_key_value)?,
            conv: imp.f32(&op.convolution)?,
            alpha: imp.weight(alpha)?,
            beta: imp.weight(&op.beta)?,
            a: imp.f32(decay)?,
            bias: imp.f32(time_bias)?,
            z: imp.weight(z)?,
            norm: imp.f32(&op.norm.weight)?,
            output: imp.weight(&op.output)?,
            heads,
            width,
            eps: op.norm.epsilon as f32,
            key_eps: op.key_norm_epsilon as f32,
            history: buf(channels as u64 * op.convolution_width)?,
            state: buf(inner as u64 * op.width)?,
            packed: buf(channels.into())?,
            av: buf(op.value_heads)?,
            bv: buf(op.value_heads)?,
            zv: buf(inner.into())?,
            out: buf(inner.into())?,
        })
    }
    pub fn step(&self, m: &Module, x: Address, out: Address, pos: u32) -> Result<()> {
        let qkv = self.packed.address();
        self.qkv.project(m, x, qkv, false)?;
        launch!(
            m,
            c"gdn_conv",
            blocks(self.qkv.rows),
            qkv,
            self.conv.ptr(),
            self.history.address(),
            self.qkv.rows,
            self.conv.cols,
            pos
        )?;
        launch!(
            m,
            c"gdn_normalize",
            rows(2 * self.heads),
            qkv,
            self.width,
            self.heads,
            self.key_eps
        )?;
        self.alpha.project(m, x, self.av.address(), false)?;
        self.beta.project(m, x, self.bv.address(), false)?;
        self.z.project(m, x, self.zv.address(), false)?;
        launch!(
            m,
            c"gdn_update",
            rows(self.z.rows),
            qkv,
            self.av.address(),
            self.bv.address(),
            self.a.ptr(),
            self.bias.ptr(),
            self.state.address(),
            self.out.address(),
            self.heads,
            self.width,
            pos
        )?;
        launch!(
            m,
            c"gdn_gate",
            rows(self.z.rows / self.width),
            self.out.address(),
            self.zv.address(),
            self.norm.ptr(),
            self.width,
            self.eps
        )?;
        self.output.project(m, self.out.address(), out, false)
    }
}
