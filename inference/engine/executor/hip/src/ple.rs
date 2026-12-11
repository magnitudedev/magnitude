//! Single-sequence Qwen4 per-layer embedding (PLE). The large n-gram
//! table stays in its GGUF shard. Projections, gates and state stay on HIP.
use super::*;
use magnitude_artifacts::gguf::{Encoding, TensorSlice};

pub struct Qwen4Ple {
    queue: Rc<Queue>,
    module: Rc<Module>,
    vocab: u64,
    hash: NGramHash,
    preceding: Vec<u64>,
    position: u64,
    table: TensorSlice,
    row_bytes: usize,
    staging: Vec<u8>,
    packed: Buffer,
    codebook: Buffer,
    embedding: Buffer,
    key: Weight,
    value: Weight,
    keys: Buffer,
    values: Buffer,
    key_norm: Weight,
    query_norm: Weight,
    conv_norm: Weight,
    conv: Weight,
    history: Buffer,
    dilation: u32,
    window: u32,
    epsilon: f32,
}

impl Qwen4Ple {
    pub(super) fn bind(
        queue: &Rc<Queue>,
        module: &Rc<Module>,
        imp: &mut Import,
        table: TensorSlice,
        op: &NGramInput,
        vocab: u64,
    ) -> Result<Self> {
        let (
            NGramGate::Norms {
                key: key_norm,
                query: query_norm,
            },
            Some(mix),
        ) = (&op.gate, &op.mixing)
        else {
            return Err("HIP Qwen4 PLE requires key/query RMS gates and causal convolution".into());
        };
        if !op.table.transforms.is_empty()
            || !matches!(
                table.encoding,
                Encoding::Iq4Nl | Encoding::BF16 | Encoding::F16 | Encoding::F32
            )
            || !op.width.is_multiple_of(table.encoding.block_elements())
        {
            return Err(format!(
                "unsupported HIP PLE table encoding/layout {:?} at width {}",
                table.encoding, op.width
            ));
        }
        let heads = op.hash.heads().map_err(|e| e.to_string())?;
        let row_bytes = op.width / table.encoding.block_elements() * table.encoding.block_bytes();
        let packed_bytes = row_bytes
            .checked_mul(heads)
            .ok_or("HIP PLE row buffer overflow")?;
        let key = imp.weight(&op.key)?;
        let value = imp.weight(&op.value)?;
        let conv = imp.weight(&mix.taps)?;
        let dilation = size(mix.dilation)?;
        let window = (conv.cols - 1)
            .checked_mul(dilation)
            .and_then(|v| v.checked_add(1))
            .ok_or("HIP PLE history length overflow")?;
        let hidden = value.rows;
        let wide = key.rows;
        if hidden == 0
            || wide == 0
            || wide % hidden != 0
            || conv.rows != wide
            || key.cols != value.cols
            || u64::from(key.cols) != heads * op.width
        {
            return Err("inconsistent HIP PLE tensor dimensions".into());
        }
        let mut scratch = 0;
        let packed_bytes =
            usize::try_from(packed_bytes).map_err(|_| "HIP PLE row buffer too large")?;
        Ok(Self {
            module: module.clone(),
            vocab,
            hash: op.hash.clone(),
            preceding: Vec::new(),
            position: 0,
            table,
            row_bytes: row_bytes as usize,
            staging: vec![0; packed_bytes],
            packed: queue.allocate(packed_bytes)?,
            codebook: imp.constant(&magnitude_ggml::tables::KVALUES_IQ4NL.map(|v| v as u8))?,
            embedding: floats(queue, key.cols.into(), &mut scratch)?,
            keys: floats(queue, wide.into(), &mut scratch)?,
            values: floats(queue, hidden.into(), &mut scratch)?,
            key_norm: imp.f32(key_norm)?,
            query_norm: imp.f32(query_norm)?,
            conv_norm: imp.f32(&mix.norm)?,
            history: floats(queue, u64::from(wide) * u64::from(window), &mut scratch)?,
            key,
            value,
            conv,
            dilation,
            window,
            epsilon: op.epsilon as f32,
            queue: queue.clone(),
        })
    }

    /// Number of FP32 elements in the decoder's residual streams for one token.
    pub fn stream_elements(&self) -> usize {
        self.key.rows as usize
    }

    pub fn reset(&mut self) {
        self.preceding.clear();
        self.position = 0;
    }

    /// Add this position's PLE contribution to the caller's device-resident
    /// residual streams in place, and advance its token and convolution histories.
    pub fn apply(&mut self, token: u32, streams: &mut Buffer) -> Result<()> {
        let token = u64::from(token);
        if token >= self.vocab {
            return Err(format!(
                "PLE token {token} outside vocabulary {}",
                self.vocab
            ));
        }
        let residual = streams.address_on(&self.queue, self.stream_elements() * 4)?;
        let next = self
            .position
            .checked_add(1)
            .ok_or("HIP PLE position overflow")?;
        let selected = self.hash.rows(&self.preceding, &[token]);
        for (row, dest) in selected
            .into_iter()
            .zip(self.staging.chunks_exact_mut(self.row_bytes))
        {
            let width = self.row_bytes as u64;
            if row >= self.table.nbytes / width {
                return Err(format!("PLE row {row} outside its GGUF tensor"));
            }
            self.table
                .source
                .read_into(self.table.offset + row * width, dest)
                .map_err(|e| e.to_string())?;
        }
        self.packed.write(0, &self.staging)?;
        let input = self.embedding.address();
        launch!(
            self.module,
            c"ple_unpack",
            blocks(self.key.cols),
            self.packed.address(),
            self.table.encoding as u32,
            self.key.cols,
            self.codebook.address(),
            input
        )?;
        self.key
            .project(&self.module, input, self.keys.address(), false)?;
        self.value
            .project(&self.module, input, self.values.address(), false)?;
        launch!(
            self.module,
            c"ple_inject",
            rows(self.key.rows / self.value.rows),
            residual,
            self.keys.address(),
            self.values.address(),
            self.key_norm.ptr(),
            self.query_norm.ptr(),
            self.conv_norm.ptr(),
            self.conv.ptr(),
            self.conv.kind,
            self.value.rows,
            self.conv.cols,
            self.dilation,
            self.window,
            self.position,
            self.epsilon,
            self.history.address()
        )?;
        if self.preceding.len() as u64 == self.hash.context {
            self.preceding.remove(0);
        }
        self.preceding.push(token);
        self.position = next;
        Ok(())
    }
}
