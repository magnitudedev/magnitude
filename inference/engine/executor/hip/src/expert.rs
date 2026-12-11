use super::*;
use magnitude_artifacts::gguf::TensorSlice;
use magnitude_executor::ExpertRecordMap;
use std::collections::BTreeSet;

struct Matrix {
    tensor: TensorSlice,
    bytes: usize,
    rows: u32,
    cols: u32,
    offset: usize,
}
impl Matrix {
    fn bind(imp: &Import, desc: &WeightDescriptor, experts: u64, offset: usize) -> Result<Self> {
        let t = imp.tensor(&desc.name)?;
        let [count, rows, cols] = desc.shape[..] else {
            return Err("expected an expert matrix stack".into());
        };
        if count != experts
            || desc.shape != t.shape
            || !desc.transforms.is_empty()
            || !crate::qwen_encoding(t.encoding)
            || cols % t.encoding.block_elements() != 0
        {
            return Err(format!("unsupported expert layout for {}", desc.name));
        }
        let bytes = usize::try_from(t.nbytes / count).map_err(|_| "expert matrix too large")?;
        Ok(Self {
            tensor: t,
            bytes,
            rows: size(rows)?,
            cols: size(cols)?,
            offset,
        })
    }
    fn project(&self, m: &Module, slot: Address, x: Address, out: Address) -> Result<()> {
        launch!(
            m,
            c"projection",
            rows(self.rows),
            slot.wrapping_byte_add(self.offset),
            self.tensor.encoding as u32,
            x,
            self.cols,
            out,
            0u32
        )
    }
}

pub(super) struct Bank {
    storage: Buffer,
    staging: Vec<u8>,
    stride: usize,
    capacity: usize,
    records: ExpertRecordMap,
    last_used: Vec<u64>,
    age: BTreeSet<(u64, usize, u32)>,
    clock: u64,
    pub hits: u64,
    pub misses: u64,
    pub transferred: u64,
}
impl Bank {
    pub fn new(
        q: &Rc<Queue>,
        stride: usize,
        capacity: usize,
        records: ExpertRecordMap,
    ) -> Result<Self> {
        if stride == 0 || capacity == 0 {
            return Err("HIP expert bank needs at least one slot".into());
        }
        // hipMemGetInfo is a snapshot. Compiling the module and allocating the fixed
        // buffers can reduce it; contiguous allocations may fail sooner under load.
        let mut capacity = capacity.min(q.memory()?.0 / stride);
        let storage = loop {
            if capacity == 0 {
                return Err(format!(
                    "HIP expert bank needs a contiguous {stride}-byte slot, available {} bytes",
                    q.memory()?.0
                ));
            }
            if let Some(buffer) =
                q.try_allocate(capacity.checked_mul(stride).ok_or("bank size overflow")?)?
            {
                break buffer;
            }
            capacity /= 2;
        };
        Ok(Self {
            storage,
            staging: vec![0; stride],
            stride,
            capacity,
            records,
            last_used: vec![0; capacity],
            age: BTreeSet::new(),
            clock: 0,
            hits: 0,
            misses: 0,
            transferred: 0,
        })
    }
    pub(super) fn allocated_bytes(&self) -> u64 {
        (self.capacity * self.stride) as u64
    }
    fn slot(&mut self, layer: usize, expert: u32, matrices: &[Matrix; 3]) -> Result<Address> {
        self.clock += 1;
        let slot = if let Some(slot) = self.records.held(layer, expert as usize) {
            self.age.remove(&(self.last_used[slot], layer, expert));
            self.hits += 1;
            slot
        } else {
            let used = matrices[2].offset + matrices[2].bytes;
            if used > self.stride {
                return Err("planned HIP expert slot too small".into());
            }
            for mat in matrices {
                let off = mat.tensor.offset + u64::from(expert) * mat.bytes as u64;
                mat.tensor
                    .source
                    .read_into(off, &mut self.staging[mat.offset..mat.offset + mat.bytes])
                    .map_err(|e| e.to_string())?;
            }
            let slot = if self.age.len() == self.capacity {
                let (_, l, e) = self.age.pop_first().expect("full bank");
                self.records.unhold(l, e as usize)
            } else {
                self.age.len()
            };
            // This transfer follows the last projection on the same queue. Its
            // completion permits staging reuse, including when there is a single slot.
            self.storage
                .write(slot * self.stride, &self.staging[..used])?;
            self.records.hold(layer, expert as usize, slot);
            self.misses += 1;
            self.transferred += used as u64;
            slot
        };
        self.last_used[slot] = self.clock;
        self.age.insert((self.clock, layer, expert));
        Ok(self.storage.address().wrapping_byte_add(slot * self.stride))
    }
}

pub(super) struct Experts {
    router: Weight,
    shared_gate: Weight,
    shared_up: Weight,
    shared_down: Weight,
    shared_router: Weight,
    matrices: [Matrix; 3],
    selected: u32,
    logits: Buffer,
    choices: Buffer,
    gate: Buffer,
    up: Buffer,
    tmp: Buffer,
    last: Vec<u8>,
}
fn gated(up: &FeedForwardUp) -> Result<(&WeightDescriptor, &WeightDescriptor)> {
    match up {
        FeedForwardUp::Gated {
            activation: ActivationFunction::Silu,
            limit: None,
            gate,
            up,
        } => Ok((gate, up)),
        _ => Err("expected SwiGLU projections".into()),
    }
}
impl Experts {
    pub fn bind(imp: &mut Import, q: &Rc<Queue>, op: &RoutedFfn, hidden: u64) -> Result<Self> {
        let shared = op.shared.as_ref().ok_or("Qwen4 requires shared expert")?;
        let SharedExpertGate::Sigmoid(r) = &shared.gate else {
            return Err("expected a gated shared expert".into());
        };
        let (sg, su) = gated(&shared.up)?;
        let (g, u) = gated(&op.expert_up)?;
        let gate = Matrix::bind(imp, g, op.experts, 0)?;
        let up = Matrix::bind(imp, u, op.experts, gate.bytes.next_multiple_of(16))?;
        let down = Matrix::bind(
            imp,
            &op.expert_down,
            op.experts,
            (up.offset + up.bytes).next_multiple_of(16),
        )?;
        let mut total = 0;
        let mut buf = |n| floats(q, n, &mut total);
        let inner = shared.intermediate.max(op.intermediate);
        Ok(Self {
            router: imp.weight(&op.router.weight)?,
            shared_gate: imp.weight(sg)?,
            shared_up: imp.weight(su)?,
            shared_down: imp.weight(&shared.down)?,
            shared_router: imp.weight(r)?,
            matrices: [gate, up, down],
            selected: size(op.selected)?,
            logits: buf(op.experts)?,
            choices: buf(2 * op.selected)?,
            gate: buf(inner)?,
            up: buf(inner)?,
            tmp: buf(hidden)?,
            last: vec![0; op.selected as usize * 8],
        })
    }
    pub(super) fn count(&self) -> usize {
        self.router.rows as usize
    }
    pub(super) fn shared(&self, m: &Module, x: Address, out: Address) -> Result<()> {
        let (g, u, log) = (
            self.gate.address(),
            self.up.address(),
            self.logits.address(),
        );
        self.shared_gate.project(m, x, g, false)?;
        self.shared_up.project(m, x, u, false)?;
        launch!(
            m,
            c"expert_swiglu",
            blocks(self.shared_up.rows),
            g,
            u,
            self.shared_up.rows
        )?;
        self.shared_down.project(m, g, out, false)?;
        self.shared_router.project(m, x, log, false)?;
        launch!(
            m,
            c"shared_gate",
            blocks(self.shared_down.rows),
            out,
            log,
            self.shared_down.rows
        )?;
        Ok(())
    }
    #[cfg(test)]
    pub fn choices(&self) -> &[u8] {
        &self.last
    }
    pub fn step(
        &mut self,
        m: &Module,
        layer: usize,
        bank: &mut Bank,
        x: Address,
        out: Address,
    ) -> Result<()> {
        let log = self.logits.address();
        let g = self.gate.address();
        let u = self.up.address();
        self.router.project(m, x, log, false)?;
        launch!(
            m,
            c"expert_top",
            rows(1),
            log,
            self.router.rows,
            self.selected,
            self.choices.address()
        )?;
        self.choices.read(0, &mut self.last)?;
        self.shared(m, x, out)?;
        let (ids, weights) = self.last.split_at(self.selected as usize * 4);
        for (id, weight) in ids.chunks_exact(4).zip(weights.chunks_exact(4)) {
            let e = u32::from_ne_bytes(id.try_into().unwrap());
            if e >= self.router.rows {
                return Err("invalid HIP expert selection".into());
            }
            let coeff = f32::from_ne_bytes(weight.try_into().unwrap());
            let slot = bank.slot(layer, e, &self.matrices)?;
            let [gate, up, down] = &self.matrices;
            gate.project(m, slot, x, g)?;
            up.project(m, slot, x, u)?;
            launch!(m, c"expert_swiglu", blocks(up.rows), g, u, up.rows)?;
            down.project(m, slot, g, self.tmp.address())?;
            launch!(
                m,
                c"expert_combine",
                blocks(down.rows),
                out,
                self.tmp.address(),
                down.rows,
                coeff
            )?;
        }
        Ok(())
    }
}
