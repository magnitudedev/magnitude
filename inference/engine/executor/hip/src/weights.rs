use super::{size, Address, Result};
use magnitude_artifacts::gguf::{ByteOrder, Encoding, GgufArtifact};
use magnitude_family_contracts::{ImportTransform, WeightDescriptor};
use seismic_hip::{Buffer, Queue};
use std::{collections::HashMap, rc::Rc};

pub(super) struct Import<'a> {
    queue: &'a Rc<Queue>,
    target: &'a GgufArtifact,
    buffers: HashMap<String, Rc<Buffer>>,
    pub bytes: u64,
    qwen: bool,
}

pub(super) struct Weight {
    buffer: Rc<Buffer>,
    offset: usize,
    pub kind: u32,
    pub rows: u32,
    pub cols: u32,
}

impl Weight {
    pub fn ptr(&self) -> Address {
        self.buffer.address().wrapping_byte_add(self.offset)
    }
}

impl<'a> Import<'a> {
    pub fn new(queue: &'a Rc<Queue>, target: &'a GgufArtifact) -> Result<Self> {
        if target.directory().byte_order != ByteOrder::Little {
            return Err("HIP requires little-endian GGUF".into());
        }
        Ok(Self {
            queue,
            target,
            buffers: HashMap::new(),
            bytes: 0,
            qwen: false,
        })
    }

    pub fn enable_qwen(&mut self) {
        self.qwen = true;
    }

    pub fn tensor(&self, name: &str) -> Result<magnitude_artifacts::gguf::TensorSlice> {
        self.target.tensor(name).map_err(|e| e.to_string())
    }

    pub fn constant(&mut self, bytes: &[u8]) -> Result<Buffer> {
        let buffer = self.queue.allocate(bytes.len())?;
        buffer.write(0, bytes)?;
        self.bytes += bytes.len() as u64;
        Ok(buffer)
    }

    pub fn f32(&mut self, descriptor: &WeightDescriptor) -> Result<Weight> {
        let weight = self.weight(descriptor)?;
        if weight.kind != Encoding::F32 as u32 {
            return Err(format!("HIP needs F32 for {}", descriptor.name));
        }
        Ok(weight)
    }

    pub fn weight(&mut self, descriptor: &WeightDescriptor) -> Result<Weight> {
        let slice = self.tensor(&descriptor.name)?;
        let encoding = slice.encoding;
        let common = matches!(
            encoding,
            Encoding::F32 | Encoding::F16 | Encoding::BF16 | Encoding::Q4K | Encoding::Q6K
        );
        if !(common || self.qwen && crate::qwen_encoding(encoding)) {
            return Err(format!(
                "HIP cannot import {} encoded as {encoding:?}",
                descriptor.name
            ));
        }
        let (rows, cols) = match descriptor.shape.as_slice() {
            [cols] => (1, *cols),
            [rows, cols] => (*rows, *cols),
            _ => {
                return Err(format!(
                    "HIP cannot import shape {:?} for {}",
                    descriptor.shape, descriptor.name
                ))
            }
        };
        let start = match descriptor.transforms.as_slice() {
            [] | [ImportTransform::MergeLeadingAxes] | [ImportTransform::Flatten] => 0,
            [ImportTransform::Rows(range)] if range.rows == rows => range.start,
            transforms => {
                return Err(format!(
                    "HIP cannot import {} with {transforms:?}",
                    descriptor.name
                ))
            }
        };
        let block = encoding.block_elements();
        if cols % block != 0 {
            return Err(format!(
                "HIP needs whole weight blocks in {}",
                descriptor.name
            ));
        }
        let row_bytes = cols / block * encoding.block_bytes();
        if start
            .checked_add(rows)
            .and_then(|n| n.checked_mul(row_bytes))
            .is_none_or(|end| end > slice.nbytes)
        {
            return Err(format!(
                "HIP weight {} exceeds its stored range",
                descriptor.name
            ));
        }
        let buffer = if let Some(buffer) = self.buffers.get(&descriptor.name) {
            buffer.clone()
        } else {
            let bytes = slice.read().map_err(|e| e.to_string())?;
            let buffer = Rc::new(self.constant(&bytes)?);
            self.buffers.insert(descriptor.name.clone(), buffer.clone());
            buffer
        };
        Ok(Weight {
            buffer,
            offset: (start * row_bytes) as usize,
            rows: size(rows)?,
            cols: size(cols)?,
            kind: encoding as u32,
        })
    }
}
