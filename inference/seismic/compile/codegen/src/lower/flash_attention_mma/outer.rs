//! Register tiles for subgroups without a hardware matrix atom.
//! For both products the low two lane bits own four rows spaced four apart.
//! Remaining lane bits own strided keys in QK and adjacent column pairs in PV.
//! Each accumulator sees the contracted dimension in ascending order.

use super::*;

pub(super) struct Lane<B: SimtBuilder> {
    rows: [B::U32; 4],
    keys: Vec<B::U32>,
    columns: Vec<B::U32>,
    panel: u32,
    depth: u32,
}

impl<B: SimtBuilder> Lane<B> {
    pub(super) fn new(b: &B, lay: FlashAttentionMmaTileLayout, sg: B::U32, lane: B::U32) -> Self {
        let row = rem_u32_const(b, lane, 4);
        let col = div_u32_const(b, lane, 4);
        let pitch = lay.block_threads / lay.num_subgroups / 4;
        let cols = lay.w_tile / lay.num_subgroups;
        let origin = |n| b.mul_u32(sg, b.const_u32(n));
        let rows = std::array::from_fn(|i| b.add_u32(row, b.const_u32(i as u32 * 4)));
        let key_span = lay.kv_tile / lay.num_subgroups;
        let keys = (0..key_span / pitch)
            .map(|i| b.add_u32(origin(key_span), b.add_u32(col, b.const_u32(i * pitch))))
            .collect();
        // A narrow or odd panel ends with one scalar per lane. The preceding
        // pairs own adjacent columns so both halves use the same LDS word.
        let n = cols / pitch;
        let columns = (0..n)
            .map(|i| {
                let offset = if i + 1 == n && n % 2 != 0 {
                    b.add_u32(col, b.const_u32(i * pitch))
                } else {
                    b.add_u32(
                        b.mul_u32(col, b.const_u32(2)),
                        b.const_u32(i / 2 * 2 * pitch + i % 2),
                    )
                };
                b.add_u32(origin(cols), offset)
            })
            .collect();
        Self {
            rows,
            keys,
            columns,
            panel: lay.w_tile,
            depth: lay.kv_tile,
        }
    }

    pub(super) fn score_cells(&self, b: &B) -> Vec<B::F32> {
        (0..4 * self.keys.len())
            .map(|_| b.alloc_f32(b.const_f32(0.0)))
            .collect()
    }

    pub(super) fn output_cells(&self, b: &B, width: u32) -> Vec<B::F32> {
        (0..self.panel_cells() * (width / self.panel) as usize)
            .map(|_| b.alloc_f32(b.const_f32(0.0)))
            .collect()
    }

    fn panel_cells(&self) -> usize {
        self.columns.len() * 4
    }

    // Staging writes individual halves. The target guarantees a shared
    // 32-bit view of the same storage. Each pair starts on an even column.
    fn pair(b: &B, base: B::U32, row: B::U32, pitch: u32, col: B::U32) -> [B::F32; 2] {
        let idx = b.add_u32(b.mul_u32(row, b.const_u32(pitch)), col);
        let off = b.add_u32(base, b.mul_u32(idx, b.const_u32(2)));
        b.unpack_f16x2_to_f32(b.ld_shared_u32(off))
    }

    pub(super) fn score(
        &self,
        b: &B,
        q: B::U32,
        k: B::U32,
        cells: &[B::F32],
    ) -> Result<(), String> {
        b.for_loop_u32(
            b.const_u32(0),
            b.const_u32(self.panel),
            b.const_u32(2),
            None,
            |b, d| {
                let x = self.rows.map(|r| Self::pair(b, q, r, self.panel, d));
                for (j, &key) in self.keys.iter().enumerate() {
                    let y = Self::pair(b, k, key, self.panel, d);
                    for (i, a) in x.iter().enumerate() {
                        let dst = cells[i * self.keys.len() + j];
                        let lo = b.fma_f32(a[0], y[0], dst);
                        b.assign_f32(dst, b.fma_f32(a[1], y[1], lo));
                    }
                }
                Ok(())
            },
        )
    }

    pub(super) fn publish_scores(&self, b: &B, base: B::U32, cells: &[B::F32]) {
        for (i, row) in self.rows.iter().enumerate() {
            for (j, &key) in self.keys.iter().enumerate() {
                let idx = b.add_u32(b.mul_u32(*row, b.const_u32(self.depth)), key);
                let addr = b.add_u32(base, b.mul_u32(idx, b.const_u32(4)));
                b.st_shared_f32(addr, cells[i * self.keys.len() + j]);
            }
        }
    }

    pub(super) fn scale(&self, b: &B, base: B::U32, cells: &[B::F32]) {
        for (i, &r) in self.rows.iter().enumerate() {
            let factor = b.ld_shared_f32(b.add_u32(base, b.mul_u32(r, b.const_u32(4))));
            for panel in cells.chunks_exact(self.panel_cells()) {
                for &dst in &panel[i * self.panel_cells() / 4..(i + 1) * self.panel_cells() / 4] {
                    b.assign_f32(dst, b.mul_f32(dst, factor));
                }
            }
        }
    }

    pub(super) fn value(
        &self,
        b: &B,
        p: B::U32,
        v: B::U32,
        wb: u32,
        cells: &[B::F32],
    ) -> Result<(), String> {
        let start = wb as usize * self.panel_cells();
        b.for_loop_u32(
            b.const_u32(0),
            b.const_u32(self.depth),
            b.const_u32(2),
            None,
            |b, k| {
                let probs = self.rows.map(|r| Self::pair(b, p, r, self.depth, k));
                for (j, cols) in self.columns.chunks(2).enumerate() {
                    let load = |row| -> Result<_, String> {
                        if cols.len() == 2 {
                            return Ok(Self::pair(b, v, row, self.panel, cols[0]));
                        }
                        let idx = b.add_u32(b.mul_u32(row, b.const_u32(self.panel)), cols[0]);
                        let addr = b.add_u32(v, b.mul_u32(idx, b.const_u32(2)));
                        let x = b.cvt_f16_to_f32(b.ld_shared_u16(addr)?);
                        Ok([x, x])
                    };
                    let lo = load(k)?;
                    let hi = load(b.add_u32(k, b.const_u32(1)))?;
                    for (i, a) in probs.iter().enumerate() {
                        for h in 0..cols.len() {
                            let dst = cells[start + i * self.columns.len() + 2 * j + h];
                            let first = b.fma_f32(a[0], lo[h], dst);
                            b.assign_f32(dst, b.fma_f32(a[1], hi[h], first));
                        }
                    }
                }
                Ok(())
            },
        )
    }

    /// Only transfer at phase boundaries. A chained successor continues
    /// directly from the previous accumulator, including a divergent predecessor.
    pub(super) fn transfer(
        &self,
        b: &B,
        cells: &[B::F32],
        lay: FlashAttentionMmaTileLayout,
        g_outer: B::U32,
        g_extent: B::U32,
        mut visit: impl FnMut(&B, B::U32, B::U32, B::U32, B::F32) -> Result<(), String>,
    ) -> Result<(), String> {
        for (i, &row) in self.rows.iter().enumerate() {
            let q = div_u32_const(b, row, lay.packed_g);
            let g = rem_u32_const(b, row, lay.packed_g);
            let g = if lay.is_dynamic_g {
                b.add_u32(g_outer, g)
            } else {
                g
            };
            let active = b.and_pred(
                b.cmp_u32(SimtCmp::Lt, row, b.const_u32(lay.q_rows_active)),
                b.cmp_u32(SimtCmp::Lt, g, g_extent),
            );
            b.if_else(
                active,
                |b| {
                    for (wb, panel) in cells.chunks_exact(self.panel_cells()).enumerate() {
                        for (j, &col) in self.columns.iter().enumerate() {
                            let c = b.add_u32(col, b.const_u32(wb as u32 * self.panel));
                            visit(b, q, g, c, panel[i * self.columns.len() + j])?;
                        }
                    }
                    Ok(())
                },
                |_| Ok(()),
            )?;
        }
        Ok(())
    }
}
