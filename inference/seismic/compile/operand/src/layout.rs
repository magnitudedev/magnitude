//! GF(2) linear layout algebra (`LinearLayoutF2`), Gluon-style 4-tier conversion
//! verifier, and unified 6-backend MMA atom catalog.
//!
//! Single owner of:
//! 1. Typed `LinearLayoutF2` over `u64` bit-vectors (`DimKind`, `DimSpec`), supporting
//!    sub-byte `BitInWord` and `CodePlane` dimensions alongside `Reg`, `Lane`, `Subgroup`, `Cta`.
//! 2. Universal `NibbleOrder::SplitHalves` and resident `nvfp4g16a4@mma16` GF(2) layouts.
//! 3. Generalized GF(2) Gaussian elimination (`invert_and_compose_pull`, `divide_left`,
//!    rank-based `bank_conflict_ways_exact`).
//! 4. Gluon-style 4-tier layout transition verifier (`Tier0aZeroCostRename`,
//!    `Tier0bLocalBitPermute`, `Tier1SubgroupShuffle`, `Tier2ConflictFreeSmem`, `Tier3FailClosed`).
//! 5. Unified 6-backend MMA atom catalog (`SM120 m16n8k64 NVFP4`, `SM86/89 m16n8k16 F16`,
//!    `Apple M4 simdgroup 8x8`, `Apple M5 NAX OpaqueCooperative`,
//!    `AMD RDNA3/4 16x16x16 Wave32`, `Arm SME2 16x16 ZA`).

/// Named dimension kind in a [`LinearLayoutF2`], ordered by ascending hardware
/// communication cost (`BitInWord < CodePlane < Reg < Lane < Subgroup < Cta`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize)]
pub enum DimKind {
    // --- Hardware / physical input dimensions (ordered by ascending communication cost) ---
    /// Bit position inside a 32-bit register/word: `0..5` (bits 0..31).
    BitInWord,
    /// Physical code plane selector: `0` = low plane (`qs`/`ql`), `1` = high plane (`qh`/`hmask`).
    CodePlane,
    /// Thread-local register / word index (`u32` register slot).
    Reg,
    /// Intra-subgroup lane index (`0..log2(subgroup_width)`: 5 bits Warp32/Wave32/Simd32,
    /// 6 bits Wave64, 4 bits SME2/AVX512).
    Lane,
    /// Subgroup (warp / simdgroup / wavefront) index within CTA/threadgroup.
    Subgroup,
    /// CTA / workgroup tile coordinate.
    Cta,

    // --- Logical / memory output dimensions ---
    /// Bit index within the decoded integer/minifloat code value.
    CodeBit,
    /// Logical tensor coordinates inside the inner power-of-two tile.
    LogicalM,
    LogicalN,
    LogicalK,
    /// Physical SMEM / LDS 32-bit word address (for bank-conflict analysis).
    SmemWord,
    /// Physical byte offset inside a power-of-two plane span `[0 .. 2^b)`.
    ByteOffset,
}

/// Bit-slice descriptor for one named dimension in a [`LinearLayoutF2`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct DimSpec {
    pub kind: DimKind,
    /// Starting bit offset in the flat bit-vector.
    pub offset: u8,
    /// Number of bits (`extent = 1 << bits`).
    pub bits: u8,
}

impl DimSpec {
    /// Pack `(DimKind, bits)` pairs into contiguous non-overlapping [`DimSpec`]s starting at bit 0.
    /// Zero-bit dimensions are omitted; duplicate `DimKind`s or total bits > 64 are rejected.
    pub fn pack(specs: &[(DimKind, u8)]) -> Result<Vec<Self>, String> {
        let mut out = Vec::with_capacity(specs.len());
        let mut offset = 0u8;
        for &(kind, bits) in specs {
            if bits == 0 {
                continue;
            }
            if out.iter().any(|d: &DimSpec| d.kind == kind) {
                return Err(format!("duplicate DimKind {kind:?} in layout specification"));
            }
            let next = offset
                .checked_add(bits)
                .ok_or_else(|| "DimSpec total bit width overflow".to_string())?;
            if next > 64 {
                return Err(format!("DimSpec total bit width {next} exceeds 64"));
            }
            out.push(DimSpec { kind, offset, bits });
            offset = next;
        }
        Ok(out)
    }

    /// Bitmask for this dimension's slice in a flat `u64` bit-vector.
    #[inline]
    pub const fn mask(self) -> u64 {
        if self.bits == 0 {
            0
        } else if self.bits == 64 {
            u64::MAX
        } else {
            ((1u64 << self.bits) - 1) << self.offset
        }
    }
}

/// GF(2) linear layout over `u64` bit-vectors (`Triton LinearLayout`, Zhou et al. 2025).
///
/// Private fields enforce that every basis vector stays within `out_bits` and that typed
/// `in_dims` / `out_dims` are contiguous, non-overlapping, and unique per side.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct LinearLayoutF2 {
    in_dims: Vec<DimSpec>,
    out_dims: Vec<DimSpec>,
    in_bits: u8,
    out_bits: u8,
    /// Column `j` (`0..in_bits`) is the output bit-vector for input basis vector `e_j`.
    bases: Vec<u64>,
}

/// Exact GF(2) column rank of a set of `u64` vectors via Gaussian elimination.
pub fn gf2_rank(cols: &[u64]) -> usize {
    let mut basis = [0u64; 64];
    let mut rank = 0usize;
    for &col in cols {
        let mut v = col;
        while v != 0 {
            let lead = v.trailing_zeros() as usize;
            if basis[lead] == 0 {
                basis[lead] = v;
                rank += 1;
                break;
            }
            v ^= basis[lead];
        }
    }
    rank
}

fn validate_dims(dims: &[DimSpec], expected_bits: u8, side: &str) -> Result<(), String> {
    if dims.is_empty() {
        return Ok(());
    }
    let mut cursor = 0u8;
    for (i, d) in dims.iter().enumerate() {
        if d.bits == 0 {
            return Err(format!("{side}_dims[{i}] ({:?}) has 0 bits", d.kind));
        }
        if d.offset != cursor {
            return Err(format!(
                "{side}_dims[{i}] ({:?}) offset {} != expected {cursor}",
                d.kind, d.offset
            ));
        }
        if dims[..i].iter().any(|prev| prev.kind == d.kind) {
            return Err(format!("duplicate {side}_dims kind {:?}", d.kind));
        }
        cursor = cursor
            .checked_add(d.bits)
            .ok_or_else(|| format!("{side}_dims bit width overflow"))?;
    }
    if cursor != expected_bits {
        return Err(format!(
            "{side}_dims total bits {cursor} != expected {expected_bits}"
        ));
    }
    Ok(())
}

#[inline]
fn bit_mask_u64(bits: u8) -> u64 {
    if bits == 0 {
        0
    } else if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

impl LinearLayoutF2 {
    pub fn in_dims(&self) -> &[DimSpec] {
        &self.in_dims
    }

    pub fn out_dims(&self) -> &[DimSpec] {
        &self.out_dims
    }

    pub fn in_bits(&self) -> u8 {
        self.in_bits
    }

    pub fn out_bits(&self) -> u8 {
        self.out_bits
    }

    pub fn bases(&self) -> &[u64] {
        &self.bases
    }

    pub fn dim_spec_in(&self, kind: DimKind) -> Option<DimSpec> {
        self.in_dims.iter().copied().find(|d| d.kind == kind)
    }

    pub fn dim_spec_out(&self, kind: DimKind) -> Option<DimSpec> {
        self.out_dims.iter().copied().find(|d| d.kind == kind)
    }

    /// Untyped identity layout over `bits` bits (`0..=64`).
    pub fn identity(bits: u8) -> Self {
        assert!(bits <= 64, "LinearLayoutF2 identity bits {bits} exceeds 64");
        Self {
            in_dims: Vec::new(),
            out_dims: Vec::new(),
            in_bits: bits,
            out_bits: bits,
            bases: (0..bits).map(|i| 1u64 << i).collect(),
        }
    }

    /// Typed identity layout preserving `dims` on both input and output.
    pub fn identity_for_dims(dims: Vec<DimSpec>) -> Result<Self, String> {
        let total: u8 = dims.iter().try_fold(0u8, |acc, d| acc.checked_add(d.bits))
            .ok_or_else(|| "identity_for_dims bit width overflow".to_string())?;
        if total > 64 {
            return Err(format!("identity_for_dims total bits {total} exceeds 64"));
        }
        validate_dims(&dims, total, "in")?;
        let bases = (0..total).map(|i| 1u64 << i).collect();
        Ok(Self {
            in_dims: dims.clone(),
            out_dims: dims,
            in_bits: total,
            out_bits: total,
            bases,
        })
    }

    /// Untyped 32-bit constructor (retained for existing callers).
    pub fn from_bases(out_bits: u8, bases: Vec<u32>) -> Result<Self, String> {
        if out_bits > 32 || bases.len() > 32 {
            return Err(format!(
                "LinearLayoutF2 bit width exceeds 32: in={}, out={}",
                bases.len(),
                out_bits
            ));
        }
        let bases_u64 = bases.into_iter().map(u64::from).collect();
        Self::from_bases_u64(out_bits, bases_u64)
    }

    /// Untyped 64-bit constructor.
    pub fn from_bases_u64(out_bits: u8, bases: Vec<u64>) -> Result<Self, String> {
        if out_bits > 64 || bases.len() > 64 {
            return Err(format!(
                "LinearLayoutF2 bit width exceeds 64: in={}, out={}",
                bases.len(),
                out_bits
            ));
        }
        let valid_mask = bit_mask_u64(out_bits);
        for (i, &b) in bases.iter().enumerate() {
            if (b & !valid_mask) != 0 {
                return Err(format!(
                    "basis[{i}] = {b:#x} exceeds out_bits={out_bits} mask {valid_mask:#x}"
                ));
            }
        }
        Ok(Self {
            in_dims: Vec::new(),
            out_dims: Vec::new(),
            in_bits: bases.len() as u8,
            out_bits,
            bases,
        })
    }

    /// Typed constructor validating contiguous unique `DimSpec`s and `u64` basis bounds.
    pub fn from_dims_and_bases(
        in_dims: Vec<DimSpec>,
        out_dims: Vec<DimSpec>,
        bases: Vec<u64>,
    ) -> Result<Self, String> {
        let in_bits: u8 = in_dims
            .iter()
            .try_fold(0u8, |acc, d| acc.checked_add(d.bits))
            .ok_or_else(|| "in_dims bit width overflow".to_string())?;
        let out_bits: u8 = out_dims
            .iter()
            .try_fold(0u8, |acc, d| acc.checked_add(d.bits))
            .ok_or_else(|| "out_dims bit width overflow".to_string())?;
        if in_bits > 64 || out_bits > 64 {
            return Err(format!(
                "LinearLayoutF2 bit width exceeds 64: in={in_bits}, out={out_bits}"
            ));
        }
        if bases.len() != in_bits as usize {
            return Err(format!(
                "bases.len() ({}) != in_bits ({in_bits})",
                bases.len()
            ));
        }
        validate_dims(&in_dims, in_bits, "in")?;
        validate_dims(&out_dims, out_bits, "out")?;
        let valid_mask = bit_mask_u64(out_bits);
        for (i, &b) in bases.iter().enumerate() {
            if (b & !valid_mask) != 0 {
                return Err(format!(
                    "basis[{i}] = {b:#x} exceeds out_bits={out_bits} mask {valid_mask:#x}"
                ));
            }
        }
        Ok(Self {
            in_dims,
            out_dims,
            in_bits,
            out_bits,
            bases,
        })
    }

    /// Attach validated typed dimension descriptors to an existing bit-matrix.
    pub fn with_dims(
        self,
        in_dims: Vec<DimSpec>,
        out_dims: Vec<DimSpec>,
    ) -> Result<Self, String> {
        validate_dims(&in_dims, self.in_bits, "in")?;
        validate_dims(&out_dims, self.out_bits, "out")?;
        Ok(Self {
            in_dims,
            out_dims,
            ..self
        })
    }

    /// Apply the GF(2) linear map to input bit-vector `x`.
    pub fn apply(&self, mut x: u64) -> u64 {
        let mut out = 0u64;
        let mut i = 0usize;
        while x != 0 && i < self.bases.len() {
            if (x & 1) != 0 {
                out ^= self.bases[i];
            }
            x >>= 1;
            i += 1;
        }
        out
    }

    /// Compose `self(other(x))`.
    pub fn compose(&self, other: &Self) -> Self {
        let bases = other.bases.iter().map(|&b| self.apply(b)).collect();
        Self {
            in_dims: other.in_dims.clone(),
            out_dims: self.out_dims.clone(),
            in_bits: other.in_bits,
            out_bits: self.out_bits,
            bases,
        }
    }

    /// Exact GF(2) column rank of this layout.
    pub fn rank(&self) -> usize {
        gf2_rank(&self.bases)
    }

    /// Exact GF(2) inverse for bijective square layouts (`in_bits == out_bits <= 64`).
    pub fn invert(&self) -> Option<Self> {
        let n = self.in_bits as usize;
        if self.out_bits as usize != n || n > 64 {
            return None;
        }
        // Augmented matrix [M | I] over GF(2) using (lhs, rhs) u64 pairs.
        let mut rows: Vec<(u64, u64)> = (0..n)
            .map(|r| {
                let mut lhs = 0u64;
                for c in 0..n {
                    if ((self.bases[c] >> r) & 1) != 0 {
                        lhs |= 1u64 << c;
                    }
                }
                (lhs, 1u64 << r)
            })
            .collect();
        for col in 0..n {
            let pivot = (col..n).find(|&r| ((rows[r].0 >> col) & 1) != 0)?;
            rows.swap(col, pivot);
            let (p_lhs, p_rhs) = rows[col];
            for r in 0..n {
                if r != col && ((rows[r].0 >> col) & 1) != 0 {
                    rows[r].0 ^= p_lhs;
                    rows[r].1 ^= p_rhs;
                }
            }
        }
        let mut inv_bases = vec![0u64; n];
        for (r, &(_, inv_row)) in rows.iter().enumerate() {
            for c in 0..n {
                if ((inv_row >> c) & 1) != 0 {
                    inv_bases[c] |= 1u64 << r;
                }
            }
        }
        Some(Self {
            in_dims: self.out_dims.clone(),
            out_dims: self.in_dims.clone(),
            in_bits: self.out_bits,
            out_bits: self.in_bits,
            bases: inv_bases,
        })
    }

    /// Compute `self.invert().compose(other)` — the exact transfer map for bijective square layouts.
    pub fn invert_and_compose(&self, other: &Self) -> Option<Self> {
        Some(self.invert()?.compose(other))
    }

    /// Exact algebraic left-division `divide_left(A, B) -> Option<Q>` for instruction selection.
    ///
    /// Returns `Some(Q)` iff `A` tiles cleanly over hardware atom `B`:
    /// 1. Every output dimension of `B` embeds into `A`'s output dimensions.
    /// 2. For every input `DimKind` `d` of `B`, `A`'s leading `k_d` basis columns on `d`
    ///    equal `B`'s embedded basis columns on `d`.
    /// 3. The remaining columns `Q` satisfy subspace disjointness over GF(2):
    ///    `rank([B | Q]) == rank(B) + rank(Q)`.
    pub fn divide_left(a: &Self, b: &Self) -> Option<Self> {
        // 1. Embed B's output basis vectors into A's output bit-space.
        let b_embedded: Vec<u64> = match (a.out_dims.is_empty(), b.out_dims.is_empty()) {
            (true, true) => {
                if a.out_bits < b.out_bits {
                    return None;
                }
                b.bases.clone()
            }
            (false, false) => {
                let mut out_bit_map = Vec::with_capacity(b.out_bits as usize);
                for bd in &b.out_dims {
                    let ad = a.dim_spec_out(bd.kind)?;
                    if ad.bits < bd.bits {
                        return None;
                    }
                    for bit in 0..bd.bits {
                        out_bit_map.push(ad.offset + bit);
                    }
                }
                b.bases
                    .iter()
                    .map(|&col| {
                        let mut mapped = 0u64;
                        for (bit_idx, &target_bit) in out_bit_map.iter().enumerate() {
                            if ((col >> bit_idx) & 1) != 0 {
                                mapped |= 1u64 << target_bit;
                            }
                        }
                        mapped
                    })
                    .collect()
            }
            _ => return None,
        };

        // 2. Match leading basis columns on each input dimension and collect quotient columns Q.
        let (q_in_dims, q_bases) = match (a.in_dims.is_empty(), b.in_dims.is_empty()) {
            (true, true) => {
                if a.in_bits < b.in_bits {
                    return None;
                }
                let bn = b.in_bits as usize;
                if a.bases[..bn] != b_embedded[..] {
                    return None;
                }
                (Vec::new(), a.bases[bn..].to_vec())
            }
            (false, false) => {
                for bd in &b.in_dims {
                    let ad = a.dim_spec_in(bd.kind)?;
                    if ad.bits < bd.bits {
                        return None;
                    }
                    for bit in 0..bd.bits {
                        let a_col = a.bases[(ad.offset + bit) as usize];
                        let b_col = b_embedded[(bd.offset + bit) as usize];
                        if a_col != b_col {
                            return None;
                        }
                    }
                }
                let mut q_specs: Vec<(DimKind, u8)> = Vec::new();
                let mut q_cols: Vec<u64> = Vec::new();
                for ad in &a.in_dims {
                    let taken = b.dim_spec_in(ad.kind).map_or(0, |bd| bd.bits);
                    let rem = ad.bits - taken;
                    if rem > 0 {
                        q_specs.push((ad.kind, rem));
                        for bit in taken..ad.bits {
                            q_cols.push(a.bases[(ad.offset + bit) as usize]);
                        }
                    }
                }
                let dims = DimSpec::pack(&q_specs).ok()?;
                (dims, q_cols)
            }
            _ => return None,
        };

        // 3. Disjointness over GF(2): rank([B | Q]) == rank(B) + rank(Q).
        let rank_b = gf2_rank(&b_embedded);
        let rank_q = gf2_rank(&q_bases);
        let mut combined = Vec::with_capacity(b_embedded.len() + q_bases.len());
        combined.extend_from_slice(&b_embedded);
        combined.extend_from_slice(&q_bases);
        if gf2_rank(&combined) != rank_b + rank_q {
            return None;
        }

        Some(Self {
            in_dims: q_in_dims,
            out_dims: a.out_dims.clone(),
            in_bits: q_bases.len() as u8,
            out_bits: a.out_bits,
            bases: q_bases,
        })
    }

    /// Exact rank-based SMEM bank conflict multiplicity in `O(lane_bits)` bitwise operations:
    /// `bank_conflict_ways = 2^(rank(word_addr_cols) - rank(bank_cols))`.
    ///
    /// Returns `1` iff the access is completely bank-conflict-free (including broadcast reads
    /// where multiple lanes read the identical word address).
    pub fn bank_conflict_ways_exact(
        &self,
        lane_bits: u8,
        bank_shift: u8,
        bank_bits: u8,
    ) -> usize {
        let lane_cols: Vec<u64> = if let Some(lane_spec) = self.dim_spec_in(DimKind::Lane) {
            let take = lane_bits.min(lane_spec.bits);
            (0..take)
                .map(|b| self.bases[(lane_spec.offset + b) as usize])
                .collect()
        } else {
            let take = lane_bits.min(self.in_bits);
            (0..take).map(|b| self.bases[b as usize]).collect()
        };
        let bank_mask = bit_mask_u64(bank_bits);
        let word_cols: Vec<u64> = lane_cols.iter().map(|&c| c >> bank_shift).collect();
        let bank_cols: Vec<u64> = word_cols.iter().map(|&w| w & bank_mask).collect();
        let rank_addr = gf2_rank(&word_cols);
        let rank_bank = gf2_rank(&bank_cols);
        1usize << rank_addr.saturating_sub(rank_bank)
    }

    /// Maximum number of lanes in `0..(1 << lane_bits)` that collide on the same
    /// SMEM bank (`bank = (addr >> bank_shift) & (banks - 1)`). `1` = conflict-free.
    ///
    /// Uses exact `O(lane_bits)` GF(2) rank analysis whenever `banks` is a power of two.
    pub fn bank_conflict_ways(&self, lane_bits: u8, bank_shift: u8, banks: usize) -> usize {
        if banks.is_power_of_two() {
            return self.bank_conflict_ways_exact(
                lane_bits,
                bank_shift,
                banks.trailing_zeros() as u8,
            );
        }
        let mut counts = vec![0usize; banks.max(1)];
        let lanes = 1u64 << lane_bits;
        for lane in 0..lanes {
            let bank = ((self.apply(lane) >> bank_shift) as usize) % banks.max(1);
            counts[bank] += 1;
        }
        counts.into_iter().max().unwrap_or(1)
    }

    // -------------------------------------------------------------------------
    // Universal Sub-Byte Packed & Resident GF(2) Constructors
    // -------------------------------------------------------------------------

    /// Universal GF(2) permutation matrix for GGML `NibbleOrder::SplitHalves { half_elems }`.
    ///
    /// Covers `gguf_nvfp4` (`w=4, H=8, E=64`), `gguf_q4_0` (`w=4, H=16, E=32`),
    /// `gguf_q4_k` (`w=4, H=32, E=256`), `gguf_q6_k` `ql` (`w=4, H=64, E=256`) &
    /// `qh` (`w=2, H=32, E=256, high_plane=true`), `gguf_q3_k` `qs` (`w=2, H=32, E=256`) &
    /// `hmask` (`w=1, H=32, E=256, high_plane=true`), `gguf_q5_k`, and `gguf_q2_k`.
    ///
    /// When `is_high_plane == true`, adds a 1-bit `CodePlane` input dimension mapping to the
    /// top `CodeBit` so multi-plane codecs (`Q3_K`, `Q5_K`, `Q6_K`) remain bijective and share
    /// identical `LogicalK[0..5)` basis columns across `CodeLow` and `CodeHigh`.
    pub fn from_split_halves(
        bit_width: u8,
        half_elems: u16,
        block_elems: u32,
        is_high_plane: bool,
    ) -> Result<Self, String> {
        if !matches!(bit_width, 1 | 2 | 4) {
            return Err(format!(
                "SplitHalves bit_width must be 1, 2, or 4 (got {bit_width})"
            ));
        }
        if !half_elems.is_power_of_two() || half_elems < 4 {
            return Err(format!(
                "SplitHalves half_elems must be a power of two >= 4 (got {half_elems})"
            ));
        }
        if !block_elems.is_power_of_two() {
            return Err(format!(
                "SplitHalves block_elems must be a power of two (got {block_elems})"
            ));
        }
        let bw = bit_width.trailing_zeros() as u8; // 0, 1, or 2
        let slice_bits = 3 - bw; // log2(8 / bit_width): 3, 2, or 1
        let h = half_elems.trailing_zeros() as u8; // >= 2
        let k_bits = block_elems.trailing_zeros() as u8;
        let chunk_elem_bits = h + slice_bits;
        if k_bits < chunk_elem_bits {
            return Err(format!(
                "SplitHalves block_elems={block_elems} smaller than one chunk ({})",
                1u32 << chunk_elem_bits
            ));
        }
        let c_bits = k_bits - chunk_elem_bits;
        let reg_bits = (h - 2) + c_bits;
        let code_plane_bits = u8::from(is_high_plane);
        let code_out_bits = bw + code_plane_bits;

        let in_dims = DimSpec::pack(&[
            (DimKind::BitInWord, 5),
            (DimKind::CodePlane, code_plane_bits),
            (DimKind::Reg, reg_bits),
        ])?;
        let out_dims = DimSpec::pack(&[
            (DimKind::CodeBit, code_out_bits),
            (DimKind::LogicalK, k_bits),
        ])?;
        let k_off = code_out_bits;
        let mut bases = Vec::with_capacity((5 + code_plane_bits + reg_bits) as usize);

        // BitInWord[0..bw) -> CodeBit[0..bw)
        for b in 0..bw {
            bases.push(1u64 << b);
        }
        // BitInWord[bw..3) -> LogicalK[h .. h + 3 - bw) (split-half slice offset +H, +2H, ...)
        for s in 0..slice_bits {
            bases.push(1u64 << (k_off + h + s));
        }
        // BitInWord[3..5) -> LogicalK[0..2) (byte 0..3 inside u32 word)
        bases.push(1u64 << k_off);
        bases.push(1u64 << (k_off + 1));

        // Optional CodePlane[0] -> CodeBit[bw]
        if is_high_plane {
            bases.push(1u64 << bw);
        }

        // Reg[0..h-2) -> LogicalK[2..h) (u32 word index inside the H-byte chunk)
        for r in 0..(h - 2) {
            bases.push(1u64 << (k_off + 2 + r));
        }
        // Reg[h-2 .. h-2+c) -> LogicalK[h + slice_bits .. k_bits) (chunk index inside superblock)
        for c in 0..c_bits {
            bases.push(1u64 << (k_off + h + slice_bits + c));
        }

        Self::from_dims_and_bases(in_dims, out_dims, bases)
    }

    /// Universal GF(2) permutation matrix for `NibbleOrder::Sequential` packed code planes
    /// (`bit_width` ∈ `{1, 2, 4, 8}`, `block_elems` a power of two >= `32 / bit_width`).
    pub fn from_sequential_codes(bit_width: u8, block_elems: u32) -> Result<Self, String> {
        if !matches!(bit_width, 1 | 2 | 4 | 8) {
            return Err(format!(
                "Sequential bit_width must be 1, 2, 4, or 8 (got {bit_width})"
            ));
        }
        if !block_elems.is_power_of_two() {
            return Err(format!(
                "Sequential block_elems must be a power of two (got {block_elems})"
            ));
        }
        let bw = bit_width.trailing_zeros() as u8; // 0, 1, 2, 3
        let elems_per_word_bits = 5 - bw;
        let k_bits = block_elems.trailing_zeros() as u8;
        if k_bits < elems_per_word_bits {
            return Err(format!(
                "Sequential block_elems={block_elems} smaller than one u32 word ({})",
                1u32 << elems_per_word_bits
            ));
        }
        let reg_bits = k_bits - elems_per_word_bits;
        let in_dims = DimSpec::pack(&[(DimKind::BitInWord, 5), (DimKind::Reg, reg_bits)])?;
        let out_dims = DimSpec::pack(&[(DimKind::CodeBit, bw), (DimKind::LogicalK, k_bits)])?;
        let mut bases = Vec::with_capacity((5 + reg_bits) as usize);
        // Identity mapping: [BitInWord(5), Reg(reg_bits)] -> [CodeBit(bw), LogicalK(k_bits)]
        for i in 0..(5 + reg_bits) {
            bases.push(1u64 << i);
        }
        Self::from_dims_and_bases(in_dims, out_dims, bases)
    }

    /// Exact GF(2) permutation matrix for `NibbleOrder::Interleaved128` 4-bit code planes,
    /// matching `extract_plane_bits` (`nib = (slot % 4) * 2 + (slot / 4)` per 32-bit word).
    ///
    /// Fails closed for any `bit_width != 4` or non-power-of-two `block_elems < 8`.
    pub fn from_interleaved128(
        bit_width: u8,
        block_elems: u32,
        is_high_plane: bool,
    ) -> Result<Self, String> {
        if bit_width != 4 {
            return Err(format!(
                "Interleaved128 requires 4-bit codes (got bit_width={bit_width})"
            ));
        }
        if !block_elems.is_power_of_two() || block_elems < 8 {
            return Err(format!(
                "Interleaved128 block_elems must be a power of two >= 8 (got {block_elems})"
            ));
        }
        let bw = 2u8; // 4-bit codes -> 2 CodeBit bits
        let k_bits = block_elems.trailing_zeros() as u8;
        let reg_bits = k_bits - 3; // 8 nibbles per 32-bit word
        let code_plane_bits = u8::from(is_high_plane);
        let code_out_bits = bw + code_plane_bits;

        let in_dims = DimSpec::pack(&[
            (DimKind::BitInWord, 5),
            (DimKind::CodePlane, code_plane_bits),
            (DimKind::Reg, reg_bits),
        ])?;
        let out_dims = DimSpec::pack(&[
            (DimKind::CodeBit, code_out_bits),
            (DimKind::LogicalK, k_bits),
        ])?;
        let k_off = code_out_bits;
        let mut bases = Vec::with_capacity((5 + code_plane_bits + reg_bits) as usize);

        // BitInWord[0..2) -> CodeBit[0..2)
        bases.push(1u64 << 0);
        bases.push(1u64 << 1);
        // nib = (slot % 4) * 2 + (slot / 4):
        //   BitInWord[2] (nib[0]) -> LogicalK[2] (slot / 4)
        //   BitInWord[3] (nib[1]) -> LogicalK[0] (slot % 2)
        //   BitInWord[4] (nib[2]) -> LogicalK[1] ((slot / 2) % 2)
        bases.push(1u64 << (k_off + 2));
        bases.push(1u64 << k_off);
        bases.push(1u64 << (k_off + 1));

        if is_high_plane {
            bases.push(1u64 << bw);
        }

        // Reg[0..reg_bits) -> LogicalK[3..k_bits) (32-bit word index)
        for r in 0..reg_bits {
            bases.push(1u64 << (k_off + 3 + r));
        }
        Self::from_dims_and_bases(in_dims, out_dims, bases)
    }

    /// Resident `nvfp4g16a4@mma16` 16-row × 64-col code tile layout (`512 B` = 32 lanes × `v4.u32`):
    /// `[lane = 4*(n%8) + (k%32)/8][reg = 2*(k/32) + n/8][nib = k%8]`.
    ///
    /// Input: `[BitInWord(5) | Reg(2) | Lane(5)]`
    /// Output: `[CodeBit(2) | LogicalK(6) | LogicalN(4)]`
    pub fn nvfp4g16a4_mma16() -> Self {
        let in_dims = DimSpec::pack(&[
            (DimKind::BitInWord, 5),
            (DimKind::Reg, 2),
            (DimKind::Lane, 5),
        ])
        .expect("static nvfp4g16a4@mma16 in_dims");
        let out_dims = DimSpec::pack(&[
            (DimKind::CodeBit, 2),
            (DimKind::LogicalK, 6),
            (DimKind::LogicalN, 4),
        ])
        .expect("static nvfp4g16a4@mma16 out_dims");
        // Output offsets: CodeBit=0..2, LogicalK=2..8, LogicalN=8..12
        Self::from_dims_and_bases(
            in_dims,
            out_dims,
            vec![
                1 << 0,  // BitInWord[0] -> CodeBit[0]
                1 << 1,  // BitInWord[1] -> CodeBit[1]
                1 << 2,  // BitInWord[2] -> LogicalK[0]
                1 << 3,  // BitInWord[3] -> LogicalK[1]
                1 << 4,  // BitInWord[4] -> LogicalK[2]
                1 << 11, // Reg[0]       -> LogicalN[3] (n / 8)
                1 << 7,  // Reg[1]       -> LogicalK[5] (k / 32)
                1 << 5,  // Lane[0]      -> LogicalK[3] ((k%32)/8 bit 0)
                1 << 6,  // Lane[1]      -> LogicalK[4] ((k%32)/8 bit 1)
                1 << 8,  // Lane[2]      -> LogicalN[0] (n % 8 bit 0)
                1 << 9,  // Lane[3]      -> LogicalN[1] (n % 8 bit 1)
                1 << 10, // Lane[4]      -> LogicalN[2] (n % 8 bit 2)
            ],
        )
        .expect("static 12-bit nvfp4g16a4@mma16 layout")
    }

    // -------------------------------------------------------------------------
    // SMEM XOR Swizzles & Transposes
    // -------------------------------------------------------------------------

    /// General bank-conflict-free SMEM XOR swizzle over `(col_bits, row_bits)`:
    /// input `[col: col_bits | row: row_bits]` -> output `[col ^ row_low | row]`.
    pub fn smem_xor_swizzle(row_bits: u8, col_bits: u8) -> Result<Self, String> {
        let total = row_bits
            .checked_add(col_bits)
            .ok_or_else(|| "smem_xor_swizzle bit width overflow".to_string())?;
        if total > 64 {
            return Err(format!(
                "smem_xor_swizzle total bits {total} exceeds 64"
            ));
        }
        let xor_bits = row_bits.min(col_bits);
        let mut bases = Vec::with_capacity(total as usize);
        for c in 0..col_bits {
            bases.push(1u64 << c);
        }
        for r in 0..row_bits {
            let mut b = 1u64 << (col_bits + r);
            if r < xor_bits {
                b |= 1u64 << r;
            }
            bases.push(b);
        }
        Self::from_bases_u64(total, bases)
    }

    /// Standard 32-bank × 4B SMEM XOR swizzle (`32 × 32` 4B words, 10 bits total):
    /// conflict-free (`bank_conflict_ways == 1`) along both rows and columns.
    pub fn smem_xor_swizzle_32x4b() -> Self {
        Self::smem_xor_swizzle(5, 5).expect("5 + 5 <= 64 is always valid")
    }

    /// 2D transpose map swapping `[col: col_bits | row: row_bits]` <-> `[row: row_bits | col: col_bits]`.
    pub fn transpose_2d(row_bits: u8, col_bits: u8) -> Result<Self, String> {
        let total = row_bits
            .checked_add(col_bits)
            .ok_or_else(|| "transpose_2d bit width overflow".to_string())?;
        if total > 64 {
            return Err(format!("transpose_2d total bits {total} exceeds 64"));
        }
        let mut bases = Vec::with_capacity(total as usize);
        for c in 0..col_bits {
            bases.push(1u64 << (row_bits + c));
        }
        for r in 0..row_bits {
            bases.push(1u64 << r);
        }
        Self::from_bases_u64(total, bases)
    }

    // -------------------------------------------------------------------------
    // Legacy Untyped Hardware Fragment Constructors (preserved for downstream callers)
    // -------------------------------------------------------------------------

    /// CUDA `mma.sync.aligned.m16n8k16` A-fragment map (16×16 = 256 elems):
    /// input `[reg: 3 bits (0..3) | lane: 5 bits (3..8)]`
    /// -> output `[k: 4 bits (0..4) | m: 4 bits (4..8)]`.
    pub fn cuda_mma_m16n8k16_a() -> Self {
        Self::from_bases(
            8,
            vec![
                1 << 0, // reg0 -> k0
                1 << 7, // reg1 -> m3
                1 << 3, // reg2 -> k3
                1 << 1, // lane0 -> k1
                1 << 2, // lane1 -> k2
                1 << 4, // lane2 -> m0
                1 << 5, // lane3 -> m1
                1 << 6, // lane4 -> m2
            ],
        )
        .expect("static 8-bit m16n8k16 A fragment layout")
    }

    /// CUDA `mma.sync.aligned.m16n8k16` B-fragment map (16×8 = 128 elems):
    /// input `[reg: 2 bits (0..2) | lane: 5 bits (2..7)]`
    /// -> output `[n: 3 bits (0..3) | k: 4 bits (3..7)]`.
    pub fn cuda_mma_m16n8k16_b() -> Self {
        Self::from_bases(
            7,
            vec![
                1 << 3, // reg0 -> k0
                1 << 6, // reg1 -> k3
                1 << 4, // lane0 -> k1
                1 << 5, // lane1 -> k2
                1 << 0, // lane2 -> n0
                1 << 1, // lane3 -> n1
                1 << 2, // lane4 -> n2
            ],
        )
        .expect("static 7-bit m16n8k16 B fragment layout")
    }

    /// CUDA `mma.sync.aligned.m16n8k16` / `m16n8k64` C/D accumulator fragment map (16×8 = 128 elems):
    /// input `[reg: 2 bits (0..2) | lane: 5 bits (2..7)]`
    /// -> output `[n: 3 bits (0..3) | m: 4 bits (3..7)]`.
    pub fn cuda_mma_m16n8k16_c() -> Self {
        Self::from_bases(
            7,
            vec![
                1 << 0, // reg0 -> n0
                1 << 6, // reg1 -> m3
                1 << 1, // lane0 -> n1
                1 << 2, // lane1 -> n2
                1 << 3, // lane2 -> m0
                1 << 4, // lane3 -> m1
                1 << 5, // lane4 -> m2
            ],
        )
        .expect("static 7-bit m16n8 C fragment layout")
    }

    /// CUDA SM120 `mma.sync.aligned.m16n8k64` (NVFP4 block-scaled) A-fragment map (16×64 = 1024 elems):
    /// input `[elem_in_u32: 3 bits (0..3) | reg: 2 bits (3..5) | lane: 5 bits (5..10)]`
    /// -> output `[k: 6 bits (0..6) | m: 4 bits (6..10)]`.
    pub fn cuda_mma_m16n8k64_a() -> Self {
        Self::from_bases(
            10,
            vec![
                1 << 0, // elem0 -> k0
                1 << 1, // elem1 -> k1
                1 << 2, // elem2 -> k2
                1 << 9, // reg0  -> m3
                1 << 5, // reg1  -> k5
                1 << 3, // lane0 -> k3
                1 << 4, // lane1 -> k4
                1 << 6, // lane2 -> m0
                1 << 7, // lane3 -> m1
                1 << 8, // lane4 -> m2
            ],
        )
        .expect("static 10-bit m16n8k64 A fragment layout")
    }

    /// CUDA SM120 `mma.sync.aligned.m16n8k64` (NVFP4 block-scaled) B-fragment map (64×8 = 512 elems):
    /// input `[elem_in_u32: 3 bits (0..3) | reg: 1 bit (3) | lane: 5 bits (4..9)]`
    /// -> output `[n: 3 bits (0..3) | k: 6 bits (3..9)]`.
    pub fn cuda_mma_m16n8k64_b() -> Self {
        Self::from_bases(
            9,
            vec![
                1 << 3, // elem0 -> k0
                1 << 4, // elem1 -> k1
                1 << 5, // elem2 -> k2
                1 << 8, // reg0  -> k5
                1 << 6, // lane0 -> k3
                1 << 7, // lane1 -> k4
                1 << 0, // lane2 -> n0
                1 << 1, // lane3 -> n1
                1 << 2, // lane4 -> n2
            ],
        )
        .expect("static 9-bit m16n8k64 B fragment layout")
    }

    /// CUDA SM120 `mma.sync.aligned.m16n8k64` C/D accumulator fragment map (identical to `m16n8k16` C).
    pub fn cuda_mma_m16n8k64_c() -> Self {
        Self::cuda_mma_m16n8k16_c()
    }

    /// Metal 3 `8x8` `simdgroup_matrix` tile map (32 SIMD lanes × 2 regs = 64 elems):
    /// input `[reg: 1 bit (0) | lane: 5 bits (1..6)]`
    /// -> output `[col: 3 bits (0..3) | row: 3 bits (3..6)]`.
    pub fn metal_simdgroup_8x8() -> Self {
        Self::from_bases(
            6,
            vec![
                1 << 0, // reg0  -> col0
                1 << 1, // lane0 -> col1
                1 << 3, // lane1 -> row0
                1 << 2, // lane2 -> col2
                1 << 4, // lane3 -> row1
                1 << 5, // lane4 -> row2
            ],
        )
        .expect("static 6-bit Metal 8x8 simdgroup_matrix layout")
    }

    /// Vulkan `16x16` `VK_KHR_cooperative_matrix` tile map for Wave32 (32 lanes × 8 regs = 256 elems):
    /// input `[reg: 3 bits (0..3) | lane: 5 bits (3..8)]`
    /// -> output `[col: 4 bits (0..4) | row: 4 bits (4..8)]`.
    pub fn vulkan_coopmat_16x16() -> Self {
        Self::from_bases(
            8,
            vec![
                1 << 5, // reg0  -> row1
                1 << 6, // reg1  -> row2
                1 << 7, // reg2  -> row3
                1 << 0, // lane0 -> col0
                1 << 1, // lane1 -> col1
                1 << 2, // lane2 -> col2
                1 << 3, // lane3 -> col3
                1 << 4, // lane4 -> row0
            ],
        )
        .expect("static 8-bit Vulkan 16x16 Wave32 CoopMat layout")
    }

    /// Vulkan `16x16` `VK_KHR_cooperative_matrix` tile map for Wave64 (64 lanes × 4 regs = 256 elems):
    /// input `[reg: 2 bits (0..2) | lane: 6 bits (2..8)]`
    /// -> output `[col: 4 bits (0..4) | row: 4 bits (4..8)]`.
    pub fn vulkan_coopmat_16x16_wave64() -> Self {
        Self::from_bases(
            8,
            vec![
                1 << 6, // reg0  -> row2
                1 << 7, // reg1  -> row3
                1 << 0, // lane0 -> col0
                1 << 1, // lane1 -> col1
                1 << 2, // lane2 -> col2
                1 << 3, // lane3 -> col3
                1 << 4, // lane4 -> row0
                1 << 5, // lane5 -> row1
            ],
        )
        .expect("static 8-bit Vulkan 16x16 Wave64 CoopMat layout")
    }
}
