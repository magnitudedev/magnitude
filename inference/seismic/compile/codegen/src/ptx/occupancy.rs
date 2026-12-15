use super::*;

/// Architectural SM register-file geometry shared across NVIDIA SM80–SM121.
const CUDA_MAX_REGS_PER_SM: u32 = 65_536;
const CUDA_SUBPARTITIONS_PER_SM: u32 = 4;
const CUDA_REGS_PER_SUBPARTITION: u32 = CUDA_MAX_REGS_PER_SM / CUDA_SUBPARTITIONS_PER_SM;
const CUDA_REG_ALLOC_GRANULARITY: u32 = 8;
const CUDA_WARP_SIZE: u32 = 32;

/// Cap `.minnctapersm` against BOTH architectural SM occupancy ceilings
/// (`max_ctas_per_sm` and `max_warps_per_sm / warps_per_cta`) AND the kernel's
/// exact backward-dataflow peak live 32-bit register demand so `ptxas` is never
/// forced to spill live registers to local memory (`__local_depot`) or given an
/// impossible occupancy directive, while NEVER silently lowering an explicit
/// legal `required_min_ctas` floor due to register pressure.
pub(super) fn cap_min_ctas_per_sm_for_regs(
    target: PtxTarget,
    body: &str,
    block_threads: u32,
    requested_min_ctas: u32,
    required_min_ctas: u32,
) -> u32 {
    if block_threads == 0 {
        return requested_min_ctas.min(target.max_ctas_per_sm());
    }
    let warps_per_cta = block_threads.div_ceil(CUDA_WARP_SIZE).max(1);
    let hw_max_ctas = target
        .max_ctas_per_sm()
        .min(target.max_warps_per_sm() / warps_per_cta)
        .max(1);
    let clamped_req = requested_min_ctas.min(hw_max_ctas);
    let floor = required_min_ctas.max(1).min(clamped_req);
    if clamped_req <= floor {
        return clamped_req;
    }
    let peak_live_regs = estimate_ptx_peak_live_regs(body);
    let alloc_regs = peak_live_regs
        .max(CUDA_REG_ALLOC_GRANULARITY)
        .div_ceil(CUDA_REG_ALLOC_GRANULARITY)
        * CUDA_REG_ALLOC_GRANULARITY;
    let max_ctas_by_regs = if warps_per_cta >= CUDA_SUBPARTITIONS_PER_SM {
        let warps_per_subpart = warps_per_cta.div_ceil(CUDA_SUBPARTITIONS_PER_SM);
        let regs_per_cta_subpart = alloc_regs
            .saturating_mul(warps_per_subpart)
            .saturating_mul(CUDA_WARP_SIZE)
            .max(1);
        CUDA_REGS_PER_SUBPARTITION / regs_per_cta_subpart
    } else {
        let regs_per_cta = alloc_regs
            .saturating_mul(warps_per_cta)
            .saturating_mul(CUDA_WARP_SIZE)
            .max(1);
        CUDA_MAX_REGS_PER_SM / regs_per_cta
    };
    clamped_req.min(max_ctas_by_regs.max(floor))
}

/// Exact backward-dataflow peak simultaneously-live 32-bit register count over
/// emitted PTX instructions (`%rd` = 2 regs, 32-bit/16-bit/8-bit scalar regs = 1 reg,
/// predicates `%p` and single-def immediate-constant `mov`s = 0 regs).
pub(super) fn estimate_ptx_peak_live_regs(body: &str) -> u32 {
    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    enum RegClass {
        U16,
        U32,
        S32,
        U64,
        F32,
        F16x2,
        BF16x2,
        B8,
    }

    impl RegClass {
        const fn width_32b(self) -> u32 {
            match self {
                Self::U64 => 2,
                _ => 1,
            }
        }
    }

    fn parse_reg_tokens(text: &str, out: &mut Vec<(RegClass, u32)>) {
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;
        while i < len {
            if bytes[i] == b'%' {
                let start = i + 1;
                let (cls, num_start) = if text[start..].starts_with("bf2_") {
                    (Some(RegClass::BF16x2), start + 4)
                } else if text[start..].starts_with("h2_") {
                    (Some(RegClass::F16x2), start + 3)
                } else if text[start..].starts_with("rd") {
                    (Some(RegClass::U64), start + 2)
                } else if text[start..].starts_with("rs") {
                    (Some(RegClass::S32), start + 2)
                } else if text[start..].starts_with("rh") {
                    (Some(RegClass::U16), start + 2)
                } else if text[start..].starts_with("rb") {
                    (Some(RegClass::B8), start + 2)
                } else if text[start..].starts_with('r') {
                    (Some(RegClass::U32), start + 1)
                } else if text[start..].starts_with('f') {
                    (Some(RegClass::F32), start + 1)
                } else {
                    (None, start)
                };
                if let Some(cls) = cls {
                    let mut end = num_start;
                    while end < len && bytes[end].is_ascii_digit() {
                        end += 1;
                    }
                    if end > num_start {
                        if let Ok(id) = text[num_start..end].parse::<u32>() {
                            out.push((cls, id));
                        }
                        i = end;
                        continue;
                    }
                }
            }
            i += 1;
        }
    }

    fn split_first_top_level_comma(s: &str) -> Option<(&str, &str)> {
        let mut depth = 0u32;
        for (idx, ch) in s.char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => depth = depth.saturating_sub(1),
                ',' if depth == 0 => return Some((&s[..idx], &s[idx + 1..])),
                _ => {}
            }
        }
        None
    }

    struct Inst {
        defs: Vec<usize>,
        uses: Vec<usize>,
        is_predicated: bool,
    }

    struct BasicBlock {
        insts: Vec<Inst>,
        succs: Vec<usize>,
        branch_target: Option<String>,
        falls_through: bool,
    }

    struct RegTable {
        map: HashMap<(RegClass, u32), usize>,
        widths: Vec<u32>,
        def_counts: Vec<u32>,
        imm_mov_flags: Vec<bool>,
        reg_only_use_flags: Vec<bool>,
    }

    impl RegTable {
        fn intern(&mut self, key: (RegClass, u32)) -> usize {
            if let Some(&idx) = self.map.get(&key) {
                return idx;
            }
            let idx = self.widths.len();
            self.map.insert(key, idx);
            self.widths.push(key.0.width_32b());
            self.def_counts.push(0);
            self.imm_mov_flags.push(false);
            self.reg_only_use_flags.push(false);
            idx
        }
    }

    let mut regs = RegTable {
        map: HashMap::new(),
        widths: Vec::new(),
        def_counts: Vec::new(),
        imm_mov_flags: Vec::new(),
        reg_only_use_flags: Vec::new(),
    };

    let mut label_to_bb: HashMap<String, usize> = HashMap::new();
    let mut blocks: Vec<BasicBlock> = vec![BasicBlock {
        insts: Vec::new(),
        succs: Vec::new(),
        branch_target: None,
        falls_through: true,
    }];
    let mut scratch_defs: Vec<(RegClass, u32)> = Vec::new();
    let mut scratch_uses: Vec<(RegClass, u32)> = Vec::new();

    for raw_line in body.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with("//") || line == "{" || line == "}" {
            continue;
        }
        if let Some(label) = line.strip_suffix(':') {
            let label_name = label.trim().to_string();
            let cur_bb = blocks.len() - 1;
            if !blocks[cur_bb].insts.is_empty() || blocks[cur_bb].branch_target.is_some() {
                blocks.push(BasicBlock {
                    insts: Vec::new(),
                    succs: Vec::new(),
                    branch_target: None,
                    falls_through: true,
                });
            }
            let bb_idx = blocks.len() - 1;
            label_to_bb.insert(label_name, bb_idx);
            continue;
        }

        // Strip optional predicate guard (`@%p0` / `@!%p0`).
        let (is_predicated, rest) = if line.starts_with('@') {
            match line.split_once(char::is_whitespace) {
                Some((_, tail)) => (true, tail.trim_start()),
                None => continue,
            }
        } else {
            (false, line)
        };

        let rest_no_semi = rest.trim_end_matches(';').trim();
        if rest_no_semi.is_empty() {
            continue;
        }

        let (opcode, operands) = match rest_no_semi.split_once(char::is_whitespace) {
            Some((op, ops)) => (op, ops.trim()),
            None => (rest_no_semi, ""),
        };

        if opcode == "bra" || opcode.starts_with("bra.") {
            let target = operands.trim().to_string();
            let cur_bb = blocks.len() - 1;
            blocks[cur_bb].branch_target = Some(target);
            blocks[cur_bb].falls_through = is_predicated;
            blocks.push(BasicBlock {
                insts: Vec::new(),
                succs: Vec::new(),
                branch_target: None,
                falls_through: true,
            });
            continue;
        }
        if opcode == "ret" {
            let cur_bb = blocks.len() - 1;
            blocks[cur_bb].falls_through = is_predicated;
            blocks.push(BasicBlock {
                insts: Vec::new(),
                succs: Vec::new(),
                branch_target: None,
                falls_through: true,
            });
            continue;
        }

        scratch_defs.clear();
        scratch_uses.clear();
        let is_no_def = opcode.starts_with("st.")
            || opcode.starts_with("cp.async.")
            || opcode.starts_with("red.")
            || opcode.starts_with("bar.")
            || opcode.starts_with("barrier.")
            || opcode.starts_with("membar.")
            || opcode.starts_with("fence.")
            || opcode.starts_with("prefetch.")
            || opcode.starts_with("griddepcontrol.")
            || opcode.starts_with("setmaxnreg.")
            || opcode.starts_with("tcgen05.alloc.")
            || opcode.starts_with("tcgen05.dealloc.")
            || opcode.starts_with("tcgen05.relinquish_alloc_permit.")
            || opcode.starts_with("tcgen05.st.")
            || opcode.starts_with("tcgen05.mma.")
            || opcode.starts_with("tcgen05.commit.")
            || opcode.starts_with("tcgen05.wait::")
            || opcode.starts_with("tcgen05.fence::")
            || operands.trim_start().starts_with('[');

        let has_reg_only_operands = opcode.starts_with("mma.")
            || opcode.starts_with("wgmma.")
            || opcode.starts_with("tcgen05.")
            || opcode.starts_with("fma.")
            || opcode.starts_with("shfl.")
            || opcode.starts_with("prmt.")
            || opcode.starts_with("dp4a.")
            || opcode.starts_with("ldmatrix.")
            || opcode.starts_with("stmatrix.")
            || opcode.starts_with("cp.async.")
            || opcode.starts_with("mbarrier.")
            || opcode.starts_with("st.")
            || opcode.starts_with("ld.")
            || opcode.starts_with("atom.")
            || opcode.starts_with("red.");

        let mut is_imm_mov = false;
        if is_no_def {
            parse_reg_tokens(operands, &mut scratch_uses);
        } else if let Some((dst_part, src_part)) = split_first_top_level_comma(operands) {
            parse_reg_tokens(dst_part, &mut scratch_defs);
            if opcode.starts_with("wgmma.mma_async.") {
                parse_reg_tokens(dst_part, &mut scratch_uses);
            }
            parse_reg_tokens(src_part, &mut scratch_uses);
            if !is_predicated
                && opcode.starts_with("mov.")
                && scratch_defs.len() == 1
                && scratch_uses.is_empty()
                && !src_part.contains('%')
                && !src_part.contains('[')
            {
                is_imm_mov = true;
            }
        } else {
            parse_reg_tokens(operands, &mut scratch_uses);
        }

        let mut defs = Vec::with_capacity(scratch_defs.len());
        for &r in &scratch_defs {
            let idx = regs.intern(r);
            regs.def_counts[idx] += 1;
            if is_imm_mov {
                regs.imm_mov_flags[idx] = true;
            }
            defs.push(idx);
        }
        let mut uses = Vec::with_capacity(scratch_uses.len());
        for &r in &scratch_uses {
            let idx = regs.intern(r);
            if has_reg_only_operands {
                regs.reg_only_use_flags[idx] = true;
            }
            uses.push(idx);
        }

        let cur_bb = blocks.len() - 1;
        blocks[cur_bb].insts.push(Inst {
            defs,
            uses,
            is_predicated,
        });
    }

    let num_regs = regs.widths.len();
    if num_regs == 0 {
        return 0;
    }

    // Fold single-def immediate-constant `mov`s to 0 physical register weight
    // only when not consumed by register-only operands (`fma`, `mma`, `shfl`,
    // memory addresses, etc.).
    let mut reg_widths = regs.widths;
    for idx in 0..num_regs {
        if regs.def_counts[idx] == 1 && regs.imm_mov_flags[idx] && !regs.reg_only_use_flags[idx] {
            reg_widths[idx] = 0;
        }
    }

    // Wire CFG successor edges.
    let num_bbs = blocks.len();
    for b_idx in 0..num_bbs {
        if let Some(ref target) = blocks[b_idx].branch_target {
            if let Some(&t_bb) = label_to_bb.get(target) {
                blocks[b_idx].succs.push(t_bb);
            }
        }
        if blocks[b_idx].falls_through && b_idx + 1 < num_bbs {
            if !blocks[b_idx].succs.contains(&(b_idx + 1)) {
                blocks[b_idx].succs.push(b_idx + 1);
            }
        }
    }

    // Precompute per-BB `bb_use` and `bb_def` bitsets.
    let words = num_regs.div_ceil(64);
    let mut bb_use = vec![vec![0u64; words]; num_bbs];
    let mut bb_def = vec![vec![0u64; words]; num_bbs];
    for (b_idx, bb) in blocks.iter().enumerate() {
        for inst in &bb.insts {
            for &u in &inst.uses {
                if reg_widths[u] > 0 && (bb_def[b_idx][u / 64] & (1u64 << (u % 64))) == 0 {
                    bb_use[b_idx][u / 64] |= 1u64 << (u % 64);
                }
            }
            if !inst.is_predicated {
                for &d in &inst.defs {
                    if reg_widths[d] > 0 {
                        bb_def[b_idx][d / 64] |= 1u64 << (d % 64);
                    }
                }
            }
        }
    }

    // Standard backward dataflow fixed-point over basic blocks.
    let mut live_in = vec![vec![0u64; words]; num_bbs];
    let mut live_out = vec![vec![0u64; words]; num_bbs];
    let mut changed = true;
    while changed {
        changed = false;
        for b_idx in (0..num_bbs).rev() {
            for w in 0..words {
                let mut out_w = 0u64;
                for &s in &blocks[b_idx].succs {
                    out_w |= live_in[s][w];
                }
                live_out[b_idx][w] = out_w;
                let in_w = bb_use[b_idx][w] | (out_w & !bb_def[b_idx][w]);
                if in_w != live_in[b_idx][w] {
                    live_in[b_idx][w] = in_w;
                    changed = true;
                }
            }
        }
    }

    // Walk each basic block backward instruction-by-instruction to measure exact
    // peak simultaneously-live 32-bit register weight.
    let mut live = vec![0u64; words];
    let mut peak: u32 = 0;
    for (b_idx, bb) in blocks.iter().enumerate() {
        live.copy_from_slice(&live_out[b_idx]);
        let mut cur_weight: u32 = 0;
        for (w, &bits) in live.iter().enumerate() {
            let mut m = bits;
            while m != 0 {
                let tz = m.trailing_zeros() as usize;
                cur_weight += reg_widths[w * 64 + tz];
                m &= m - 1;
            }
        }
        if cur_weight > peak {
            peak = cur_weight;
        }
        for inst in bb.insts.iter().rev() {
            // Peak while `defs` are written (live_out U defs).
            let mut after_weight = cur_weight;
            for &d in &inst.defs {
                let w = reg_widths[d];
                if w > 0 && (live[d / 64] & (1u64 << (d % 64))) == 0 {
                    after_weight += w;
                }
            }
            if after_weight > peak {
                peak = after_weight;
            }
            // Remove unconditional `defs`, add `uses` -> live_before.
            // Predicated writes are conditional defs and do NOT kill the prior
            // value of `dst` on the false path.
            if !inst.is_predicated {
                for &d in &inst.defs {
                    let w = reg_widths[d];
                    let mask = 1u64 << (d % 64);
                    if w > 0 && (live[d / 64] & mask) != 0 {
                        live[d / 64] &= !mask;
                        cur_weight -= w;
                    }
                }
            }
            for &u in &inst.uses {
                let w = reg_widths[u];
                let mask = 1u64 << (u % 64);
                if w > 0 && (live[u / 64] & mask) == 0 {
                    live[u / 64] |= mask;
                    cur_weight += w;
                }
            }
            if cur_weight > peak {
                peak = cur_weight;
            }
        }
    }
    peak
}
