//! Prove exclusive ownership of both halfwords before emitting a whole-word shared store.

use super::*;

/// Bounded pair-index domain witness for paired 16-bit (`u16x2`) Workgroup
/// shared-memory stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairIndexDomain {
    /// Static index `0`: writes only the single 32-bit word at `base_byte_offset`.
    StaticZero,
    /// Bounded induction variable `index` proven to lie in `0..domain_extent`
    /// (`domain_extent >= 1`, `max_index = domain_extent - 1`).
    BoundedInduction {
        index: SpirvU32,
        domain_extent: u32,
    },
    /// Runtime dynamic `index` whose 32-bit `OpStore` is predicated in SPIR-V
    /// on `index < max_words` (`max_words >= 1`, `max_index = max_words - 1`).
    PredicatedDynamic {
        index: SpirvU32,
        max_words: u32,
    },
}

/// Explicit per-participant ownership entry for a paired 16-bit half-word slot
/// (`lo_half_byte_offset` and `hi_half_byte_offset`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParticipantHalfPair {
    pub participant_id: u32,
    pub lo_half_byte_offset: u32,
    pub hi_half_byte_offset: u32,
}

/// Physical mapping from active invocations (participants) to 32-bit Workgroup
/// shared-memory words for paired 16-bit (`u16x2`) stores.
///
/// Replaces unchecked caller-supplied owner integers with a structural
/// participant-to-word injectivity proof so no two distinct active invocations
/// can ever collide on the same physical 32-bit word or split its two 16-bit
/// halves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParticipantWordMapping {
    /// Single active participant owning a whole 32-bit word (requires
    /// `lo_half_participant == hi_half_participant`).
    SingleParticipant {
        lo_half_participant: u32,
        hi_half_participant: u32,
    },
    /// Injective linear mapping `word_byte_offset(p) = base + p * dynamic_stride_bytes`
    /// over `active_participants` invocations (`p in 0..active_participants`).
    ///
    /// Strictly collision-free iff:
    /// - `active_participants >= 1`,
    /// - `participants_per_word == 1`,
    /// - `exclusive_both_halves == true`,
    /// - when `active_participants > 1`, `dynamic_stride_bytes >= 4` and the
    ///   index domain is dynamic (`BoundedInduction` with `active_participants <= domain_extent`,
    ///   or `PredicatedDynamic` which predicates off `index >= max_words`).
    InjectiveLinear {
        active_participants: u32,
        participants_per_word: u32,
        exclusive_both_halves: bool,
    },
    /// Explicit per-participant half-pair table verified directly for 4-byte
    /// word pairing (`lo % 4 == 0 && hi == lo + 2`), slot bounds, and strict
    /// injectivity across distinct `participant_id`s.
    ExplicitTable(Vec<ParticipantHalfPair>),
}

/// Proven whole-word (`u32`) Workgroup shared-memory mapping for atomic-free
/// paired 16-bit stores (`st_shared_u16x2` / `st_shared_u16x2_packed`).
///
/// Correct by construction: all fields are private, so a `WholeWordPairProof`
/// can only be constructed via [`WholeWordPairProof::prove`], which verifies:
/// 1. Static base alignment (`base_byte_offset % 4 == 0`).
/// 2. Dynamic stride alignment (`dynamic_stride_bytes % 4 == 0`).
/// 3. Bounded pair-index domain (`PairIndexDomain`): `base_byte_offset +
///    max_index * dynamic_stride_bytes + 4` fits within `slot_allocated_bytes`
///    and does not overlap `next_live_slot_byte_offset` (or for
///    `PredicatedDynamic`, the emitted 32-bit `OpStore` is predicated on
///    `index < max_words` in SPIR-V).
/// 4. Exclusive physical word ownership derived from [`ParticipantWordMapping`]:
///    no two distinct active participants map to the same physical 32-bit word
///    or split its two 16-bit halves.
/// 5. Odd-tail padding safety: when `logical_elem_count` is odd, the trailing
///    2 padding bytes must belong exclusively to this slot's own padded
///    allocation (`slot_allocated_bytes >= align_up(logical_elem_count * 2, 4)`)
///    and must not overlap `next_live_slot_byte_offset` (if present).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WholeWordPairProof {
    base_byte_offset: u32,
    index_domain: PairIndexDomain,
    dynamic_stride_bytes: u32,
    active_participants: u32,
    logical_elem_count: u32,
    slot_allocated_bytes: u32,
    padded_slot_bytes: u32,
    max_word_end_bytes: u32,
    next_live_slot_byte_offset: Option<u32>,
}

impl WholeWordPairProof {
    /// Prove that a paired 16-bit (`u16x2`) Workgroup shared-memory store is
    /// safe to lower as a single atomic-free 32-bit `OpStore` (predicated when
    /// `index_domain` is [`PairIndexDomain::PredicatedDynamic`]).
    #[allow(clippy::too_many_arguments)]
    pub fn prove(
        base_byte_offset: u32,
        index_domain: PairIndexDomain,
        dynamic_stride_bytes: u32,
        participant_mapping: &ParticipantWordMapping,
        logical_elem_count: u32,
        slot_allocated_bytes: u32,
        next_live_slot_byte_offset: Option<u32>,
    ) -> Result<Self, String> {
        if base_byte_offset % 4 != 0 {
            return Err(format!(
                "SPIR-V WholeWordPairProof: base_byte_offset {base_byte_offset} must be 4-byte aligned for exclusive paired u32 store"
            ));
        }
        if dynamic_stride_bytes % 4 != 0 {
            return Err(format!(
                "SPIR-V WholeWordPairProof: dynamic_stride_bytes {dynamic_stride_bytes} must be 4-byte aligned for exclusive paired u32 store"
            ));
        }
        if logical_elem_count == 0 {
            return Err(
                "SPIR-V WholeWordPairProof: logical_elem_count must be > 0".to_string(),
            );
        }
        let logical_bytes = logical_elem_count.checked_mul(2).ok_or_else(|| {
            format!(
                "SPIR-V WholeWordPairProof: logical_elem_count {logical_elem_count} overflows byte length"
            )
        })?;
        let has_odd_tail = logical_elem_count % 2 != 0;
        let padded_slot_bytes = if has_odd_tail {
            logical_bytes.checked_add(2).ok_or_else(|| {
                format!(
                    "SPIR-V WholeWordPairProof: odd-tail padded byte length overflows u32 for logical_elem_count {logical_elem_count}"
                )
            })?
        } else {
            logical_bytes
        };
        if slot_allocated_bytes < padded_slot_bytes {
            return Err(format!(
                "SPIR-V WholeWordPairProof: slot_allocated_bytes ({slot_allocated_bytes}) < required {padded_slot_bytes} bytes \
                 for logical_elem_count={logical_elem_count}{}",
                if has_odd_tail {
                    " (odd tail requires 2 exclusive trailing padding bytes)"
                } else {
                    ""
                }
            ));
        }
        let slot_end = base_byte_offset
            .checked_add(slot_allocated_bytes)
            .ok_or_else(|| {
                format!(
                    "SPIR-V WholeWordPairProof: base_byte_offset ({base_byte_offset}) + slot_allocated_bytes ({slot_allocated_bytes}) overflows u32"
                )
            })?;
        let padded_end = base_byte_offset
            .checked_add(padded_slot_bytes)
            .ok_or_else(|| {
                format!(
                    "SPIR-V WholeWordPairProof: base_byte_offset ({base_byte_offset}) + padded_slot_bytes ({padded_slot_bytes}) overflows u32"
                )
            })?;
        if let Some(next_live_off) = next_live_slot_byte_offset {
            if padded_end > next_live_off {
                return Err(format!(
                    "SPIR-V WholeWordPairProof: slot end byte {padded_end} (base {base_byte_offset} + {padded_slot_bytes} bytes{}) \
                     overlaps adjacent live slot at byte offset {next_live_off}",
                    if has_odd_tail {
                        ", including 2-byte odd-tail padding"
                    } else {
                        ""
                    }
                ));
            }
        }

        // Bounded pair-domain witness check: max_index * dynamic_stride_bytes + 4
        // MUST stay within the slot's allocated bytes and before any adjacent live slot.
        let max_index: u32 = match index_domain {
            PairIndexDomain::StaticZero => 0,
            PairIndexDomain::BoundedInduction { domain_extent, .. } => {
                if domain_extent == 0 {
                    return Err(
                        "SPIR-V WholeWordPairProof: BoundedInduction domain_extent must be >= 1"
                            .to_string(),
                    );
                }
                domain_extent - 1
            }
            PairIndexDomain::PredicatedDynamic { max_words, .. } => {
                if max_words == 0 {
                    return Err(
                        "SPIR-V WholeWordPairProof: PredicatedDynamic max_words must be >= 1"
                            .to_string(),
                    );
                }
                max_words - 1
            }
        };
        let max_offset_bytes = (max_index as u64)
            .checked_mul(dynamic_stride_bytes as u64)
            .and_then(|v| v.checked_add(4))
            .ok_or_else(|| {
                format!(
                    "SPIR-V WholeWordPairProof: max_index ({max_index}) * dynamic_stride_bytes ({dynamic_stride_bytes}) + 4 overflows"
                )
            })?;
        if max_offset_bytes > slot_allocated_bytes as u64 {
            return Err(format!(
                "SPIR-V WholeWordPairProof: dynamic write extent max_index ({max_index}) * stride ({dynamic_stride_bytes}) + 4 = {max_offset_bytes} bytes \
                 exceeds slot_allocated_bytes ({slot_allocated_bytes})"
            ));
        }
        let max_word_end_bytes = (base_byte_offset as u64)
            .checked_add(max_offset_bytes)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| {
                format!(
                    "SPIR-V WholeWordPairProof: base_byte_offset ({base_byte_offset}) + max_offset_bytes ({max_offset_bytes}) overflows u32"
                )
            })?;
        if let Some(next_live_off) = next_live_slot_byte_offset {
            if max_word_end_bytes > next_live_off {
                return Err(format!(
                    "SPIR-V WholeWordPairProof: dynamic write end byte {max_word_end_bytes} \
                     (base {base_byte_offset} + max_index {max_index} * stride {dynamic_stride_bytes} + 4) \
                     overlaps adjacent live slot at byte offset {next_live_off}"
                ));
            }
        }

        // Physical participant-to-word ownership injectivity check.
        let active_participants = match participant_mapping {
            ParticipantWordMapping::SingleParticipant {
                lo_half_participant,
                hi_half_participant,
            } => {
                if lo_half_participant != hi_half_participant {
                    return Err(format!(
                        "SPIR-V WholeWordPairProof: lo_half_participant ({lo_half_participant}) != hi_half_participant ({hi_half_participant}); \
                         two distinct half owners sharing one 32-bit word cannot use an atomic-free paired u32 store"
                    ));
                }
                1
            }
            ParticipantWordMapping::InjectiveLinear {
                active_participants,
                participants_per_word,
                exclusive_both_halves,
            } => {
                if *active_participants == 0 {
                    return Err(
                        "SPIR-V WholeWordPairProof: active_participants must be >= 1".to_string(),
                    );
                }
                if !*exclusive_both_halves {
                    return Err(
                        "SPIR-V WholeWordPairProof: two distinct half owners sharing one 32-bit word \
                         cannot use an atomic-free paired u32 store"
                            .to_string(),
                    );
                }
                if *participants_per_word != 1 {
                    return Err(format!(
                        "SPIR-V WholeWordPairProof: colliding participant-to-word mapping \
                         (participants_per_word={participants_per_word} != 1); distinct active participants \
                         would write the same physical 32-bit word"
                    ));
                }
                if *active_participants > 1 {
                    if matches!(index_domain, PairIndexDomain::StaticZero) {
                        return Err(format!(
                            "SPIR-V WholeWordPairProof: colliding participant-to-word mapping; \
                             {active_participants} active participants cannot share PairIndexDomain::StaticZero"
                        ));
                    }
                    if dynamic_stride_bytes < 4 {
                        return Err(format!(
                            "SPIR-V WholeWordPairProof: colliding participant-to-word mapping; \
                             {active_participants} active participants require dynamic_stride_bytes >= 4 (got {dynamic_stride_bytes})"
                        ));
                    }
                    if let PairIndexDomain::BoundedInduction { domain_extent, .. } = index_domain {
                        if *active_participants > domain_extent {
                            return Err(format!(
                                "SPIR-V WholeWordPairProof: active_participants ({active_participants}) exceeds \
                                 unpredicated BoundedInduction domain_extent ({domain_extent}); use PredicatedDynamic or widen domain"
                            ));
                        }
                    }
                }
                *active_participants
            }
            ParticipantWordMapping::ExplicitTable(entries) => {
                if entries.is_empty() {
                    return Err(
                        "SPIR-V WholeWordPairProof: ExplicitTable participant mapping must not be empty"
                            .to_string(),
                    );
                }
                let mut word_owner: HashMap<u32, u32> = HashMap::with_capacity(entries.len());
                let mut distinct_participants: BTreeSet<u32> = BTreeSet::new();
                for entry in entries {
                    if entry.lo_half_byte_offset % 4 != 0
                        || entry.hi_half_byte_offset != entry.lo_half_byte_offset.saturating_add(2)
                    {
                        return Err(format!(
                            "SPIR-V WholeWordPairProof: participant {} half pair ({}, {}) is not a 4-byte-aligned whole 32-bit word",
                            entry.participant_id,
                            entry.lo_half_byte_offset,
                            entry.hi_half_byte_offset
                        ));
                    }
                    let word_end = entry.lo_half_byte_offset.checked_add(4).ok_or_else(|| {
                        format!(
                            "SPIR-V WholeWordPairProof: participant {} byte offset {} overflows",
                            entry.participant_id, entry.lo_half_byte_offset
                        )
                    })?;
                    if entry.lo_half_byte_offset < base_byte_offset || word_end > slot_end {
                        return Err(format!(
                            "SPIR-V WholeWordPairProof: participant {} word [{}..{}) lies outside slot [{}..{})",
                            entry.participant_id,
                            entry.lo_half_byte_offset,
                            word_end,
                            base_byte_offset,
                            slot_end
                        ));
                    }
                    if let Some(next_live_off) = next_live_slot_byte_offset {
                        if word_end > next_live_off {
                            return Err(format!(
                                "SPIR-V WholeWordPairProof: participant {} word [{}..{}) overlaps adjacent live slot at byte offset {next_live_off}",
                                entry.participant_id, entry.lo_half_byte_offset, word_end
                            ));
                        }
                    }
                    let word_idx = entry.lo_half_byte_offset / 4;
                    if let Some(&prev_participant) = word_owner.get(&word_idx) {
                        if prev_participant != entry.participant_id {
                            return Err(format!(
                                "SPIR-V WholeWordPairProof: colliding participant-to-word mapping; \
                                 distinct participants {prev_participant} and {} both map to physical 32-bit word at byte offset {}",
                                entry.participant_id, entry.lo_half_byte_offset
                            ));
                        }
                    } else {
                        word_owner.insert(word_idx, entry.participant_id);
                    }
                    distinct_participants.insert(entry.participant_id);
                }
                if distinct_participants.len() > 1
                    && matches!(index_domain, PairIndexDomain::StaticZero)
                {
                    return Err(format!(
                        "SPIR-V WholeWordPairProof: colliding participant-to-word mapping; \
                         {} distinct participants cannot share PairIndexDomain::StaticZero",
                        distinct_participants.len()
                    ));
                }
                distinct_participants.len() as u32
            }
        };

        Ok(Self {
            base_byte_offset,
            index_domain,
            dynamic_stride_bytes,
            active_participants,
            logical_elem_count,
            slot_allocated_bytes,
            padded_slot_bytes,
            max_word_end_bytes,
            next_live_slot_byte_offset,
        })
    }

    pub const fn base_byte_offset(&self) -> u32 {
        self.base_byte_offset
    }

    pub const fn index_domain(&self) -> PairIndexDomain {
        self.index_domain
    }

    pub const fn dynamic_stride_bytes(&self) -> u32 {
        self.dynamic_stride_bytes
    }

    pub const fn active_participants(&self) -> u32 {
        self.active_participants
    }

    pub const fn logical_elem_count(&self) -> u32 {
        self.logical_elem_count
    }

    pub const fn slot_allocated_bytes(&self) -> u32 {
        self.slot_allocated_bytes
    }

    pub const fn padded_slot_bytes(&self) -> u32 {
        self.padded_slot_bytes
    }

    pub const fn max_word_end_bytes(&self) -> u32 {
        self.max_word_end_bytes
    }

    pub const fn next_live_slot_byte_offset(&self) -> Option<u32> {
        self.next_live_slot_byte_offset
    }
}

impl<'d> SpirvState<'d> {
    fn emit_paired_word_store(
        &mut self,
        proof: &WholeWordPairProof,
        packed_word_ssa: u32,
        op_name: &'static str,
    ) -> Result<(), String> {
        let required_end = (proof.base_byte_offset + proof.padded_slot_bytes)
            .max(proof.max_word_end_bytes);
        if self.smem_allocated && required_end > self.smem_cursor_bytes {
            return Err(format!(
                "SPIR-V {op_name}: proven slot end byte {required_end} exceeds allocated Workgroup SMEM ({} bytes)",
                self.smem_cursor_bytes
            ));
        }

        let emit_addr_and_store =
            |this: &mut Self, dyn_idx: Option<SpirvU32>| {
                let base_ssa = this.get_const_u32(proof.base_byte_offset);
                let off = match dyn_idx {
                    Some(idx) if proof.dynamic_stride_bytes != 0 => {
                        let u32_ty = this.ty_u32();
                        let idx_ssa = this.read_u32(idx);
                        let stride_ssa = this.get_const_u32(proof.dynamic_stride_bytes);
                        let scaled = this.fresh_id();
                        this.emit_body(op::I_MUL, &[u32_ty, scaled, idx_ssa, stride_ssa]);
                        if proof.base_byte_offset == 0 {
                            scaled
                        } else {
                            let sum = this.fresh_id();
                            this.emit_body(op::I_ADD, &[u32_ty, sum, base_ssa, scaled]);
                            sum
                        }
                    }
                    _ => base_ssa,
                };
                let ptr = this.smem_word_ptr(off);
                this.emit_body(
                    op::STORE,
                    &[ptr, packed_word_ssa, MEM_ACCESS_NON_PRIVATE_POINTER],
                );
            };

        match proof.index_domain {
            PairIndexDomain::StaticZero => {
                emit_addr_and_store(self, None);
            }
            PairIndexDomain::BoundedInduction { index, .. } => {
                let _ = self.use_u32(index);
                emit_addr_and_store(self, Some(index));
            }
            PairIndexDomain::PredicatedDynamic { index, max_words } => {
                let _ = self.use_u32(index);
                let bool_ty = self.ty_bool();
                let idx_ssa = self.read_u32(index);
                let max_c = self.get_const_u32(max_words);
                let in_bounds = self.fresh_id();
                self.emit_body(op::U_LESS_THAN, &[bool_ty, in_bounds, idx_ssa, max_c]);
                let then_lbl = self.fresh_id();
                let merge_lbl = self.fresh_id();
                self.emit_body(op::SELECTION_MERGE, &[merge_lbl, 0]);
                self.emit_body(op::BRANCH_CONDITIONAL, &[in_bounds, then_lbl, merge_lbl]);
                self.emit_body(op::LABEL, &[then_lbl]);
                emit_addr_and_store(self, Some(index));
                self.emit_body(op::BRANCH, &[merge_lbl]);
                self.emit_body(op::LABEL, &[merge_lbl]);
            }
        }
        Ok(())
    }
}

impl<'d> SpirvEmitter<'d> {
    /// Store a packed pair of 16-bit half-words (`lo` in bits `[15:0]`, `hi` in
    /// bits `[31:16]`) to a proven 4-byte-aligned Workgroup shared memory offset
    /// as a single atomic-free 32-bit `OpStore`.
    ///
    /// **Safety invariant (enforced by [`WholeWordPairProof`]):** Both static
    /// base offset and dynamic stride are 4-byte aligned, a single owner holds
    /// exclusive ownership of both 16-bit halves, and any odd-tail 2-byte
    /// padding belongs exclusively to this slot without overlapping an adjacent
    /// live slot. This path NEVER performs read-modify-write or dual LDS atomics.
    pub fn st_shared_u16x2(
        &self,
        proof: WholeWordPairProof,
        lo: SpirvU16,
        hi: SpirvU16,
    ) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        let _ = s.use_u16(lo);
        let _ = s.use_u16(hi);
        let u32_ty = s.ty_u32();
        let c16 = s.get_const_u32(16);
        let lo32 = s.fresh_id();
        s.emit_body(op::U_CONVERT, &[u32_ty, lo32, lo.0]);
        let hi32 = s.fresh_id();
        s.emit_body(op::U_CONVERT, &[u32_ty, hi32, hi.0]);
        let hi_shifted = s.fresh_id();
        s.emit_body(op::SHIFT_LEFT_LOGICAL, &[u32_ty, hi_shifted, hi32, c16]);
        let packed = s.fresh_id();
        s.emit_body(op::BITWISE_OR, &[u32_ty, packed, lo32, hi_shifted]);
        s.emit_paired_word_store(&proof, packed, "st_shared_u16x2")
    }

    /// Store a packed pair of 16-bit payloads carried in `u32` registers
    /// (`lo_u32 & 0xFFFF` in bits `[15:0]`, `hi_u32 << 16` in bits `[31:16]`)
    /// to a proven 4-byte-aligned Workgroup shared memory offset as a single
    /// atomic-free 32-bit `OpStore`.
    ///
    /// Works on all Vulkan 1.1+ targets, including devices without `Int16` or
    /// `SPV_KHR_workgroup_memory_explicit_layout`, gated by a verified
    /// [`WholeWordPairProof`] guaranteeing 4-byte static/dynamic alignment,
    /// bounded pair-index domain (or predicated store), exclusive physical word
    /// ownership across participants, and non-overlapping odd-tail padding.
    pub fn st_shared_u16x2_packed(
        &self,
        proof: WholeWordPairProof,
        lo_u32: SpirvU32,
        hi_u32: SpirvU32,
    ) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        let _ = s.use_u32(lo_u32);
        let _ = s.use_u32(hi_u32);
        let u32_ty = s.ty_u32();
        let lo_id = s.read_u32(lo_u32);
        let hi_id = s.read_u32(hi_u32);
        let c_ffff = s.get_const_u32(0xFFFF);
        let c16 = s.get_const_u32(16);
        let lo_masked = s.fresh_id();
        s.emit_body(op::BITWISE_AND, &[u32_ty, lo_masked, lo_id, c_ffff]);
        let hi_shifted = s.fresh_id();
        s.emit_body(op::SHIFT_LEFT_LOGICAL, &[u32_ty, hi_shifted, hi_id, c16]);
        let packed = s.fresh_id();
        s.emit_body(op::BITWISE_OR, &[u32_ty, packed, lo_masked, hi_shifted]);
        s.emit_paired_word_store(&proof, packed, "st_shared_u16x2_packed")
    }
}
