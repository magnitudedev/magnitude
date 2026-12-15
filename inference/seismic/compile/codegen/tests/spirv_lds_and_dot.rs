//! Tests for Lane P4-SPIRV:
//! 1. Zero-atomic 16-bit Workgroup shared memory (`st_shared_u16` / `ld_shared_u16`
//!    via `SPV_KHR_workgroup_memory_explicit_layout` or non-Block `Int16`, explicit
//!    paired-`u32` `st_shared_u16x2` / `st_shared_u16x2_packed`, and fail-closed
//!    rejection when native 16-bit Workgroup storage is unavailable).
//! 2. `SPV_KHR_integer_dot_product` (`OpSDot` / `OpSUDot` with 4×8-bit packed `u32`
//!    inputs -> `i32` accum), capability-gated without vendor hardcoding.

use std::collections::HashMap;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use seismic_codegen::spirv::{
    PairIndexDomain, ParticipantHalfPair, ParticipantWordMapping, SpirvCapFlags, SpirvEmitter,
    SpirvModule, SpirvTarget, WholeWordPairProof, SPIRV_MAGIC,
};
use seismic_codegen::{DirectLaunchAbi, KernelMeta, MmaOperand, PdlPolicy, SimtBuilder};
use seismic_operand::{
    MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport,
};

// SPIR-V opcodes & constants verified against spirv/unified1/spirv.h.
const OP_EXTENSION: u16 = 10;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_POINTER: u16 = 32;
const OP_CONSTANT: u16 = 43;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
const OP_S_DOT: u16 = 4450;
const OP_U_DOT: u16 = 4451;
const OP_SU_DOT: u16 = 4452;
const OP_FMA_KHR: u16 = 4427;
const OP_COOPERATIVE_MATRIX_STORE_KHR: u16 = 4458;
const OP_COOPERATIVE_MATRIX_MUL_ADD_KHR: u16 = 4459;

const CAP_INT16: u32 = 22;
const CAP_INT8: u32 = 39;
const CAP_FLOAT8_EXT: u32 = 4212;
const CAP_FLOAT8_COOP_MAT_EXT: u32 = 4213;
const CAP_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_KHR: u32 = 4428;
const CAP_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_16BIT_ACCESS_KHR: u32 = 4430;
const CAP_DENORM_PRESERVE: u32 = 4464;
const CAP_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4466;
const CAP_ROUNDING_MODE_RTE: u32 = 4467;
const CAP_DOT_PRODUCT_INPUT_4X8_BIT_PACKED: u32 = 6018;
const CAP_DOT_PRODUCT: u32 = 6019;
const CAP_FMA_KHR: u32 = 6030;

const EXEC_MODE_DENORM_PRESERVE: u32 = 4459;
const EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4461;
const EXEC_MODE_ROUNDING_MODE_RTE: u32 = 4462;
const FP_ENCODING_FLOAT8_E4M3_EXT: u32 = 4214;

const SC_WORKGROUP: u32 = 4;
const MEM_ACCESS_NON_PRIVATE_POINTER: u32 = 0x20;
const PACKED_VECTOR_FORMAT_4X8_BIT: u32 = 0;

#[derive(Debug)]
struct DecodedInst {
    opcode: u16,
    operands: Vec<u32>,
}

fn decode_words(words: &[u32]) -> Vec<DecodedInst> {
    assert!(words.len() >= 5, "SPIR-V binary too short");
    assert_eq!(words[0], SPIRV_MAGIC, "invalid SPIR-V magic");
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let hdr = words[i];
        let wc = (hdr >> 16) as usize;
        let opcode = (hdr & 0xFFFF) as u16;
        assert!(wc >= 1 && i + wc <= words.len(), "malformed instruction");
        out.push(DecodedInst {
            opcode,
            operands: words[i + 1..i + wc].to_vec(),
        });
        i += wc;
    }
    out
}

fn decode_cstr(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8(bytes).expect("valid UTF-8");
            }
            bytes.push(b);
        }
    }
    String::from_utf8(bytes).expect("valid UTF-8")
}

fn has_cap(insts: &[DecodedInst], cap: u32) -> bool {
    insts
        .iter()
        .any(|i| i.opcode == OP_CAPABILITY && i.operands == [cap])
}

fn has_ext(insts: &[DecodedInst], name: &str) -> bool {
    insts
        .iter()
        .any(|i| i.opcode == OP_EXTENSION && decode_cstr(&i.operands) == name)
}

fn validate_with_spirv_val(module: &SpirvModule, target_env: &str) {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "seismic_p4_spirv_{}_{}_{}.spv",
        module.entry_point,
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed),
    ));
    std::fs::write(&path, module.to_bytes()).expect("write temp .spv");
    let out = Command::new("spirv-val")
        .arg("--target-env")
        .arg(target_env)
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    match out {
        Ok(o) => {
            assert!(
                o.status.success(),
                "spirv-val ({target_env}) failed for `{}`:\nstdout: {}\nstderr: {}",
                module.entry_point,
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr),
            );
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            // spirv-val not installed in this environment; structural word checks still run.
        }
        Err(e) => panic!("failed to invoke spirv-val: {e}"),
    }
}

fn default_meta(block_threads: u32) -> KernelMeta {
    KernelMeta {
        block_threads,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: PdlPolicy::disabled(),
    }
}

#[test]
fn st_shared_u16_native_explicit_layout_emits_zero_atomics_and_validates() {
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "lds_u16_explicit_layout",
        DirectLaunchAbi::new(1, 0),
    );
    e.set_kernel_meta(default_meta(64));

    let smem = e.shared_alloc("tile_u16", 16, 64);
    let off0 = smem;
    let off2 = e.add_u32(smem, e.const_u32(2));
    let base = e.load_buf_base(0);
    let v0 = e.ld_global_u16(base, e.const_u32(0));
    let v1 = e.ld_global_u16(base, e.const_u32(2));

    e.st_shared_u16(off0, v0).expect("st_shared_u16 even");
    e.st_shared_u16(off2, v1).expect("st_shared_u16 odd");
    e.barrier();

    let r0 = e.ld_shared_u16(off0).expect("ld_shared_u16 even");
    let r1 = e.ld_shared_u16(off2).expect("ld_shared_u16 odd");
    // Aliased 32-bit read of the exact same shared memory word.
    let packed = e.ld_shared_u32(off0);

    e.st_global_u16(base, e.const_u32(4), r1);
    e.st_global_u16(base, e.const_u32(6), r0);
    e.st_global_u32(base, e.const_u32(8), packed);

    let module = e.finish();
    validate_with_spirv_val(&module, "vulkan1.3");

    let insts = decode_words(&module.words);
    assert!(
        !insts.iter().any(|i| i.opcode == OP_ATOMIC_AND || i.opcode == OP_ATOMIC_OR),
        "native st_shared_u16 must emit ZERO OpAtomicAnd / OpAtomicOr"
    );
    assert!(has_cap(&insts, CAP_INT16), "expected OpCapability Int16");
    assert!(
        has_cap(&insts, CAP_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_KHR),
        "expected WorkgroupMemoryExplicitLayoutKHR"
    );
    assert!(
        has_cap(&insts, CAP_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_16BIT_ACCESS_KHR),
        "expected WorkgroupMemoryExplicitLayout16BitAccessKHR"
    );
    assert!(
        has_ext(&insts, "SPV_KHR_workgroup_memory_explicit_layout"),
        "expected SPV_KHR_workgroup_memory_explicit_layout"
    );

    // Verify OpStore and OpLoad target OpTypePointer Workgroup u16 with NonPrivatePointer.
    let u16_ty = insts
        .iter()
        .find(|i| i.opcode == OP_TYPE_INT && i.operands.get(1) == Some(&16))
        .expect("expected OpTypeInt 16")
        .operands[0];
    let mut ptr_wg_u16_tys = Vec::new();
    let mut val_ptr_ty: HashMap<u32, u32> = HashMap::new();
    for inst in &insts {
        if inst.opcode == OP_TYPE_POINTER
            && inst.operands[1] == SC_WORKGROUP
            && inst.operands[2] == u16_ty
        {
            ptr_wg_u16_tys.push(inst.operands[0]);
        } else if inst.opcode == OP_ACCESS_CHAIN {
            val_ptr_ty.insert(inst.operands[1], inst.operands[0]);
        } else if inst.opcode == OP_VARIABLE {
            val_ptr_ty.insert(inst.operands[1], inst.operands[0]);
        }
    }
    assert!(
        !ptr_wg_u16_tys.is_empty(),
        "expected OpTypePointer Workgroup u16"
    );

    let wg_u16_stores = insts
        .iter()
        .filter(|i| {
            i.opcode == OP_STORE
                && val_ptr_ty
                    .get(&i.operands[0])
                    .is_some_and(|ty| ptr_wg_u16_tys.contains(ty))
        })
        .collect::<Vec<_>>();
    assert_eq!(wg_u16_stores.len(), 2, "expected 2 direct 16-bit Workgroup OpStores");
    for st in &wg_u16_stores {
        let mem_access = st.operands.get(2).copied().unwrap_or(0);
        assert_ne!(
            mem_access & MEM_ACCESS_NON_PRIVATE_POINTER,
            0,
            "Workgroup u16 OpStore must set NonPrivatePointer"
        );
    }

    let wg_u16_loads = insts
        .iter()
        .filter(|i| {
            i.opcode == OP_LOAD
                && val_ptr_ty
                    .get(&i.operands[2])
                    .is_some_and(|ty| ptr_wg_u16_tys.contains(ty))
        })
        .collect::<Vec<_>>();
    assert_eq!(wg_u16_loads.len(), 2, "expected 2 direct 16-bit Workgroup OpLoads");
}

#[test]
fn st_shared_u16_path_a_int16_only_emits_zero_extensions_and_zero_atomics() {
    // Path A: Int16 enabled, Workgroup explicit layout disabled (pure-u16 SMEM kernel).
    let target = SpirvTarget::vulkan_1_2().with_caps(
        SpirvCapFlags::VULKAN_1_2_BASELINE.without(SpirvCapFlags::WORKGROUP_EXPLICIT_LAYOUT_16BIT),
    );
    let e = SpirvEmitter::new(target, "lds_u16_path_a", DirectLaunchAbi::new(1, 0));
    e.set_kernel_meta(default_meta(64));

    let smem = e.shared_alloc("u16_only", 4, 32);
    let base = e.load_buf_base(0);
    let v = e.ld_global_u16(base, e.const_u32(0));
    e.st_shared_u16(smem, v).expect("Path A st_shared_u16");
    e.barrier();
    let r = e.ld_shared_u16(smem).expect("Path A ld_shared_u16");
    e.st_global_u16(base, e.const_u32(2), r);

    let module = e.finish();
    validate_with_spirv_val(&module, "vulkan1.2");

    let insts = decode_words(&module.words);
    assert!(
        !insts.iter().any(|i| i.opcode == OP_ATOMIC_AND || i.opcode == OP_ATOMIC_OR),
        "Path A st_shared_u16 must emit ZERO atomics"
    );
    assert!(has_cap(&insts, CAP_INT16), "Path A requires OpCapability Int16");
    assert!(
        !has_ext(&insts, "SPV_KHR_workgroup_memory_explicit_layout"),
        "Path A must not require SPV_KHR_workgroup_memory_explicit_layout"
    );
}

#[test]
fn mixed_u16_and_u32_smem_without_explicit_layout_fails_closed() {
    let target = SpirvTarget::vulkan_1_3().with_caps(
        SpirvCapFlags::VULKAN_1_3_BASELINE.without(SpirvCapFlags::WORKGROUP_EXPLICIT_LAYOUT_16BIT),
    );
    let e = SpirvEmitter::new(target, "lds_mixed_fail_closed", DirectLaunchAbi::new(1, 0));
    e.set_kernel_meta(default_meta(64));

    let smem = e.shared_alloc("mixed", 4, 32);
    let base = e.load_buf_base(0);
    let v = e.ld_global_u16(base, e.const_u32(0));
    e.st_shared_u16(smem, v).expect("u16 store");
    let _w = e.ld_shared_u32(smem);

    let err = e
        .try_finish()
        .expect_err("mixing u16 and u32 SMEM without explicit layout must fail closed");
    assert!(
        err.contains("WORKGROUP_EXPLICIT_LAYOUT_16BIT"),
        "unexpected error: {err}"
    );
}

#[test]
fn no_int16_fails_closed_on_single_u16_store_and_allows_paired_u16x2() {
    let no_int16_caps = SpirvCapFlags::VULKAN_1_2_BASELINE
        .without(SpirvCapFlags::INT16)
        .without(SpirvCapFlags::WORKGROUP_EXPLICIT_LAYOUT_16BIT);
    let target = SpirvTarget::vulkan_1_2().with_caps(no_int16_caps);

    // 1. Single half-word st_shared_u16 must fail closed (NEVER emit dual atomics or racy RMW).
    let e_fail = SpirvEmitter::new(target, "lds_no_int16_fail", DirectLaunchAbi::new(1, 0));
    e_fail.set_kernel_meta(default_meta(64));
    let smem_f = e_fail.shared_alloc("s", 4, 16);
    let dummy_u16 = seismic_codegen::spirv::SpirvU16(1);
    let err = e_fail
        .st_shared_u16(smem_f, dummy_u16)
        .expect_err("st_shared_u16 without INT16 must fail closed");
    assert!(
        err.contains("st_shared_u16") && err.contains("unsupported on target"),
        "unexpected error: {err}"
    );

    // 2. Explicit paired u32 store (`st_shared_u16x2_packed`) succeeds with ZERO Int16 and ZERO atomics.
    let e_ok = SpirvEmitter::new(target, "lds_paired_u16x2_no_int16", DirectLaunchAbi::new(1, 0));
    e_ok.set_kernel_meta(default_meta(64));
    let smem = e_ok.shared_alloc("paired", 4, 32);
    let base = e_ok.load_buf_base(0);
    let lo = e_ok.ld_global_u32(base, e_ok.const_u32(0), false);
    let hi = e_ok.ld_global_u32(base, e_ok.const_u32(4), false);

    // Unaligned static base offset (2 bytes) must be rejected by WholeWordPairProof::prove.
    let single_owner = ParticipantWordMapping::SingleParticipant {
        lo_half_participant: 0,
        hi_half_participant: 0,
    };
    let unaligned_err = WholeWordPairProof::prove(
        2,
        PairIndexDomain::StaticZero,
        0,
        &single_owner,
        2,
        4,
        None,
    )
    .expect_err("unaligned base_byte_offset must fail closed");
    assert!(
        unaligned_err.contains("4-byte aligned"),
        "unexpected error: {unaligned_err}"
    );

    // 64-thread workgroup writing into a 32-byte (8-word) slot with PredicatedDynamic
    // predicates the 32-bit OpStore on `tid < 8` in SPIR-V so threads 8..63 never write OOB.
    let tid = e_ok.tid_x();
    let linear_map = ParticipantWordMapping::InjectiveLinear {
        active_participants: 64,
        participants_per_word: 1,
        exclusive_both_halves: true,
    };
    let dyn_proof = WholeWordPairProof::prove(
        0,
        PairIndexDomain::PredicatedDynamic {
            index: tid,
            max_words: 8,
        },
        4,
        &linear_map,
        16,
        32,
        None,
    )
    .expect("proven predicated dynamic paired store");
    e_ok.st_shared_u16x2_packed(dyn_proof, lo, hi)
        .expect("aligned paired u32 store");
    e_ok.barrier();
    let word = e_ok.ld_shared_u32(smem);
    e_ok.st_global_u32(base, e_ok.const_u32(8), word);

    let module = e_ok.finish();
    validate_with_spirv_val(&module, "vulkan1.2");

    let insts = decode_words(&module.words);
    assert!(
        !insts.iter().any(|i| i.opcode == OP_ATOMIC_AND || i.opcode == OP_ATOMIC_OR),
        "paired st_shared_u16x2_packed must emit ZERO atomics"
    );
    assert!(
        !has_cap(&insts, CAP_INT16),
        "paired st_shared_u16x2_packed must not require Int16"
    );

    // 3. Typed `st_shared_u16x2(proof, SpirvU16, SpirvU16)` on Vulkan 1.3 also validates cleanly.
    let e_typed = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "lds_paired_u16x2_typed",
        DirectLaunchAbi::new(1, 0),
    );
    e_typed.set_kernel_meta(default_meta(64));
    let smem_t = e_typed.shared_alloc("paired_t", 4, 32);
    let base_t = e_typed.load_buf_base(0);
    let h0 = e_typed.ld_global_u16(base_t, e_typed.const_u32(0));
    let h1 = e_typed.ld_global_u16(base_t, e_typed.const_u32(2));
    let static_proof = WholeWordPairProof::prove(
        0,
        PairIndexDomain::StaticZero,
        0,
        &single_owner,
        2,
        32,
        None,
    )
    .expect("proven static paired u16x2 store");
    e_typed
        .st_shared_u16x2(static_proof, h0, h1)
        .expect("typed st_shared_u16x2");
    e_typed.barrier();
    let w_t = e_typed.ld_shared_u32(smem_t);
    e_typed.st_global_u32(base_t, e_typed.const_u32(4), w_t);
    let mod_t = e_typed.finish();
    validate_with_spirv_val(&mod_t, "vulkan1.3");
    let insts_t = decode_words(&mod_t.words);
    assert!(
        !insts_t.iter().any(|i| i.opcode == OP_ATOMIC_AND || i.opcode == OP_ATOMIC_OR),
        "typed st_shared_u16x2 must emit ZERO atomics"
    );
}

#[test]
fn paired_u16x2_rejects_two_half_owners_sharing_one_word() {
    let split_word_owners = ParticipantWordMapping::SingleParticipant {
        lo_half_participant: 0,
        hi_half_participant: 1,
    };
    let err = WholeWordPairProof::prove(
        0,
        PairIndexDomain::StaticZero,
        0,
        &split_word_owners,
        2,
        4,
        None,
    )
    .expect_err("two distinct half owners sharing one 32-bit word must be rejected");
    assert!(
        err.contains("lo_half_participant") && err.contains("hi_half_participant"),
        "unexpected error: {err}"
    );
}

#[test]
fn paired_u16x2_rejects_misaligned_dynamic_stride() {
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "lds_misaligned_dyn_stride",
        DirectLaunchAbi::new(1, 0),
    );
    e.set_kernel_meta(default_meta(64));
    let tid = e.tid_x();
    let linear_map = ParticipantWordMapping::InjectiveLinear {
        active_participants: 8,
        participants_per_word: 1,
        exclusive_both_halves: true,
    };

    // 2-byte stride: odd tid lands on 2 mod 4, violating 4-byte word alignment at runtime.
    let err_2 = WholeWordPairProof::prove(
        0,
        PairIndexDomain::BoundedInduction {
            index: tid,
            domain_extent: 8,
        },
        2,
        &linear_map,
        16,
        32,
        None,
    )
    .expect_err("2-byte dynamic stride must be rejected");
    assert!(
        err_2.contains("dynamic_stride_bytes") && err_2.contains("4-byte aligned"),
        "unexpected error: {err_2}"
    );

    // 6-byte stride: also not 4-byte aligned.
    let err_6 = WholeWordPairProof::prove(
        0,
        PairIndexDomain::BoundedInduction {
            index: tid,
            domain_extent: 8,
        },
        6,
        &linear_map,
        16,
        64,
        None,
    )
    .expect_err("6-byte dynamic stride must be rejected");
    assert!(
        err_6.contains("dynamic_stride_bytes") && err_6.contains("4-byte aligned"),
        "unexpected error: {err_6}"
    );
}

#[test]
fn paired_u16x2_rejects_odd_tail_overlapping_adjacent_live_slot() {
    let single_owner = ParticipantWordMapping::SingleParticipant {
        lo_half_participant: 0,
        hi_half_participant: 0,
    };
    // 3 logical u16 elements = 6 logical bytes; whole-word paired store requires 8 bytes
    // (2 trailing odd-tail padding bytes [6..8)).
    // Case 1: adjacent live slot starts at byte 6 -> odd-tail padding overlaps it.
    let overlap_err = WholeWordPairProof::prove(
        0,
        PairIndexDomain::StaticZero,
        0,
        &single_owner,
        3,
        8,
        Some(6),
    )
    .expect_err("odd-tail padding overlapping adjacent live slot must be rejected");
    assert!(
        overlap_err.contains("overlaps adjacent live slot") && overlap_err.contains("odd-tail"),
        "unexpected error: {overlap_err}"
    );

    // Case 2: slot allocation itself is only 6 bytes (no exclusive 2-byte odd-tail padding).
    let unpadded_err = WholeWordPairProof::prove(
        0,
        PairIndexDomain::StaticZero,
        0,
        &single_owner,
        3,
        6,
        None,
    )
    .expect_err("odd-tail without exclusive 2-byte trailing padding allocation must be rejected");
    assert!(
        unpadded_err.contains("slot_allocated_bytes") && unpadded_err.contains("odd tail"),
        "unexpected error: {unpadded_err}"
    );

    // Contrast: when slot_allocated_bytes == 8 and adjacent live slot starts at byte 8,
    // the trailing 2 padding bytes [6..8) belong exclusively to this slot and spirv-val passes.
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "lds_odd_tail_safe_padding",
        DirectLaunchAbi::new(1, 0),
    );
    e.set_kernel_meta(default_meta(64));
    let _slot0 = e.shared_alloc("slot0_odd_padded", 4, 8);
    let _slot1 = e.shared_alloc("slot1_adjacent_live", 4, 8);
    let base = e.load_buf_base(0);
    let lo = e.ld_global_u32(base, e.const_u32(0), false);
    let hi = e.const_u32(0);
    let safe_odd_proof = WholeWordPairProof::prove(
        0,
        PairIndexDomain::StaticZero,
        0,
        &single_owner,
        3,
        8,
        Some(8),
    )
    .expect("odd tail with exclusive 2-byte padding before adjacent slot at 8 must succeed");
    e.st_shared_u16x2_packed(safe_odd_proof, lo, hi)
        .expect("emit safe odd-tail paired store");
    e.barrier();
    let w = e.ld_shared_u32(e.const_u32(0));
    e.st_global_u32(base, e.const_u32(4), w);
    let module = e.finish();
    validate_with_spirv_val(&module, "vulkan1.3");
}

#[test]
fn paired_u16x2_rejects_dynamic_index_oob_stride4_on_8b_slot() {
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "lds_oob_stride4",
        DirectLaunchAbi::new(1, 0),
    );
    e.set_kernel_meta(default_meta(64));
    let tid = e.tid_x();
    let linear_map = ParticipantWordMapping::InjectiveLinear {
        active_participants: 3,
        participants_per_word: 1,
        exclusive_both_halves: true,
    };

    // base=0, slot=8, stride=4, domain_extent=3 allows index=2 -> writes bytes [8..12) into next slot!
    let err = WholeWordPairProof::prove(
        0,
        PairIndexDomain::BoundedInduction {
            index: tid,
            domain_extent: 3,
        },
        4,
        &linear_map,
        4,
        8,
        Some(8),
    )
    .expect_err("index=2 with stride=4 on 8-byte slot must be rejected");
    assert!(
        err.contains("exceeds slot_allocated_bytes"),
        "unexpected error: {err}"
    );
}

#[test]
fn paired_u16x2_rejects_dynamic_index_oob_stride8_on_8b_slot() {
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "lds_oob_stride8",
        DirectLaunchAbi::new(1, 0),
    );
    e.set_kernel_meta(default_meta(64));
    let tid = e.tid_x();
    let linear_map = ParticipantWordMapping::InjectiveLinear {
        active_participants: 2,
        participants_per_word: 1,
        exclusive_both_halves: true,
    };

    // base=0, slot=8, stride=8, domain_extent=2 allows index=1 -> writes bytes [8..12) into next slot!
    let err = WholeWordPairProof::prove(
        0,
        PairIndexDomain::BoundedInduction {
            index: tid,
            domain_extent: 2,
        },
        8,
        &linear_map,
        4,
        8,
        Some(8),
    )
    .expect_err("index=1 with stride=8 on 8-byte slot must be rejected");
    assert!(
        err.contains("exceeds slot_allocated_bytes"),
        "unexpected error: {err}"
    );
}

#[test]
fn paired_u16x2_rejects_colliding_participant_word_mapping() {
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "lds_colliding_participants",
        DirectLaunchAbi::new(1, 0),
    );
    e.set_kernel_meta(default_meta(64));
    let tid = e.tid_x();

    // Case 1: ExplicitTable where distinct participants 0 and 1 both map to physical word at byte 0.
    let colliding_table = ParticipantWordMapping::ExplicitTable(vec![
        ParticipantHalfPair {
            participant_id: 0,
            lo_half_byte_offset: 0,
            hi_half_byte_offset: 2,
        },
        ParticipantHalfPair {
            participant_id: 1,
            lo_half_byte_offset: 0,
            hi_half_byte_offset: 2,
        },
    ]);
    let err_table = WholeWordPairProof::prove(
        0,
        PairIndexDomain::BoundedInduction {
            index: tid,
            domain_extent: 2,
        },
        4,
        &colliding_table,
        4,
        8,
        None,
    )
    .expect_err("distinct active participants colliding on the same 32-bit word must be rejected");
    assert!(
        err_table.contains("colliding participant-to-word mapping"),
        "unexpected error: {err_table}"
    );

    // Case 2: InjectiveLinear with participants_per_word == 2 (2 threads sharing each 32-bit word).
    let colliding_linear = ParticipantWordMapping::InjectiveLinear {
        active_participants: 4,
        participants_per_word: 2,
        exclusive_both_halves: true,
    };
    let err_linear = WholeWordPairProof::prove(
        0,
        PairIndexDomain::BoundedInduction {
            index: tid,
            domain_extent: 4,
        },
        4,
        &colliding_linear,
        8,
        16,
        None,
    )
    .expect_err("participants_per_word > 1 must be rejected");
    assert!(
        err_linear.contains("colliding participant-to-word mapping"),
        "unexpected error: {err_linear}"
    );

    // Case 3: Multiple active participants sharing StaticZero (or stride == 0) collide on word 0.
    let multi_static = ParticipantWordMapping::InjectiveLinear {
        active_participants: 4,
        participants_per_word: 1,
        exclusive_both_halves: true,
    };
    let err_static = WholeWordPairProof::prove(
        0,
        PairIndexDomain::StaticZero,
        0,
        &multi_static,
        8,
        16,
        None,
    )
    .expect_err("multiple active participants sharing StaticZero must be rejected");
    assert!(
        err_static.contains("colliding participant-to-word mapping"),
        "unexpected error: {err_static}"
    );
}

#[test]
fn sdot_and_sudot_4x8_packed_emit_caps_ext_opcodes_and_validate() {
    // 1. Vulkan 1.3: both OpSDot and OpSUDot enabled.
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "dot_sdot_sudot_vk13",
        DirectLaunchAbi::new(1, 0),
    );
    e.set_kernel_meta(default_meta(64));

    let base = e.load_buf_base(0);
    let a = e.ld_global_u32(base, e.const_u32(0), false);
    let b = e.ld_global_u32(base, e.const_u32(4), false);
    let acc0 = e.const_s32(0);
    let acc1 = e.sdot_4x8_packed(a, b, acc0).expect("OpSDot");
    let acc2 = e.sudot_4x8_packed(a, b, acc1).expect("OpSUDot");
    let out_f32 = e.cvt_s32_to_f32(acc2);
    e.st_global_f32(base, e.const_u32(8), out_f32);

    let module = e.finish();
    validate_with_spirv_val(&module, "vulkan1.3");

    let insts = decode_words(&module.words);
    assert!(has_cap(&insts, CAP_DOT_PRODUCT), "expected OpCapability DotProduct");
    assert!(
        has_cap(&insts, CAP_DOT_PRODUCT_INPUT_4X8_BIT_PACKED),
        "expected OpCapability DotProductInput4x8BitPacked"
    );
    assert!(
        has_ext(&insts, "SPV_KHR_integer_dot_product"),
        "expected OpExtension SPV_KHR_integer_dot_product"
    );
    assert!(
        !has_cap(&insts, CAP_INT8),
        "4x8-bit packed dot must NOT require OpCapability Int8"
    );
    let sdot = insts
        .iter()
        .find(|i| i.opcode == OP_S_DOT)
        .expect("expected OpSDot (4450)");
    assert_eq!(
        sdot.operands.get(4),
        Some(&PACKED_VECTOR_FORMAT_4X8_BIT),
        "OpSDot must pass PackedVectorFormat4x8Bit (0)"
    );
    let sudot = insts
        .iter()
        .find(|i| i.opcode == OP_SU_DOT)
        .expect("expected OpSUDot (4452)");
    assert_eq!(
        sudot.operands.get(4),
        Some(&PACKED_VECTOR_FORMAT_4X8_BIT),
        "OpSUDot must pass PackedVectorFormat4x8Bit (0)"
    );

    // 2. Vulkan 1.2 (SPIR-V 1.5) with explicit DOT_4X8 | DOT_4X8_MIXED_SIGN extension flags.
    let vk12_dot = SpirvTarget::vulkan_1_2().with_caps(
        SpirvCapFlags::VULKAN_1_2_BASELINE
            .union(SpirvCapFlags::DOT_4X8)
            .union(SpirvCapFlags::DOT_4X8_MIXED_SIGN),
    );
    let e12 = SpirvEmitter::new(vk12_dot, "dot_sdot_sudot_vk12", DirectLaunchAbi::new(1, 0));
    e12.set_kernel_meta(default_meta(64));
    let base12 = e12.load_buf_base(0);
    let a12 = e12.ld_global_u32(base12, e12.const_u32(0), false);
    let b12 = e12.ld_global_u32(base12, e12.const_u32(4), false);
    let d12 = e12
        .sdot_4x8_packed(a12, b12, e12.const_s32(0))
        .expect("vk12 OpSDot");
    let d12 = e12.sudot_4x8_packed(a12, b12, d12).expect("vk12 OpSUDot");
    e12.st_global_f32(base12, e12.const_u32(8), e12.cvt_s32_to_f32(d12));
    let mod12 = e12.finish();
    validate_with_spirv_val(&mod12, "vulkan1.2");

    // 3. Separate capability gating (e.g. RDNA2/3: DOT_4X8 enabled, DOT_4X8_MIXED_SIGN disabled).
    let sdot_only_target = SpirvTarget::vulkan_1_3()
        .with_caps(SpirvCapFlags::VULKAN_1_3_BASELINE.without(SpirvCapFlags::DOT_4X8_MIXED_SIGN));
    let e_rdna = SpirvEmitter::new(sdot_only_target, "dot_sdot_only", DirectLaunchAbi::new(1, 0));
    e_rdna.set_kernel_meta(default_meta(64));
    let base_r = e_rdna.load_buf_base(0);
    let ar = e_rdna.ld_global_u32(base_r, e_rdna.const_u32(0), false);
    let br = e_rdna.ld_global_u32(base_r, e_rdna.const_u32(4), false);
    let acc_r = e_rdna
        .sdot_4x8_packed(ar, br, e_rdna.const_s32(0))
        .expect("OpSDot allowed when DOT_4X8 is set");
    let err_su = e_rdna
        .sudot_4x8_packed(ar, br, acc_r)
        .expect_err("OpSUDot must fail closed when DOT_4X8_MIXED_SIGN is absent");
    assert!(
        err_su.contains("OpSUDot"),
        "unexpected OpSUDot gating error: {err_su}"
    );

    // 4. Both dot flags disabled -> both fail closed.
    let no_dot_target = SpirvTarget::vulkan_1_2();
    let e_none = SpirvEmitter::new(no_dot_target, "dot_disabled", DirectLaunchAbi::new(1, 0));
    e_none.set_kernel_meta(default_meta(64));
    let base_n = e_none.load_buf_base(0);
    let an = e_none.ld_global_u32(base_n, e_none.const_u32(0), false);
    let bn = e_none.ld_global_u32(base_n, e_none.const_u32(4), false);
    assert!(e_none.sdot_4x8_packed(an, bn, e_none.const_s32(0)).is_err());
    assert!(e_none.dp4a_s32(an, bn, e_none.const_s32(0)).is_err());
    assert!(e_none.sudot_4x8_packed(an, bn, e_none.const_s32(0)).is_err());
}

#[test]
fn coop_mat_smem_tile_aliases_native_st_shared_u16_and_validates() {
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3_coop_mat(),
        "coopmat_with_u16_staging",
        DirectLaunchAbi::new(1, 0),
    );
    e.set_kernel_meta(default_meta(32));

    let spec = MatrixAtomSpec {
        m: 16,
        n: 16,
        k: 16,
        a: MatrixElem::F16,
        b: MatrixElem::F16,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::OpaqueCooperative,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };
    let smem_a = e.shared_alloc("tile_a", 16, 16 * 16 * 2);
    let smem_b = e.shared_alloc("tile_b", 16, 16 * 16 * 2);
    let base = e.load_buf_base(0);
    let val = e.ld_global_u16(base, e.const_u32(0));

    // Stage 16-bit elements natively into SMEM with zero atomics.
    e.st_shared_u16(smem_a, val).expect("stage A u16");
    e.st_shared_u16(smem_b, val).expect("stage B u16");
    e.barrier();

    // Consume the exact same SMEM tiles via CooperativeMatrixKHR.
    let acc = e.mma_zero(&spec).expect("mma_zero");
    let a_op = MmaOperand::SmemTile {
        offset: smem_a,
        row_stride_bytes: 32,
        transpose: false,
        elem_dtype: MatrixElem::F16,
    };
    let b_op = MmaOperand::SmemTile {
        offset: smem_b,
        row_stride_bytes: 32,
        transpose: false,
        elem_dtype: MatrixElem::F16,
    };
    let _acc = e.mma_step(&spec, &a_op, &b_op, acc, None).expect("mma_step");

    let module = e.finish();
    validate_with_spirv_val(&module, "vulkan1.3");

    let insts = decode_words(&module.words);
    assert!(
        !insts.iter().any(|i| i.opcode == OP_ATOMIC_AND || i.opcode == OP_ATOMIC_OR),
        "CoopMat u16 tile staging must emit ZERO atomics"
    );
}

#[test]
fn coop_mat_enumerated_shapes_xe2_xe1_moltenvk_rdna4_fp8_and_subgroup_coupling() {
    // 1. Intel Xe2 SIMD16: 8x16x32 S8xS8->S32 validates with spirv-val.
    let xe2_target = SpirvTarget::vulkan_1_3_coop_mat().with_subgroup_size(16);
    let e_xe2 = SpirvEmitter::new(xe2_target, "coopmat_xe2_8x16x32", DirectLaunchAbi::new(1, 0));
    e_xe2.set_kernel_meta(KernelMeta {
        block_threads: 16,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(16),
        max_smem_bytes: 4096,
        pdl_policy: PdlPolicy::disabled(),
    });
    let xe2_spec = MatrixAtomSpec {
        m: 8,
        n: 16,
        k: 32,
        a: MatrixElem::S8,
        b: MatrixElem::S8,
        acc: MatrixElem::S32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(16),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::OpaqueCooperative,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };
    let smem_a = e_xe2.shared_alloc("xe2_a", 16, 8 * 32);
    let smem_b = e_xe2.shared_alloc("xe2_b", 16, 32 * 16);
    let smem_c = e_xe2.shared_alloc("xe2_c", 16, 8 * 16 * 4);
    let acc = e_xe2.mma_zero(&xe2_spec).expect("xe2 8x16x32 mma_zero");
    let a_op = MmaOperand::SmemTile {
        offset: smem_a,
        row_stride_bytes: 32,
        transpose: false,
        elem_dtype: MatrixElem::S8,
    };
    let b_op = MmaOperand::SmemTile {
        offset: smem_b,
        row_stride_bytes: 16,
        transpose: false,
        elem_dtype: MatrixElem::S8,
    };
    let acc = e_xe2
        .mma_step(&xe2_spec, &a_op, &b_op, acc, None)
        .expect("xe2 8x16x32 mma_step");
    e_xe2
        .mma_store_shared(&xe2_spec, &acc, smem_c, e_xe2.const_u32(16 * 4))
        .expect("xe2 8x16x32 mma_store_shared");
    let mod_xe2 = e_xe2.finish();
    validate_with_spirv_val(&mod_xe2, "vulkan1.3");

    // 2. Subgroup-size coupling rejection: Xe2 8x16x32 on Wave32 must fail closed.
    let wrong_sg_target = SpirvTarget::vulkan_1_3_coop_mat().with_subgroup_size(32);
    let e_bad_sg = SpirvEmitter::new(wrong_sg_target, "coopmat_xe2_bad_sg", DirectLaunchAbi::new(1, 0));
    e_bad_sg.set_kernel_meta(default_meta(32));
    let err = e_bad_sg
        .mma_zero(&xe2_spec)
        .expect_err("Xe2 8x16x32 must reject subgroup_size=32");
    assert!(
        err.contains("requires subgroup_size 16, got 32"),
        "unexpected subgroup coupling error: {err}"
    );

    // 3. Intel Xe1 SIMD8: 8x8x16 F16xF16->F16 + mma_store_shared uses 16-bit stride (>> 1).
    let xe1_target = SpirvTarget::vulkan_1_3_coop_mat().with_subgroup_size(8);
    let e_xe1 = SpirvEmitter::new(xe1_target, "coopmat_xe1_8x8x16_f16acc", DirectLaunchAbi::new(1, 0));
    e_xe1.set_kernel_meta(KernelMeta {
        block_threads: 8,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(8),
        max_smem_bytes: 4096,
        pdl_policy: PdlPolicy::disabled(),
    });
    let xe1_spec = MatrixAtomSpec {
        m: 8,
        n: 8,
        k: 16,
        a: MatrixElem::F16,
        b: MatrixElem::F16,
        acc: MatrixElem::F16,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(8),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::OpaqueCooperative,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };
    let xe1_a = e_xe1.shared_alloc("xe1_a", 16, 8 * 16 * 2);
    let xe1_b = e_xe1.shared_alloc("xe1_b", 16, 16 * 8 * 2);
    let xe1_c = e_xe1.shared_alloc("xe1_c", 16, 8 * 8 * 2);
    let acc_xe1 = e_xe1.mma_zero(&xe1_spec).expect("xe1 8x8x16 mma_zero");
    let acc_xe1 = e_xe1
        .mma_step(
            &xe1_spec,
            &MmaOperand::SmemTile {
                offset: xe1_a,
                row_stride_bytes: 32,
                transpose: false,
                elem_dtype: MatrixElem::F16,
            },
            &MmaOperand::SmemTile {
                offset: xe1_b,
                row_stride_bytes: 16,
                transpose: false,
                elem_dtype: MatrixElem::F16,
            },
            acc_xe1,
            None,
        )
        .expect("xe1 8x8x16 mma_step");
    // 8 * 2 = 16 bytes/row; 16-bit accumulator uses u16 Workgroup pointer with >> 1 stride shift.
    e_xe1
        .mma_store_shared(&xe1_spec, &acc_xe1, xe1_c, e_xe1.const_u32(16))
        .expect("xe1 f16 mma_store_shared");
    let mod_xe1 = e_xe1.finish();
    validate_with_spirv_val(&mod_xe1, "vulkan1.3");
    let insts_xe1 = decode_words(&mod_xe1.words);
    let const_u32_map: HashMap<u32, u32> = insts_xe1
        .iter()
        .filter(|i| i.opcode == OP_CONSTANT && i.operands.len() == 3)
        .map(|i| (i.operands[1], i.operands[2]))
        .collect();
    let store_inst = insts_xe1
        .iter()
        .find(|i| i.opcode == OP_COOPERATIVE_MATRIX_STORE_KHR)
        .expect("expected OpCooperativeMatrixStoreKHR");
    let stride_id = store_inst.operands[3];
    let shift_inst = insts_xe1
        .iter()
        .find(|i| i.opcode == OP_SHIFT_RIGHT_LOGICAL && i.operands[1] == stride_id)
        .expect("expected OpShiftRightLogical computing mma_store_shared stride");
    assert_eq!(
        const_u32_map.get(&shift_inst.operands[3]),
        Some(&1),
        "16-bit F16 accumulator mma_store_shared must shift byte stride by >> 1 (not >> 2)"
    );

    // 4. MoltenVK 8x8x8 F16xF16->F32 on Wave32 validates with spirv-val.
    let e_mvk = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3_coop_mat(),
        "coopmat_moltenvk_8x8x8",
        DirectLaunchAbi::new(1, 0),
    );
    e_mvk.set_kernel_meta(default_meta(32));
    let mvk_spec = MatrixAtomSpec {
        m: 8,
        n: 8,
        k: 8,
        a: MatrixElem::F16,
        b: MatrixElem::F16,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::OpaqueCooperative,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };
    let mvk_a = e_mvk.shared_alloc("mvk_a", 16, 8 * 8 * 2);
    let mvk_b = e_mvk.shared_alloc("mvk_b", 16, 8 * 8 * 2);
    let mvk_acc = e_mvk.mma_zero(&mvk_spec).expect("mvk 8x8x8 mma_zero");
    let _mvk_acc = e_mvk
        .mma_step(
            &mvk_spec,
            &MmaOperand::SmemTile {
                offset: mvk_a,
                row_stride_bytes: 16,
                transpose: false,
                elem_dtype: MatrixElem::F16,
            },
            &MmaOperand::SmemTile {
                offset: mvk_b,
                row_stride_bytes: 16,
                transpose: false,
                elem_dtype: MatrixElem::F16,
            },
            mvk_acc,
            None,
        )
        .expect("mvk 8x8x8 mma_step");
    let mod_mvk = e_mvk.finish();
    validate_with_spirv_val(&mod_mvk, "vulkan1.3");

    // 5. RDNA4 FP8 16x16x32 (SPV_EXT_float8) gated by SpirvCapFlags::FLOAT8_EXT.
    let rdna4_spec = MatrixAtomSpec {
        m: 16,
        n: 16,
        k: 32,
        a: MatrixElem::MxFp8,
        b: MatrixElem::MxFp8,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::OpaqueCooperative,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };
    let e_no_fp8 = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3_coop_mat(),
        "coopmat_rdna4_no_fp8",
        DirectLaunchAbi::new(1, 0),
    );
    e_no_fp8.set_kernel_meta(default_meta(32));
    assert!(
        e_no_fp8.mma_zero(&rdna4_spec).is_err(),
        "FP8 CoopMat must fail closed when FLOAT8_EXT is absent"
    );

    let rdna4_target = SpirvTarget::vulkan_1_3_coop_mat()
        .with_caps(SpirvCapFlags::VULKAN_1_3_COOP_MAT.union(SpirvCapFlags::FLOAT8_EXT));
    let e_fp8 = SpirvEmitter::new(rdna4_target, "coopmat_rdna4_fp8_16x16x32", DirectLaunchAbi::new(1, 0));
    e_fp8.set_kernel_meta(default_meta(32));
    let fp8_a = e_fp8.shared_alloc("fp8_a", 16, 16 * 32);
    let fp8_b = e_fp8.shared_alloc("fp8_b", 16, 32 * 16);
    let fp8_acc = e_fp8.mma_zero(&rdna4_spec).expect("rdna4 fp8 mma_zero");
    let _fp8_acc = e_fp8
        .mma_step(
            &rdna4_spec,
            &MmaOperand::SmemTile {
                offset: fp8_a,
                row_stride_bytes: 32,
                transpose: false,
                elem_dtype: MatrixElem::MxFp8,
            },
            &MmaOperand::SmemTile {
                offset: fp8_b,
                row_stride_bytes: 16,
                transpose: false,
                elem_dtype: MatrixElem::MxFp8,
            },
            fp8_acc,
            None,
        )
        .expect("rdna4 fp8 mma_step");
    let mod_fp8 = e_fp8.finish();
    validate_with_spirv_val(&mod_fp8, "vulkan1.3");
    let insts_fp8 = decode_words(&mod_fp8.words);
    assert!(has_cap(&insts_fp8, CAP_FLOAT8_EXT), "expected Float8EXT");
    assert!(
        has_cap(&insts_fp8, CAP_FLOAT8_COOP_MAT_EXT),
        "expected Float8CooperativeMatrixEXT"
    );
    assert!(
        has_ext(&insts_fp8, "SPV_EXT_float8"),
        "expected SPV_EXT_float8"
    );
    assert!(
        insts_fp8
            .iter()
            .any(|i| i.opcode == OP_TYPE_FLOAT && i.operands.get(1) == Some(&8) && i.operands.get(2) == Some(&FP_ENCODING_FLOAT8_E4M3_EXT)),
        "expected OpTypeFloat 8 Float8E4M3EXT"
    );
}

#[test]
fn udot_4x8_packed_emits_cap_ext_opcode_gating_and_validates() {
    // 1. Vulkan 1.3 with DOT_4X8_UNSIGNED enabled.
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "dot_udot_vk13",
        DirectLaunchAbi::new(1, 0),
    );
    e.set_kernel_meta(default_meta(64));
    let base = e.load_buf_base(0);
    let a = e.ld_global_u32(base, e.const_u32(0), false);
    let b = e.ld_global_u32(base, e.const_u32(4), false);
    let acc = e.udot_4x8_packed(a, b, e.const_u32(0)).expect("OpUDot");
    e.st_global_u32(base, e.const_u32(8), acc);
    let module = e.finish();
    validate_with_spirv_val(&module, "vulkan1.3");

    let insts = decode_words(&module.words);
    assert!(has_cap(&insts, CAP_DOT_PRODUCT), "expected OpCapability DotProduct");
    assert!(
        has_cap(&insts, CAP_DOT_PRODUCT_INPUT_4X8_BIT_PACKED),
        "expected OpCapability DotProductInput4x8BitPacked"
    );
    assert!(
        has_ext(&insts, "SPV_KHR_integer_dot_product"),
        "expected SPV_KHR_integer_dot_product"
    );
    assert!(
        !has_cap(&insts, CAP_INT8),
        "OpUDot 4x8-bit packed must NOT require OpCapability Int8"
    );
    let udot = insts
        .iter()
        .find(|i| i.opcode == OP_U_DOT)
        .expect("expected OpUDot (4451)");
    assert_eq!(
        udot.operands.get(4),
        Some(&PACKED_VECTOR_FORMAT_4X8_BIT),
        "OpUDot must pass PackedVectorFormat4x8Bit (0)"
    );

    // 2. Separate capability gating: DOT_4X8 enabled, DOT_4X8_UNSIGNED disabled -> fail closed.
    let no_udot = SpirvTarget::vulkan_1_3()
        .with_caps(SpirvCapFlags::VULKAN_1_3_BASELINE.without(SpirvCapFlags::DOT_4X8_UNSIGNED));
    let e_gate = SpirvEmitter::new(no_udot, "dot_udot_gated", DirectLaunchAbi::new(1, 0));
    e_gate.set_kernel_meta(default_meta(64));
    let base_g = e_gate.load_buf_base(0);
    let ag = e_gate.ld_global_u32(base_g, e_gate.const_u32(0), false);
    let bg = e_gate.ld_global_u32(base_g, e_gate.const_u32(4), false);
    let err = e_gate
        .udot_4x8_packed(ag, bg, e_gate.const_u32(0))
        .expect_err("OpUDot must fail closed when DOT_4X8_UNSIGNED is absent");
    assert!(err.contains("OpUDot"), "unexpected error: {err}");
}

#[test]
fn exact_math_emits_float_controls_execution_modes_and_validates() {
    // 1. Vulkan 1.3 (SPIR-V 1.6): core capabilities + execution modes.
    let e13 = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "exact_math_float_controls_vk13",
        DirectLaunchAbi::new(1, 0),
    );
    e13.set_kernel_meta(default_meta(64));
    e13.set_exact_math(true);
    let base13 = e13.load_buf_base(0);
    let x13 = e13.ld_global_f32(base13, e13.const_u32(0));
    let y13 = e13.add_f32(x13, e13.const_f32(1.0));
    e13.st_global_f32(base13, e13.const_u32(4), y13);
    let mod13 = e13.finish();
    validate_with_spirv_val(&mod13, "vulkan1.3");
    let insts13 = decode_words(&mod13.words);
    assert!(has_cap(&insts13, CAP_SIGNED_ZERO_INF_NAN_PRESERVE));
    assert!(has_cap(&insts13, CAP_ROUNDING_MODE_RTE));
    assert!(has_cap(&insts13, CAP_DENORM_PRESERVE));
    assert!(insts13.iter().any(|i| {
        i.opcode == OP_EXECUTION_MODE
            && i.operands.get(1) == Some(&EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE)
            && i.operands.get(2) == Some(&32)
    }));
    assert!(insts13.iter().any(|i| {
        i.opcode == OP_EXECUTION_MODE
            && i.operands.get(1) == Some(&EXEC_MODE_ROUNDING_MODE_RTE)
            && i.operands.get(2) == Some(&32)
    }));
    assert!(insts13.iter().any(|i| {
        i.opcode == OP_EXECUTION_MODE
            && i.operands.get(1) == Some(&EXEC_MODE_DENORM_PRESERVE)
            && i.operands.get(2) == Some(&32)
    }));

    // 2. Vulkan 1.2 (SPIR-V 1.5): capabilities + SPV_KHR_float_controls extension + execution modes.
    let e12 = SpirvEmitter::new(
        SpirvTarget::vulkan_1_2(),
        "exact_math_float_controls_vk12",
        DirectLaunchAbi::new(1, 0),
    );
    e12.set_kernel_meta(default_meta(64));
    e12.set_exact_math(true);
    let base12 = e12.load_buf_base(0);
    let x12 = e12.ld_global_f32(base12, e12.const_u32(0));
    let y12 = e12.mul_f32(x12, e12.const_f32(2.0));
    e12.st_global_f32(base12, e12.const_u32(4), y12);
    let mod12 = e12.finish();
    validate_with_spirv_val(&mod12, "vulkan1.2");
    let insts12 = decode_words(&mod12.words);
    assert!(
        has_ext(&insts12, "SPV_KHR_float_controls"),
        "SPIR-V 1.5 exact_math must declare SPV_KHR_float_controls"
    );
    assert!(has_cap(&insts12, CAP_SIGNED_ZERO_INF_NAN_PRESERVE));
    assert!(has_cap(&insts12, CAP_ROUNDING_MODE_RTE));
    assert!(has_cap(&insts12, CAP_DENORM_PRESERVE));

    // 3. Standard mode (exact_math = false) must NOT emit float-control modes.
    let e_std = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "standard_math_no_float_controls",
        DirectLaunchAbi::new(1, 0),
    );
    e_std.set_kernel_meta(default_meta(64));
    let base_s = e_std.load_buf_base(0);
    let xs = e_std.ld_global_f32(base_s, e_std.const_u32(0));
    e_std.st_global_f32(base_s, e_std.const_u32(4), xs);
    let mod_s = e_std.finish();
    validate_with_spirv_val(&mod_s, "vulkan1.3");
    let insts_s = decode_words(&mod_s.words);
    assert!(!has_cap(&insts_s, CAP_SIGNED_ZERO_INF_NAN_PRESERVE));
    assert!(!has_cap(&insts_s, CAP_ROUNDING_MODE_RTE));
    assert!(!has_cap(&insts_s, CAP_DENORM_PRESERVE));
}

#[test]
fn wave64_and_wave128_subgroup_shuffle_and_lane_id_no_truncation_and_validates() {
    // 1. Wave64: butterfly shuffle offset=32 + indexed shuffle lane=63 + full u128 mask.
    let w64_target = SpirvTarget::vulkan_1_3().with_subgroup_size(64);
    let e64 = SpirvEmitter::new(w64_target, "wave64_shfl", DirectLaunchAbi::new(1, 0));
    e64.set_kernel_meta(KernelMeta {
        block_threads: 64,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(64),
        max_smem_bytes: 0,
        pdl_policy: PdlPolicy::disabled(),
    });
    let base64 = e64.load_buf_base(0);
    let lane = e64.subgroup_lane_id();
    let v = e64.ld_global_f32(base64, e64.shl_u32(lane, e64.const_u32(2)));
    let bfly32 = e64.shfl_bfly_f32(v, 32);
    let bfly16 = e64.shfl_bfly_f32_masked_u128(bfly32, 16, u64::MAX as u128);
    let lane63 = e64.shfl_idx_f32(bfly16, e64.const_u32(63));
    e64.st_global_f32(base64, e64.const_u32(0), lane63);
    let mod64 = e64.finish();
    validate_with_spirv_val(&mod64, "vulkan1.3");

    let insts64 = decode_words(&mod64.words);
    let const_map: HashMap<u32, u32> = insts64
        .iter()
        .filter(|i| i.opcode == OP_CONSTANT && i.operands.len() == 3)
        .map(|i| (i.operands[1], i.operands[2]))
        .collect();
    assert!(
        insts64.iter().any(|i| {
            i.opcode == OP_GROUP_NON_UNIFORM_SHUFFLE_XOR && const_map.get(&i.operands[4]) == Some(&32)
        }),
        "Wave64 butterfly shuffle must emit offset=32 without truncation"
    );
    assert!(
        insts64.iter().any(|i| {
            i.opcode == OP_GROUP_NON_UNIFORM_SHUFFLE && const_map.get(&i.operands[4]) == Some(&63)
        }),
        "Wave64 indexed shuffle must preserve lane index 63 (> 31)"
    );

    // 2. Wave64 partial 32-bit mask (0xFFFF_FFFFu128) via u128 API must fail closed.
    let e_partial = SpirvEmitter::new(w64_target, "wave64_partial_fail", DirectLaunchAbi::new(1, 0));
    e_partial.set_kernel_meta(KernelMeta {
        block_threads: 64,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(64),
        max_smem_bytes: 0,
        pdl_policy: PdlPolicy::disabled(),
    });
    let _ = e_partial.shfl_bfly_f32_masked_u128(e_partial.const_f32(1.0), 32, 0xFFFF_FFFFu128);
    assert!(
        e_partial.try_finish().is_err(),
        "32-bit partial mask on Wave64 must fail closed (never silently cover lanes 32..63)"
    );

    // 3. Wave128: butterfly shuffle offset=64 + indexed shuffle lane=127.
    let w128_target = SpirvTarget::vulkan_1_3().with_subgroup_size(128);
    let e128 = SpirvEmitter::new(w128_target, "wave128_shfl", DirectLaunchAbi::new(1, 0));
    e128.set_kernel_meta(KernelMeta {
        block_threads: 128,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(128),
        max_smem_bytes: 0,
        pdl_policy: PdlPolicy::disabled(),
    });
    let base128 = e128.load_buf_base(0);
    let v128 = e128.ld_global_f32(base128, e128.const_u32(0));
    let bfly64 = e128.shfl_bfly_f32(v128, 64);
    let lane127 = e128.shfl_idx_f32(bfly64, e128.const_u32(127));
    e128.st_global_f32(base128, e128.const_u32(4), lane127);
    let mod128 = e128.finish();
    validate_with_spirv_val(&mod128, "vulkan1.3");
}

#[test]
fn fma_khr_is_gated_per_width_by_shader_fma_witnesses() {
    use seismic_operand::recipe::{
        FloatControlCapabilities, StorageCapabilities, SubgroupContract, SubgroupOps,
    };
    use seismic_operand::{
        DeviceCapabilities, DeviceSpec, DialectVersionFloor, HardExecutionLimits,
        OnChipHierarchySpec, PhysicalIdentity,
    };

    let make_vk13_spec = |shader_fma_float16: bool, shader_fma_float32: bool| {
        let storage = StorageCapabilities {
            shader_float16: true,
            shader_int64: true,
            shader_fma_float16,
            shader_fma_float32,
            ..StorageCapabilities::default()
        };
        DeviceSpec::try_new(
            PhysicalIdentity::Registry(77),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: Vec::new(),
                packed_dots: Vec::new(),
                storage,
                float_controls: FloatControlCapabilities::default(),
                execution_mode_edges: Vec::new(),
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 32,
                    max_regs_per_thread: 128,
                    max_regs_per_sm: 32_768,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: 49_152,
                max_static_smem_bytes_per_cta: 49_152,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 256,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 16,
                supports_in_dispatch_host_poll: false,
                max_subgroups_per_cta: None,
            },
            DialectVersionFloor::VulkanSpirv {
                api_major: 1,
                api_minor: 3,
                spirv_major: 1,
                spirv_minor: 6,
            },
            OnChipHierarchySpec::default(),
        )
        .expect("valid Vulkan 1.3 DeviceSpec")
    };

    // 1. Neither shader_fma_float32 nor shader_fma_float16 -> ZERO OpFmaKHR, ZERO SPV_KHR_fma.
    let none_spec = make_vk13_spec(false, false);
    let e_none = SpirvEmitter::new(
        SpirvTarget::from_device_spec(&none_spec).expect("valid SpirvTarget"),
        "fma_none",
        DirectLaunchAbi::new(1, 0),
    );
    e_none.set_kernel_meta(default_meta(64));
    let b0 = e_none.load_buf_base(0);
    let x0 = e_none.ld_global_f32(b0, e_none.const_u32(0));
    let y0 = e_none.fma_f32(x0, e_none.const_f32(2.0), e_none.const_f32(1.0));
    e_none.st_global_f32(b0, e_none.const_u32(4), y0);
    let m_none = e_none.finish();
    validate_with_spirv_val(&m_none, "vulkan1.3");
    let insts_none = decode_words(&m_none.words);
    assert!(!has_cap(&insts_none, CAP_FMA_KHR));
    assert!(!has_ext(&insts_none, "SPV_KHR_fma"));
    assert!(
        !insts_none.iter().any(|i| i.opcode == OP_FMA_KHR),
        "OpFmaKHR must NOT be emitted when shader_fma_float32 is false"
    );

    // 2. shader_fma_float32 = true, shader_fma_float16 = false ->
    //    fma_f32 emits OpFmaKHR, while fma_f16x2 falls back to GLSL.std.450 Fma.
    let f32_only_spec = make_vk13_spec(false, true);
    let e_f32_only = SpirvEmitter::new(
        SpirvTarget::from_device_spec(&f32_only_spec).expect("valid SpirvTarget"),
        "fma_f32_only",
        DirectLaunchAbi::new(1, 0),
    );
    e_f32_only.set_kernel_meta(default_meta(64));
    let b1 = e_f32_only.load_buf_base(0);
    let x1 = e_f32_only.ld_global_f32(b1, e_f32_only.const_u32(0));
    let y1 = e_f32_only.fma_f32(x1, e_f32_only.const_f32(2.0), e_f32_only.const_f32(1.0));
    e_f32_only.st_global_f32(b1, e_f32_only.const_u32(4), y1);
    let h_bits = e_f32_only.ld_global_u32(b1, e_f32_only.const_u32(8), false);
    let h = e_f32_only.bitcast_u32_to_f16x2(h_bits);
    let h_out = e_f32_only.fma_f16x2(h, h, h);
    if let Some(packed) = e_f32_only.bitcast_f16x2_to_u32(h_out) {
        e_f32_only.st_global_u32(b1, e_f32_only.const_u32(12), packed);
    }
    let m_f32_only = e_f32_only.finish();
    let insts_f32_only = decode_words(&m_f32_only.words);
    assert!(has_cap(&insts_f32_only, CAP_FMA_KHR));
    assert!(has_ext(&insts_f32_only, "SPV_KHR_fma"));
    let fma_khr_count = insts_f32_only
        .iter()
        .filter(|i| i.opcode == OP_FMA_KHR)
        .count();
    assert_eq!(
        fma_khr_count, 1,
        "only fma_f32 should emit OpFmaKHR when shader_fma_float16 is false"
    );
}

#[test]
fn exact_math_respects_float_control_capabilities_and_joint_independence() {
    use seismic_operand::recipe::{
        FloatControlCapabilities, FloatControlsIndependence, FloatWidthControlCapabilities,
    };

    let has_exec_mode = |insts: &[DecodedInst], mode: u32, width: u32| {
        insts.iter().any(|i| {
            i.opcode == OP_EXECUTION_MODE
                && i.operands.get(1) == Some(&mode)
                && i.operands.get(2) == Some(&width)
        })
    };

    // 1. Device with NO float-control support -> exact_math omits all unsupported
    //    FloatControls caps/modes and still validates cleanly under spirv-val.
    let no_fc_target = SpirvTarget::vulkan_1_2().with_caps(
        SpirvCapFlags::VULKAN_1_2_BASELINE.with_float_controls(FloatControlCapabilities::default()),
    );
    let e_none = SpirvEmitter::new(no_fc_target, "exact_math_no_fc", DirectLaunchAbi::new(1, 0));
    e_none.set_kernel_meta(default_meta(64));
    e_none.set_exact_math(true);
    let b0 = e_none.load_buf_base(0);
    let x0 = e_none.ld_global_f32(b0, e_none.const_u32(0));
    let y0 = e_none.add_f32(x0, e_none.const_f32(1.0));
    e_none.st_global_f32(b0, e_none.const_u32(4), y0);
    let m_none = e_none.finish();
    validate_with_spirv_val(&m_none, "vulkan1.2");
    let insts_none = decode_words(&m_none.words);
    assert!(!has_ext(&insts_none, "SPV_KHR_float_controls"));
    assert!(!has_cap(&insts_none, CAP_SIGNED_ZERO_INF_NAN_PRESERVE));
    assert!(!has_cap(&insts_none, CAP_ROUNDING_MODE_RTE));
    assert!(!has_cap(&insts_none, CAP_DENORM_PRESERVE));

    // 2. Shader uses BOTH f32 and f16, f32 supports RTE+DenormPreserve, f16 does NOT,
    //    and cross-width independence is `None` -> MUST omit RTE 32 and DenormPreserve 32
    //    (cannot set f32 independently of f16), while still emitting SZINP 32 (per-width).
    let fc_f32_only_no_indep = FloatControlCapabilities {
        f16: FloatWidthControlCapabilities::default(),
        f32: FloatWidthControlCapabilities {
            denorm_preserve: true,
            denorm_flush_to_zero: false,
            signed_zero_inf_nan_preserve: true,
            rounding_mode_rte: true,
            rounding_mode_rtz: false,
        },
        f64: FloatWidthControlCapabilities::default(),
        denorm_behavior_independence: FloatControlsIndependence::None,
        rounding_mode_independence: FloatControlsIndependence::None,
    };
    let target_no_indep = SpirvTarget::vulkan_1_3()
        .with_caps(SpirvCapFlags::VULKAN_1_3_BASELINE.with_float_controls(fc_f32_only_no_indep));
    let e_ni = SpirvEmitter::new(
        target_no_indep,
        "exact_math_f16_f32_no_indep",
        DirectLaunchAbi::new(1, 0),
    );
    e_ni.set_kernel_meta(default_meta(64));
    e_ni.set_exact_math(true);
    let b1 = e_ni.load_buf_base(0);
    let x1 = e_ni.ld_global_f32(b1, e_ni.const_u32(0));
    let h1 = e_ni.bitcast_u32_to_f16x2(e_ni.ld_global_u32(b1, e_ni.const_u32(4), false));
    let _ = e_ni.fma_f16x2(h1, h1, h1);
    e_ni.st_global_f32(b1, e_ni.const_u32(8), e_ni.add_f32(x1, e_ni.const_f32(1.0)));
    let m_ni = e_ni.finish();
    validate_with_spirv_val(&m_ni, "vulkan1.3");
    let insts_ni = decode_words(&m_ni.words);
    assert!(has_exec_mode(&insts_ni, EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE, 32));
    assert!(!has_exec_mode(&insts_ni, EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE, 16));
    assert!(!has_cap(&insts_ni, CAP_ROUNDING_MODE_RTE));
    assert!(!has_cap(&insts_ni, CAP_DENORM_PRESERVE));
    assert!(!has_exec_mode(&insts_ni, EXEC_MODE_ROUNDING_MODE_RTE, 32));
    assert!(!has_exec_mode(&insts_ni, EXEC_MODE_DENORM_PRESERVE, 32));

    // 3. Same f32-only support with `Bits32Only` independence -> legally emits
    //    RoundingModeRTE 32 and DenormPreserve 32 while omitting 16-bit modes.
    let fc_bits32_indep = FloatControlCapabilities {
        denorm_behavior_independence: FloatControlsIndependence::Bits32Only,
        rounding_mode_independence: FloatControlsIndependence::Bits32Only,
        ..fc_f32_only_no_indep
    };
    let target_indep = SpirvTarget::vulkan_1_3()
        .with_caps(SpirvCapFlags::VULKAN_1_3_BASELINE.with_float_controls(fc_bits32_indep));
    let e_ind = SpirvEmitter::new(
        target_indep,
        "exact_math_f16_f32_bits32_indep",
        DirectLaunchAbi::new(1, 0),
    );
    e_ind.set_kernel_meta(default_meta(64));
    e_ind.set_exact_math(true);
    let b2 = e_ind.load_buf_base(0);
    let x2 = e_ind.ld_global_f32(b2, e_ind.const_u32(0));
    let h2 = e_ind.bitcast_u32_to_f16x2(e_ind.ld_global_u32(b2, e_ind.const_u32(4), false));
    let _ = e_ind.fma_f16x2(h2, h2, h2);
    e_ind.st_global_f32(b2, e_ind.const_u32(8), e_ind.add_f32(x2, e_ind.const_f32(1.0)));
    let m_ind = e_ind.finish();
    validate_with_spirv_val(&m_ind, "vulkan1.3");
    let insts_ind = decode_words(&m_ind.words);
    assert!(has_exec_mode(&insts_ind, EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE, 32));
    assert!(has_exec_mode(&insts_ind, EXEC_MODE_ROUNDING_MODE_RTE, 32));
    assert!(has_exec_mode(&insts_ind, EXEC_MODE_DENORM_PRESERVE, 32));
    assert!(!has_exec_mode(&insts_ind, EXEC_MODE_ROUNDING_MODE_RTE, 16));
    assert!(!has_exec_mode(&insts_ind, EXEC_MODE_DENORM_PRESERVE, 16));
}

#[test]
fn device_spec_derivation_enforces_no_feature_implication_and_per_sign_dot() {
    use seismic_operand::recipe::{
        FloatControlCapabilities, PackedDotSignMode, PackedDotSpec, StorageCapabilities,
        SubgroupContract, SubgroupOps,
    };
    use seismic_operand::{
        DeviceCapabilities, DeviceSpec, DialectVersionFloor, HardExecutionLimits,
        OnChipHierarchySpec, PhysicalIdentity,
    };

    let make_spec = |storage: StorageCapabilities, packed_dots: Vec<PackedDotSpec>| {
        DeviceSpec::try_new(
            PhysicalIdentity::Registry(88),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: Vec::new(),
                packed_dots,
                storage,
                float_controls: FloatControlCapabilities::default(),
                execution_mode_edges: Vec::new(),
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 32,
                    max_regs_per_thread: 128,
                    max_regs_per_sm: 32_768,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: 49_152,
                max_static_smem_bytes_per_cta: 49_152,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 256,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 16,
                supports_in_dispatch_host_poll: false,
                max_subgroups_per_cta: None,
            },
            DialectVersionFloor::VulkanSpirv {
                api_major: 1,
                api_minor: 3,
                spirv_major: 1,
                spirv_minor: 6,
            },
            OnChipHierarchySpec::default(),
        )
        .expect("valid Vulkan 1.3 DeviceSpec")
    };

    // 1. Storage8/16 + BDA-only (all explicit arithmetic/atomic/FMA witnesses false):
    //    MUST NOT mint INT8, INT16, FLOAT16, INT64, INT64_ATOMICS, BDA, or FMA_KHR*.
    let storage_only = StorageCapabilities::default();
    let storage_spec = make_spec(storage_only, Vec::new());
    let t_storage = SpirvTarget::from_device_spec(&storage_spec).expect("valid target");
    for forbidden in [
        SpirvCapFlags::INT8,
        SpirvCapFlags::INT16,
        SpirvCapFlags::FLOAT16,
        SpirvCapFlags::INT64,
        SpirvCapFlags::INT64_ATOMICS,
        SpirvCapFlags::BDA,
        SpirvCapFlags::FMA_KHR,
        SpirvCapFlags::FMA_KHR_F16,
        SpirvCapFlags::FMA_KHR_F64,
    ] {
        assert!(
            !t_storage.caps().contains(forbidden),
            "Storage8/16 + BDA alone must NOT mint {forbidden:?}"
        );
    }

    // 2. BDA + shader_int64 without buffer/workgroup int64 atomics ->
    //    mints BDA + INT64, MUST NOT mint INT64_ATOMICS.
    let bda_int64 = StorageCapabilities {
        buffer_device_address: true,
        shader_int64: true,
        buffer_int64_atomics: false,
        workgroup_int64_atomics: false,
        ..StorageCapabilities::default()
    };
    let bda_spec = make_spec(bda_int64, Vec::new());
    let t_bda = SpirvTarget::from_device_spec(&bda_spec).expect("valid target");
    assert!(t_bda.caps().contains(SpirvCapFlags::BDA));
    assert!(t_bda.caps().contains(SpirvCapFlags::INT64));
    assert!(!t_bda.caps().contains(SpirvCapFlags::INT64_ATOMICS));

    // 3. Per-sign-tuple packed dot: UnsignedUnsigned-only MUST NOT authorize DOT_4X8 (S8xS8)
    //    or DOT_4X8_MIXED_SIGN.
    let u8_dot = PackedDotSpec {
        lanes_per_acc: 4,
        input_bits: 8,
        intermediate_bits: 32,
        acc_bits: 32,
        saturates_intermediate: false,
        saturates_acc: false,
        packed_4x8_input: true,
        hardware_accelerated: true,
        sign_modes: vec![PackedDotSignMode::UnsignedUnsigned],
    };
    let udot_spec = make_spec(bda_int64, vec![u8_dot]);
    let t_udot = SpirvTarget::from_device_spec(&udot_spec).expect("valid target");
    assert!(t_udot.caps().contains(SpirvCapFlags::DOT_4X8_UNSIGNED));
    assert!(!t_udot.caps().contains(SpirvCapFlags::DOT_4X8));
    assert!(!t_udot.caps().contains(SpirvCapFlags::DOT_4X8_MIXED_SIGN));
}

#[test]
fn coop_mat_8x16x16_accepts_advertised_subgroup_width_and_rejects_mismatch() {
    // 8x16x16 F16xF16->F32 advertised at subgroup width 32 (outside the removed
    // hardcoded table which only permitted 16) must emit valid SPIR-V.
    let spec_w32 = MatrixAtomSpec {
        m: 8,
        n: 16,
        k: 16,
        a: MatrixElem::F16,
        b: MatrixElem::F16,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        layout: MatrixLayoutTransparency::OpaqueCooperative,
        required_subgroup_size: Some(32),
        saturating_accumulation: false,
        scale_support: MatrixScaleSupport::None,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };

    let target = SpirvTarget::vulkan_1_3_coop_mat();
    let e = SpirvEmitter::new(target, "coop_mat_8x16x16_w32", DirectLaunchAbi::new(1, 0));
    e.set_kernel_meta(default_meta(32));

    let smem_a = e.shared_alloc("a_f16", 16, 8 * 16 * 2);
    let smem_b = e.shared_alloc("b_f16", 16, 16 * 16 * 2);
    let acc = e.coop_mat_zero(&spec_w32).expect("8x16x16 zero at sg=32");
    let a_op = MmaOperand::SmemTile {
        offset: smem_a,
        row_stride_bytes: 16 * 2,
        transpose: false,
        elem_dtype: MatrixElem::F16,
    };
    let b_op = MmaOperand::SmemTile {
        offset: smem_b,
        row_stride_bytes: 16 * 2,
        transpose: false,
        elem_dtype: MatrixElem::F16,
    };
    let _acc = e
        .coop_mat_step(&spec_w32, &a_op, &b_op, acc, None)
        .expect("8x16x16 step at sg=32");

    // Mismatched required_subgroup_size (16 vs emitter's 32) must still fail closed.
    let spec_w16 = MatrixAtomSpec {
        required_subgroup_size: Some(16),
        ..spec_w32
    };
    let err = e
        .coop_mat_zero(&spec_w16)
        .expect_err("8x16x16 requiring sg=16 must fail on sg=32 emitter");
    assert!(
        err.contains("requires subgroup_size 16, got 32"),
        "unexpected error: {err}"
    );

    let module = e.finish();
    validate_with_spirv_val(&module, "vulkan1.3");

    let insts = decode_words(&module.words);
    let mul_add = insts
        .iter()
        .find(|i| i.opcode == OP_COOPERATIVE_MATRIX_MUL_ADD_KHR)
        .expect("expected OpCooperativeMatrixMulAddKHR");
    assert_eq!(
        mul_add.operands.len(),
        5,
        "F16xF16->F32 with saturating_accumulation=false must omit operands word"
    );
}

#[test]
fn coop_mat_integer_signedness_and_per_atom_saturation_validate() {
    const COOP_A_SIGNED: u32 = 0x1;
    const COOP_B_SIGNED: u32 = 0x2;
    const COOP_C_SIGNED: u32 = 0x4;
    const COOP_RESULT_SIGNED: u32 = 0x8;
    const COOP_SATURATING: u32 = 0x10;

    let make_spec = |a: MatrixElem, b: MatrixElem, acc: MatrixElem, sat: bool| MatrixAtomSpec {
        m: 16,
        n: 16,
        k: 16,
        a,
        b,
        acc,
        scope: MatrixAtomScope::Subgroup,
        layout: MatrixLayoutTransparency::OpaqueCooperative,
        required_subgroup_size: Some(32),
        saturating_accumulation: sat,
        scale_support: MatrixScaleSupport::None,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };

    let emit_and_check = |name: &str,
                          spec: MatrixAtomSpec,
                          expected_operands: Option<u32>| {
        let target = SpirvTarget::vulkan_1_3_coop_mat();
        let e = SpirvEmitter::new(target, name, DirectLaunchAbi::new(1, 0));
        e.set_kernel_meta(default_meta(32));

        let smem_a = e.shared_alloc("a_int8", 16, 16 * 16);
        let smem_b = e.shared_alloc("b_int8", 16, 16 * 16);
        let acc = e.coop_mat_zero(&spec).expect("coop_mat_zero");
        let a_op = MmaOperand::SmemTile {
            offset: smem_a,
            row_stride_bytes: 16,
            transpose: false,
            elem_dtype: spec.a,
        };
        let b_op = MmaOperand::SmemTile {
            offset: smem_b,
            row_stride_bytes: 16,
            transpose: false,
            elem_dtype: spec.b,
        };
        let _acc = e
            .coop_mat_step(&spec, &a_op, &b_op, acc, None)
            .expect("coop_mat_step");
        let module = e.finish();
        validate_with_spirv_val(&module, "vulkan1.3");

        let insts = decode_words(&module.words);
        let mul_add = insts
            .iter()
            .find(|i| i.opcode == OP_COOPERATIVE_MATRIX_MUL_ADD_KHR)
            .expect("expected OpCooperativeMatrixMulAddKHR");
        let actual = if mul_add.operands.len() == 6 {
            Some(mul_add.operands[5])
        } else {
            assert_eq!(mul_add.operands.len(), 5);
            None
        };
        assert_eq!(actual, expected_operands, "mismatch for {name}");
    };

    // U8 x U8 -> U32, saturating = false -> no signedness bits, no saturation bit.
    emit_and_check(
        "coop_u8_u8_u32_nosat",
        make_spec(MatrixElem::U8, MatrixElem::U8, MatrixElem::U32, false),
        None,
    );

    // U8 x U8 -> U32, saturating = true -> only SaturatingAccumulationKHR (0x10).
    emit_and_check(
        "coop_u8_u8_u32_sat",
        make_spec(MatrixElem::U8, MatrixElem::U8, MatrixElem::U32, true),
        Some(COOP_SATURATING),
    );

    // S8 x S8 -> S32, saturating = false -> 0xF.
    emit_and_check(
        "coop_s8_s8_s32_nosat",
        make_spec(MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, false),
        Some(COOP_A_SIGNED | COOP_B_SIGNED | COOP_C_SIGNED | COOP_RESULT_SIGNED),
    );

    // S8 x S8 -> S32, saturating = true -> 0x1F.
    emit_and_check(
        "coop_s8_s8_s32_sat",
        make_spec(MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, true),
        Some(COOP_A_SIGNED | COOP_B_SIGNED | COOP_C_SIGNED | COOP_RESULT_SIGNED | COOP_SATURATING),
    );

    // Mixed S8 x U8 -> S32, saturating = false -> A, C, Result signed; B unsigned (0xD).
    emit_and_check(
        "coop_s8_u8_s32_nosat",
        make_spec(MatrixElem::S8, MatrixElem::U8, MatrixElem::S32, false),
        Some(COOP_A_SIGNED | COOP_C_SIGNED | COOP_RESULT_SIGNED),
    );
}
