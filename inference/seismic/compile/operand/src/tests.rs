use super::*;
use magnitude_ggml::Encoding;

/// Deterministic xorshift64 byte generator for reproducible cross-check fixtures.
fn pseudo_random_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut x = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        out.push((x & 0xFF) as u8);
    }
    out
}

fn assert_f32_slice_bit_exact(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        if a.is_nan() && e.is_nan() {
            continue;
        }
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{label}[{i}]: actual={a} ({:#010x}) != expected={e} ({:#010x})",
            a.to_bits(),
            e.to_bits()
        );
    }
}

#[test]
fn resolves_all_production_formats_with_true_physical_geometry() {
    let expected: &[(&str, u32, u32)] = &[
        ("gguf_nvfp4", 64, 36),
        ("nvfp4g16a4", 64, 36),
        ("mxfp8g32a8", 32, 33),
        ("q8_0", 32, 34),
        ("q8g32s", 32, 36),
        ("q4k", 256, 144),
        ("gguf_q3_k", 256, 110),
        ("q3k", 256, 112),
        ("q5k", 256, 176),
        ("gguf_q6_k", 256, 210),
        ("q6k", 256, 212),
        ("q2k", 256, 84),
        ("k8v4", 32, 20),
        ("bf16", 1, 2),
        ("f16", 1, 2),
        ("f32", 1, 4),
    ];

    for &(name, elems, bytes) in expected {
        let fmt = OperandFormat::from_registry_name(name)
            .unwrap_or_else(|e| panic!("failed to resolve '{name}': {e}"));
        assert_eq!(
            fmt.elems_per_block(),
            elems,
            "elems_per_block mismatch for '{name}'"
        );
        assert_eq!(
            fmt.bytes_per_block(),
            bytes,
            "bytes_per_block mismatch for '{name}'"
        );
        if elems > 1 {
            assert!(
                fmt.planes().is_some(),
                "packed format '{name}' must carry BlockPlaneLayout"
            );
        }
    }

    // Verify from_encoding resolves identical geometry.
    for &(enc, elems, bytes) in &[
        (Encoding::Nvfp4, 64, 36),
        (Encoding::Mxfp4, 32, 17),
        (Encoding::Q8_0, 32, 34),
        (Encoding::Q4_0, 32, 18),
        (Encoding::Q4_1, 32, 20),
        (Encoding::Q5_0, 32, 22),
        (Encoding::Q5_1, 32, 24),
        (Encoding::Q4K, 256, 144),
        (Encoding::Q3K, 256, 110),
        (Encoding::Q5K, 256, 176),
        (Encoding::Q6K, 256, 210),
        (Encoding::Q2K, 256, 84),
        (Encoding::BF16, 1, 2),
        (Encoding::F16, 1, 2),
        (Encoding::F32, 1, 4),
    ] {
        let fmt = OperandFormat::from_encoding(enc)
            .unwrap_or_else(|e| panic!("from_encoding({enc:?}) failed: {e}"));
        assert_eq!(fmt.elems_per_block(), elems);
        assert_eq!(fmt.bytes_per_block(), bytes);
        assert_eq!(fmt.ggml(), Some(enc));
    }
}

#[test]
fn hand_computed_physical_byte_fixtures_and_ggml_crosscheck() {
    // 1. Q3_K: all bytes zero except d = 1.0 (f16 0x3C00 at bytes 108..110).
    //    scale_code = 0 -> (0 - 32) = -32; q2 = 0, hmask = 0 -> (0 - 4) = -4.
    //    Every element MUST equal 1.0 * (-32) * (-4) = +128.0!
    {
        let fmt = OperandFormat::from_encoding(Encoding::Q3K).expect("Q3K");
        let mut blk = [0u8; 110];
        blk[108..110].copy_from_slice(&0x3C00u16.to_le_bytes());
        let mut out_planes = [0.0f32; 256];
        let mut out_ref = [0.0f32; 256];
        fmt.decode_block_from_planes(&blk, &mut out_planes).unwrap();
        fmt.decode_block_reference(&blk, &mut out_ref).unwrap();
        for (i, &v) in out_planes.iter().enumerate() {
            assert_eq!(v, 128.0, "Q3_K zero-except-d=1 elem[{i}] must be 128.0");
        }
        assert_f32_slice_bit_exact(&out_planes, &out_ref, "Q3_K fixture");
    }

    // 2. Q5_K: nonzero d=2.0 (0x4000), dmin=0.5 (0x3800), sc[0]=3, mn[0]=5,
    //    qh[0] bit 0 = 1 (adds 16), qs[0] low nibble = 7 -> q = 7 + 16 = 23.
    //    Hand-computed elem[0] = (2.0 * 3) * 23 - (0.5 * 5) = 138.0 - 2.5 = 135.5!
    //    Also elem[32]: sc[1]=2, mn[1]=4, qh[0] bit 1 = 1, qs[0] high nibble = 1 -> q = 17.
    //    Hand-computed elem[32] = (2.0 * 2) * 17 - (0.5 * 4) = 68.0 - 2.0 = 66.0!
    {
        let fmt = OperandFormat::from_registry_name("gguf_q5_k").expect("gguf_q5_k");
        let mut blk = [0u8; 176];
        blk[0..2].copy_from_slice(&0x4000u16.to_le_bytes()); // d = 2.0
        blk[2..4].copy_from_slice(&0x3800u16.to_le_bytes()); // dmin = 0.5
        blk[4] = 3; // sc[0] = 3
        blk[5] = 2; // sc[1] = 2
        blk[8] = 5; // mn[0] = 5
        blk[9] = 4; // mn[1] = 4
        blk[16] = 0b0000_0011; // qh[0]: bit 0 (elem 0) and bit 1 (elem 32) set
        blk[48] = 0x17; // qs[0]: low nibble 7 (elem 0), high nibble 1 (elem 32)
        let mut out_planes = [0.0f32; 256];
        let mut out_ref = [0.0f32; 256];
        fmt.decode_block_from_planes(&blk, &mut out_planes).unwrap();
        fmt.decode_block_reference(&blk, &mut out_ref).unwrap();
        assert_eq!(out_planes[0], 135.5);
        assert_eq!(out_planes[32], 66.0);
        assert_eq!(out_planes[1], -2.5); // q=0 -> 0 - 0.5*5 = -2.5
        assert_f32_slice_bit_exact(&out_planes, &out_ref, "Q5_K fixture");
    }

    // 3. Q4_K: d=1.0 (0x3C00), dmin=0.25 (0x3400), sc[0]=4, mn[0]=6, qs[0]=0xA3 (lo=3, hi=10),
    //    sc[1]=2, mn[1]=3.
    //    elem[0]  = (1.0 * 4) * 3  - (0.25 * 6) = 12.0 - 1.5  = 10.5.
    //    elem[32] = (1.0 * 2) * 10 - (0.25 * 3) = 20.0 - 0.75 = 19.25.
    {
        let fmt = OperandFormat::from_registry_name("gguf_q4_k").expect("gguf_q4_k");
        let mut blk = [0u8; 144];
        blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        blk[2..4].copy_from_slice(&0x3400u16.to_le_bytes()); // dmin = 0.25
        blk[4] = 4; // sc[0] = 4
        blk[5] = 2; // sc[1] = 2
        blk[8] = 6; // mn[0] = 6
        blk[9] = 3; // mn[1] = 3
        blk[16] = 0xA3;
        let mut out_planes = [0.0f32; 256];
        let mut out_ref = [0.0f32; 256];
        fmt.decode_block_from_planes(&blk, &mut out_planes).unwrap();
        fmt.decode_block_reference(&blk, &mut out_ref).unwrap();
        assert_eq!(out_planes[0], 10.5);
        assert_eq!(out_planes[32], 19.25);
        assert_f32_slice_bit_exact(&out_planes, &out_ref, "Q4_K fixture");
    }

    // 4. NVFP4: d[0] = 0x38 (UE4M3 = 1.0: exp=7, man=0), qs[0] = 0x29
    //    (low nibble 0x9 -> -0.5, high nibble 0x2 -> +1.0), SplitHalves(8):
    //    elem[0] = -0.5, elem[1] = 0.0, elem[8] = +1.0!
    {
        let fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("gguf_nvfp4");
        let mut blk = [0u8; 36];
        blk[0] = 0x38; // UE4M3 = 1.0
        blk[4] = 0x29; // low=0x9 (-0.5), high=0x2 (+1.0)
        let mut out_planes = [0.0f32; 64];
        let mut out_ref = [0.0f32; 64];
        fmt.decode_block_from_planes(&blk, &mut out_planes).unwrap();
        fmt.decode_block_reference(&blk, &mut out_ref).unwrap();
        assert_eq!(out_planes[0], -0.5);
        assert_eq!(out_planes[1], 0.0);
        assert_eq!(out_planes[8], 1.0);
        assert_f32_slice_bit_exact(&out_planes, &out_ref, "NVFP4 fixture");
    }

    // 5. MXFP8 (`mxfp8g32a8`, 33B resident packet: words[0..32] E4M3, block_scale[32] E8M0):
    //    UE8M0 0x00 = 2^-127, 0xFF = NaN, 0x7F = 1.0.
    //    E4M3 0x38 = +1.0 (exp=7, man=0), 0xB8 = -1.0.
    {
        let fmt = OperandFormat::from_registry_name("mxfp8g32a8").expect("mxfp8g32a8");
        let mut blk = [0u8; 33];
        // Case A: scale = 0x00 -> 2^-127
        blk[0] = 0x38; // E4M3 = +1.0
        blk[1] = 0xB8; // E4M3 = -1.0
        blk[32] = 0x00;
        let mut out_planes = [0.0f32; 32];
        let mut out_ref = [0.0f32; 32];
        fmt.decode_block_from_planes(&blk, &mut out_planes).unwrap();
        fmt.decode_block_reference(&blk, &mut out_ref).unwrap();
        let two_neg_127 = f32::from_bits(0x0040_0000); // 2^-127 exact subnormal
        assert_eq!(out_planes[0].to_bits(), two_neg_127.to_bits());
        assert_eq!(out_planes[1].to_bits(), (-two_neg_127).to_bits());
        assert_f32_slice_bit_exact(&out_planes, &out_ref, "MXFP8 0x00 fixture");

        // Case B: scale = 0xFF -> NaN
        blk[32] = 0xFF;
        fmt.decode_block_from_planes(&blk, &mut out_planes).unwrap();
        fmt.decode_block_reference(&blk, &mut out_ref).unwrap();
        assert!(out_planes[0].is_nan(), "MXFP8 scale 0xFF must produce NaN");
        assert_f32_slice_bit_exact(&out_planes, &out_ref, "MXFP8 0xFF fixture");
    }

    // 6. MXFP4 (`gguf_mxfp4` wire + `mxfp4g32` resident packed): orthogonal 1x E2M1 + 1x E8M0!
    //    E8M0 0x7F = 1.0, nib 0x9 = -0.5, nib 0x2 = +1.0, nib 0x7 = +6.0.
    {
        let gguf = OperandFormat::from_registry_name("gguf_mxfp4").expect("gguf_mxfp4");
        let mut blk = [0u8; 17];
        blk[0] = 0x7F; // E8M0 = 1.0
        blk[1] = 0x29; // SplitHalves(16): elem[0] = 0x9 (-0.5), elem[16] = 0x2 (+1.0)
        blk[2] = 0x70; // elem[1] = 0x0 (0.0), elem[17] = 0x7 (+6.0)
        let mut out_planes = [0.0f32; 32];
        let mut out_ref = [0.0f32; 32];
        gguf.decode_block_from_planes(&blk, &mut out_planes).unwrap();
        gguf.decode_block_reference(&blk, &mut out_ref).unwrap();
        assert_eq!(out_planes[0], -0.5);
        assert_eq!(out_planes[1], 0.0);
        assert_eq!(out_planes[16], 1.0);
        assert_eq!(out_planes[17], 6.0);
        assert_f32_slice_bit_exact(&out_planes, &out_ref, "gguf_mxfp4 fixture");

        let packed = OperandFormat::from_registry_name("mxfp4g32").expect("mxfp4g32");
        let mut pkt = [0u8; 17];
        pkt[0] = 0x29; // Sequential: elem[0] = 0x9 (-0.5), elem[1] = 0x2 (+1.0)
        pkt[1] = 0x70; // elem[2] = 0x0 (0.0), elem[3] = 0x7 (+6.0)
        pkt[16] = 0x7F; // E8M0 = 1.0
        let mut pkt_out = [0.0f32; 32];
        packed.decode_block_from_planes(&pkt, &mut pkt_out).unwrap();
        assert_eq!(pkt_out[0], -0.5);
        assert_eq!(pkt_out[1], 1.0);
        assert_eq!(pkt_out[2], 0.0);
        assert_eq!(pkt_out[3], 6.0);
    }

    // 7. GGUF Q5_0 & Q5_1: SplitHalves(16) low 4-bit + Sequential 1-bit qh.
    {
        let q5_0 = OperandFormat::from_registry_name("gguf_q5_0").expect("gguf_q5_0");
        let mut blk = [0u8; 22];
        blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        // qh bit 0 = 1 (elem 0 high bit), bit 16 = 1 (elem 16 high bit)
        blk[2..6].copy_from_slice(&((1u32 << 0) | (1u32 << 16)).to_le_bytes());
        blk[6] = 0x35; // elem 0 low=5 -> (5|16)-16 = +5; elem 16 low=3 -> (3|16)-16 = +3
        blk[7] = 0x21; // elem 1 low=1 -> 1-16 = -15; elem 17 low=2 -> 2-16 = -14
        let mut out_planes = [0.0f32; 32];
        let mut out_ref = [0.0f32; 32];
        q5_0.decode_block_from_planes(&blk, &mut out_planes).unwrap();
        q5_0.decode_block_reference(&blk, &mut out_ref).unwrap();
        assert_eq!(out_planes[0], 5.0);
        assert_eq!(out_planes[1], -15.0);
        assert_eq!(out_planes[16], 3.0);
        assert_eq!(out_planes[17], -14.0);
        assert_f32_slice_bit_exact(&out_planes, &out_ref, "gguf_q5_0 fixture");

        let q5_1 = OperandFormat::from_registry_name("gguf_q5_1").expect("gguf_q5_1");
        let mut blk = [0u8; 24];
        blk[0..2].copy_from_slice(&0x4000u16.to_le_bytes()); // d = 2.0
        blk[2..4].copy_from_slice(&0x3800u16.to_le_bytes()); // m = 0.5
        blk[4..8].copy_from_slice(&((1u32 << 0) | (1u32 << 16)).to_le_bytes());
        blk[8] = 0x35; // elem 0 = 2*(5+16)+0.5 = 42.5; elem 16 = 2*(3+16)+0.5 = 38.5
        let mut out_planes = [0.0f32; 32];
        let mut out_ref = [0.0f32; 32];
        q5_1.decode_block_from_planes(&blk, &mut out_planes).unwrap();
        q5_1.decode_block_reference(&blk, &mut out_ref).unwrap();
        assert_eq!(out_planes[0], 42.5);
        assert_eq!(out_planes[16], 38.5);
        assert_f32_slice_bit_exact(&out_planes, &out_ref, "gguf_q5_1 fixture");
    }
}

#[test]
fn generic_plane_decoder_matches_ggml_reference_bit_for_bit_on_random_blocks() {
    let formats = [
        ("gguf_nvfp4", 0x1111_u64),
        ("nvfp4g16a4", 0x1112_u64),
        ("gguf_mxfp4", 0x1113_u64),
        ("mxfp8g32a8", 0x2222_u64),
        ("gguf_q8_0", 0x3333_u64),
        ("gguf_q4_0", 0x3335_u64),
        ("gguf_q4_1", 0x3336_u64),
        ("gguf_q5_0", 0x3337_u64),
        ("gguf_q5_1", 0x3338_u64),
        ("gguf_q4_k", 0x4444_u64),
        ("gguf_q3_k", 0x5555_u64),
        ("gguf_q5_k", 0x6666_u64),
        ("gguf_q6_k", 0x7777_u64),
        ("gguf_q2_k", 0x8888_u64),
        ("bf16", 0xAAAA_u64),
        ("f16", 0xBBBB_u64),
        ("f32", 0xCCCC_u64),
    ];

    for (name, seed) in formats {
        let fmt = OperandFormat::from_registry_name(name).expect(name);
        let mut blk = pseudo_random_bytes(seed, fmt.bytes_per_block() as usize);
        // Avoid f16 NaN payload bit differences in super-scales by clearing top exponent bit on f16 headers.
        if matches!(
            name,
            "f16"
                | "gguf_q8_0"
                | "gguf_q4_0"
                | "gguf_q4_1"
                | "gguf_q5_0"
                | "gguf_q5_1"
                | "gguf_q4_k"
                | "gguf_q5_k"
        ) {
            blk[1] &= 0x7B;
            if blk.len() >= 4
                && matches!(
                    name,
                    "gguf_q4_1" | "gguf_q5_1" | "gguf_q4_k" | "gguf_q5_k"
                )
            {
                blk[3] &= 0x7B;
            }
        }
        if name == "gguf_q3_k" {
            blk[109] &= 0x7B;
        }
        if name == "gguf_q6_k" {
            blk[209] &= 0x7B;
        }
        if name == "gguf_q2_k" {
            blk[81] &= 0x7B;
            blk[83] &= 0x7B;
        }
        if name == "gguf_mxfp4" {
            // Keep E8M0 scale finite (0xFF is OCP NaN; ggml's e8m0_to_f32_half maps 0xFF -> 2^127).
            blk[0] &= 0x7F;
        }
        let mut out_planes = vec![0.0f32; fmt.elems_per_block() as usize];
        let mut out_ref = vec![0.0f32; fmt.elems_per_block() as usize];
        fmt.decode_block_from_planes(&blk, &mut out_planes)
            .unwrap_or_else(|e| panic!("decode_block_from_planes({name}): {e}"));
        fmt.decode_block_reference(&blk, &mut out_ref)
            .unwrap_or_else(|e| panic!("decode_block_reference({name}): {e}"));
        assert_f32_slice_bit_exact(&out_planes, &out_ref, name);
    }
}

#[cfg(unix)]
#[test]
fn prot_none_guard_page_prevents_mxfp8_33b_and_unaligned_16b_overread() {
    use core::ffi::c_void;

    const PROT_NONE: i32 = 0x0;
    const PROT_READ: i32 = 0x1;
    const PROT_WRITE: i32 = 0x2;
    const MAP_PRIVATE: i32 = 0x02;
    #[cfg(target_os = "macos")]
    const MAP_ANON: i32 = 0x1000;
    #[cfg(not(target_os = "macos"))]
    const MAP_ANON: i32 = 0x20;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: isize,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn sysconf(name: i32) -> isize;
    }

    #[cfg(target_os = "macos")]
    const _SC_PAGESIZE: i32 = 29;
    #[cfg(not(target_os = "macos"))]
    const _SC_PAGESIZE: i32 = 30;

    let page_size = unsafe { sysconf(_SC_PAGESIZE) } as usize;
    assert!(page_size >= 4096);

    // Map 2 consecutive pages: page 0 = RW, page 1 = PROT_NONE guard page.
    let total_len = page_size * 2;
    let base = unsafe {
        mmap(
            core::ptr::null_mut(),
            total_len,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANON,
            -1,
            0,
        )
    };
    assert_ne!(base, MAP_FAILED, "mmap failed");
    let guard_ptr = unsafe { (base as *mut u8).add(page_size) };
    let rc = unsafe { mprotect(guard_ptr as *mut c_void, page_size, PROT_NONE) };
    assert_eq!(rc, 0, "mprotect PROT_NONE failed");

    // 1. Place 33B MXFP8 resident packet (`mxfp8g32a8`: words[0..32] E4M3, block_scale[32] E8M0)
    //    flush against the PROT_NONE guard page (bytes [page_size-33 .. page_size]).
    //    Any read of byte 33 triggers SIGSEGV!
    let mxfp8_ptr = unsafe { guard_ptr.sub(33) };
    let mxfp8_slice = unsafe { core::slice::from_raw_parts_mut(mxfp8_ptr, 33) };
    for b in &mut mxfp8_slice[0..32] {
        *b = 0x38; // E4M3 = +1.0
    }
    mxfp8_slice[32] = 0x7F; // UE8M0 = 1.0
    let mxfp8_iv = AlignmentInterval {
        base_align: 16,
        stride_gcd: 33,
        min_byte: 0,
        max_byte_exclusive: Some(33),
        alloc_bytes: Some(33),
    };
    assert_eq!(mxfp8_iv.max_safe_load_bytes(), Some(1));

    let fmt = OperandFormat::from_registry_name("mxfp8g32a8").unwrap();
    let mut out = [0.0f32; 32];
    fmt.decode_block_from_planes(mxfp8_slice, &mut out).unwrap();
    assert!(out.iter().all(|&v| v == 1.0));

    // 2. Place a 16B allocation flush against the PROT_NONE guard page and test unaligned [1, 2).
    let buf16_ptr = unsafe { guard_ptr.sub(16) };
    let buf16 = unsafe { core::slice::from_raw_parts_mut(buf16_ptr, 16) };
    buf16[1] = 0xAB;
    let unaligned_iv = AlignmentInterval {
        base_align: 16,
        stride_gcd: 16,
        min_byte: 1,
        max_byte_exclusive: Some(2),
        alloc_bytes: Some(16),
    };
    let safe_w = unaligned_iv.max_safe_load_bytes().expect("safe width");
    assert_eq!(safe_w, 1);
    // Perform an actual load of width `safe_w` at offset `min_byte = 1`: must stay inside buf16!
    let loaded = buf16[1..1 + safe_w as usize][0];
    assert_eq!(loaded, 0xAB);

    let unmap_rc = unsafe { munmap(base, total_len) };
    assert_eq!(unmap_rc, 0, "munmap failed");
}

#[test]
fn linear_layout_f2_hardware_library_bijectivity_and_bank_conflicts() {
    // 1. 32 banks x 4B SMEM XOR swizzle: bijective & conflict-free on both rows and columns!
    let swizzle32 = LinearLayoutF2::smem_xor_swizzle_32x4b();
    assert_eq!(
        swizzle32.invert_and_compose(&swizzle32),
        Some(LinearLayoutF2::identity(10))
    );
    // Row access (col varies 0..32, row fixed = 0):
    assert_eq!(swizzle32.bank_conflict_ways(5, 0, 32), 1);
    // Column access (row varies 0..32, col fixed = 0 via transpose):
    let transpose = LinearLayoutF2::transpose_2d(5, 5).unwrap();
    let col_swizzled = swizzle32.compose(&transpose);
    assert_eq!(col_swizzled.bank_conflict_ways(5, 0, 32), 1);

    // 2. All hardware MMA / matrix tile maps must be strictly bijective!
    let hw_layouts: &[(&str, LinearLayoutF2)] = &[
        ("cuda_m16n8k16_a", LinearLayoutF2::cuda_mma_m16n8k16_a()),
        ("cuda_m16n8k16_b", LinearLayoutF2::cuda_mma_m16n8k16_b()),
        ("cuda_m16n8k16_c", LinearLayoutF2::cuda_mma_m16n8k16_c()),
        ("cuda_m16n8k64_a", LinearLayoutF2::cuda_mma_m16n8k64_a()),
        ("cuda_m16n8k64_b", LinearLayoutF2::cuda_mma_m16n8k64_b()),
        ("cuda_m16n8k64_c", LinearLayoutF2::cuda_mma_m16n8k64_c()),
        ("metal_simdgroup_8x8", LinearLayoutF2::metal_simdgroup_8x8()),
        ("vulkan_coopmat_16x16", LinearLayoutF2::vulkan_coopmat_16x16()),
        (
            "vulkan_coopmat_16x16_wave64",
            LinearLayoutF2::vulkan_coopmat_16x16_wave64(),
        ),
    ];
    for (name, layout) in hw_layouts {
        let n = layout.in_bits();
        assert_eq!(layout.out_bits(), n, "{name} must be square");
        let id = layout
            .invert_and_compose(layout)
            .unwrap_or_else(|| panic!("{name} must be invertible"));
        assert_eq!(id, LinearLayoutF2::identity(n), "{name} inv(L) o L != id");
    }

    // 3. Cross-layout transfer via invert_and_compose: SMEM swizzle -> SM120 m16n8k64 A fragment!
    let transfer = swizzle32
        .invert_and_compose(&LinearLayoutF2::cuda_mma_m16n8k64_a())
        .expect("10-bit swizzle -> 10-bit m16n8k64_a transfer");
    assert_eq!(
        swizzle32.compose(&transfer),
        LinearLayoutF2::cuda_mma_m16n8k64_a()
    );

    // 4. Out-of-range basis rejection by construction.
    assert!(LinearLayoutF2::from_bases(1, vec![3]).is_err());
    assert!(LinearLayoutF2::from_bases(33, vec![0]).is_err());
}

#[test]
fn derive_recipes_covers_all_targets_and_bind_requirements() {
    let nvfp4 = OperandFormat::from_registry_name("gguf_nvfp4").unwrap();
    let q4k = OperandFormat::from_registry_name("q4k").unwrap();
    let q2k = OperandFormat::from_registry_name("q2k").unwrap();
    let q6k = OperandFormat::from_registry_name("q6k").unwrap();
    let k8v4 = OperandFormat::from_registry_name("k8v4").unwrap();
    let q8_0 = OperandFormat::from_registry_name("q8_0").unwrap();

    // 1. SM120 NVFP4 M <= 8: NativeUnpack(E2M1 -> F16x2) + GroupFold(16, external=true), InRegister, no MMA.
    let sm120_decode = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma: true,
            has_dp4a: true,
            has_bf16: true,
        },
        1,
    );
    let dec_recipes = derive_recipes(&nvfp4, sm120_decode.clone());
    assert_eq!(dec_recipes.len(), 6);
    assert_eq!(
        dec_recipes[0].view(),
        OperandView::NativeUnpack {
            from: NarrowCode::E2M1,
            to: PackedFloat::F16x2,
        }
    );
    assert_eq!(
        dec_recipes[0].fold(),
        Some(GroupFold {
            group_elems: 16,
            has_min_bias: false,
            has_external_tensor_scale: true,
        })
    );
    assert_eq!(dec_recipes[0].placement(), DecodePlacement::InRegister);
    assert_eq!(dec_recipes[0].mma(), None);
    assert_eq!(
        dec_recipes[1].view(),
        OperandView::DirectNative(MatrixElem::NvFp4)
    );

    // 2. SM120 NVFP4 large M: emits the exact same hardware-legal recipe set
    //    (including DirectNative(NvFp4), ExactSignedI8, and InRegister NativeUnpack)
    //    without a `batch_m` heuristic sort in `seismic-operand`.
    let sm120_prefill = TargetCapabilities {
        batch_m: 64,
        ..sm120_decode.clone()
    };
    let pre_recipes = derive_recipes(&nvfp4, sm120_prefill);
    assert_eq!(pre_recipes, dec_recipes);
    assert_eq!(pre_recipes.len(), 6);
    assert!(
        pre_recipes.iter().any(|r| {
            r.placement() == DecodePlacement::SharedTile
                && r.mma().is_some_and(|m| m.m == 16 && m.n == 8 && m.k == 16 && m.b == MatrixElem::BF16)
        }),
        "SM120 NVFP4 must also emit W4A16 BF16 m16n8k16 MMA recipe for dense BF16 activations"
    );
    let mma_rec = pre_recipes
        .iter()
        .find(|r| r.view() == OperandView::DirectNative(MatrixElem::NvFp4))
        .expect("DirectNative(NvFp4) MMA recipe");
    let nvfp4_expected = MatrixAtomSpec {
        m: 16,
        n: 8,
        k: 64,
        a: MatrixElem::NvFp4,
        b: MatrixElem::NvFp4,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::BlockScaled {
            group_elems: 16,
            scale_vec_factor: 4,
            scale_format: MatrixScaleFormat::Ue4m3,
        },
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };
    assert_eq!(mma_rec.mma(), Some(&nvfp4_expected));
    assert!(mma_rec
        .bind_requirements()
        .contains(&BindRequirement::NvFp4ScaleBit7Clear));
    assert!(pre_recipes
        .iter()
        .any(|r| r.view() == OperandView::ExactSignedI8 { code_multiplier: 2 }));
    assert!(pre_recipes
        .iter()
        .any(|r| r.placement() == DecodePlacement::InRegister));

    // 3. CUDA K-quants & K8V4: SwarPacked (F16x2 0x64006400 / 0x54005400 + BF16x2 0x43004300 needs_prmt=true).
    for (fmt, expected_f16_magic) in [
        (&q4k, 0x6400_6400u32),
        (&k8v4, 0x6400_6400u32),
        (&q2k, 0x5400_5400u32),
        (&q6k, 0x5400_5400u32),
    ] {
        let recs = derive_recipes(fmt, sm120_decode.clone());
        assert!(
            recs.iter().any(|r| matches!(
                r.view(),
                OperandView::SwarPacked {
                    magic_bias,
                    target: PackedFloat::F16x2,
                    needs_prmt: false,
                    ..
                } if magic_bias == expected_f16_magic
            )),
            "expected F16x2 SWAR {expected_f16_magic:#x} for {}",
            fmt.name()
        );
        assert!(
            recs.iter().any(|r| matches!(
                r.view(),
                OperandView::SwarPacked {
                    magic_bias: 0x4300_4300,
                    target: PackedFloat::BF16x2,
                    needs_prmt: true,
                    ..
                }
            )),
            "expected BF16x2 SWAR 0x43004300 + needs_prmt for {}",
            fmt.name()
        );
    }

    // 4. Apple M1-M4 float-only prefill: PackedLanes { lanes: 2, carrier: F32 } (G2) + G2CertifiedPartnerBounds.
    let m4_prefill = TargetCapabilities::from_backend(
        BackendTarget::Metal {
            gpu_family: 10,
            has_simdgroup_matrix: true,
            has_nax_int8: false,
            has_bf16: true,
        },
        64,
    );
    let m4_recs = derive_recipes(&q4k, m4_prefill);
    let g2 = m4_recs
        .iter()
        .find(|r| {
            r.view()
                == OperandView::PackedLanes {
                    lanes: 2,
                    carrier: DType::F32,
                }
        })
        .expect("M1-M4 prefill must emit G2 PackedLanes recipe");
    assert!(g2
        .bind_requirements()
        .contains(&BindRequirement::G2CertifiedPartnerBounds));
    assert!(
        !g2.bind_requirements()
            .iter()
            .any(|r| matches!(r, BindRequirement::AlignedPageBytes(_))),
        "Metal per-operand view recipes must not emit backing-slab AlignedPageBytes"
    );

    // 5. Vulkan CoopMat: mandatory BindRequirement::VulkanCoopMatScope { subgroup_size }.
    let vk_prefill = TargetCapabilities::from_backend(
        BackendTarget::Vulkan {
            subgroup_size: 32,
            has_coop_mat: true,
            has_int8_coop_mat: true,
            has_int_dot: true,
            has_bf16: true,
        },
        64,
    );
    let vk_recs = derive_recipes(&q4k, vk_prefill);
    assert!(vk_recs.iter().any(|r| r
        .bind_requirements()
        .contains(&BindRequirement::VulkanCoopMatScope { subgroup_size: 32 })));

    // 6. CPU SME2: mandatory BindRequirement::CpuSme2StreamingActive.
    let cpu_sme2 = TargetCapabilities::from_backend(
        BackendTarget::Cpu {
            has_sme2: true,
            has_neon_sdot: true,
            has_avx512_vnni: false,
        },
        32,
    );
    let cpu_recs = derive_recipes(&q8_0, cpu_sme2);
    assert!(!cpu_recs.is_empty());
    assert!(cpu_recs[0]
        .bind_requirements()
        .contains(&BindRequirement::CpuSme2StreamingActive));
}

#[test]
fn alignment_interval_and_affine_addr_checked_bounds() {
    let iv = AlignmentInterval {
        base_align: 16,
        stride_gcd: 33,
        min_byte: 0,
        max_byte_exclusive: Some(33),
        alloc_bytes: Some(33),
    };
    assert_eq!(iv.max_safe_load_bytes(), Some(1));

    let unaligned = AlignmentInterval {
        base_align: 16,
        stride_gcd: 16,
        min_byte: 1,
        max_byte_exclusive: Some(2),
        alloc_bytes: Some(16),
    };
    assert_eq!(unaligned.max_safe_load_bytes(), Some(1));

    let unknown = AlignmentInterval {
        base_align: 16,
        stride_gcd: 16,
        min_byte: 0,
        max_byte_exclusive: Some(16),
        alloc_bytes: None,
    };
    assert_eq!(unknown.max_safe_load_bytes(), None);

    let empty = AlignmentInterval {
        base_align: 16,
        stride_gcd: 16,
        min_byte: 0,
        max_byte_exclusive: Some(0),
        alloc_bytes: Some(0),
    };
    assert_eq!(empty.max_safe_load_bytes(), None);

    let max_u64 = AlignmentInterval {
        base_align: 16,
        stride_gcd: 16,
        min_byte: u64::MAX - 15,
        max_byte_exclusive: Some(u64::MAX),
        alloc_bytes: Some(u64::MAX),
    };
    assert_eq!(max_u64.max_safe_load_bytes(), Some(1));

    // AffineAddr checked overflow and interval derivation.
    let affine = AffineAddr {
        base_offset: 0,
        stride: 36,
    };
    assert_eq!(affine.checked_byte_offset(4), Some(144));
    assert_eq!(affine.checked_byte_offset(u64::MAX), None);
    let affine_iv = affine.to_interval(16, 4, 36, Some(144)).unwrap();
    assert_eq!(affine_iv.max_safe_load_bytes(), Some(4));
}

#[test]
fn resident_multi_row_nvfp4_decode_matches_reference_and_derives_sm120_recipes() {
    let sm120_decode = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma: true,
            has_dp4a: true,
            has_bf16: true,
        },
        1,
    );
    let sm120_prefill = TargetCapabilities {
        batch_m: 64,
        ..sm120_decode.clone()
    };

    // Multi-row, multi-block matrix (20 rows spanning 2 MMA16 tiles incl. partial tail tile,
    // 128 cols = 2 NVFP4 blocks per row = 40 distinct blocks total).
    let rows = 20u64;
    let cols = 128u64;
    let extents = [rows, cols];
    let blocks_per_row = (cols / 64) as usize;
    let total_blocks = (rows as usize) * blocks_per_row;

    // Generate deterministic non-identical GGUF NVFP4 blocks and compute reference f32 matrix.
    let gguf_bytes = pseudo_random_bytes(0x5EED_F004, total_blocks * 36);
    let mut ref_out = vec![0.0f32; (rows * cols) as usize];
    let mut resident_packets = vec![0u8; total_blocks * 36];
    for blk_idx in 0..total_blocks {
        let gblk = &gguf_bytes[blk_idx * 36..(blk_idx + 1) * 36];
        magnitude_ggml::reference::dequantize_block(
            Encoding::Nvfp4,
            gblk,
            &mut ref_out[blk_idx * 64..(blk_idx + 1) * 64],
        )
        .expect("ggml nvfp4 reference decode");

        // Repack GGUF block_nvfp4 ([d:4][qs:32 SplitHalves(8)]) into resident nvfp4g16 packet
        // ([words:32 Sequential][scales:4]) via single-owner repacker.
        let gblk_arr: &[u8; 36] = gblk.try_into().unwrap();
        let pblk_arr: &mut [u8; 36] = (&mut resident_packets[blk_idx * 36..(blk_idx + 1) * 36])
            .try_into()
            .unwrap();
        repack_gguf_nvfp4_block_to_packet(gblk_arr, pblk_arr);
    }

    for &(name, expect_fp4_mma) in &[
        ("nvfp4g16a4@mma16", true),
        ("nvfp4g16a4f@mma16", true),
        ("nvfp4g16@mma16", false),
        ("nvfp4g16a4@rows16", false),
        ("nvfp4g16@rows16", false),
    ] {
        let fmt = OperandFormat::from_registry_name(name)
            .unwrap_or_else(|e| panic!("failed to resolve '{name}': {e}"));
        assert_eq!(fmt.elems_per_block(), 64, "{name}");
        assert_eq!(fmt.bytes_per_block(), 36, "{name}");

        let planes = fmt
            .planes()
            .unwrap_or_else(|| panic!("'{name}' must have registry-derived BlockPlaneLayout"));
        assert_eq!(planes.low_bits_offset, 0, "{name}");
        assert_eq!(planes.low_bits_width, 4, "{name}");
        assert_eq!(planes.scale_offset, Some(32), "{name}");
        assert_eq!(planes.nibble_order, NibbleOrder::Sequential, "{name}");
        assert_eq!(planes.group_elems, 16, "{name}");
        assert_eq!(planes.code_semantics, CodeSemantics::FloatE2M1, "{name}");
        assert_eq!(
            planes.scale_layout,
            ScaleLayout::DirectUe4m3 { offset: 32 },
            "{name}"
        );

        // Place resident packets into canonical stored multi-row bytes and decode via planes!
        let seismic_lang::registry::RepresentationKind::PackedRows(row_layout) = fmt.kind() else {
            panic!("'{name}' must be PackedRows");
        };
        let stored_bytes = row_layout.place(&extents, &resident_packets);
        let mut actual_out = vec![0.0f32; (rows * cols) as usize];
        fmt.decode_stored_from_planes(&extents, &stored_bytes, &mut actual_out)
            .unwrap_or_else(|e| panic!("decode_stored_from_planes({name}): {e}"));
        assert_f32_slice_bit_exact(&actual_out, &ref_out, name);

        // Verify SM120 recipe derivation emits all hardware-legal recipes with deterministic ordering.
        let dec = derive_recipes(&fmt, sm120_decode.clone());
        assert!(dec.len() >= 5, "{name} SM120 decode recipes: got {}", dec.len());
        assert_eq!(
            dec[0].view(),
            OperandView::NativeUnpack {
                from: NarrowCode::E2M1,
                to: PackedFloat::F16x2,
            }
        );

        let pre = derive_recipes(&fmt, sm120_prefill.clone());
        assert_eq!(pre, dec, "{name} SM120 prefill vs decode recipes");
        assert!(
            pre.iter().any(|r| {
                r.placement() == DecodePlacement::SharedTile
                    && r.mma().is_some_and(|m| m.m == 16 && m.n == 8 && m.k == 16 && m.b == MatrixElem::BF16)
            }),
            "{name} SM120 must emit W4A16 BF16 m16n8k16 MMA recipe"
        );
        if expect_fp4_mma {
            let mma_rec = pre
                .iter()
                .find(|r| r.view() == OperandView::DirectNative(MatrixElem::NvFp4))
                .expect("DirectNative(NvFp4) MMA recipe");
            let nvfp4_expected = MatrixAtomSpec {
                m: 16,
                n: 8,
                k: 64,
                a: MatrixElem::NvFp4,
                b: MatrixElem::NvFp4,
                acc: MatrixElem::F32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::BlockScaled {
                    group_elems: 16,
                    scale_vec_factor: 4,
                    scale_format: MatrixScaleFormat::Ue4m3,
                },
                layout: MatrixLayoutTransparency::ExplicitLaneMap,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            };
            assert_eq!(mma_rec.mma(), Some(&nvfp4_expected));
            assert!(mma_rec
                .bind_requirements()
                .contains(&BindRequirement::NvFp4ScaleBit7Clear));
        } else {
            let i8_rec = pre
                .iter()
                .find(|r| r.view() == OperandView::ExactSignedI8 { code_multiplier: 2 })
                .expect("ExactSignedI8 MMA recipe");
            let s8_expected = MatrixAtomSpec::new_dense(
                16,
                8,
                32,
                MatrixElem::S8,
                MatrixElem::S8,
                MatrixElem::S32,
                MatrixAtomScope::Subgroup,
                Some(32),
                MatrixLayoutTransparency::ExplicitLaneMap,
            );
            assert_eq!(i8_rec.mma(), Some(&s8_expected));
        }
    }
}

#[test]
fn repack_gguf_nvfp4_matches_packed_row_layout_place_and_gguf_decode_across_asymmetric_shapes() {
    let gguf_fmt = OperandFormat::from_registry_name("gguf_nvfp4").unwrap();
    let pkt_fmt = OperandFormat::from_registry_name("nvfp4g16a4").unwrap();
    assert!(!gguf_fmt.supports_16b_code_loads());
    assert!(!pkt_fmt.supports_16b_code_loads());

    // 1. Block <-> packet canonicalized round-trip (`-0.0` nibble `0x8` -> `+0.0` nibble `0x0`).
    let raw_blk_vec = pseudo_random_bytes(0xB10C_4444, 36);
    let mut raw_blk: [u8; 36] = raw_blk_vec.try_into().unwrap();
    raw_blk[4] = 0x82; // Ensure `-0.0` (0x8) is explicitly tested in high nibble!
    raw_blk[5] = 0x98; // Ensure `-0.0` (0x8) is explicitly tested in low nibble!
    let mut pkt_blk = [0u8; 36];
    let mut roundtrip_blk = [0u8; 36];
    repack_gguf_nvfp4_block_to_packet(&raw_blk, &mut pkt_blk);
    // Resident packet must contain zero `-0.0` (`0x8`) nibbles.
    for &b in &pkt_blk[0..32] {
        assert_ne!(b & 0x0F, 0x08, "resident packet low nibble must canonicalize -0.0 -> +0.0");
        assert_ne!(b >> 4, 0x08, "resident packet high nibble must canonicalize -0.0 -> +0.0");
    }
    repack_packet_to_gguf_nvfp4_block(&pkt_blk, &mut roundtrip_blk);
    let mut expected_canonical = raw_blk;
    for b in &mut expected_canonical[4..36] {
        let lo = if (*b & 0x0F) == 0x08 { 0x00 } else { *b & 0x0F };
        let hi = if (*b >> 4) == 0x08 { 0x00 } else { *b >> 4 };
        *b = lo | (hi << 4);
    }
    assert_eq!(roundtrip_blk, expected_canonical);

    // 2. Byte-exact parity with `PackedRowLayout::place` across all 6 resident NVFP4 formats
    //    on an asymmetric odd-N partial-superblock shape `[17, 128]`.
    let extents_17x128 = [17u64, 128];
    let gguf_17x128 = pseudo_random_bytes(0x1712_8001, 17 * 2 * 36);
    let mut pkt_17x128 = vec![0u8; 17 * 2 * 36];
    for i in 0..(17 * 2) {
        let s: &[u8; 36] = gguf_17x128[i * 36..(i + 1) * 36].try_into().unwrap();
        let d: &mut [u8; 36] = (&mut pkt_17x128[i * 36..(i + 1) * 36]).try_into().unwrap();
        repack_gguf_nvfp4_block_to_packet(s, d);
    }
    let mut ref_17x128 = vec![0.0f32; 17 * 128];
    gguf_fmt
        .decode_stored_from_planes(&extents_17x128, &gguf_17x128, &mut ref_17x128)
        .unwrap();

    for name in [
        "nvfp4g16a4@mma16",
        "nvfp4g16a4f@mma16",
        "nvfp4g16@mma16",
        "nvfp4g16a4@rows16",
        "nvfp4g16a4f@rows16",
        "nvfp4g16@rows16",
    ] {
        let fmt = OperandFormat::from_registry_name(name).unwrap();
        assert!(
            fmt.supports_16b_code_loads(),
            "resident format '{name}' must prove 16-byte-aligned code loads"
        );
        assert_eq!(fmt.code_plane_bytes_per_block(), Some(32));

        let (repacked, layout) = repack_gguf_nvfp4(&fmt, &extents_17x128, &gguf_17x128)
            .unwrap_or_else(|e| panic!("repack_gguf_nvfp4({name}): {e}"));

        // Verify metadata & 16-byte AlignmentInterval proof on every tile.
        let desc = layout.row().code_plane_descriptor();
        assert_eq!(desc.low_bits_offset % 16, 0, "{name}");
        assert_eq!(layout.row().code_bytes_per_block % 16, 0, "{name}");
        assert!(layout.row().code_plane_is_16b_aligned(), "{name}");
        assert!(layout.supports_v4_u32_code_loads(), "{name}");
        for t in 0..layout.tile_count() {
            let iv = layout.code_plane_interval(t).expect("code_plane_interval");
            assert_eq!(iv.max_safe_load_bytes(), Some(16), "{name} tile {t}");
        }

        // Exact byte-for-byte identity against BOTH `PackedRowLayout::place` AND
        // `seismic_lang::interp::repack` (including E2M1 `-0.0` -> `+0.0` canonicalization)!
        let seismic_lang::registry::RepresentationKind::PackedRows(row_layout) = fmt.kind() else {
            panic!("'{name}' must be PackedRows");
        };
        let oracle_bytes = row_layout.place(&extents_17x128, &pkt_17x128);
        assert_eq!(
            repacked, oracle_bytes,
            "fast repacker byte output must match PackedRowLayout::place bit-for-bit for '{name}'"
        );
        let conv = seismic_lang::registry::representation_conversion(gguf_fmt.repr(), fmt.repr())
            .unwrap_or_else(|| panic!("conversion gguf_nvfp4 -> {name} must exist"));
        let interp_bytes = seismic_lang::interp::repack(conv.id, &[17, 128], &gguf_17x128)
            .expect("seismic_lang::interp::repack");
        assert_eq!(
            repacked, interp_bytes,
            "fast repacker byte output must match seismic_lang::interp::repack bit-for-bit for '{name}'"
        );

        // Bit-exact f32 decode parity against `gguf_nvfp4`.
        let mut decoded = vec![0.0f32; 17 * 128];
        fmt.decode_stored_from_planes(&extents_17x128, &repacked, &mut decoded)
            .unwrap();
        assert_f32_slice_bit_exact(&decoded, &ref_17x128, name);
    }

    // 3. Asymmetric shapes including odd N, K=128, K=2048, partial last block, batched [2, 17, 128].
    let mma16_fmt = OperandFormat::from_registry_name("nvfp4g16a4@mma16").unwrap();
    let rows16_fmt = OperandFormat::from_registry_name("nvfp4g16a4@rows16").unwrap();
    let shapes: &[&[u64]] = &[
        &[1, 64],
        &[3, 128],
        &[7, 192],
        &[15, 256],
        &[17, 96],
        &[17, 128],
        &[31, 320],
        &[33, 2048],
        &[2, 17, 128],
    ];
    for (idx, &extents) in shapes.iter().enumerate() {
        let (&cols, leading) = extents.split_last().unwrap();
        let rows: usize = leading.iter().map(|&d| d as usize).product();
        let cols_usize = cols as usize;
        let blocks_per_row = cols_usize.div_ceil(64);
        let gguf_bytes = pseudo_random_bytes(
            0xA5A5_0000 + idx as u64,
            rows * blocks_per_row * GGUF_NVFP4_BLOCK_BYTES,
        );

        let mut gguf_ref = vec![0.0f32; rows * cols_usize];
        gguf_fmt
            .decode_stored_from_planes(extents, &gguf_bytes, &mut gguf_ref)
            .unwrap();

        for (tag, fmt) in [("mma16", &mma16_fmt), ("rows16", &rows16_fmt)] {
            let (repacked, layout) = repack_gguf_nvfp4(fmt, extents, &gguf_bytes)
                .unwrap_or_else(|e| panic!("repack {tag} {extents:?}: {e}"));
            assert!(
                layout.supports_v4_u32_code_loads(),
                "{tag} {extents:?} must prove v4.u32 code loads"
            );
            let mut actual = vec![0.0f32; rows * cols_usize];
            decode_resident_nvfp4(&layout, &repacked, &mut actual).unwrap();
            assert_f32_slice_bit_exact(&actual, &gguf_ref, &format!("{tag} {extents:?}"));
        }
    }

    // 4. Zero-extent shapes succeed cleanly with 0 bytes.
    for empty_extents in [&[0u64, 128][..], &[16u64, 0][..]] {
        let (repacked, layout) = repack_gguf_nvfp4(&mma16_fmt, empty_extents, &[]).unwrap();
        assert_eq!(repacked.len(), 0);
        assert_eq!(layout.total_bytes(), 0);
        assert!(!layout.supports_v4_u32_code_loads());
    }
}

#[test]
fn exhaustive_all_256_ue4m3_scales_and_all_16_e2m1_nibbles_parity_and_bit7_check() {
    let gguf_fmt = OperandFormat::from_registry_name("gguf_nvfp4").unwrap();
    let mma16_fmt = OperandFormat::from_registry_name("nvfp4g16a4@mma16").unwrap();
    let rows16_fmt = OperandFormat::from_registry_name("nvfp4g16a4@rows16").unwrap();

    // 256 UE4M3 scale bytes = 64 GGUF NVFP4 blocks (4 scales per block).
    // Lay out as `[17, 256]` (17 rows x 4 blocks/row = 68 blocks), cycling all 256 scale
    // values (0x00..=0xFF, including 0x7f and 0xff) while placing ALL 16 E2M1 nibbles
    // (0x0..=0xF) in every 16-element group!
    let rows = 17usize;
    let cols = 256usize;
    let blocks_per_row = cols / 64;
    let total_blocks = rows * blocks_per_row;
    let mut gguf_bytes = vec![0u8; total_blocks * 36];

    for blk_idx in 0..total_blocks {
        let blk = &mut gguf_bytes[blk_idx * 36..(blk_idx + 1) * 36];
        for g in 0..4usize {
            let scale_byte = ((blk_idx * 4 + g) & 0xFF) as u8;
            blk[g] = scale_byte;
            // In SplitHalves(8), byte `4 + g*8 + j` has low nibble = elem `j` (`0..8`)
            // and high nibble = elem `8 + j` (`8..16`), so all 16 E2M1 nibbles 0x0..=0xF
            // appear in every single group!
            for j in 0..8usize {
                let lo = j as u8;
                let hi = (8 + j) as u8;
                blk[4 + g * 8 + j] = lo | (hi << 4);
            }
        }
    }

    // Reference decode through `magnitude_ggml::reference::dequantize_block(Encoding::Nvfp4)`.
    let mut ggml_ref = vec![0.0f32; rows * cols];
    for blk_idx in 0..total_blocks {
        let gblk = &gguf_bytes[blk_idx * 36..(blk_idx + 1) * 36];
        magnitude_ggml::reference::dequantize_block(
            Encoding::Nvfp4,
            gblk,
            &mut ggml_ref[blk_idx * 64..(blk_idx + 1) * 64],
        )
        .unwrap();
    }

    // Explicitly verify scale 0x7f -> 0.0 and scale 0xff -> 240.0 * E2M1 in the fixture!
    // Scale 0x7f is at global group index 127 (elem 127*16 .. 128*16).
    let idx_7f = 127 * 16;
    for k in 0..16 {
        assert_eq!(ggml_ref[idx_7f + k], 0.0, "UE4M3 0x7f must decode to 0.0");
    }
    // Scale 0xff is at global group index 255 (elem 255*16 .. 256*16), decoding to 480.0.
    // Orthogonal 1x E2M1: nib=1 -> +0.5 (480.0 * 0.5 = 240.0), nib=2 -> +1.0 (480.0 * 1.0 = 480.0),
    // nib=9 -> -0.5 (480.0 * -0.5 = -240.0).
    let idx_ff = 255 * 16;
    assert_eq!(ggml_ref[idx_ff + 1], 240.0);
    assert_eq!(ggml_ref[idx_ff + 2], 480.0);
    assert_eq!(ggml_ref[idx_ff + 9], -240.0);

    let extents = [rows as u64, cols as u64];
    let mut gguf_planes = vec![0.0f32; rows * cols];
    gguf_fmt
        .decode_stored_from_planes(&extents, &gguf_bytes, &mut gguf_planes)
        .unwrap();
    assert_f32_slice_bit_exact(&gguf_planes, &ggml_ref, "gguf_nvfp4 exhaustive 256x16");

    for (tag, fmt) in [("mma16", &mma16_fmt), ("rows16", &rows16_fmt)] {
        let (repacked, layout) = repack_gguf_nvfp4(fmt, &extents, &gguf_bytes).unwrap();
        let mut actual = vec![0.0f32; rows * cols];
        fmt.decode_stored_from_planes(&extents, &repacked, &mut actual)
            .unwrap();
        assert_f32_slice_bit_exact(&actual, &ggml_ref, &format!("{tag} exhaustive 256x16"));

        // Bit-7 check MUST reject the exhaustive buffer because 0x80..=0xFF are present!
        let err = verify_resident_nvfp4_scales_bit7_clear(&layout, &repacked)
            .expect_err("must reject scales >= 0x80");
        assert!(err.contains("0x80"), "expected first violating byte 0x80, got: {err}");
    }

    // Clear bit 7 on every scale (leaving 0x00..=0x7F including 0x7F): bit-7 check MUST pass!
    let mut clean_gguf = gguf_bytes;
    for blk_idx in 0..total_blocks {
        for g in 0..4usize {
            clean_gguf[blk_idx * 36 + g] &= 0x7F;
        }
    }
    let (clean_repacked, clean_layout) =
        repack_gguf_nvfp4(&mma16_fmt, &extents, &clean_gguf).unwrap();
    verify_resident_nvfp4_scales_bit7_clear(&clean_layout, &clean_repacked)
        .expect("all scales in 0x00..=0x7F must pass bit-7 check");
}

#[cfg(unix)]
#[test]
fn prot_none_guard_page_bounds_for_nvfp4_mma16_repack_and_v4_u32_reads() {
    use core::ffi::c_void;

    const PROT_NONE: i32 = 0x0;
    const PROT_READ: i32 = 0x1;
    const PROT_WRITE: i32 = 0x2;
    const MAP_PRIVATE: i32 = 0x02;
    #[cfg(target_os = "macos")]
    const MAP_ANON: i32 = 0x1000;
    #[cfg(not(target_os = "macos"))]
    const MAP_ANON: i32 = 0x20;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: isize,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn sysconf(name: i32) -> isize;
    }

    #[cfg(target_os = "macos")]
    const _SC_PAGESIZE: i32 = 29;
    #[cfg(not(target_os = "macos"))]
    const _SC_PAGESIZE: i32 = 30;

    let page_size = unsafe { sysconf(_SC_PAGESIZE) } as usize;
    assert!(page_size >= 4096);

    // Helper: map 2 pages (page 0 RW, page 1 PROT_NONE) so any 1-byte over-read or over-write SIGSEGVs.
    let map_guarded = |rw_pages: usize| -> (*mut c_void, *mut u8, usize) {
        let total = (rw_pages + 1) * page_size;
        let base = unsafe {
            mmap(
                core::ptr::null_mut(),
                total,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANON,
                -1,
                0,
            )
        };
        assert_ne!(base, MAP_FAILED, "mmap failed");
        let guard = unsafe { (base as *mut u8).add(rw_pages * page_size) };
        let rc = unsafe { mprotect(guard as *mut c_void, page_size, PROT_NONE) };
        assert_eq!(rc, 0, "mprotect PROT_NONE failed");
        (base, guard, total)
    };

    let gguf_fmt = OperandFormat::from_registry_name("gguf_nvfp4").unwrap();
    let mma16_fmt = OperandFormat::from_registry_name("nvfp4g16a4@mma16").unwrap();

    // Test both odd-N partial-superblock [17, 128] and minimal odd-N [1, 64] flush against PROT_NONE.
    for extents in [&[17u64, 128][..], &[1u64, 64][..]] {
        let rows = extents[0] as usize;
        let cols = extents[1] as usize;
        let blocks_per_row = cols.div_ceil(64);
        let src_bytes_len = rows * blocks_per_row * GGUF_NVFP4_BLOCK_BYTES;
        let layout = mma16_fmt.resident_planes(extents).unwrap();
        let dst_bytes_len = layout.total_bytes() as usize;

        let src_pages = src_bytes_len.div_ceil(page_size).max(1);
        let dst_pages = dst_bytes_len.div_ceil(page_size).max(1);
        let (src_base, src_guard, src_total) = map_guarded(src_pages);
        let (dst_base, dst_guard, dst_total) = map_guarded(dst_pages);

        // Place `gguf_src` flush against `src_guard`, and `dst` flush against `dst_guard`.
        let src_slice = unsafe {
            core::slice::from_raw_parts_mut(src_guard.sub(src_bytes_len), src_bytes_len)
        };
        let dst_slice = unsafe {
            core::slice::from_raw_parts_mut(dst_guard.sub(dst_bytes_len), dst_bytes_len)
        };
        let seed_bytes = pseudo_random_bytes(0x60A2_D000 + rows as u64, src_bytes_len);
        src_slice.copy_from_slice(&seed_bytes);
        // Clear bit 7 on scales so bit-7 verification also runs cleanly against the guard page.
        for blk_idx in 0..(rows * blocks_per_row) {
            for g in 0..4 {
                src_slice[blk_idx * 36 + g] &= 0x7F;
            }
        }

        // 1. Zero-copy repack from guarded source directly into guarded destination.
        let repacked_layout =
            repack_gguf_nvfp4_into(&mma16_fmt, extents, src_slice, dst_slice).unwrap();
        assert_eq!(repacked_layout, layout);
        assert!(repacked_layout.supports_v4_u32_code_loads());

        // 2. Verify bit-7 check against guarded destination.
        verify_resident_nvfp4_scales_bit7_clear(&repacked_layout, dst_slice).unwrap();

        // 3. Perform actual 16-byte (`v4.u32`) loads at EVERY `(tile, k_block, lane)` address
        //    against the guarded destination — any misalignment or over-read hits PROT_NONE!
        let mut checksum = 0u32;
        for tile in 0..repacked_layout.tile_count() {
            for kb in 0..repacked_layout.row().row_groups {
                for lane in 0..32u64 {
                    let off = repacked_layout
                        .code_lane_byte_offset(tile, kb, lane)
                        .expect("valid lane offset") as usize;
                    assert_eq!(off % 16, 0, "v4.u32 code load offset must be 16B-aligned");
                    let chunk = &dst_slice[off..off + 16];
                    checksum ^= u32::from_le_bytes(chunk[0..4].try_into().unwrap());
                    checksum ^= u32::from_le_bytes(chunk[12..16].try_into().unwrap());
                }
            }
        }
        let _ = checksum;

        // 4. Decode directly from guarded destination and verify bit-exact parity with guarded source.
        let mut expected = vec![0.0f32; rows * cols];
        let mut actual = vec![0.0f32; rows * cols];
        gguf_fmt
            .decode_stored_from_planes(extents, src_slice, &mut expected)
            .unwrap();
        mma16_fmt
            .decode_stored_from_planes(extents, dst_slice, &mut actual)
            .unwrap();
        assert_f32_slice_bit_exact(&actual, &expected, &format!("PROT_NONE mma16 {extents:?}"));

        assert_eq!(unsafe { munmap(src_base, src_total) }, 0);
        assert_eq!(unsafe { munmap(dst_base, dst_total) }, 0);
    }
}

#[test]
fn q4g64_and_direct_packed_formats_derive_planes_and_swar_recipes_without_hardcoding() {
    // 1. q4g64 (MLX affine 4-bit, group 64, BF16 scale + BF16 bias):
    //    32B sequential 4-bit codes at offset 0, 2B BF16 scale at 32, 2B BF16 bias at 34 (36B total).
    let q4g64 = OperandFormat::from_registry_name("q4g64").expect("q4g64");
    assert_eq!(q4g64.elems_per_block(), 64);
    assert_eq!(q4g64.bytes_per_block(), 36);
    let planes = q4g64
        .planes()
        .expect("q4g64 must derive BlockPlaneLayout generically from PackedPacketLayout");
    assert_eq!(planes.low_bits_offset, 0);
    assert_eq!(planes.low_bits_width, 4);
    assert_eq!(planes.nibble_order, NibbleOrder::Sequential);
    assert_eq!(planes.group_elems, 64);
    assert_eq!(planes.code_semantics, CodeSemantics::Unsigned);
    assert_eq!(
        planes.scale_layout,
        ScaleLayout::DirectBf16 {
            scale_offset: 32,
            bias_offset: Some(BiasField {
                offset: 34,
                sign: BiasSign::Add,
            }),
        }
    );

    // Hand-computed physical byte fixture:
    // scale = 2.0 (BF16 0x4000), bias = -1.5 (BF16 0xBFC0),
    // byte 0 = 0xA3 -> elem[0] = 3 -> 2.0*3 + (-1.5) = 4.5,
    //                  elem[1] = 10 -> 2.0*10 + (-1.5) = 18.5,
    //                  elem[2] = 0 -> -1.5.
    let mut blk = [0u8; 36];
    blk[0] = 0xA3;
    blk[32..34].copy_from_slice(&0x4000u16.to_le_bytes()); // BF16 2.0
    blk[34..36].copy_from_slice(&0xBFC0u16.to_le_bytes()); // BF16 -1.5
    let mut decoded = [0.0f32; 64];
    q4g64.decode_block_from_planes(&blk, &mut decoded).unwrap();
    assert_eq!(decoded[0], 4.5);
    assert_eq!(decoded[1], 18.5);
    assert_eq!(decoded[2], -1.5);

    // 2. Recipe derivation across all 4 backends (CUDA decode/prefill, Metal, Vulkan, CPU).
    let expected_fold = Some(GroupFold {
        group_elems: 64,
        has_min_bias: true,
        has_external_tensor_scale: false,
    });
    let sm120_decode = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma: true,
            has_dp4a: true,
            has_bf16: true,
        },
        1,
    );
    let cuda_dec = derive_recipes(&q4g64, sm120_decode.clone());
    assert!(
        cuda_dec.iter().any(|r| {
            r.view()
                == OperandView::SwarPacked {
                    bits: 4,
                    magic_bias: 0x6400_6400,
                    target: PackedFloat::F16x2,
                    needs_prmt: false,
                }
                && r.fold() == expected_fold
                && r.placement() == DecodePlacement::InRegister
        }),
        "q4g64 CUDA decode must derive InRegister 4-bit F16x2 SWAR recipe with group-64 fold"
    );
    let cuda_pre = derive_recipes(
        &q4g64,
        TargetCapabilities {
            batch_m: 32,
            ..sm120_decode.clone()
        },
    );
    assert!(
        cuda_pre.iter().any(|r| {
            matches!(r.view(), OperandView::SwarPacked { bits: 4, .. })
                && r.fold() == expected_fold
                && r.placement() == DecodePlacement::SharedTile
        }),
        "q4g64 CUDA prefill must derive SharedTile SWAR recipe"
    );

    let metal_dec = derive_recipes(
        &q4g64,
        TargetCapabilities::from_backend(
            BackendTarget::Metal {
                gpu_family: 9,
                has_simdgroup_matrix: true,
                has_nax_int8: false,
                has_bf16: true,
            },
            1,
        ),
    );
    assert!(!metal_dec.is_empty());
    assert!(metal_dec.iter().all(|r| r.fold() == expected_fold));

    let vulkan_pre = derive_recipes(
        &q4g64,
        TargetCapabilities::from_backend(
            BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: true,
                has_int8_coop_mat: false,
                has_int_dot: true,
                has_bf16: true,
            },
            32,
        ),
    );
    assert!(!vulkan_pre.is_empty());

    let cpu_dec = derive_recipes(
        &q4g64,
        TargetCapabilities::from_backend(
            BackendTarget::Cpu {
                has_sme2: false,
                has_neon_sdot: true,
                has_avx512_vnni: false,
            },
            1,
        ),
    );
    assert!(!cpu_dec.is_empty());

    // 3. Other direct packed formats (q8g32, mxfp4g32, fp8g128) also derive generically.
    for name in ["q8g32", "mxfp4g32", "fp8g128"] {
        let fmt = OperandFormat::from_registry_name(name).expect(name);
        assert!(
            fmt.planes().is_some(),
            "direct packed format '{name}' must derive BlockPlaneLayout generically"
        );
        let recs = derive_recipes(&fmt, sm120_decode.clone());
        assert!(
            !recs.is_empty(),
            "direct packed format '{name}' must derive at least one CUDA recipe"
        );
    }
}

#[test]
fn affine_outer_map_carry_free_collapse_and_max_safe_load_widths() {
    use crate::{
        AffineOuterMap, OuterAxis, OuterAxisKind, PlaneId, TailGuard, ValidityPredicate,
    };

    // 1. Check all non-pow2 GGUF superblock strides via OperandFormat::physical_mappings.
    let cases: &[(&str, u64, usize, u64, bool, u32)] = &[
        // (format, k_elems, expected_planes, expected_gcd, expected_carry_free, expected_load_bytes)
        ("gguf_nvfp4", 256, 1, 4, false, 4),
        ("gguf_q4_0", 256, 1, 2, false, 2),
        ("gguf_q4_k", 512, 1, 16, false, 16),
        ("gguf_q6_k", 512, 2, 2, false, 2),
        ("gguf_q3_k", 512, 2, 2, false, 2),
    ];

    let rows = 8u64;
    for &(name, k_elems, expected_planes, expected_gcd, expected_carry_free, expected_load) in cases
    {
        let fmt = OperandFormat::from_registry_name(name).expect(name);
        let blocks_per_row = k_elems / u64::from(fmt.elems_per_block());
        let alloc = rows * blocks_per_row * u64::from(fmt.bytes_per_block());
        let mappings = fmt
            .physical_mappings(k_elems, 256, Some(alloc))
            .unwrap_or_else(|e| panic!("{name} physical_mappings failed: {e}"));
        assert_eq!(mappings.len(), expected_planes, "{name} plane count");

        let m0 = &mappings[0];
        assert_eq!(m0.outer.plane, PlaneId::CodeLow, "{name} plane[0]");
        assert_eq!(m0.outer.alignment_gcd(), expected_gcd, "{name} gcd");
        assert_eq!(
            m0.is_carry_free(),
            expected_carry_free,
            "{name} carry-free"
        );
        assert_eq!(
            m0.max_safe_load_bytes(&[rows, blocks_per_row]),
            Some(expected_load),
            "{name} max_safe_load_bytes"
        );
        // Zero-extent launch must refuse any load width (Bug Class #3 prevention).
        assert_eq!(m0.max_safe_load_bytes(&[0, blocks_per_row]), None);
        assert_eq!(m0.max_safe_load_bytes(&[rows, 0]), None);
        // Exact checked outer byte offset check on block (row=3, blk=1).
        let expected_off = m0.outer.plane_base_offset
            + 3 * blocks_per_row * u64::from(fmt.bytes_per_block())
            + u64::from(fmt.bytes_per_block());
        assert_eq!(m0.outer.checked_outer_byte(&[3, 1]), Some(expected_off));
    }

    // 2. Resident nvfp4g16a4@mma16: 16B aligned v4.u32 loads & carry-free when aligned to 512B.
    let resident_fmt = OperandFormat::from_registry_name("nvfp4g16a4@mma16").unwrap();
    let k_elems = 256u64;
    let res_maps = resident_fmt
        .physical_mappings(k_elems, 512, Some(1024 * 1024))
        .expect("nvfp4g16a4@mma16 physical_mappings");
    assert_eq!(res_maps.len(), 1);
    assert_eq!(res_maps[0].max_safe_load_bytes(&[4, 4]), Some(16));

    // Pure carry-free 512B-aligned code plane (e.g. separate code/scale allocations):
    let pure_code_plane = AffineOuterMap {
        plane: PlaneId::CodeLow,
        plane_base_offset: 0,
        base_align: 512,
        inner_byte_bits: 9, // 512 B
        axes: vec![
            OuterAxis {
                kind: OuterAxisKind::RowOrTileN,
                elem_span: 16,
                byte_stride: 2048,
            },
            OuterAxis {
                kind: OuterAxisKind::SuperblockK,
                elem_span: 64,
                byte_stride: 512,
            },
        ],
        alloc_bytes: Some(8192),
    };
    assert!(pure_code_plane.is_carry_free_with_inner());
    assert_eq!(pure_code_plane.max_safe_load_bytes(&[4, 4]), Some(16));
    // Checked overflow returns None.
    assert_eq!(pure_code_plane.checked_outer_byte(&[u64::MAX, 0]), None);
    assert_eq!(pure_code_plane.to_alignment_interval(&[u64::MAX, 1]), None);

    // 3. ValidityPredicate elides tail guards when statically divisible, keeps them otherwise.
    let static_div = ValidityPredicate::for_dims(16, 16, 64, Some(64), Some(128), Some(256));
    assert!(!static_div.guard_zero_m);
    assert!(!static_div.guard_zero_n);
    assert_eq!(static_div.m_tail_guard, None);
    assert_eq!(static_div.n_tail_guard, None);
    assert_eq!(static_div.k_tail_guard, None);

    let dynamic_tail = ValidityPredicate::for_dims(16, 16, 64, None, Some(100), Some(192));
    assert!(dynamic_tail.guard_zero_m);
    assert!(!dynamic_tail.guard_zero_n);
    assert_eq!(dynamic_tail.m_tail_guard, Some(TailGuard::PerLaneMask));
    assert_eq!(dynamic_tail.n_tail_guard, Some(TailGuard::PerLaneMask));
    assert_eq!(dynamic_tail.k_tail_guard, None);

    let k_tail = ValidityPredicate::for_dims(16, 16, 64, Some(0), Some(32), Some(96));
    assert!(k_tail.guard_zero_m);
    assert_eq!(k_tail.k_tail_guard, Some(TailGuard::ZeroFillOob));
}

#[test]
fn subbyte_split_halves_and_multiplane_code_plane_f2_layouts() {
    use crate::{DimKind, LinearLayoutF2};

    // 1. gguf_nvfp4 (64 elems, w=4, H=8): verify word 0 holds k={0..4} low, k={8..12} high.
    let nvfp4 = LinearLayoutF2::from_split_halves(4, 8, 64, false).unwrap();
    assert_eq!(nvfp4.in_bits(), 8);
    assert_eq!(nvfp4.out_bits(), 8);
    assert!(nvfp4.invert().is_some(), "gguf_nvfp4 must be bijective");

    for byte_idx in 0u64..4 {
        // Low nibble (BitInWord[2] = 0), bit 0 (CodeBit = 0), Reg = 0:
        let low_in = byte_idx << 3;
        let low_out = nvfp4.apply(low_in);
        let code_bit = low_out & 0x3;
        let k_low = low_out >> 2;
        assert_eq!(code_bit, 0);
        assert_eq!(k_low, byte_idx);

        // High nibble (BitInWord[2] = 1), bit 0 (CodeBit = 0), Reg = 0:
        let high_in = (1u64 << 2) | (byte_idx << 3);
        let high_out = nvfp4.apply(high_in);
        let k_high = high_out >> 2;
        assert_eq!(k_high, byte_idx + 8);
    }

    // 2. gguf_q4_0 (32 elems, w=4, H=16) and gguf_q4_k (256 elems, w=4, H=32) bijectivity.
    for (name, w, h, e, hi) in [
        ("q4_0", 4, 16, 32, false),
        ("q4_k", 4, 32, 256, false),
        ("q3_k_qs", 2, 32, 256, false),
        ("q3_k_hmask", 1, 32, 256, true),
        ("q6_k_ql", 4, 64, 256, false),
        ("q6_k_qh", 2, 32, 256, true),
    ] {
        let l = LinearLayoutF2::from_split_halves(w, h, e, hi).unwrap();
        let inv = l
            .invert()
            .unwrap_or_else(|| panic!("{name} SplitHalves must be bijective"));
        let roundtrip = inv.compose(&l);
        assert_eq!(
            roundtrip,
            LinearLayoutF2::identity_for_dims(l.in_dims().to_vec()).unwrap(),
            "{name} inv ∘ L != I"
        );
    }

    // 3. Multi-plane algebraic payoff for Q3_K & Q6_K:
    //    LogicalK[0..5) has IDENTICAL basis columns (BitInWord[3..5) and Reg[0..3)) across
    //    CodeLow and CodeHigh, proving zero cross-lane shuffle SWAR alignment!
    for (low_w, low_h, hi_w, hi_h) in [(2u8, 32u16, 1u8, 32u16), (4u8, 64u16, 2u8, 32u16)] {
        let low = LinearLayoutF2::from_split_halves(low_w, low_h, 256, false).unwrap();
        let high = LinearLayoutF2::from_split_halves(hi_w, hi_h, 256, true).unwrap();
        assert!(high.dim_spec_in(DimKind::CodePlane).is_some());

        let low_k_off = low.dim_spec_out(DimKind::LogicalK).unwrap().offset;
        let hi_k_off = high.dim_spec_out(DimKind::LogicalK).unwrap().offset;
        let low_reg_off = low.dim_spec_in(DimKind::Reg).unwrap().offset as usize;
        let hi_reg_off = high.dim_spec_in(DimKind::Reg).unwrap().offset as usize;

        // BitInWord[3..5) -> LogicalK[0..2)
        for b in 0..2 {
            assert_eq!(low.bases()[3 + b] >> low_k_off, 1u64 << b);
            assert_eq!(high.bases()[3 + b] >> hi_k_off, 1u64 << b);
        }
        // Reg[0..3) -> LogicalK[2..5)
        for r in 0..3 {
            assert_eq!(low.bases()[low_reg_off + r] >> low_k_off, 1u64 << (2 + r));
            assert_eq!(high.bases()[hi_reg_off + r] >> hi_k_off, 1u64 << (2 + r));
        }
    }
}

#[test]
fn all_registered_representations_derive_valid_recipes_across_all_targets() {
    use seismic_lang::registry::{representations, RepresentationKind};

    let all_reprs = representations();
    assert!(
        all_reprs.len() > 50,
        "expected full seismic_lang registry, got only {} representations",
        all_reprs.len()
    );

    let targets: Vec<(&str, TargetCapabilities)> = vec![
        (
            "cuda_sm86_decode",
            TargetCapabilities::from_backend(
                BackendTarget::Cuda {
                    sm_arch: 86,
                    has_nvfp4_mma: false,
                    has_dp4a: true,
                    has_bf16: true,
                },
                1,
            ),
        ),
        (
            "cuda_sm86_prefill",
            TargetCapabilities::from_backend(
                BackendTarget::Cuda {
                    sm_arch: 86,
                    has_nvfp4_mma: false,
                    has_dp4a: true,
                    has_bf16: true,
                },
                64,
            ),
        ),
        (
            "cuda_sm120_decode",
            TargetCapabilities::from_backend(
                BackendTarget::Cuda {
                    sm_arch: 120,
                    has_nvfp4_mma: true,
                    has_dp4a: true,
                    has_bf16: true,
                },
                1,
            ),
        ),
        (
            "cuda_sm120_prefill",
            TargetCapabilities::from_backend(
                BackendTarget::Cuda {
                    sm_arch: 120,
                    has_nvfp4_mma: true,
                    has_dp4a: true,
                    has_bf16: true,
                },
                64,
            ),
        ),
        (
            "metal_m4_decode",
            TargetCapabilities::from_backend(
                BackendTarget::Metal {
                    gpu_family: 10,
                    has_simdgroup_matrix: true,
                    has_nax_int8: false,
                    has_bf16: true,
                },
                1,
            ),
        ),
        (
            "metal_m4_prefill",
            TargetCapabilities::from_backend(
                BackendTarget::Metal {
                    gpu_family: 10,
                    has_simdgroup_matrix: true,
                    has_nax_int8: false,
                    has_bf16: true,
                },
                64,
            ),
        ),
        (
            "metal_m5_prefill",
            TargetCapabilities::from_backend(
                BackendTarget::Metal {
                    gpu_family: 11,
                    has_simdgroup_matrix: true,
                    has_nax_int8: true,
                    has_bf16: true,
                },
                64,
            ),
        ),
        (
            "vulkan_decode",
            TargetCapabilities::from_backend(
                BackendTarget::Vulkan {
                    subgroup_size: 32,
                    has_coop_mat: true,
                    has_int8_coop_mat: true,
                    has_int_dot: true,
                    has_bf16: true,
                },
                1,
            ),
        ),
        (
            "vulkan_prefill",
            TargetCapabilities::from_backend(
                BackendTarget::Vulkan {
                    subgroup_size: 32,
                    has_coop_mat: true,
                    has_int8_coop_mat: true,
                    has_int_dot: true,
                    has_bf16: true,
                },
                64,
            ),
        ),
        (
            "cpu_neon",
            TargetCapabilities::from_backend(
                BackendTarget::Cpu {
                    has_sme2: false,
                    has_neon_sdot: true,
                    has_avx512_vnni: false,
                },
                1,
            ),
        ),
        (
            "cpu_sme2",
            TargetCapabilities::from_backend(
                BackendTarget::Cpu {
                    has_sme2: true,
                    has_neon_sdot: true,
                    has_avx512_vnni: false,
                },
                32,
            ),
        ),
        (
            "cuda_sm120_exact",
            TargetCapabilities::from_backend(
                BackendTarget::Cuda {
                    sm_arch: 120,
                    has_nvfp4_mma: true,
                    has_dp4a: true,
                    has_bf16: true,
                },
                1,
            ),
        ),
    ];

    for info in all_reprs {
        let fmt = OperandFormat::from_registry_name(info.name)
            .unwrap_or_else(|e| panic!("failed to resolve registered repr '{}': {e}", info.name));
        if matches!(
            info.kind,
            RepresentationKind::Packed(_) | RepresentationKind::PackedRows(_)
        ) {
            assert!(
                fmt.planes().is_some(),
                "registered packed/resident repr '{}' must derive BlockPlaneLayout generically",
                info.name
            );
        }
        for (target_name, caps) in &targets {
            let recipes = derive_recipes(&fmt, caps.clone());
            assert!(
                !recipes.is_empty(),
                "repr '{}' derived zero recipes on target '{target_name}'",
                info.name
            );
            for r in &recipes {
                assert_eq!(r.format().repr(), info.id);
                if matches!(caps.backend, BackendTarget::Metal { .. }) {
                    assert!(
                        !r.bind_requirements()
                            .iter()
                            .any(|req| matches!(req, BindRequirement::AlignedPageBytes(_))),
                        "Metal per-operand recipe for '{}' must not emit backing-slab AlignedPageBytes",
                        info.name
                    );
                }
                if matches!(caps.backend, BackendTarget::Cpu { has_sme2: true, .. }) {
                    assert!(
                        r.bind_requirements()
                            .contains(&BindRequirement::CpuSme2StreamingActive),
                        "CPU SME2 recipe for '{}' missing CpuSme2StreamingActive requirement",
                        info.name
                    );
                }
            }
        }
    }

    // Targeted contract checks for resident K-quants, Q8, NVFP4, and MXFP8.
    let sm120_dec = targets[2].1.clone();
    let sm120_pre = targets[3].1.clone();
    let m4_pre = targets[5].1.clone();
    let vk_pre = targets[8].1.clone();

    for &(name, expected_bits, expected_f16_magic, expected_group, expected_min_bias) in &[
        ("q4k@mma16", 4u8, 0x6400_6400u32, 32u32, true),
        ("q5k@mma16", 5, 0x6400_6400, 32, true),
        ("q6k@mma16", 6, 0x5400_5400, 16, false),
        ("q3k@mma16", 3, 0x5400_5400, 16, false),
        ("q2k@mma16", 2, 0x5400_5400, 16, true),
        ("q4k@rows16", 4, 0x6400_6400, 32, true),
        ("q4k@rows32", 4, 0x6400_6400, 32, true),
        ("q5k@rows32", 5, 0x6400_6400, 32, true),
        ("q6k@rows32", 6, 0x5400_5400, 16, false),
    ] {
        let fmt = OperandFormat::from_registry_name(name).expect(name);
        let expected_fold = Some(GroupFold {
            group_elems: expected_group,
            has_min_bias: expected_min_bias,
            has_external_tensor_scale: false,
        });
        let dec = derive_recipes(&fmt, sm120_dec.clone());
        assert!(
            dec.iter().any(|r| {
                r.view()
                    == OperandView::SwarPacked {
                        bits: expected_bits,
                        magic_bias: expected_f16_magic,
                        target: PackedFloat::F16x2,
                        needs_prmt: false,
                    }
                    && r.fold() == expected_fold
                    && r.placement() == DecodePlacement::InRegister
            }),
            "{name} SM120 decode must derive InRegister F16x2 SWAR"
        );
        let pre = derive_recipes(&fmt, sm120_pre.clone());
        assert!(
            pre.iter().any(|r| {
                matches!(
                    r.view(),
                    OperandView::SwarPacked {
                        bits,
                        target: PackedFloat::BF16x2,
                        needs_prmt: true,
                        ..
                    } if bits == expected_bits
                ) && r.fold() == expected_fold
                    && r.placement() == DecodePlacement::SharedTile
            }),
            "{name} SM120 prefill must derive SharedTile BF16x2 SWAR"
        );
        let m4 = derive_recipes(&fmt, m4_pre.clone());
        assert!(
            m4.iter().any(|r| {
                r.view()
                    == OperandView::PackedLanes {
                        lanes: 2,
                        carrier: DType::F32,
                    }
                    && r.fold() == expected_fold
            }),
            "{name} Metal M4 prefill must derive G2 PackedLanes"
        );
        let vk = derive_recipes(&fmt, vk_pre.clone());
        assert!(
            vk.iter().any(|r| {
                r.bind_requirements()
                    .contains(&BindRequirement::VulkanCoopMatScope { subgroup_size: 32 })
                    && r.fold() == expected_fold
            }),
            "{name} Vulkan prefill must derive CoopMat SWAR recipe"
        );
    }

    // Resident Q8 (`q8g32s@mma16`): native S8 dp4a / IMMA.
    {
        let fmt = OperandFormat::from_registry_name("q8g32s@mma16").unwrap();
        let dec = derive_recipes(&fmt, sm120_dec.clone());
        assert_eq!(dec[0].view(), OperandView::DirectNative(MatrixElem::S8));
        assert_eq!(dec[0].placement(), DecodePlacement::InRegister);
        assert_eq!(dec[0].mma(), None);
        let pre = derive_recipes(&fmt, sm120_pre.clone());
        assert!(
            pre.iter().any(|r| {
                r.view() == OperandView::DirectNative(MatrixElem::S8)
                    && r.placement() == DecodePlacement::SharedTile
                    && r.mma().map(|m| m.a) == Some(MatrixElem::S8)
            }),
            "q8g32s@mma16 must derive SharedTile S8 MMA recipe"
        );
    }

    // Resident NVFP4 W4A16 (`nvfp4g16@rows32`, `nvfp4g16@mma16`): native E2M1 unpack.
    for name in ["nvfp4g16@rows32", "nvfp4g16@mma16"] {
        let fmt = OperandFormat::from_registry_name(name).unwrap();
        let dec = derive_recipes(&fmt, sm120_dec.clone());
        assert_eq!(
            dec[0].view(),
            OperandView::NativeUnpack {
                from: NarrowCode::E2M1,
                to: PackedFloat::F16x2,
            },
            "{name} decode"
        );
        let pre = derive_recipes(&fmt, sm120_pre.clone());
        assert!(
            pre.iter().any(|r| {
                r.view() == OperandView::ExactSignedI8 { code_multiplier: 2 }
                    && r.placement() == DecodePlacement::SharedTile
            }),
            "{name} prefill emits ExactSignedI8 S8 MMA"
        );
        assert!(
            pre.iter().any(|r| {
                r.view()
                    == OperandView::NativeUnpack {
                        from: NarrowCode::E2M1,
                        to: PackedFloat::F16x2,
                    }
                    && r.placement() == DecodePlacement::SharedTile
            }),
            "{name} prefill retains NativeUnpack SharedTile fallback"
        );
    }

    // Resident MXFP8 (`mxfp8g32@mma16`): SM120 decode NativeUnpack, prefill MxFp8 MMA + unpack fallback.
    {
        let fmt = OperandFormat::from_registry_name("mxfp8g32@mma16").unwrap();
        let dec = derive_recipes(&fmt, sm120_dec.clone());
        assert!(dec.iter().any(|r| {
            r.view()
                == OperandView::NativeUnpack {
                    from: NarrowCode::E4M3,
                    to: PackedFloat::F16x2,
                }
        }));
        let pre = derive_recipes(&fmt, sm120_pre.clone());
        assert!(pre
            .iter()
            .any(|r| r.view() == OperandView::DirectNative(MatrixElem::MxFp8)));
        assert!(pre.iter().any(|r| {
            r.view()
                == OperandView::NativeUnpack {
                    from: NarrowCode::E4M3,
                    to: PackedFloat::F16x2,
                }
                && r.mma().is_none()
        }));
    }
}

#[test]
fn resident_kquant_mma16_hierarchical_plane_decode_matches_hand_computed_values() {
    use seismic_lang::registry::RepresentationKind;

    // 1. q4k@mma16: 4-bit unsigned codes, 6-bit (scale, min) pairs per 32, f16 scale_factor & bias_factor.
    {
        let fmt = OperandFormat::from_registry_name("q4k@mma16").unwrap();
        let RepresentationKind::PackedRows(row_layout) = fmt.kind() else {
            panic!("q4k@mma16 must be PackedRows");
        };
        let pkt = &row_layout.packet;
        let words_off = pkt.planes.iter().find(|p| p.name == "words").unwrap().offset as usize;
        let coeff_off = pkt
            .planes
            .iter()
            .find(|p| p.name == "coefficients")
            .unwrap()
            .offset as usize;
        let sf_off = pkt
            .planes
            .iter()
            .find(|p| p.name == "scale_factor")
            .unwrap()
            .offset as usize;
        let bf_off = pkt
            .planes
            .iter()
            .find(|p| p.name == "bias_factor")
            .unwrap()
            .offset as usize;

        let mut packet = vec![0u8; pkt.packet_size as usize];
        // elem[0] = 3, elem[1] = 10 -> byte 0 = 0xA3
        packet[words_off] = 0xA3;
        // sub 0: sc=4 (bits 0..6), mn=6 (bits 6..12) => 4 | (6 << 6) = 0x0184
        packet[coeff_off..coeff_off + 2].copy_from_slice(&0x0184u16.to_le_bytes());
        packet[sf_off..sf_off + 2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        packet[bf_off..bf_off + 2].copy_from_slice(&0x3400u16.to_le_bytes()); // dmin = 0.25

        let extents = [1u64, 256];
        let stored = row_layout.place(&extents, &packet);
        let mut out = vec![0.0f32; 256];
        fmt.decode_stored_from_planes(&extents, &stored, &mut out)
            .unwrap();
        // elem[0] = (1.0 * 4) * 3 - (0.25 * 6) = 10.5
        // elem[1] = (1.0 * 4) * 10 - (0.25 * 6) = 38.5
        // elem[2] = (1.0 * 4) * 0 - (0.25 * 6) = -1.5
        assert_eq!(out[0], 10.5);
        assert_eq!(out[1], 38.5);
        assert_eq!(out[2], -1.5);
    }

    // 2. q6k@mma16: 6-bit Offset(32) codes (tests byte-straddling sequential extraction),
    //    8-bit SignedI8 sub-scales per 16, f16 scale_factor.
    {
        let fmt = OperandFormat::from_registry_name("q6k@mma16").unwrap();
        let RepresentationKind::PackedRows(row_layout) = fmt.kind() else {
            panic!("q6k@mma16 must be PackedRows");
        };
        let pkt = &row_layout.packet;
        let words_off = pkt.planes.iter().find(|p| p.name == "words").unwrap().offset as usize;
        let coeff_off = pkt
            .planes
            .iter()
            .find(|p| p.name == "coefficients")
            .unwrap()
            .offset as usize;
        let sf_off = pkt
            .planes
            .iter()
            .find(|p| p.name == "scale_factor")
            .unwrap()
            .offset as usize;

        let mut packet = vec![0u8; pkt.packet_size as usize];
        // elem[0] = 35 (35 - 32 = +3), elem[1] = 30 (30 - 32 = -2) straddling byte 0/1:
        // bits = 35 | (30 << 6) = 35 + 1920 = 1955 = 0x07A3
        packet[words_off..words_off + 2].copy_from_slice(&0x07A3u16.to_le_bytes());
        packet[coeff_off] = (-4i8) as u8; // sc[0] = -4
        packet[sf_off..sf_off + 2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5

        let extents = [1u64, 256];
        let stored = row_layout.place(&extents, &packet);
        let mut out = vec![0.0f32; 256];
        fmt.decode_stored_from_planes(&extents, &stored, &mut out)
            .unwrap();
        // elem[0] = 0.5 * (-4) * (+3) = -6.0
        // elem[1] = 0.5 * (-4) * (-2) = +4.0
        assert_eq!(out[0], -6.0);
        assert_eq!(out[1], 4.0);
    }
}

#[test]
fn physical_address_plan_static_vs_symbolic_k_parity_across_all_packed_rows_and_external() {
    use seismic_lang::registry::{Layout, RepresentationKind, RowPlaneContent};

    let packed_rows_formats = [
        "q4k@mma16",
        "q6k@mma16",
        "q5k@mma16",
        "q3k@mma16",
        "q2k@mma16",
        "q8g32s@mma16",
        "mxfp8g32@mma16",
        "nvfp4g16@mma16",
        "nvfp4g16a4@mma16",
        "nvfp4g16@rows32",
        "q4k@rows16",
        "q4k@rows8",
        "nvfp4g16@rows8",
    ];

    // Non-trivial K values spanning partial groups, non-multiple-of-256 superblocks,
    // and multi-superblock boundaries; plus odd N spanning multiple tiles.
    let k_values = [32u64, 64, 96, 128, 192, 256, 320, 384, 512, 768];
    let n_rows = 35u64;

    for name in packed_rows_formats {
        let fmt = OperandFormat::from_registry_name(name)
            .unwrap_or_else(|e| panic!("failed to resolve '{name}': {e}"));
        let RepresentationKind::PackedRows(row_layout) = fmt.kind() else {
            panic!("'{name}' must be PackedRows");
        };

        let sym_plan = fmt
            .physical_address_plan()
            .unwrap_or_else(|e| panic!("physical_address_plan({name}): {e}"));

        // Verify ExecutableOperandRecipe exposes the exact same PhysicalAddressPlan.
        let sm120 = TargetCapabilities::from_backend(
            BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            1,
        );
        let recipes = derive_recipes(&fmt, sm120);
        assert!(!recipes.is_empty(), "'{name}' must produce at least one recipe");
        assert_eq!(
            recipes[0].physical_address_plan().unwrap(),
            sym_plan,
            "recipe.physical_address_plan() must match format.physical_address_plan() for '{name}'"
        );

        let tile_rows = row_layout.tile_rows();
        assert_eq!(sym_plan.tile_rows(), tile_rows, "{name}");
        assert_eq!(sym_plan.plane_count(), row_layout.planes.len(), "{name}");

        for &k in &k_values {
            let expected_geom = row_layout
                .geometry(k)
                .unwrap_or_else(|| panic!("PackedRowLayout::geometry({name}, K={k})"));
            let expected_rg = row_layout
                .row_groups(k)
                .unwrap_or_else(|| panic!("PackedRowLayout::row_groups({name}, K={k})"));
            let expected_matrix_bytes = row_layout
                .bytes(&[n_rows, k])
                .unwrap_or_else(|| panic!("PackedRowLayout::bytes({name}, [{n_rows}, {k}])"));

            let const_plan = sym_plan.simplify_for_const_k(k);
            let env_nk = AddrEnv::new().with_n(n_rows).with_k(k);
            let env_n_only = AddrEnv::new().with_n(n_rows);

            // 1. row_groups(K), row_stride_bytes(K), tile_stride_bytes(K), matrix_stride_bytes(N, K)
            //    must fold to exact constants when K is static and match symbolic K and PackedRowLayout.
            let sym_rg = sym_plan.row_groups(AddrExpr64::param(AddrParam::K));
            let fold_rg = sym_rg.simplify_for_const_k(k);
            assert_eq!(fold_rg.as_const(), Some(expected_rg), "{name} K={k} fold row_groups");
            assert_eq!(sym_rg.eval_u64(&env_nk).unwrap(), expected_rg, "{name} K={k} sym row_groups");
            assert_eq!(const_plan.geometry().row_groups.as_const(), Some(expected_rg), "{name} K={k}");

            let sym_stride = sym_plan.row_stride_bytes(AddrExpr64::param(AddrParam::K));
            assert_eq!(
                sym_stride.simplify_for_const_k(k).as_const(),
                Some(expected_geom.stride),
                "{name} K={k} fold row_stride"
            );
            assert_eq!(
                sym_stride.eval_u64(&env_nk).unwrap(),
                expected_geom.stride,
                "{name} K={k} sym row_stride"
            );
            assert_eq!(
                const_plan.geometry().row_stride_bytes.as_const(),
                Some(expected_geom.stride),
                "{name} K={k} const_plan row_stride"
            );

            let expected_tile_stride = expected_geom.stride * tile_rows;
            let sym_tile_stride = sym_plan.tile_stride_bytes(AddrExpr64::param(AddrParam::K));
            assert_eq!(
                sym_tile_stride.simplify_for_const_k(k).as_const(),
                Some(expected_tile_stride),
                "{name} K={k} fold tile_stride"
            );
            assert_eq!(
                sym_tile_stride.eval_u64(&env_nk).unwrap(),
                expected_tile_stride,
                "{name} K={k} sym tile_stride"
            );

            let sym_mat_stride = sym_plan.matrix_stride_bytes(
                AddrExpr64::param(AddrParam::N),
                AddrExpr64::param(AddrParam::K),
            );
            assert_eq!(
                sym_mat_stride.eval_u64(&env_nk).unwrap(),
                expected_matrix_bytes,
                "{name} K={k} sym matrix_stride"
            );
            assert_eq!(
                sym_mat_stride.simplify_for_const_k(k).eval_u64(&env_n_only).unwrap(),
                expected_matrix_bytes,
                "{name} K={k} fold matrix_stride"
            );
            assert_eq!(
                const_plan.geometry().matrix_stride_bytes.eval_u64(&env_n_only).unwrap(),
                expected_matrix_bytes,
                "{name} K={k} const_plan matrix_stride"
            );

            // 2. Per-plane offsets & byte lengths (aligned to ROW_ALIGNMENT).
            for plane_idx in 0..row_layout.planes.len() {
                let sym_off = sym_plan
                    .plane_byte_offset(AddrExpr64::param(AddrParam::K), plane_idx)
                    .unwrap();
                let sym_len = sym_plan
                    .plane_byte_len(AddrExpr64::param(AddrParam::K), plane_idx)
                    .unwrap();
                assert_eq!(
                    sym_off.simplify_for_const_k(k).as_const(),
                    Some(expected_geom.offsets[plane_idx]),
                    "{name} K={k} plane={plane_idx} fold offset"
                );
                assert_eq!(
                    sym_off.eval_u64(&env_nk).unwrap(),
                    expected_geom.offsets[plane_idx],
                    "{name} K={k} plane={plane_idx} sym offset"
                );
                assert_eq!(
                    sym_len.simplify_for_const_k(k).as_const(),
                    Some(expected_geom.bytes_per_row[plane_idx]),
                    "{name} K={k} plane={plane_idx} fold len"
                );
                assert_eq!(
                    sym_len.eval_u64(&env_nk).unwrap(),
                    expected_geom.bytes_per_row[plane_idx],
                    "{name} K={k} plane={plane_idx} sym len"
                );
            }

            // 3. Exact parity with `ResidentRowGeometry` for 2-plane resident NVFP4 formats.
            if let Ok(res_geom) = fmt.resident_row_geometry(k) {
                assert_eq!(
                    sym_plan.geometry().eval_row_groups(k).unwrap(),
                    res_geom.row_groups,
                    "{name} K={k} ResidentRowGeometry.row_groups"
                );
                assert_eq!(
                    sym_plan.geometry().eval_row_stride_bytes(k).unwrap(),
                    res_geom.row_stride_bytes,
                    "{name} K={k} ResidentRowGeometry.row_stride_bytes"
                );
                assert_eq!(
                    sym_plan.geometry().eval_tile_stride_bytes(k).unwrap(),
                    res_geom.tile_stride_bytes,
                    "{name} K={k} ResidentRowGeometry.tile_stride_bytes"
                );
                assert_eq!(
                    sym_plan.geometry().eval_plane_byte_offset(k, 0).unwrap(),
                    res_geom.code_plane_offset_in_row,
                    "{name} K={k} ResidentRowGeometry.code_plane_offset_in_row"
                );
                assert_eq!(
                    sym_plan.geometry().eval_plane_byte_offset(k, 1).unwrap(),
                    res_geom.scale_plane_offset_in_row,
                    "{name} K={k} ResidentRowGeometry.scale_plane_offset_in_row"
                );
                if row_layout.layout == Layout::Mma16 {
                    let lane_sym = sym_plan
                        .mma16_code_lane_byte_offset(
                            AddrExpr64::Const(0),
                            AddrExpr64::Const(1),
                            AddrExpr64::param(AddrParam::KGroup),
                            AddrExpr64::param(AddrParam::Lane),
                            0,
                        )
                        .unwrap();
                    let lane_fold = const_plan
                        .mma16_code_lane_byte_offset(
                            AddrExpr64::Const(0),
                            AddrExpr64::Const(1),
                            AddrExpr64::param(AddrParam::KGroup),
                            AddrExpr64::param(AddrParam::Lane),
                            0,
                        )
                        .unwrap();
                    let res_plane = fmt.resident_planes(&[n_rows, k]).unwrap();
                    for kb in 0..expected_rg {
                        for lane in [0u64, 1, 7, 15, 31] {
                            let expected = res_plane.code_lane_byte_offset(1, kb, lane).unwrap();
                            let e_sym = AddrEnv::new().with_k(k).with_k_group(kb).with_lane(lane);
                            let e_fold = AddrEnv::new().with_k_group(kb).with_lane(lane);
                            assert_eq!(lane_sym.eval_u64(&e_sym).unwrap(), expected);
                            assert_eq!(lane_fold.eval_u64(&e_fold).unwrap(), expected);
                        }
                    }
                }
            }

            // 4. `tile_and_lane_byte_offset` & `code_element_byte_and_bit_shift` exact
            //    byte/bit parity with `PackedRowLayout::code_bit` and `share_byte` across
            //    batches, rows spanning tile boundaries, k_groups, and columns!
            let test_rows = [0u64, 1, 7, 8, 15, 16, 17, 31, 32, 34];
            let test_batches = [0u64, 1, 2];

            for plane_idx in 0..row_layout.planes.len() {
                let sym_tile_off = sym_plan
                    .tile_and_lane_byte_offset(
                        AddrExpr64::param(AddrParam::Batch),
                        AddrExpr64::param(AddrParam::Row),
                        AddrExpr64::param(AddrParam::KGroup),
                        plane_idx,
                    )
                    .unwrap();
                let fold_tile_off = const_plan
                    .tile_and_lane_byte_offset(
                        AddrExpr64::param(AddrParam::Batch),
                        AddrExpr64::param(AddrParam::Row),
                        AddrExpr64::param(AddrParam::KGroup),
                        plane_idx,
                    )
                    .unwrap();
                let fold_via_expr = sym_tile_off.simplify_for_const_k(k);

                for &batch in &test_batches {
                    for &row in &test_rows {
                        for kg in 0..expected_rg {
                            let e_sym = AddrEnv::new()
                                .with_n(n_rows)
                                .with_k(k)
                                .with_batch(batch)
                                .with_row(row)
                                .with_k_group(kg);
                            let e_no_k = AddrEnv::new()
                                .with_n(n_rows)
                                .with_batch(batch)
                                .with_row(row)
                                .with_k_group(kg);

                            let got_sym = sym_tile_off.eval_u64(&e_sym).unwrap();
                            let got_const_plan = fold_tile_off.eval_u64(&e_no_k).unwrap();
                            let got_expr_fold = fold_via_expr.eval_u64(&e_no_k).unwrap();
                            assert_eq!(
                                got_sym, got_const_plan,
                                "{name} K={k} p={plane_idx} b={batch} r={row} kg={kg}: sym vs const_plan"
                            );
                            assert_eq!(
                                got_sym, got_expr_fold,
                                "{name} K={k} p={plane_idx} b={batch} r={row} kg={kg}: sym vs expr_fold"
                            );

                            let batch_base = batch * expected_matrix_bytes;
                            match &row_layout.planes[plane_idx].content {
                                RowPlaneContent::Codes { .. } => {
                                    let col0 = kg * u64::from(row_layout.packet.group);
                                    let ref_bit =
                                        row_layout.code_bit(&expected_geom, plane_idx, row, col0);
                                    assert_eq!(
                                        got_sym,
                                        batch_base + ref_bit / 8,
                                        "{name} K={k} p={plane_idx} b={batch} r={row} kg={kg} vs code_bit"
                                    );
                                }
                                RowPlaneContent::Groups { .. }
                                | RowPlaneContent::TileFactors { .. } => {
                                    if let Some(ref_share) = row_layout.share_byte(
                                        &expected_geom,
                                        row,
                                        kg,
                                        plane_idx,
                                    ) {
                                        assert_eq!(
                                            got_sym,
                                            batch_base + ref_share,
                                            "{name} K={k} p={plane_idx} b={batch} r={row} kg={kg} vs share_byte"
                                        );
                                    } else if row_layout.layout == Layout::Rows8 {
                                        let ref_span = row_layout.span_byte(
                                            &expected_geom,
                                            row,
                                            kg,
                                            plane_idx,
                                        );
                                        assert_eq!(
                                            got_sym,
                                            batch_base + ref_span,
                                            "{name} K={k} p={plane_idx} b={batch} r={row} kg={kg} vs span_byte"
                                        );
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }

                // Exact bit-level parity across intra-block columns for code planes.
                if matches!(
                    row_layout.planes[plane_idx].content,
                    RowPlaneContent::Codes { .. }
                ) {
                    let (sym_byte, sym_bit) = sym_plan
                        .code_element_byte_and_bit_shift(
                            AddrExpr64::param(AddrParam::Batch),
                            AddrExpr64::param(AddrParam::Row),
                            AddrExpr64::param(AddrParam::ColK),
                            plane_idx,
                        )
                        .unwrap();
                    let (fold_byte, fold_bit) = const_plan
                        .code_element_byte_and_bit_shift(
                            AddrExpr64::param(AddrParam::Batch),
                            AddrExpr64::param(AddrParam::Row),
                            AddrExpr64::param(AddrParam::ColK),
                            plane_idx,
                        )
                        .unwrap();
                    let sample_cols = [0u64, 1, 7, 8, 15, 16, 31, k - 1];
                    for &row in &[0u64, 7, 8, 15, 16, 31, 34] {
                        for &col in &sample_cols {
                            if col >= k {
                                continue;
                            }
                            let e_sym = AddrEnv::new()
                                .with_n(n_rows)
                                .with_k(k)
                                .with_batch(1)
                                .with_row(row)
                                .with_col_k(col);
                            let e_no_k = AddrEnv::new()
                                .with_n(n_rows)
                                .with_batch(1)
                                .with_row(row)
                                .with_col_k(col);
                            let b_sym = sym_byte.eval_u64(&e_sym).unwrap();
                            let s_sym = sym_bit.eval_u64(&e_sym).unwrap();
                            let b_fold = fold_byte.eval_u64(&e_no_k).unwrap();
                            let s_fold = fold_bit.eval_u64(&e_no_k).unwrap();
                            assert_eq!((b_sym, s_sym), (b_fold, s_fold));
                            let ref_bit =
                                row_layout.code_bit(&expected_geom, plane_idx, row, col);
                            assert_eq!(
                                (b_sym - expected_matrix_bytes) * 8 + s_sym,
                                ref_bit,
                                "{name} K={k} p={plane_idx} r={row} c={col} bit mismatch"
                            );
                        }
                    }
                }
            }
        }
    }

    // 5. External & Packet & Dense contiguous formats: exact static vs symbolic K equivalence.
    let contiguous_formats: &[(&str, u64, u64)] = &[
        ("gguf_nvfp4", 64, 36),
        ("gguf_q4_k", 256, 144),
        ("gguf_q4_0", 32, 18),
        ("nvfp4g16a4", 64, 36),
        ("q4k", 256, 144),
        ("f16", 1, 2),
        ("f32", 1, 4),
    ];

    for &(name, expected_group, expected_bpg) in contiguous_formats {
        let fmt = OperandFormat::from_registry_name(name).unwrap();
        let sym_plan = fmt.physical_address_plan().unwrap();
        assert_eq!(sym_plan.tile_rows(), 1, "{name}");
        assert_eq!(sym_plan.plane_count(), 1, "{name}");
        assert_eq!(sym_plan.group_elems(), expected_group, "{name}");

        for &k in &[32u64, 64, 192, 256, 512] {
            let expected_rg = k.div_ceil(expected_group);
            let expected_row_stride = expected_rg * expected_bpg;
            let expected_mat_stride = n_rows * expected_row_stride;
            let const_plan = sym_plan.simplify_for_const_k(k);

            let env_nk = AddrEnv::new().with_n(n_rows).with_k(k);
            let env_n_only = AddrEnv::new().with_n(n_rows);
            assert_eq!(
                sym_plan.row_groups(AddrExpr64::param(AddrParam::K)).eval_u64(&env_nk).unwrap(),
                expected_rg
            );
            assert_eq!(const_plan.geometry().row_groups.as_const(), Some(expected_rg));
            assert_eq!(
                sym_plan.row_stride_bytes(AddrExpr64::param(AddrParam::K)).eval_u64(&env_nk).unwrap(),
                expected_row_stride
            );
            assert_eq!(
                const_plan.geometry().row_stride_bytes.as_const(),
                Some(expected_row_stride)
            );
            assert_eq!(
                sym_plan.plane_byte_offset(AddrExpr64::param(AddrParam::K), 0).unwrap().eval_u64(&env_nk).unwrap(),
                0
            );
            assert_eq!(
                sym_plan.plane_byte_len(AddrExpr64::param(AddrParam::K), 0).unwrap().eval_u64(&env_nk).unwrap(),
                expected_row_stride
            );
            assert_eq!(
                sym_plan
                    .matrix_stride_bytes(AddrExpr64::param(AddrParam::N), AddrExpr64::param(AddrParam::K))
                    .eval_u64(&env_nk)
                    .unwrap(),
                expected_mat_stride
            );
            assert_eq!(
                const_plan.geometry().matrix_stride_bytes.eval_u64(&env_n_only).unwrap(),
                expected_mat_stride
            );

            let sym_off = sym_plan
                .tile_and_lane_byte_offset(
                    AddrExpr64::param(AddrParam::Batch),
                    AddrExpr64::param(AddrParam::Row),
                    AddrExpr64::param(AddrParam::KGroup),
                    0,
                )
                .unwrap();
            let fold_off = const_plan
                .tile_and_lane_byte_offset(
                    AddrExpr64::param(AddrParam::Batch),
                    AddrExpr64::param(AddrParam::Row),
                    AddrExpr64::param(AddrParam::KGroup),
                    0,
                )
                .unwrap();
            for batch in [0u64, 1, 3] {
                for row in [0u64, 17, 34] {
                    for kg in [0u64, expected_rg - 1] {
                        let expected = batch * expected_mat_stride
                            + row * expected_row_stride
                            + kg * expected_bpg;
                        let e_sym = AddrEnv::new()
                            .with_n(n_rows)
                            .with_k(k)
                            .with_batch(batch)
                            .with_row(row)
                            .with_k_group(kg);
                        let e_no_k = AddrEnv::new()
                            .with_n(n_rows)
                            .with_batch(batch)
                            .with_row(row)
                            .with_k_group(kg);
                        assert_eq!(sym_off.eval_u64(&e_sym).unwrap(), expected);
                        assert_eq!(fold_off.eval_u64(&e_no_k).unwrap(), expected);
                    }
                }
            }
        }
    }
}

#[test]
fn physical_address_plan_proves_64bit_strides_above_4gib_and_checked_overflow() {
    const FOUR_GIB: u64 = 0x1_0000_0000;

    // 1. PackedRows (nvfp4g16a4@mma16, q4k@mma16, q4k@rows16), External (gguf_q4_k), Dense (f16):
    //    choose (N, K) such that matrix_stride_bytes > 4 GiB without allocating any buffer!
    //    For nvfp4g16a4@mma16: K = 65536 -> row_groups = 1024 -> code=32768B, scale=4096B ->
    //    row_stride = 36864B. With N = 131072 (8192 tiles of 16 rows):
    //    matrix_stride_bytes = 131072 * 36864 = 4_831_838_208 (> 4 GiB!).
    let cases: &[(&str, u64, u64)] = &[
        ("nvfp4g16a4@mma16", 131_072, 65_536),
        ("q4k@mma16", 131_072, 65_536),
        ("q4k@rows16", 131_072, 65_536),
        ("gguf_q4_k", 131_072, 65_536),
        ("f16", 65_536, 65_536), // 65536 * 65536 * 2 = 8 GiB!
    ];

    for &(name, n, k) in cases {
        let fmt = OperandFormat::from_registry_name(name).unwrap();
        let sym_plan = fmt.physical_address_plan().unwrap();
        let const_plan = sym_plan.simplify_for_const_k(k);

        let mat_stride_sym = sym_plan.geometry().eval_matrix_stride_bytes(n, k).unwrap();
        let mat_stride_fold = const_plan
            .geometry()
            .matrix_stride_bytes
            .eval_u64(&AddrEnv::new().with_n(n))
            .unwrap();
        assert_eq!(mat_stride_sym, mat_stride_fold, "{name}");
        assert!(
            mat_stride_sym >= FOUR_GIB,
            "{name}: expected matrix_stride_bytes >= 4 GiB, got {mat_stride_sym:#x}"
        );

        // batch = 0 vs batch = 1 vs batch = 2 at (row = 0, k_group = 0, plane = 0):
        // batch = 1 MUST be >= 0x1_0000_0000 and NEVER wrap onto batch 0!
        let off_expr = sym_plan
            .tile_and_lane_byte_offset(
                AddrExpr64::param(AddrParam::Batch),
                AddrExpr64::param(AddrParam::Row),
                AddrExpr64::param(AddrParam::KGroup),
                0,
            )
            .unwrap();
        let off_fold = off_expr.simplify_for_const_k(k);

        let env_b0 = AddrEnv::new().with_n(n).with_k(k).with_batch(0).with_row(0).with_k_group(0);
        let env_b1 = AddrEnv::new().with_n(n).with_k(k).with_batch(1).with_row(0).with_k_group(0);
        let env_b2 = AddrEnv::new().with_n(n).with_k(k).with_batch(2).with_row(0).with_k_group(0);

        let b0 = off_expr.eval_u64(&env_b0).unwrap();
        let b1 = off_expr.eval_u64(&env_b1).unwrap();
        let b2 = off_expr.eval_u64(&env_b2).unwrap();

        assert_eq!(b0, 0, "{name} batch 0");
        assert_eq!(b1, mat_stride_sym, "{name} batch 1 must equal exact 64-bit matrix_stride");
        assert!(b1 >= FOUR_GIB, "{name} batch 1 must not wrap below 4 GiB");
        assert_ne!(b1, b0, "{name} batch 1 must never wrap onto batch 0");
        assert_eq!(b2, mat_stride_sym * 2, "{name} batch 2 exact 64-bit stride");

        // Constant-folded K expression must produce identical 64-bit offsets without needing K in env.
        let env_b1_no_k = AddrEnv::new().with_n(n).with_batch(1).with_row(0).with_k_group(0);
        assert_eq!(off_fold.eval_u64(&env_b1_no_k).unwrap(), b1, "{name} folded batch 1");
    }

    // 2. Checked u64 overflow / underflow / div-by-zero / unbound param errors.
    let empty_env = AddrEnv::new();
    assert!(AddrExpr64::param(AddrParam::K).eval_u64(&empty_env).is_err());
    assert!(AddrExpr64::Const(u64::MAX).add(AddrExpr64::Const(1)).eval_u64(&empty_env).is_err());
    assert!(AddrExpr64::Const(0).sub(AddrExpr64::Const(1)).eval_u64(&empty_env).is_err());
    assert!(AddrExpr64::Const(u64::MAX).mul(AddrExpr64::Const(2)).eval_u64(&empty_env).is_err());
    assert!(AddrExpr64::Const(10).div(AddrExpr64::Const(0)).eval_u64(&empty_env).is_err());
    assert!(AddrExpr64::Const(10).rem(AddrExpr64::Const(0)).eval_u64(&empty_env).is_err());
    assert!(AddrExpr64::Const(u64::MAX).align_up(16).eval_u64(&empty_env).is_err());
    assert!(AddrExpr64::Const(1u64 << 63).shl(1).eval_u64(&empty_env).is_err());
    assert!(AddrExpr64::Const(1).shl(64).eval_u64(&empty_env).is_err());
    assert!(AddrExpr64::Const(1).shr(64).eval_u64(&empty_env).is_err());

    // Ensure simplify() preserves overflowable expressions without panicking so eval_u64 reports Err.
    let overflow_mul = AddrExpr64::Const(u64::MAX).mul(AddrExpr64::Const(2)).simplify();
    assert!(overflow_mul.eval_u64(&empty_env).is_err());
}

#[test]
fn physical_address_plan_external_2d_grid_exact_sentinel_witness() {
    use seismic_lang::registry::RepresentationKind;

    // 1. Exact spot-check for `gguf_f8_e4m3_e8m0_32x32` with N = K = 32:
    //    1024 code bytes (32 rows * 32 bytes/row) followed by 1 shared scale byte = 1025 bytes.
    let fmt32 = OperandFormat::from_registry_name("gguf_f8_e4m3_e8m0_32x32").unwrap();
    let RepresentationKind::External(ext32) = fmt32.kind() else {
        panic!("gguf_f8_e4m3_e8m0_32x32 must be External");
    };
    let plan32 = fmt32.physical_address_plan().unwrap();
    assert_eq!(plan32.plane_count(), 2);
    assert_eq!(plan32.tile_rows(), 32);
    assert_eq!(plan32.group_elems(), 32);

    assert_eq!(ext32.matrix_bytes(32, 32), Some(1025));
    assert_eq!(plan32.geometry().eval_matrix_stride_bytes(32, 32).unwrap(), 1025);
    assert_eq!(plan32.geometry().eval_row_stride_bytes(32).unwrap(), 32);
    assert_eq!(plan32.geometry().eval_matrix_plane_byte_offset(32, 32, 0).unwrap(), 0);
    assert_eq!(plan32.geometry().eval_matrix_plane_byte_offset(32, 32, 1).unwrap(), 1024);
    assert_eq!(plan32.geometry().eval_matrix_plane_byte_len(32, 32, 0).unwrap(), 1024);
    assert_eq!(plan32.geometry().eval_matrix_plane_byte_len(32, 32, 1).unwrap(), 1);

    let env_r1 = AddrEnv::new()
        .with_n(32)
        .with_k(32)
        .with_batch(0)
        .with_row(1)
        .with_k_group(0);
    let row1_code = plan32
        .tile_and_lane_byte_offset(
            AddrExpr64::param(AddrParam::Batch),
            AddrExpr64::param(AddrParam::Row),
            AddrExpr64::param(AddrParam::KGroup),
            0,
        )
        .unwrap();
    let row1_scale = plan32
        .tile_and_lane_byte_offset(
            AddrExpr64::param(AddrParam::Batch),
            AddrExpr64::param(AddrParam::Row),
            AddrExpr64::param(AddrParam::KGroup),
            1,
        )
        .unwrap();
    assert_eq!(row1_code.eval_u64(&env_r1).unwrap(), 32);
    assert_eq!(row1_scale.eval_u64(&env_r1).unwrap(), 1024);

    // 2. Independent sentinel-byte witness across all registered 2D grid formats and
    //    both tile-multiple and non-tile-multiple (N, K) shapes.
    let grid_cases: &[(&str, &[(u64, u64)])] = &[
        ("gguf_f8_e4m3_e8m0_32x32", &[(32, 32), (35, 96), (64, 64)]),
        ("gguf_f8_e4m3_e8m0_1x32", &[(1, 32), (17, 96)]),
        ("gguf_f8_e4m3_f32_128x128", &[(128, 128), (130, 256)]),
    ];

    for &(name, shapes) in grid_cases {
        let fmt = OperandFormat::from_registry_name(name).unwrap();
        let RepresentationKind::External(ext) = fmt.kind() else {
            panic!("{name} must be External");
        };
        let planes = ext.planes.expect("grid format must have GridPlanes");
        let code_bytes = u64::from(ext.code_bytes());
        let scale_bytes = u64::from(planes.scale_bytes);
        let sym_plan = fmt.physical_address_plan().unwrap();
        assert_eq!(sym_plan.plane_count(), 2, "{name}");

        for &(n, k) in shapes {
            let expected_mat_bytes = ext.matrix_bytes(n, k).unwrap();
            let const_plan = sym_plan.simplify_for_const_k(k);
            assert_eq!(
                sym_plan.geometry().eval_matrix_stride_bytes(n, k).unwrap(),
                expected_mat_bytes,
                "{name} [{n}, {k}] sym matrix_bytes"
            );
            assert_eq!(
                const_plan
                    .geometry()
                    .matrix_stride_bytes
                    .eval_u64(&AddrEnv::new().with_n(n))
                    .unwrap(),
                expected_mat_bytes,
                "{name} [{n}, {k}] const_k matrix_bytes"
            );

            // Fill a 2-batch buffer with distinct sentinel bytes indexed via
            // `ExternalPacketLayout::packet_pieces` as independent oracle.
            let batches = 2u64;
            let mut buf = vec![0u8; (batches * expected_mat_bytes) as usize];
            let row_packets = k.div_ceil(u64::from(ext.logical_group));
            for batch in 0..batches {
                let mat_base = batch * expected_mat_bytes;
                for row in 0..n {
                    for pkt in 0..row_packets {
                        let pieces = ext.packet_pieces(n, k, row, pkt);
                        let code_sentinel =
                            ((batch * 131 + row * 17 + pkt * 7 + 1) & 0xFF) as u8;
                        buf[(mat_base + pieces.codes) as usize] = code_sentinel;
                        let tile_r = row / u64::from(planes.tile[0]);
                        let tile_c = (pkt * u64::from(ext.logical_group))
                            / u64::from(planes.tile[1]);
                        let scale_sentinel =
                            ((batch * 97 + tile_r * 29 + tile_c * 11 + 3) & 0xFF) as u8;
                        let scale_off = pieces.scale.unwrap();
                        for b in 0..scale_bytes {
                            buf[(mat_base + scale_off + b) as usize] =
                                scale_sentinel.wrapping_add(b as u8);
                        }
                    }
                }
            }

            let sym_code = sym_plan
                .tile_and_lane_byte_offset(
                    AddrExpr64::param(AddrParam::Batch),
                    AddrExpr64::param(AddrParam::Row),
                    AddrExpr64::param(AddrParam::KGroup),
                    0,
                )
                .unwrap();
            let sym_scale = sym_plan
                .tile_and_lane_byte_offset(
                    AddrExpr64::param(AddrParam::Batch),
                    AddrExpr64::param(AddrParam::Row),
                    AddrExpr64::param(AddrParam::KGroup),
                    1,
                )
                .unwrap();
            let fold_code = const_plan
                .tile_and_lane_byte_offset(
                    AddrExpr64::param(AddrParam::Batch),
                    AddrExpr64::param(AddrParam::Row),
                    AddrExpr64::param(AddrParam::KGroup),
                    0,
                )
                .unwrap();
            let fold_scale = const_plan
                .tile_and_lane_byte_offset(
                    AddrExpr64::param(AddrParam::Batch),
                    AddrExpr64::param(AddrParam::Row),
                    AddrExpr64::param(AddrParam::KGroup),
                    1,
                )
                .unwrap();

            for batch in 0..batches {
                let mat_base = batch * expected_mat_bytes;
                for row in [0, 1, n / 2, n - 1].into_iter().filter(|&r| r < n) {
                    for pkt in 0..row_packets {
                        let pieces = ext.packet_pieces(n, k, row, pkt);
                        let e_sym = AddrEnv::new()
                            .with_n(n)
                            .with_k(k)
                            .with_batch(batch)
                            .with_row(row)
                            .with_k_group(pkt);
                        let e_no_k = AddrEnv::new()
                            .with_n(n)
                            .with_batch(batch)
                            .with_row(row)
                            .with_k_group(pkt);

                        let got_code_sym = sym_code.eval_u64(&e_sym).unwrap();
                        let got_code_fold = fold_code.eval_u64(&e_no_k).unwrap();
                        let got_scale_sym = sym_scale.eval_u64(&e_sym).unwrap();
                        let got_scale_fold = fold_scale.eval_u64(&e_no_k).unwrap();

                        assert_eq!(got_code_sym, mat_base + pieces.codes);
                        assert_eq!(got_code_fold, mat_base + pieces.codes);
                        assert_eq!(got_scale_sym, mat_base + pieces.scale.unwrap());
                        assert_eq!(got_scale_fold, mat_base + pieces.scale.unwrap());

                        // Verify sentinel bytes directly in the witness buffer.
                        let expected_code_sentinel =
                            ((batch * 131 + row * 17 + pkt * 7 + 1) & 0xFF) as u8;
                        assert_eq!(buf[got_code_sym as usize], expected_code_sentinel);
                        assert!(got_code_sym + code_bytes <= (batch + 1) * expected_mat_bytes);
                        let tile_r = row / u64::from(planes.tile[0]);
                        let tile_c = (pkt * u64::from(ext.logical_group))
                            / u64::from(planes.tile[1]);
                        let expected_scale_sentinel =
                            ((batch * 97 + tile_r * 29 + tile_c * 11 + 3) & 0xFF) as u8;
                        assert_eq!(buf[got_scale_sym as usize], expected_scale_sentinel);
                        assert!(got_scale_sym + scale_bytes <= (batch + 1) * expected_mat_bytes);
                    }
                }
            }
        }
    }
}

#[test]
fn addr_expr64_observational_equivalence_and_fail_closed_zero_divisor() {
    let empty_env = AddrEnv::new();
    let overflow_add = AddrExpr64::Const(u64::MAX).add(AddrExpr64::Const(1));

    // 1. `0 * (u64::MAX + 1)` and `(u64::MAX + 1) * 0` MUST fail BOTH before and after simplify().
    let zero_times_ovf = AddrExpr64::Const(0).mul(overflow_add.clone());
    assert!(zero_times_ovf.eval_u64(&empty_env).is_err());
    assert!(zero_times_ovf.simplify().eval_u64(&empty_env).is_err());

    let ovf_times_zero = overflow_add.clone().mul(AddrExpr64::Const(0));
    assert!(ovf_times_zero.eval_u64(&empty_env).is_err());
    assert!(ovf_times_zero.simplify().eval_u64(&empty_env).is_err());

    let ovf_mul_const_zero = overflow_add.clone().mul_const(0);
    assert!(ovf_mul_const_zero.eval_u64(&empty_env).is_err());
    assert!(ovf_mul_const_zero.simplify().eval_u64(&empty_env).is_err());

    // 2. `(u64::MAX + 1) % 1` MUST also fail BOTH before and after simplify().
    let ovf_rem_one = overflow_add.clone().rem(AddrExpr64::Const(1));
    assert!(ovf_rem_one.eval_u64(&empty_env).is_err());
    assert!(ovf_rem_one.simplify().eval_u64(&empty_env).is_err());

    let ovf_rem_const_one = overflow_add.clone().rem_const(1);
    assert!(ovf_rem_const_one.eval_u64(&empty_env).is_err());
    assert!(ovf_rem_const_one.simplify().eval_u64(&empty_env).is_err());

    // 3. Valid leaves (`Const`, `Param`) and folded constants STILL fold `0 * x -> 0`.
    assert_eq!(
        AddrExpr64::Const(0)
            .mul(AddrExpr64::param(AddrParam::Row))
            .simplify(),
        AddrExpr64::Const(0)
    );
    assert_eq!(
        AddrExpr64::Const(0)
            .mul(AddrExpr64::Const(1).add(AddrExpr64::Const(2)))
            .simplify(),
        AddrExpr64::Const(0)
    );

    // 4. `ceil_div_const(0)` fails closed: `try_ceil_div_const(0)` returns Err and
    //    `ceil_div_const(0)` panics (NEVER silently returns its input!).
    assert!(AddrExpr64::Const(64).try_ceil_div_const(0).is_err());
    let panic_res = std::panic::catch_unwind(|| AddrExpr64::Const(64).ceil_div_const(0));
    assert!(panic_res.is_err(), "ceil_div_const(0) must panic");

    // 5. `align_up(0)` also fails closed BOTH before and after simplify().
    let align_zero = AddrExpr64::Const(64).align_up(0);
    assert!(align_zero.eval_u64(&empty_env).is_err());
    assert!(align_zero.simplify().eval_u64(&empty_env).is_err());
}

#[test]
fn bound_physical_view_pitched_broadcast_indirect_and_slab_64bit_composition() {
    const FOUR_GIB: u64 = 0x1_0000_0000;

    // 1. Pitched dense view with > 4 GiB batch stride and non-contiguous row stride.
    let f16_plan = OperandFormat::from_registry_name("f16")
        .unwrap()
        .physical_address_plan()
        .unwrap();
    let pitched = f16_plan
        .clone()
        .bind(BoundViewOrigin::Pitched {
            byte_offset: 512,
            row_stride_bytes: 256,
            batch_stride_bytes: FOUR_GIB + 4096,
        })
        .unwrap();
    let addr = pitched
        .resolve_tile_and_lane(
            AddrExpr64::param(AddrParam::Batch),
            AddrExpr64::param(AddrParam::Row),
            AddrExpr64::param(AddrParam::KGroup),
            0,
        )
        .unwrap();
    assert!(addr.table_index.is_none());
    let env = AddrEnv::new().with_batch(2).with_row(3).with_k_group(5);
    assert_eq!(
        addr.byte_offset.eval_u64(&env).unwrap(),
        512 + 2 * (FOUR_GIB + 4096) + 3 * 256 + 5 * 2
    );

    // 2. Broadcast dense view (row_stride_bytes = 0, batch_stride_bytes = 0).
    let broadcast = f16_plan
        .bind(BoundViewOrigin::Pitched {
            byte_offset: 128,
            row_stride_bytes: 0,
            batch_stride_bytes: 0,
        })
        .unwrap();
    let b_addr = broadcast
        .resolve_tile_and_lane(
            AddrExpr64::param(AddrParam::Batch),
            AddrExpr64::param(AddrParam::Row),
            AddrExpr64::param(AddrParam::KGroup),
            0,
        )
        .unwrap();
    // Both batch and row strides are 0 so they fold away; only KGroup matters!
    let env_k_only = AddrEnv::new().with_k_group(7);
    assert_eq!(b_addr.byte_offset.eval_u64(&env_k_only).unwrap(), 128 + 7 * 2);

    // 3. Pitched MUST fail closed on tiled PackedRows and 2D ExternalGrid layouts.
    let mma_plan = OperandFormat::from_registry_name("nvfp4g16a4@mma16")
        .unwrap()
        .physical_address_plan()
        .unwrap();
    assert!(mma_plan
        .clone()
        .bind(BoundViewOrigin::Pitched {
            byte_offset: 0,
            row_stride_bytes: 64,
            batch_stride_bytes: 1024,
        })
        .is_err());

    let grid_plan = OperandFormat::from_registry_name("gguf_f8_e4m3_e8m0_32x32")
        .unwrap()
        .physical_address_plan()
        .unwrap();
    assert!(grid_plan
        .clone()
        .bind(BoundViewOrigin::Pitched {
            byte_offset: 0,
            row_stride_bytes: 64,
            batch_stride_bytes: 1024,
        })
        .is_err());

    // 4. Contiguous offset view on PackedRows (`@mma16`) with > 4 GiB base offset.
    let contig_mma = mma_plan
        .clone()
        .bind(BoundViewOrigin::Contiguous {
            byte_offset: FOUR_GIB + 64,
        })
        .unwrap();
    let raw_lane = mma_plan
        .mma16_code_lane_byte_offset(
            AddrExpr64::Const(0),
            AddrExpr64::Const(1),
            AddrExpr64::Const(2),
            AddrExpr64::Const(5),
            0,
        )
        .unwrap();
    let bound_lane = contig_mma
        .resolve_mma16_code_lane(
            AddrExpr64::Const(0),
            AddrExpr64::Const(1),
            AddrExpr64::Const(2),
            AddrExpr64::Const(5),
            0,
        )
        .unwrap();
    let env_k = AddrEnv::new().with_k(256);
    assert!(bound_lane.table_index.is_none());
    assert_eq!(
        bound_lane.byte_offset.eval_u64(&env_k).unwrap(),
        FOUR_GIB + 64 + raw_lane.eval_u64(&env_k).unwrap()
    );

    // 5. IndirectRecordTable on `@mma16`: resolves table index from Batch and
    //    within-record byte offset at batch = 0 (no N required!).
    let indirect = mma_plan
        .clone()
        .bind(BoundViewOrigin::IndirectRecordTable {
            table_index_expr: AddrExpr64::param(AddrParam::Batch)
                .mul_const(2)
                .add(AddrExpr64::Const(1)),
        })
        .unwrap();
    let ind_addr = indirect
        .resolve_mma16_code_lane(
            AddrExpr64::param(AddrParam::Batch),
            AddrExpr64::Const(1),
            AddrExpr64::Const(2),
            AddrExpr64::Const(5),
            0,
        )
        .unwrap();
    let env_bk = AddrEnv::new().with_batch(3).with_k(256);
    assert_eq!(ind_addr.table_index.unwrap().eval_u64(&env_bk).unwrap(), 7);
    assert_eq!(
        ind_addr.byte_offset.eval_u64(&env_bk).unwrap(),
        raw_lane.eval_u64(&env_k).unwrap()
    );

    // 6. SlabTable on `@mma16` (tile_rows = 16) and `gguf_f8_e4m3_e8m0_32x32` (tile_rows = 32):
    //    fails closed on slab_rows = 0 or non-multiple of tile_rows.
    assert!(mma_plan
        .clone()
        .bind(BoundViewOrigin::SlabTable { slab_rows: 0 })
        .is_err());
    assert!(mma_plan
        .clone()
        .bind(BoundViewOrigin::SlabTable { slab_rows: 24 })
        .is_err());

    let slab_mma = mma_plan
        .clone()
        .bind(BoundViewOrigin::SlabTable { slab_rows: 32 })
        .unwrap();
    // tile_idx = 3 with slab_rows = 32 (2 tiles/slab) -> slab_idx = 1, tile_in_slab = 1.
    let slab_lane = slab_mma
        .resolve_mma16_code_lane(
            AddrExpr64::Const(0),
            AddrExpr64::Const(3),
            AddrExpr64::Const(2),
            AddrExpr64::Const(5),
            0,
        )
        .unwrap();
    assert_eq!(slab_lane.table_index.unwrap().eval_u64(&env_k).unwrap(), 1);
    assert_eq!(
        slab_lane.byte_offset.eval_u64(&env_k).unwrap(),
        raw_lane.eval_u64(&env_k).unwrap()
    );

    // SlabTable on 2D ExternalGrid (`slab_rows = 32`, `K = 32`):
    // row = 33 -> slab_idx = 1, row_in_slab = 1 -> code offset = 32, scale offset = 1024.
    let slab_grid = grid_plan
        .bind(BoundViewOrigin::SlabTable { slab_rows: 32 })
        .unwrap();
    let sg_code = slab_grid
        .resolve_tile_and_lane(
            AddrExpr64::Const(0),
            AddrExpr64::Const(33),
            AddrExpr64::Const(0),
            0,
        )
        .unwrap();
    let sg_scale = slab_grid
        .resolve_tile_and_lane(
            AddrExpr64::Const(0),
            AddrExpr64::Const(33),
            AddrExpr64::Const(0),
            1,
        )
        .unwrap();
    let env_k32 = AddrEnv::new().with_k(32);
    assert_eq!(sg_code.table_index.unwrap().eval_u64(&env_k32).unwrap(), 1);
    assert_eq!(sg_code.byte_offset.eval_u64(&env_k32).unwrap(), 32);
    assert_eq!(sg_scale.table_index.unwrap().eval_u64(&env_k32).unwrap(), 1);
    assert_eq!(sg_scale.byte_offset.eval_u64(&env_k32).unwrap(), 1024);
}

#[test]
fn batched_nvfp4g16_rows32_and_slab_table_never_alias_padding() {
    // Batched `nvfp4g16@rows32` with shape [B=2, N=1, K=32]:
    // `tile_rows = 32`, so each batch slice occupies `stored_rows = align_up(1, 32) = 32` rows
    // (row 0 live + rows 1..32 tile padding). Batch slice 1 MUST advance by the full per-matrix
    // byte footprint and never alias batch slice 0's padding rows.
    let fmt = OperandFormat::from_registry_name("nvfp4g16@rows32").unwrap();
    let plan = PhysicalAddressPlan::from_format(&fmt).unwrap();
    let (b_dim, n_dim, k_dim) = (2u64, 1u64, 32u64);
    let env_nk = AddrEnv::new().with_n(n_dim).with_k(k_dim);

    assert_eq!(plan.tile_rows(), 32);
    let row_groups = plan.geometry().eval_row_groups(k_dim).unwrap();
    let row_stride = plan.geometry().eval_row_stride_bytes(k_dim).unwrap();
    let matrix_stride = plan.geometry().eval_matrix_stride_bytes(n_dim, k_dim).unwrap();
    assert_eq!(matrix_stride, 32 * row_stride);

    // 1. Contiguous batched buffer filled with sentinel witness 0xA5.
    const SENTINEL: u8 = 0xA5;
    let mut buf = vec![SENTINEL; (b_dim * matrix_stride) as usize];
    let contig = plan
        .clone()
        .bind(BoundViewOrigin::Contiguous { byte_offset: 0 })
        .unwrap();

    // Write distinct 4-bit code payloads and scale bytes for batch 0 vs batch 1 (row 0).
    let mut b0_written = std::collections::HashSet::new();
    let mut b1_written = std::collections::HashSet::new();
    for batch in 0..b_dim {
        let env_b = env_nk.with_batch(batch);
        // Plane 0: codes (4-bit nibbles, K=32).
        for col in 0..k_dim {
            let (addr, bit_shift) = contig
                .resolve_code_element(
                    AddrExpr64::param(AddrParam::Batch),
                    AddrExpr64::Const(0),
                    AddrExpr64::Const(col),
                    0,
                )
                .unwrap();
            assert!(addr.table_index.is_none());
            let byte_off = addr.byte_offset.eval_u64(&env_b).unwrap() as usize;
            let shift = bit_shift.eval_u64(&env_b).unwrap() as u8;
            let nibble: u8 = if batch == 0 {
                ((col + 1) & 0x0F) as u8
            } else {
                (((col * 3) + 5) & 0x0F) as u8
            };
            if batch == 0 {
                assert!(byte_off < matrix_stride as usize);
                if b0_written.insert(byte_off) {
                    buf[byte_off] = 0;
                }
            } else {
                assert!(
                    byte_off >= matrix_stride as usize,
                    "batch 1 code byte_off {byte_off} aliased batch 0 footprint [0..{matrix_stride})"
                );
                if b1_written.insert(byte_off) {
                    buf[byte_off] = 0;
                }
            }
            buf[byte_off] |= nibble << shift;
        }
        // Plane 1: scales (`0..row_groups` packets for K=32).
        for grp in 0..row_groups {
            let addr = contig
                .resolve_tile_and_lane(
                    AddrExpr64::param(AddrParam::Batch),
                    AddrExpr64::Const(0),
                    AddrExpr64::Const(grp),
                    1,
                )
                .unwrap();
            let byte_off = addr.byte_offset.eval_u64(&env_b).unwrap() as usize;
            let scale_byte: u8 = if batch == 0 {
                0x30 + grp as u8
            } else {
                0x70 + grp as u8
            };
            if batch == 0 {
                assert!(byte_off < matrix_stride as usize);
                b0_written.insert(byte_off);
            } else {
                assert!(
                    byte_off >= matrix_stride as usize,
                    "batch 1 scale byte_off {byte_off} aliased batch 0 footprint [0..{matrix_stride})"
                );
                b1_written.insert(byte_off);
            }
            buf[byte_off] = scale_byte;
        }
    }

    // Verify batch 0's padding rows (rows 1..32) still hold the untouched sentinel witness.
    for pad_row in 1..32u64 {
        for col in 0..k_dim {
            let (addr, _) = contig
                .resolve_code_element(
                    AddrExpr64::Const(0),
                    AddrExpr64::Const(pad_row),
                    AddrExpr64::Const(col),
                    0,
                )
                .unwrap();
            let off = addr.byte_offset.eval_u64(&env_nk).unwrap() as usize;
            assert!(
                !b1_written.contains(&off),
                "batch 1 aliased batch 0 padding row {pad_row} at byte {off}"
            );
            assert_eq!(
                buf[off], SENTINEL,
                "batch 0 padding row {pad_row} code byte {off} was clobbered"
            );
        }
        for grp in 0..row_groups {
            let addr = contig
                .resolve_tile_and_lane(
                    AddrExpr64::Const(0),
                    AddrExpr64::Const(pad_row),
                    AddrExpr64::Const(grp),
                    1,
                )
                .unwrap();
            let off = addr.byte_offset.eval_u64(&env_nk).unwrap() as usize;
            assert_eq!(
                buf[off], SENTINEL,
                "batch 0 padding row {pad_row} scale byte {off} was clobbered"
            );
        }
    }

    // Read back distinct payloads for batch 0 and batch 1 and verify exact round-trip.
    for batch in 0..b_dim {
        let env_b = env_nk.with_batch(batch);
        for col in 0..k_dim {
            let (addr, bit_shift) = contig
                .resolve_code_element(
                    AddrExpr64::param(AddrParam::Batch),
                    AddrExpr64::Const(0),
                    AddrExpr64::Const(col),
                    0,
                )
                .unwrap();
            let byte_off = addr.byte_offset.eval_u64(&env_b).unwrap() as usize;
            let shift = bit_shift.eval_u64(&env_b).unwrap() as u8;
            let expected: u8 = if batch == 0 {
                ((col + 1) & 0x0F) as u8
            } else {
                (((col * 3) + 5) & 0x0F) as u8
            };
            assert_eq!((buf[byte_off] >> shift) & 0x0F, expected);
        }
        for grp in 0..row_groups {
            let addr = contig
                .resolve_tile_and_lane(
                    AddrExpr64::param(AddrParam::Batch),
                    AddrExpr64::Const(0),
                    AddrExpr64::Const(grp),
                    1,
                )
                .unwrap();
            let byte_off = addr.byte_offset.eval_u64(&env_b).unwrap() as usize;
            let expected: u8 = if batch == 0 {
                0x30 + grp as u8
            } else {
                0x70 + grp as u8
            };
            assert_eq!(buf[byte_off], expected);
        }
    }

    // 2. SlabTable on batched `nvfp4g16@rows32` [B=2, N=1, K=32] (`slab_rows = 32` and `64`):
    //    batch 0 uses slab 0, batch 1 advances cleanly to slab 1 (never aliasing slab 0).
    for slab_rows in [32u64, 64u64] {
        let slab_view = plan
            .clone()
            .bind(BoundViewOrigin::SlabTable { slab_rows })
            .unwrap();
        let (b0_code, _) = slab_view
            .resolve_code_element(
                AddrExpr64::param(AddrParam::Batch),
                AddrExpr64::Const(0),
                AddrExpr64::Const(0),
                0,
            )
            .unwrap();
        let b0_scale = slab_view
            .resolve_tile_and_lane(
                AddrExpr64::param(AddrParam::Batch),
                AddrExpr64::Const(0),
                AddrExpr64::Const(0),
                1,
            )
            .unwrap();
        assert_eq!(
            b0_code
                .table_index
                .as_ref()
                .unwrap()
                .eval_u64(&env_nk.with_batch(0))
                .unwrap(),
            0
        );
        assert_eq!(
            b0_code
                .table_index
                .as_ref()
                .unwrap()
                .eval_u64(&env_nk.with_batch(1))
                .unwrap(),
            1
        );
        assert_eq!(
            b0_scale
                .table_index
                .as_ref()
                .unwrap()
                .eval_u64(&env_nk.with_batch(1))
                .unwrap(),
            1
        );
    }

    // 3. SlabTable on batched 2D ExternalGrid [B=2, N=33, K=32] (`slab_rows = 32`):
    //    each matrix spans ceil_div(33, 32) = 2 slabs -> batch 0: slabs 0..2, batch 1: slabs 2..4.
    let grid_fmt = OperandFormat::from_registry_name("gguf_f8_e4m3_e8m0_32x32").unwrap();
    let grid_slab = PhysicalAddressPlan::from_format(&grid_fmt)
        .unwrap()
        .bind(BoundViewOrigin::SlabTable { slab_rows: 32 })
        .unwrap();
    let env_grid = AddrEnv::new().with_n(33).with_k(32);
    let g_b0_r32 = grid_slab
        .resolve_tile_and_lane(
            AddrExpr64::param(AddrParam::Batch),
            AddrExpr64::Const(32),
            AddrExpr64::Const(0),
            1,
        )
        .unwrap();
    let g_b1_r0 = grid_slab
        .resolve_tile_and_lane(
            AddrExpr64::param(AddrParam::Batch),
            AddrExpr64::Const(0),
            AddrExpr64::Const(0),
            1,
        )
        .unwrap();
    assert_eq!(
        g_b0_r32
            .table_index
            .unwrap()
            .eval_u64(&env_grid.with_batch(0))
            .unwrap(),
        1
    );
    assert_eq!(
        g_b1_r0
            .table_index
            .unwrap()
            .eval_u64(&env_grid.with_batch(1))
            .unwrap(),
        2
    );
    assert_eq!(
        g_b1_r0
            .byte_offset
            .eval_u64(&env_grid.with_batch(1))
            .unwrap(),
        1024
    );
}

#[test]
fn derive_metal_recipes_emits_nax_32x32_dense_f16_bf16_by_hardware_capability() {
    let f16 = OperandFormat::from_registry_name("f16").unwrap();
    let bf16 = OperandFormat::from_registry_name("bf16").unwrap();
    let f32_fmt = OperandFormat::from_registry_name("f32").unwrap();

    let nax_f16 = MatrixAtomSpec::new_dense(
        32,
        32,
        32,
        MatrixElem::F16,
        MatrixElem::F16,
        MatrixElem::F32,
        MatrixAtomScope::Subgroup,
        Some(32),
        MatrixLayoutTransparency::OpaqueCooperative,
    );
    let nax_bf16 = MatrixAtomSpec {
        a: MatrixElem::BF16,
        b: MatrixElem::BF16,
        ..nax_f16.clone()
    };

    // Emitted unconditionally across batch_m (e.g. M=1 and M=64) when gpu_family >= 10 || has_nax_int8.
    for (gpu_family, has_nax_int8) in [(10u32, false), (9u32, true), (11u32, true)] {
        for batch_m in [1u32, 64] {
            let caps = TargetCapabilities::from_backend(
                BackendTarget::Metal {
                    gpu_family,
                    has_simdgroup_matrix: true,
                    has_nax_int8,
                    has_bf16: true,
                },
                batch_m,
            );
            let f16_recs = derive_recipes(&f16, caps.clone());
            assert!(
                f16_recs.iter().any(|r| {
                    r.mma() == Some(&nax_f16)
                        && r.view() == OperandView::DirectNative(MatrixElem::F16)
                        && r.placement() == DecodePlacement::SharedTile
                        && !r.bind_requirements()
                            .iter()
                            .any(|req| matches!(req, BindRequirement::AlignedPageBytes(_)))
                }),
                "gpu_family={gpu_family} has_nax_int8={has_nax_int8} batch_m={batch_m}: must emit Metal NAX 32x32x32 F16 recipe"
            );
            let bf16_recs = derive_recipes(&bf16, caps.clone());
            assert!(
                bf16_recs.iter().any(|r| r.mma() == Some(&nax_bf16)),
                "gpu_family={gpu_family} has_nax_int8={has_nax_int8} batch_m={batch_m}: must emit Metal NAX 32x32x32 BF16 recipe"
            );
            let f32_recs = derive_recipes(&f32_fmt, caps);
            assert!(
                f32_recs.iter().all(|r| r.mma().is_none_or(|m| m.m < 32)),
                "dense F32 must not emit 32x32 NAX recipe"
            );
        }
    }

    // Not emitted on older Metal families without NAX.
    let legacy_metal = TargetCapabilities::from_backend(
        BackendTarget::Metal {
            gpu_family: 9,
            has_simdgroup_matrix: true,
            has_nax_int8: false,
            has_bf16: true,
        },
        64,
    );
    assert!(
        derive_recipes(&f16, legacy_metal)
            .iter()
            .all(|r| r.mma().is_none_or(|m| m.m < 32)),
        "gpu_family=9 without has_nax_int8 must not emit Metal NAX 32x32x32 recipe"
    );
}

#[test]
fn as40_mma16_paired_tile_factor_span_matches_canonical_addressing() {
    use seismic_lang::registry::{RepresentationKind, RowPlaneContent};

    for fmt_name in ["q4k@mma16", "q6k@mma16", "q5k@mma16", "q3k@mma16", "q2k@mma16"] {
        let fmt = OperandFormat::from_registry_name(fmt_name)
            .unwrap_or_else(|e| panic!("load {fmt_name}: {e}"));
        let plan = PhysicalAddressPlan::from_format(&fmt).expect("plan");
        let view = BoundPhysicalView::new(
            plan.clone(),
            BoundViewOrigin::Contiguous { byte_offset: 64 },
        )
        .expect("contiguous view");

        let RepresentationKind::PackedRows(row_layout) = fmt.kind() else {
            panic!("expected PackedRows for {fmt_name}");
        };
        let tf_planes: Vec<(usize, u32)> = row_layout
            .planes
            .iter()
            .enumerate()
            .filter_map(|(idx, p)| match p.content {
                RowPlaneContent::TileFactors { .. } => Some((idx, p.bytes_per_group)),
                _ => None,
            })
            .collect();
        assert!(
            !tf_planes.is_empty(),
            "{fmt_name} must have at least one TileFactors plane"
        );

        for (plane_idx, bpg) in tf_planes {
            // Valid `pairs` dividing `half_tile = 8`: 1, 2, 4, 8.
            for pairs in [1usize, 2, 4, 8] {
                let span = view
                    .mma16_paired_tile_factor_span(plane_idx, 8, pairs)
                    .expect("span call")
                    .expect("eligible TileFactors paired span");
                assert_eq!(span.bytes_per_group, bpg);
                assert_eq!(span.readable_span_bytes, (2 * pairs as u32) * bpg);
                assert_eq!(span.k_group_stride_bytes, 16 * bpg);
                assert_eq!(span.row_byte_deltas.len(), 2 * pairs);

                // Verify bit-exact parity with `tile_and_lane_byte_offset` across
                // multiple tiles, aligned `pair_base`s, and K-groups.
                let k = 512u64;
                for tile_idx in [0u64, 1, 3] {
                    for warp_id in 0..(8 / pairs as u64) {
                        let pair_base = tile_idx * 16 + warp_id * pairs as u64;
                        for k_group in [0u64, 1] {
                            let env_base = AddrEnv::new()
                                .with_k(k)
                                .with_n(64)
                                .with_row(pair_base)
                                .with_k_group(k_group);
                            let base_off = plan
                                .tile_and_lane_byte_offset(
                                    AddrExpr64::Const(0),
                                    AddrExpr64::param(AddrParam::Row),
                                    AddrExpr64::param(AddrParam::KGroup),
                                    plane_idx,
                                )
                                .unwrap()
                                .eval_u64(&env_base)
                                .unwrap();
                            for r in 0..(2 * pairs) {
                                let logical_row = if r < pairs {
                                    pair_base + r as u64
                                } else {
                                    pair_base + 8 + (r - pairs) as u64
                                };
                                let env_r = AddrEnv::new()
                                    .with_k(k)
                                    .with_n(64)
                                    .with_row(logical_row)
                                    .with_k_group(k_group);
                                let want_off = plan
                                    .tile_and_lane_byte_offset(
                                        AddrExpr64::Const(0),
                                        AddrExpr64::param(AddrParam::Row),
                                        AddrExpr64::param(AddrParam::KGroup),
                                        plane_idx,
                                    )
                                    .unwrap()
                                    .eval_u64(&env_r)
                                    .unwrap();
                                assert_eq!(
                                    base_off + u64::from(span.row_byte_deltas[r]),
                                    want_off,
                                    "{fmt_name} plane={plane_idx} pairs={pairs} tile={tile_idx} warp={warp_id} k_group={k_group} r={r}"
                                );
                                assert!(
                                    span.row_byte_deltas[r] + bpg <= span.readable_span_bytes,
                                    "delta must stay within readable_span_bytes"
                                );
                            }
                        }
                    }
                }
            }

            // Incompatible `half_tile` or non-dividing `pairs` must be rejected (`Ok(None)`).
            assert_eq!(
                view.mma16_paired_tile_factor_span(plane_idx, 4, 2).unwrap(),
                None
            );
            assert_eq!(
                view.mma16_paired_tile_factor_span(plane_idx, 16, 2).unwrap(),
                None
            );
            assert_eq!(
                view.mma16_paired_tile_factor_span(plane_idx, 8, 0).unwrap(),
                None
            );
            assert_eq!(
                view.mma16_paired_tile_factor_span(plane_idx, 8, 3).unwrap(),
                None
            );
        }
    }

    // Non-@mma16 layout (`@rows16`) must return `Ok(None)`.
    let rows16 = OperandFormat::from_registry_name("q4k@rows16").expect("q4k@rows16");
    let rows16_plan = PhysicalAddressPlan::from_format(&rows16).expect("plan");
    assert_eq!(rows16_plan.mma16_paired_tile_factor_span(0, 8, 2).unwrap(), None);
}

#[test]
fn packed_and_gguf_plane_decoders_match_seismic_lang_interp_decode_values() {
    use seismic_lang::interp;
    use seismic_lang::registry;

    fn assert_matches_interp(actual: &[f32], expected_f64: &[f64], has_bias: bool, label: &str) {
        assert_eq!(actual.len(), expected_f64.len(), "{label}: length mismatch");
        let max_mag = expected_f64
            .iter()
            .map(|&v| v.abs() as f32)
            .fold(0.0f32, f32::max);
        for (i, (&a, &e_f64)) in actual.iter().zip(expected_f64.iter()).enumerate() {
            let e = e_f64 as f32;
            if a.is_nan() && e.is_nan() {
                continue;
            }
            if !has_bias {
                // Unbiased single-multiply formats match `interp::decode_values` bit-for-bit
                // (treating +0.0 and -0.0 as equal).
                if a == 0.0 && e == 0.0 {
                    continue;
                }
                assert_eq!(
                    a.to_bits(),
                    e.to_bits(),
                    "{label}[{i}]: actual={a} ({:#010x}) != interp={e} ({:#010x})",
                    a.to_bits(),
                    e.to_bits()
                );
            } else {
                // Biased formats compute `scale * q + bias` vs `interp`'s FMA `mul_add(scale, q, bias)`,
                // differing by at most 1 rounding of the product magnitude.
                let tol = 2e-6 * max_mag.max(1e-30);
                assert!(
                    (a - e).abs() <= tol,
                    "{label}[{i}]: actual={a} != interp={e} (diff={}, tol={tol})",
                    (a - e).abs()
                );
            }
        }
    }

    // 1. All GGUF external -> resident packed / packed_rows conversions:
    //    verify BOTH the destination packed decoder AND (when present) the GGUF external
    //    wire decoder match `seismic_lang::interp::decode_values`!
    let conversions: &[(&str, &str, bool)] = &[
        // (gguf_src, resident_dst, has_bias)
        ("gguf_mxfp4", "mxfp4g32", false),
        ("gguf_mxfp4", "mxfp4g32@rows16", false),
        ("gguf_mxfp4", "mxfp4g32@mma16", false),
        ("gguf_nvfp4", "nvfp4g16", false),
        ("gguf_nvfp4", "nvfp4g16a4", false),
        ("gguf_nvfp4", "nvfp4g16@rows16", false),
        ("gguf_nvfp4", "nvfp4g16a4@mma16", false),
        ("gguf_f8_e4m3_e8m0_1x32", "mxfp8g32", false),
        ("gguf_f8_e4m3_e8m0_1x32", "mxfp8g32a8", false),
        ("gguf_f8_e4m3_f32_128x128", "fp8g128", false),
        ("gguf_q8_0", "q8g32s", false),
        ("gguf_q8_0", "q8g32s@rows16", false),
        ("gguf_q4_0", "q4g32s", false),
        ("gguf_q4_1", "q4g32", true),
        ("gguf_q5_0", "q5g32s", false),
        ("gguf_q5_0", "q5g32s@rows16", false),
        ("gguf_q5_1", "q5g32", true),
        ("gguf_q5_1", "q5g32@rows16", true),
        ("gguf_q2_k", "q2k", true),
        ("gguf_q3_k", "q3k", false),
        ("gguf_q4_k", "q4k", true),
        ("gguf_q4_k", "q4k@rows16", true),
        ("gguf_q5_k", "q5k", true),
        ("gguf_q6_k", "q6k", false),
        ("gguf_q6_k", "q6k@mma16", false),
        ("gguf_iq4_nl", "iq4g32s", false),
        ("gguf_iq4_xs", "iq4xs", false),
        ("gguf_iq2_xs", "iq2xs", false),
        ("gguf_iq2_xxs", "iq2xxs", false),
        ("gguf_iq2_s", "iq2s", false),
        ("gguf_iq3_xxs", "iq3xxs", false),
        ("gguf_iq3_s", "iq3s", false),
        ("gguf_iq1_s", "iq1s", true),
        ("gguf_iq1_m", "iq1m", false),
        ("gguf_q1_0", "q1g128", false),
        ("gguf_q2_0", "q2g64", false),
        ("gguf_tq2_0", "q2g256", false),
    ];

    for (idx, &(src_name, dst_name, has_bias)) in conversions.iter().enumerate() {
        let src_fmt = OperandFormat::from_registry_name(src_name)
            .unwrap_or_else(|e| panic!("resolve {src_name}: {e}"));
        let dst_fmt = OperandFormat::from_registry_name(dst_name)
            .unwrap_or_else(|e| panic!("resolve {dst_name}: {e}"));

        // Packed / PackedRows formats must never carry shadowed GGUF Encoding.
        assert_eq!(
            dst_fmt.ggml(),
            None,
            "packed/packed_rows format '{dst_name}' must derive solely from seismic-lang registry"
        );
        assert!(
            dst_fmt.planes().is_some(),
            "packed/packed_rows format '{dst_name}' must have derived BlockPlaneLayout"
        );

        let conv = registry::representation_conversion(src_fmt.repr(), dst_fmt.repr())
            .unwrap_or_else(|| panic!("missing conversion {src_name} -> {dst_name}"));
        let rows = 3usize;
        let group_mult = match &conv.destination_layout {
            registry::ConversionLayout::Packet(_) => 2usize,
            registry::ConversionLayout::Rows(r) => r.group_multiple.max(1) as usize * 2,
        };
        let cols = (conv.source_layout.logical_group as usize) * group_mult;
        let shape = [rows, cols];
        let extents = [rows as u64, cols as u64];
        let src_byte_len = registry::canonical_bytes(src_fmt.repr(), &extents)
            .expect("canonical_bytes") as usize;
        let mut src_bytes = pseudo_random_bytes(0xC0DE_0001 + idx as u64, src_byte_len);
        conv.finite_source(&extents, &mut src_bytes);

        let dst_bytes = interp::repack(conv.id, &shape, &src_bytes)
            .unwrap_or_else(|| panic!("interp::repack({src_name} -> {dst_name})"));
        let interp_vals = interp::decode_values(dst_fmt.repr(), &shape, &dst_bytes)
            .unwrap_or_else(|e| panic!("interp::decode_values({dst_name}): {e}"));

        let mut dst_decoded = vec![0.0f32; rows * cols];
        dst_fmt
            .decode_stored_from_planes(&extents, &dst_bytes, &mut dst_decoded)
            .unwrap_or_else(|e| panic!("decode_stored_from_planes({dst_name}): {e}"));
        assert_matches_interp(&dst_decoded, &interp_vals, has_bias, dst_name);

        // External GGUF wire formats with `BlockPlaneLayout` must also match `interp::decode_values`.
        if src_fmt.planes().is_some() {
            let mut src_decoded = vec![0.0f32; rows * cols];
            src_fmt
                .decode_stored_from_planes(&extents, &src_bytes, &mut src_decoded)
                .unwrap_or_else(|e| panic!("decode_stored_from_planes({src_name}): {e}"));
            assert_matches_interp(&src_decoded, &interp_vals, has_bias, src_name);
        }
    }

    // 2. Direct packed representations without GGUF wire sources (`q4g64`, `q8g32`, `nvfp4_e2m1_block16`).
    for (idx, &(name, has_bias)) in [
        ("q4g64", true),
        ("q8g32", true),
        ("nvfp4_e2m1_block16", false),
    ]
    .iter()
    .enumerate()
    {
        let fmt = OperandFormat::from_registry_name(name).expect(name);
        let rows = 2usize;
        let cols = (fmt.elems_per_block() as usize) * 2;
        let shape = [rows, cols];
        let extents = [rows as u64, cols as u64];
        let total_bytes = rows * 2 * (fmt.bytes_per_block() as usize);
        let mut bytes = pseudo_random_bytes(0xD00D_0001 + idx as u64, total_bytes);
        // Keep all floats/scales finite (avoid NaN/Inf exponent bits).
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = if i % 2 == 1 { (*b & 0x3B) | 0x20 } else { *b & 0x7E };
        }
        let interp_vals = interp::decode_values(fmt.repr(), &shape, &bytes)
            .unwrap_or_else(|e| panic!("interp::decode_values({name}): {e}"));
        let mut decoded = vec![0.0f32; rows * cols];
        fmt.decode_stored_from_planes(&extents, &bytes, &mut decoded)
            .unwrap_or_else(|e| panic!("decode_stored_from_planes({name}): {e}"));
        assert_matches_interp(&decoded, &interp_vals, has_bias, name);
    }
}
