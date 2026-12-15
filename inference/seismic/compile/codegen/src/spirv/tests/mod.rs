//! Instruction decoding and Vulkan fixtures for emitter tests.

use super::*;

mod arithmetic;
mod memory;
mod mma;
mod target;

#[derive(Debug)]
struct DecodedInst {
    opcode: u16,
    operands: Vec<u32>,
}

fn decode_words(words: &[u32]) -> Vec<DecodedInst> {
    assert!(words.len() >= 5);
    assert_eq!(words[0], SPIRV_MAGIC);
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let hdr = words[i];
        let wc = (hdr >> 16) as usize;
        let opcode = (hdr & 0xFFFF) as u16;
        assert!(wc >= 1 && i + wc <= words.len());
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

fn has_extension(insts: &[DecodedInst], name: &str) -> bool {
    insts
        .iter()
        .any(|inst| inst.opcode == op::EXTENSION && decode_cstr(&inst.operands) == name)
}

fn has_execution_mode(insts: &[DecodedInst], mode: u32) -> bool {
    insts
        .iter()
        .any(|inst| inst.opcode == op::EXECUTION_MODE && inst.operands.get(1) == Some(&mode))
}

fn validate_with_spirv_val(module: &SpirvModule) {
    let env = if module.words[1] == SPIRV_VERSION_1_5 { "vulkan1.2" } else { "vulkan1.3" };
    if let Ok(mut child) = std::process::Command::new("spirv-val")
        .args(["--target-env", env, "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
    {
        use std::io::Write;
        let bytes = module.to_bytes();
        child.stdin.take().unwrap().write_all(&bytes).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "spirv-val --target-env {env} failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn collect_control_barriers(module: &SpirvModule) -> Vec<(u32, u32, u32)> {
    let insts = decode_words(&module.words);
    let const_u32: HashMap<u32, u32> = insts
        .iter()
        .filter(|i| i.opcode == op::CONSTANT && i.operands.len() == 3)
        .map(|i| (i.operands[1], i.operands[2]))
        .collect();
    insts
        .iter()
        .filter(|i| i.opcode == op::CONTROL_BARRIER)
        .map(|b| {
            (
                *const_u32.get(&b.operands[0]).expect("exec scope const"),
                *const_u32.get(&b.operands[1]).expect("mem scope const"),
                *const_u32.get(&b.operands[2]).expect("mem sem const"),
            )
        })
        .collect()
}

fn test_coop_mat_atom(
    a: MatrixElem,
    b: MatrixElem,
    acc: MatrixElem,
    saturating_accumulation: bool,
) -> MatrixAtomSpec {
    MatrixAtomSpec {
        m: 16,
        n: 16,
        k: 16,
        a,
        b,
        acc,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: None,
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::OpaqueCooperative,
        saturating_accumulation,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    }
}

fn test_vulkan_spec(
    storage: seismic_operand::recipe::StorageCapabilities,
    float_controls: FloatControlCapabilities,
    packed_dots: Vec<seismic_operand::recipe::PackedDotSpec>,
    matrix_atoms: Vec<MatrixAtomSpec>,
    subgroup: seismic_operand::recipe::SubgroupContract,
    max_smem_bytes_per_cta: u32,
    dialect_floor: DialectVersionFloor,
) -> DeviceSpec {
    use seismic_operand::{
        DeviceCapabilities, HardExecutionLimits, OnChipHierarchySpec, PhysicalIdentity, SubgroupOps,
    };

    DeviceSpec::try_new(
        PhysicalIdentity::Registry(1),
        DeviceCapabilities {
            subgroup,
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms,
            packed_dots,
            storage,
            float_controls,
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
            max_smem_bytes_per_cta,
            max_static_smem_bytes_per_cta: max_smem_bytes_per_cta,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 256,
            max_grid_dim: [65535, 65535, 65535],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll: false,
            max_subgroups_per_cta: None,
        },
        dialect_floor,
        OnChipHierarchySpec::default(),
    )
    .expect("valid test DeviceSpec")
}
