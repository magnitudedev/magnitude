//! Inspect the emitted SPIR-V and protocol graph on both wave sizes. Host
//! publication on Vulkan is ordered by a submission boundary. A consumer
//! may never spin on a host-visible word in an issued kernel.
#[path = "common/formation.rs"]
mod formation;

use magnitude_kernels::entries::*;
use seismic::{
    kernel::{DeviceSpec, KernelEntry, PreparedCompiledKernel, RowRegime, StagedBindings},
    BackendName, Element,
};
use seismic_schedule::planning::protocol::ProtocolOp;
use seismic_loop_ir::compute::to_loop_ir::RingActionKind;
use std::collections::HashMap;

fn check_memory_model(words: &[u32]) {
    assert_eq!(words[0], 0x07230203);
    let mut constants = HashMap::new();
    let mut model = false;
    let mut offset = 5;
    while offset < words.len() {
        let count = (words[offset] >> 16) as usize;
        assert!(count > 0);
        let inst = &words[offset..offset + count];
        match inst[0] & 0xffff {
            14 => {
                assert_eq!(inst[2], 3, "Vulkan memory model");
                model = true;
            }
            43 => {
                constants.insert(inst[2], inst[3]);
            }
            224 | 225 => {
                let semantics = constants[inst.last().unwrap()];
                // Device-memory barriers under the Vulkan memory model
                // must publish and/or make visible on the relevant side.
                if semantics & 0x40 != 0 {
                    if semantics & (0x8 | 0x4) != 0 {
                        assert_ne!(semantics & 0x2000, 0, "release lacks MakeAvailable");
                    }
                    if semantics & (0x8 | 0x2) != 0 {
                        assert_ne!(semantics & 0x4000, 0, "acquire lacks MakeVisible");
                    }
                }
            }
            _ => {}
        }
        offset += count;
    }
    assert!(model);
}

fn compile<E: KernelEntry>(
    target: &DeviceSpec,
    regime: RowRegime,
    setup: impl FnOnce(&mut StagedBindings),
) -> PreparedCompiledKernel {
    let mut b = formation::bindings::<E>();
    setup(&mut b);
    let prepared = formation::form::<E>(target, &b, regime);
    for kernel in prepared.lowered_kernels() {
        check_memory_model(kernel.payload.as_spirv_words().unwrap())
    }
    let protocol = prepared.protocol_graph();
    assert_eq!(protocol.topo_order.len(), protocol.nodes.len());
    prepared
}

fn weights(b: &mut StagedBindings, names: &[&str], repr: &str) {
    let id = Element::named(repr)
        .unwrap_or_else(|| panic!("{repr}"))
        .id();
    for &name in names {
        *b.reprs
            .get_mut(name)
            .unwrap_or_else(|| panic!("missing {name}")) = id;
    }
}
fn present(b: &mut StagedBindings, names: &[&str]) {
    for &name in names {
        *b.optional_ports
            .get_mut(name)
            .unwrap_or_else(|| panic!("missing {name}")) = true;
    }
}

const CONVERSIONS: &[(&str, &str)] = &[
    ("gguf_q4_k", "q4k@rows16"),
    ("gguf_q3_k", "q3k@rows16"),
    ("gguf_iq3_xxs", "iq3xxs@rows16"),
    ("gguf_iq2_s", "iq2s@rows16"),
    ("gguf_iq1_m", "iq1m@rows16"),
    ("gguf_iq1_s", "iq1s@rows16"),
    ("gguf_q2_0", "q2g64@rows16"),
    ("gguf_nvfp4", "nvfp4g16a4@rows16"),
];

#[test]
fn vulkan_streaming_forms() {
    let target = formation::floor(BackendName::Vulkan);
    for &(source, destination) in CONVERSIONS {
        compile::<repack_weight::Entry>(&target, RowRegime::General, |b| {
            weights(b, &["E"], source);
            weights(b, &["U"], destination);
        });
        for gated in [false, true] {
            let rounded = compile::<routed_round::Entry>(&target, RowRegime::General, |b| {
                weights(b, &["SG", "SU", "SD"], source);
                weights(b, &["U"], destination);
                if gated {
                    present(b, &["gate_dst"]);
                }
            });
            assert!(!rounded.channel_abis().is_empty());
            let launches = &rounded.dispatch_layout().launches;
            let find = |kind| launches.iter().enumerate().find_map(|(index, launch)| {
                launch.ring_actions.iter().find(|action| action.kind == kind)
                    .map(|action| (index, action))
            }).unwrap();
            let (producer, signal) = find(RingActionKind::Signal);
            let (consumer, wait) = find(RingActionKind::Wait);
            assert!(producer < consumer, "host publication needs a distinct earlier issue");
            assert_eq!(signal.buffer_ordinal, wait.buffer_ordinal);
            assert_eq!(signal.record, wait.record);
            assert_eq!(signal.epoch, wait.epoch);
            compile::<routed_stage_host::Entry>(&target, RowRegime::General, |b| {
                weights(b, &["UG", "UU", "UD"], destination);
                if gated {
                    present(b, &["tier_gate", "expert_gate"]);
                }
            });
        }
    }
    macro_rules! stream {($($e:ident),*)=>{$(compile::<$e::Entry>(&target,RowRegime::Decode,|_|{});)*}}
    stream!(
        routed_route,
        routed_route_shared,
        routed_route_streamed,
        routed_select,
        routed_select_streamed,
        routed_site_request,
        routed_step,
        routed_scratch_grids,
        routed_list_grid,
        routed_copy,
        routed_gate_up,
        routed_gate_up_part,
        routed_up,
        routed_down,
        routed_down_project,
        routed_output_project
    );
}

#[test]
fn vulkan_attention_worklist_forms_without_maximal_reconvergence() {
    let target = formation::floor(BackendName::Vulkan);
    for regime in [RowRegime::Decode, RowRegime::Prefill] {
        for affine in [false, true] {
            let prepared = compile::<attention_kv::Entry>(&target, regime, |b| {
                present(b, &["selection"]);
                b.known_dims = [
                    ("KV".into(), 4),
                    ("G".into(), 8),
                    ("P".into(), 32),
                    ("S".into(), 192),
                    ("B".into(), 128),
                ]
                .into();
                if affine {
                    weights(b, &["K"], "AffineK8");
                    weights(b, &["V"], "AffineV4");
                }
            });
            assert!(prepared
                .dispatch_layout()
                .tensor_params
                .iter()
                .any(|t| t.name == "selection"));
        }
    }
}

#[test]
fn vulkan_routed_output_and_landing_order_publication() {
    for width in [32, 64] {
        let target = formation::vulkan_profile(256, 32 * 1024, width, false);
        for &(source, destination) in CONVERSIONS {
            let landed = compile::<routed_land::Entry>(&target, RowRegime::Decode, |b| {
                weights(b, &["SG", "SU", "SD"], source);
                weights(b, &["UG", "UU", "UD"], destination);
                present(b, &["file_ticket", "gate_dst"]);
            });
            assert!(landed
                .protocol_graph()
                .nodes
                .iter()
                .any(|n| matches!(&n.op, ProtocolOp::RingStream { .. })));
            compile::<routed_output::Entry>(&target, RowRegime::Decode, |b| {
                weights(b, &["EDW", "SDW"], destination)
            });
            compile::<routed_experts::Entry>(&target, RowRegime::Prefill, |b| {
                weights(b, &["EGW", "EUW", "EDW"], destination)
            });
        }
    }
}

#[test]
fn vulkan_vision_and_q3k_form_on_wide_and_narrow_subgroups() {
    for width in [32, 64] {
        let target = formation::vulkan_profile(256, 32 * 1024, width, false);
        compile::<vision_linear::Entry>(&target, RowRegime::Prefill, |b| {
            weights(b, &["W"], "q3k@rows16")
        });
        compile::<vision_patch_stem::Entry>(&target, RowRegime::Prefill, |b| {
            weights(b, &["W0", "W1"], "q3k@rows16")
        });
        compile::<attention_project::Entry>(&target, RowRegime::Prefill, |b| {
            weights(b, &["QW", "KW", "VW"], "q3k@rows16")
        });
        compile::<stream_mix_down::Entry>(&target, RowRegime::Prefill, |b| {
            weights(b, &["DW", "IW"], "q3k@rows16")
        });
        compile::<stream_mix_up::Entry>(&target, RowRegime::Prefill, |b| {
            weights(b, &["UW"], "q3k@rows16")
        });
        compile::<indexer_score::Entry>(&target, RowRegime::Prefill, |_| {});
        compile::<pool_rows::Entry>(&target, RowRegime::Prefill, |_| {});
    }
}

#[test]
fn vulkan_readout_projection_retains_the_gather_choice() {
    let target = formation::floor(BackendName::Vulkan);
    for gathered in [true, false] {
        for repr in ["f16", "q4k@rows16", "iq3xxs@rows16"] {
            let program = compile::<readout_project_rows::Entry>(&target, RowRegime::Decode, |b| {
                weights(b, &["OW"], repr);
                if gathered {
                    present(b, &["token_rows"]);
                }
                b.known_dims = [
                    ("V".into(), 131072),
                    ("D".into(), 4096),
                    ("S".into(), if gathered { 32 } else { 131072 }),
                ]
                .into();
            });
            assert_eq!(
                program
                    .dispatch_layout()
                    .tensor_params
                    .iter()
                    .any(|p| p.name == "token_rows"),
                gathered
            );
        }
    }
}

#[test]
fn vulkan_sited_reads_require_the_ready_lease() {
    let target = formation::vulkan_profile(256, 32 * 1024, 64, false);
    let site = |b: &mut StagedBindings| present(b, &["site_ticket"]);
    for program in [
        compile::<routed_down_sited::Entry>(&target, RowRegime::Decode, site),
        compile::<routed_output_sited::Entry>(&target, RowRegime::Decode, site),
    ] {
        let actions = &program.protocol_graph().nodes;
        assert!(actions
            .iter()
            .any(|n| matches!(&n.op, ProtocolOp::RingAwait { .. })));
        assert!(actions
            .iter()
            .any(|n| matches!(&n.op, ProtocolOp::RingRetire { .. })));
    }
    compile::<routed_copy::Entry>(&target, RowRegime::Decode, |b| {
        weights(b, &["U"], "iq3xxs@rows16")
    });
}
