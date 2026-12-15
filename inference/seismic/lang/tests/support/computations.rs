use seismic_lang::source::{self, ProgramSources, SourceFile, SourceSet};
use std::collections::BTreeSet;
use std::path::PathBuf;

// Snapshot the semantic coverage of the compiler corpus. A helper may move
// between modules without reducing coverage. New declarations automatically
// enter every pipeline test, but cannot mask a lost entry by increasing a count.
const REQUIRED_ENTRIES: &str = "
attention_append attention_kv attention_output attention_project attention_rel_bias head_l2_clip
prepare_encode_key prepare_encode_value
block_attn_res_mix block_attn_res_mix_norm inkling_head_prep message_gate_mix
message_gate_mix_norm rel_bias_project rms_concat rms_concat_project
cluster_token_rows place_logits_rows select_compact_rows shortlist_token_rows
corrector_attention corrector_factors corrector_features corrector_nodes corrector_path
corrector_rows
project_rows project_segments
draft_confidence draft_convolve_input draft_convolve_residual draft_convolve_residual_norm
draft_gated_rows draft_path_step draft_select_chain draft_top_k feature_rows rnn_markov_gate
tap_rows token_confidence widen_rows
joined_rows readout_project_rows
dense_expand dense_output dense_up
activate cap_logit form_input output_gate rank_choices rank_experts route_shared scale_rows
scatter select_experts sum_parts
guess_chain
import_dense packing_bound repack_weight
candidate_blocks candidate_rows history_runs rows_topk select_unit_segments unit_reads
ngram_add ngram_gate ngram_inject ngram_rows
per_layer_gate
block_round block_scale element_mantissa element_max element_min_exponent indexer_keys
indexer_score finish_pool pool_identity pool_rows power_of_two_ceil round_codes round_element round_runs run_scale
scaled_code token_norm
bit3_sign_dot8 crumb_dot8 nibble_dot8 planes_dot8_p1 planes_dot8_p3 progressive_high_code
readout_exact_rows readout_features_rows readout_head_rows readout_planes_rows
readout_refine_rows readout_selected_rows readout_top_rows
gated_delta gated_delta_project kimi_delta
gated_post_norm_residual moe_tail per_layer_inputs post_norm_residual
block_fwht_256 decode_pass_active expert_present rank_score rotate_rht_row routed_combine routed_copy
routed_down routed_down_norm_combine routed_down_project routed_down_sited routed_expand
routed_expert_norm routed_experts routed_experts_up routed_gate_up routed_gate_up_part
routed_group routed_group_sources routed_land routed_list_grid routed_output
routed_output_project routed_output_sited routed_output_streamed routed_own_routes
routed_own_sources routed_pass_map routed_round routed_route routed_route_shared
routed_route_streamed routed_scatter routed_scratch_grids routed_scratch_request
routed_seed_commit routed_select routed_select_streamed routed_site_request routed_stage_host
routed_step routed_up routed_up_part
count_boundary mass_boundary ordered_key rank_max sample_rows shape_rows tie_cutoff
causal_short_conv short_conv_project short_conv_rows
copy_rows
state_space state_space_gate
weight_magnitude_key
collapse group_rms repeat_rows stream_collapse stream_join stream_mix_down stream_mix_sinkhorn
stream_mix_up
conditioning_overlay draft_rows embedding_rows feature_copy gathered_bucket gathered_row
selection_notice stored_rows
vision_activate vision_attention vision_clamp vision_gated_convolution vision_linear vision_norm
vision_patch_stem vision_pool vision_position vision_rotate
";

pub fn checked(root: PathBuf) -> Vec<(String, ProgramSources)> {
    let files = source::source_paths(&[root]).expect("discover Seismic computations");
    let mut programs = Vec::new();
    let mut names = BTreeSet::new();
    let mut constants = BTreeSet::new();
    let mut errors = Vec::new();
    for file in files {
        let path = file.file_name().unwrap().to_string_lossy().into_owned();
        let text =
            std::fs::read_to_string(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
        let sources = SourceSet::new(vec![SourceFile {
            path: path.clone(),
            text,
        }]);
        match source::check_program(sources) {
            Ok(module) => {
                for name in module.program.entries().keys() {
                    assert!(names.insert(name.clone()), "{path} duplicates entry {name}");
                }
                constants.extend(module.program.consts().keys().cloned());
                programs.push((path, module));
            }
            Err(e) => errors.push(format!("{path}: {e}")),
        }
    }
    assert!(errors.is_empty(), "{}", errors.join("\n"));
    let missing: Vec<_> = REQUIRED_ENTRIES
        .split_whitespace()
        .filter(|name| !names.contains(*name))
        .collect();
    assert!(missing.is_empty(), "missing computations: {missing:?}");
    for name in ["VERIFY_ROWS", "PROJECTION_GEMV_MAX_M"] {
        assert!(constants.contains(name), "missing staged constant {name}");
    }
    programs
}
