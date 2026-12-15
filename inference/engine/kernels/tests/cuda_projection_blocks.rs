//! CUDA recurrent and attention projections with single and mixed weight recipes.
mod projections;
use projections::*;
const ROWS: [usize; 8] = [1, 3, 8, 12, 16, 17, 40, 128];
#[test]
fn cuda_recurrent_project_matches_host_model() {
    // The 4B mix (qkv q5k, z q4k, alpha/beta q8), a uniform q6k set, and the
    // 4B MTP GGUF's mix (qkv q6k, alpha/beta F32 in the file: dense, resident
    // bf16). `None` is a dense bf16 weight.
    recurrent_project_cases(
        &[
            [
                Some(Format::Q5K),
                Some(Format::Q4K),
                Some(Format::Q8),
                Some(Format::Q8),
            ],
            [Some(Format::Q6K); 4],
            [Some(Format::Q6K), Some(Format::Q4K), None, None],
        ],
        41,
    );
}

/// IQ4_XS weights (iq4xs).
#[test]
fn cuda_recurrent_project_iq4_matches_host_model() {
    recurrent_project_cases(&[[Some(Format::IQ4_XS); 4]], 43);
}

fn recurrent_project_cases(mixes: &[[Option<Format>; 4]], seed: u64) {
    let Some(device) = cuda() else { return };
    for &mix in mixes {
        for m in ROWS {
            blocks::recurrent(&device, m, mix, seed);
        }
    }
}
#[test]
fn cuda_attention_project_matches_host_model() {
    // The 4B mix (q+gate q4k, k q4k, v q6k) and a uniform q5k set.
    attention_project_cases(&[[Format::Q4K, Format::Q4K, Format::Q6K], [Format::Q5K; 3]]);
}

/// IQ4_XS weights (iq4xs).
#[test]
fn cuda_attention_project_iq4_matches_host_model() {
    attention_project_cases(&[[Format::IQ4_XS; 3]]);
}

/// Grid weights of three grids (iq2s, iq3xxs, iq1s): the segmented GEMV
/// stages each grid's points once a block, every weight reading its own.
#[test]
fn cuda_attention_project_grids_match_host_model() {
    use magnitude_ggml::Encoding;
    attention_project_cases(&[[Encoding::Iq2S, Encoding::Iq3Xxs, Encoding::Iq1S].map(Format::rounded)]);
}

fn attention_project_cases(sets: &[[Format; 3]]) {
    let Some(device) = cuda() else { return };
    for &[q, k, v] in sets {
        let segments = [
            Some((Some(q), 512)),
            None,
            Some((Some(k), 128)),
            Some((Some(v), 128)),
            None,
            None,
        ];
        for m in ROWS {
            for history in [false, true] {
                blocks::attention(&device, m, 512, segments, false, history);
            }
        }
    }
}

fn attention_output_matches_host_model(format: Format) {
    let Some(device) = cuda() else { return };
    for m in ROWS {
        blocks::output(&device, Some(format), (m, 272, 4, 128), None, false);
    }
}

#[test]
fn cuda_scaled_projections_match_host_model() {
    let Some(device) = cuda() else { return };
    for format in [Format::NVFP4, Format::NVFP4_A4, Format::Q4K] {
        let f = Some((Some(format), 512));
        for m in ROWS {
            blocks::attention(&device, m, 512, [f, f, f, f, None, None], true, false);
            blocks::output(&device, Some(format), (m, 512, 4, 128), Some(0.4), false);
        }
    }
}

gguf_format_tests! {
    mma16;
    every: [attention_output_matches_host_model];
    partial_block: [];
    own_storage: [];
}
