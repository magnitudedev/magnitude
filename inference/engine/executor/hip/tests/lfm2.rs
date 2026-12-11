#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use magnitude_artifacts::Package;
use magnitude_executor_hip::Model;
use seismic_hip::{discover, Queue};

// Tokenized LFM2.5 chat: "What is 2 + 2? Reply with the digit only."
const PROMPT: &[u32] = &[
    1, 6, 6423, 708, 3493, 856, 730, 527, 2011, 730, 527, 540, 4274, 876, 916, 779, 20264, 1550,
    523, 7, 708, 6, 64015, 708,
];

#[test]
#[ignore = "hardware and LFM2.5-1.2B-Instruct-Q4_K_M.gguf required"]
fn generates_on_radeon_and_resets_history() {
    let path = std::env::var_os("MAGNITUDE_HIP_TEST_MODEL").expect("set MAGNITUDE_HIP_TEST_MODEL");
    eprintln!("Opening model package");
    let package = Package::open_without_projector(path).unwrap();
    eprintln!("Selecting HIP device");
    let device = discover().unwrap().remove(0);
    let mut model = Model::load(Queue::open(device.uuid).unwrap(), &package, 128).unwrap();
    let mut previous = None;
    eprintln!("Loaded {} bytes of weights", model.weight_bytes);
    for request in 0..2 {
        model.reset();
        for token in &PROMPT[..PROMPT.len() - 1] {
            model.step(*token, false).unwrap();
        }
        let mut token = *PROMPT.last().unwrap();
        let mut output = Vec::new();
        for step in 0..4 {
            let logits = model.step(token, true).unwrap().unwrap();
            assert!(logits.iter().all(|v| v.is_finite()));
            if request == 0 {
                if let Some(path) = std::env::var_os("MAGNITUDE_HIP_TEST_OUTPUT") {
                    let bytes: Vec<_> = logits.iter().flat_map(|n| n.to_le_bytes()).collect();
                    std::fs::write(
                        std::path::Path::new(&path).join(format!("lfm2-{step}.f32")),
                        bytes,
                    )
                    .unwrap();
                }
            }
            token = logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .unwrap()
                .0 as u32;
            output.push(token);
        }
        eprintln!("HIP greedy tokens {output:?}");
        // Fixed by llama.cpp cd959bae9, CPU, on the identical input and GGUF.
        assert_eq!(output, [527, 7, 2, 1]);
        if let Some(tokens) = &previous {
            assert_eq!(&output, tokens);
        }
        previous = Some(output);
    }
}
