use magnitude_artifacts::TokenId;
use magnitude_chat::request::AudioInput;
use magnitude_engine::{
    host::HostArtifacts,
    options::{PackageOptions, ProjectorSelection},
};
use std::{path::PathBuf, sync::Arc, time::Instant};

fn main() {
    let mut arguments = std::env::args().skip(1);
    let target = PathBuf::from(
        arguments
            .next()
            .expect("usage: qwen3a_cpu_encode MODEL.gguf MMPROJ.gguf AUDIO.wav"),
    );
    let projector = PathBuf::from(arguments.next().expect("mmproj"));
    let wav = PathBuf::from(arguments.next().expect("wav"));
    let load_started = Instant::now();
    let host = HostArtifacts::open(&PackageOptions::single(
        target,
        ProjectorSelection::Explicit(projector),
        None,
    ))
    .expect("host artifacts");
    let load_elapsed = load_started.elapsed();
    let audio = AudioInput {
        media_type: "audio/wav".into(),
        bytes: Arc::from(std::fs::read(wav).expect("wav bytes")),
    };
    let tokens = vec![
        TokenId(1),
        TokenId(151669),
        TokenId(151676),
        TokenId(151670),
        TokenId(2),
    ];
    let started = Instant::now();
    let prepared = host
        .prepare_input(tokens, &[], &[audio])
        .expect("prepare and encode audio");
    let elapsed = started.elapsed();
    let input = prepared.audio().values().next().expect("audio entry");
    let encoded = input.decoder_features().expect("encoded features");
    let output = encoded
        .data()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("f32")))
        .collect::<Vec<_>>();
    let frames = input.features().shape()[1];
    let rows = encoded.shape()[0];
    let mean = output.iter().sum::<f32>() / output.len() as f32;
    let rms = (output.iter().map(|x| x * x).sum::<f32>() / output.len() as f32).sqrt();
    let fingerprint = output.iter().fold(0u64, |hash, value| {
        hash.wrapping_mul(1099511628211)
            .wrapping_add(u64::from(value.to_bits()))
    });
    println!(
        "load={:.3}s prepare_encode={:.3}s frames={} windows={:?} rows={} shape={:?} mean={:.9} rms={:.9} fingerprint={:016x}",
        load_elapsed.as_secs_f64(),
        elapsed.as_secs_f64(),
        frames,
        input.window_lengths(),
        rows,
        encoded.shape(),
        mean,
        rms,
        fingerprint
    );
    println!("first={:?}", &output[..8]);
    println!("last={:?}", &output[output.len() - 8..]);
}
