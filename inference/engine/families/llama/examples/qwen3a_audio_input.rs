use magnitude_artifacts::{AudioProcessor, BoundaryRule, InputLayout, TokenId, gguf::inspect_header, PackageIdentity};
use magnitude_family_contracts::{AudioMarkers, ModelInputAdapter, SequentialAudioInput, TokenPlan};
use magnitude_family_llama::inspect_qwen3vl_components;

fn main() {
    let mut arguments = std::env::args().skip(1);
    let target = arguments
        .next()
        .expect("usage: qwen3a_audio_input MODEL.gguf MMPROJ.gguf AUDIO.wav...");
    let projector = arguments.next().expect("mmproj");
    let wavs = arguments.collect::<Vec<_>>();
    if wavs.is_empty() {
        panic!("at least one wav");
    }
    let identity = "0000000000000000000000000000000000000000000000000000000000000001"
        .parse::<PackageIdentity>()
        .expect("identity");
    let target = inspect_header(target).expect("target header");
    let projector = inspect_header(projector).expect("mmproj header");
    let definition = inspect_qwen3vl_components(&target, Some(&projector), identity).expect("definition");
    let audio = definition.audio.as_ref().expect("audio definition");
    let processor = AudioProcessor::new(audio.audio_processor_config().expect("processor config"))
        .expect("audio processor");
    let encoded = wavs
        .iter()
        .map(|wav| std::fs::read(wav).expect("wav bytes"))
        .collect::<Vec<_>>();
    let media = processor.prepare(&encoded).expect("prepare wav");
    let adapter = SequentialAudioInput::new(
        "qwen3vl",
        AudioMarkers::new(
            TokenId(151669),
            TokenId(151676),
            TokenId(151670),
        )
        .expect("markers"),
        BoundaryRule::Causal,
    );
    let mut tokens = vec![TokenId(1)];
    for _ in &wavs {
        tokens.extend([TokenId(151669), TokenId(151676), TokenId(151670)]);
    }
    tokens.push(TokenId(2));
    let layout = InputLayout::new(tokens.len(), Vec::new()).expect("layout");
    let prepared = adapter
        .prepare(
            &definition,
            TokenPlan::new(tokens, layout).expect("token plan"),
            &[media],
        )
        .expect("prepare input");
    print!(
        "spans={} audio_entries={} tokens={}",
        prepared.layout().spans().len(),
        prepared.audio().len(),
        prepared.tokens().len(),
    );
    for span in prepared.layout().spans() {
        print!(
            " [{}..{} rows={} windows={:?}]",
            span.start,
            span.end,
            span.end - span.start,
            prepared.audio()[&span.identity].window_lengths(),
        );
    }
    println!();
}
