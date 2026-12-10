use magnitude_artifacts::{gguf::inspect_header, PackageIdentity};
use magnitude_family_llama::inspect_qwen3vl_components;

fn main() {
    let mut arguments = std::env::args().skip(1);
    let path = arguments
        .next()
        .expect("usage: qwen3vl_inspect MODEL.gguf [MMPROJ.gguf]");
    let projector_path = arguments.next();
    let directory = inspect_header(path).expect("read GGUF header");
    let projector = projector_path.map(|path| inspect_header(path).expect("read mmproj header"));
    let identity = "0000000000000000000000000000000000000000000000000000000000000001"
        .parse::<PackageIdentity>()
        .expect("identity");
    match inspect_qwen3vl_components(&directory, projector.as_ref(), identity) {
        Ok(definition) => {
            println!(
                "ok family={} blocks={} hidden={} vocab={} axes={}",
                definition.family.0,
                definition.decoder.blocks.len(),
                definition.decoder.hidden,
                definition.decoder.vocabulary,
                definition.inputs.coordinate_axes,
            );
            if let Some(audio) = &definition.audio {
                println!(
                    "audio blocks={} hidden={} output_hidden={} mel={} chunk={} window={} rows332={}",
                    audio.blocks.len(),
                    audio.hidden,
                    audio.output_hidden,
                    audio.preprocessing.mel_bins,
                    audio.preprocessing.chunk_frames,
                    audio.preprocessing.window_frames,
                    audio.output_rows(332).expect("audio rows"),
                );
            } else {
                println!("audio none");
            }
        }
        Err(error) => {
            eprintln!("error {error}");
            std::process::exit(1);
        }
    }
}
