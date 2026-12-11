use super::*;
use std::{
    env, fs,
    path::{Path, PathBuf},
};

fn bytes(path: &Path, name: &str) -> Vec<u8> {
    fs::read(path.join(name)).unwrap()
}
fn floats_at(path: &Path, name: &str) -> Vec<f32> {
    bytes(path, &format!("{name}.f32"))
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
fn check(label: &str, cpu: &[f32], gpu: &Buffer, offset: usize) -> f32 {
    let mut bytes = vec![0; cpu.len() * 4];
    gpu.read(offset, &mut bytes).unwrap();
    let mut worst = 0f32;
    for (i, (expect, b)) in cpu.iter().zip(bytes.chunks_exact(4)).enumerate() {
        let got = f32::from_ne_bytes(b.try_into().unwrap());
        let err = (got - expect).abs();
        assert!(
            err <= 0.00025 + 0.00025 * expect.abs(),
            "{label}[{i}] HIP {got} reference {expect}"
        );
        worst = worst.max(err);
    }
    worst
}

#[test]
#[ignore = "requires a Radeon and independent split GGUF boundary fixtures"]
fn real_block_bank_and_sparse_attention() -> Result<()> {
    let paths: Vec<_> = env::split_paths(&env::var_os("QWEN_SHARDS").unwrap()).collect();
    let data = PathBuf::from(env::var_os("QWEN_BOUNDARIES").unwrap());
    let refs = PathBuf::from(env::var_os("QWEN_REFS").unwrap());
    let package = Package::open_target_shards(&paths, None).unwrap();
    let q = Queue::open(seismic_hip::discover()?[0].uuid)?;
    let mut ops = Qwen4Operators::new(&q, &package, None)?;
    let m = ops.module.clone();
    let plan =
        crate::MemoryPlan::from_headers(&ops.definition, &package.target().directory().tensors)?;
    for record in fs::read_to_string(data.join("rows.txt")).unwrap().lines() {
        let mut fields = record.split_whitespace();
        let kind: u32 = fields.next().unwrap().parse().unwrap();
        let width: u32 = fields.next().unwrap().parse().unwrap();
        let name = fields.next().unwrap();
        let stored = bytes(&data, &format!("row-{kind}.bin"));
        let cpu = floats_at(&data, &format!("row-{kind}"));
        let w = q.allocate(stored.len())?;
        w.write(0, &stored)?;
        let out = q.allocate(width as usize * 4)?;
        let mut worst = 0f32;
        for (token, row) in cpu.chunks_exact(width as usize).enumerate() {
            launch!(
                m,
                c"token_streams",
                blocks(width),
                w.address(),
                kind,
                token as u32,
                width,
                width,
                out.address()
            )?;
            worst = worst.max(check(name, row, &out, 0));
        }
        assert_eq!(worst, 0., "row decoding {name}");
        eprintln!("exact three decoded rows: {name}, GGUF type {kind}");
    }
    let hidden = ops.decoder().hidden as usize;
    let embedding = ops.import.weight(&ops.definition.decoder.entry.embedding)?;
    let at = |sublayer| SublayerIndex { block: 0, sublayer };
    let mut mix = ops.input_mix(at(0))?;
    let mut ffn_mix = ops.input_mix(at(1))?;
    let block = &ops.definition.decoder.blocks[0];
    let Operator::GatedDelta(d) = &block.sublayers[0].op else {
        panic!("expected delta")
    };
    let Operator::RoutedFfn(f) = &block.sublayers[1].op else {
        panic!("expected routed")
    };
    let state_len = (d.value_heads * d.width * d.width) as usize;
    let channels = d.channels().unwrap() as usize;
    let d = gdn::Delta::bind(&mut ops.import, &q, d)?;
    let chosen = f.selected as usize;
    let mut ffn = expert::Experts::bind(&mut ops.import, &q, f, hidden as u64)?;
    let tokens = [42, 17, 900, 5, 710, 17, 900];
    let wide = mix.streams as usize * hidden;
    let mut streams = q.allocate(wide * 4)?;
    let out = q.allocate(hidden * 4)?;
    let ids = bytes(&refs, "ids.u32");
    let coeff = floats_at(&refs, "weights");
    let inputs = floats_at(&refs, "embedding");
    let mixed = floats_at(&refs, "mix");
    let delta = floats_at(&refs, "delta");
    let end = floats_at(&refs, "block");
    let ff = floats_at(&refs, "ffn");
    let state = floats_at(&data, "state");
    let history = floats_at(&data, "history");
    let shared = floats_at(&data, "shared");
    for capacity in [1, 128] {
        let mut bank = expert::Bank::new(
            &q,
            plan.streaming.as_ref().unwrap().stride as usize,
            capacity,
            magnitude_executor::ExpertRecordMap::new([(0, ffn.count())]),
        )?;
        let mut max_block = 0f32;
        for segment in [0..3, 3..tokens.len()] {
            for pos in segment {
                let token = tokens[pos];
                launch!(
                    m,
                    c"token_streams",
                    blocks(wide as u32),
                    embedding.ptr(),
                    embedding.kind,
                    token,
                    hidden as u32,
                    wide as u32,
                    streams.address()
                )?;
                check(
                    "embedding",
                    &inputs[pos * wide..(pos + 1) * wide],
                    &streams,
                    0,
                );
                let branch = mix.mix(&mut streams)?;
                check(
                    "mix",
                    &mixed[pos * hidden..(pos + 1) * hidden],
                    branch.input(),
                    0,
                );
                d.step(&m, branch.input().address(), out.address(), pos as u32)?;
                check(
                    "history",
                    &history[pos * channels..(pos + 1) * channels],
                    &d.history,
                    (pos % d.conv.cols as usize) * channels * 4,
                );
                check(
                    "state",
                    &state[pos * state_len..(pos + 1) * state_len],
                    &d.state,
                    0,
                );
                check("GDN", &delta[pos * hidden..(pos + 1) * hidden], &out, 0);
                branch.scatter(&out)?;
                let branch = ffn_mix.mix(&mut streams)?;
                ffn.shared(&m, branch.input().address(), out.address())?;
                check(
                    "shared expert",
                    &shared[pos * hidden..(pos + 1) * hidden],
                    &out,
                    0,
                );
                ffn.step(&m, 0, &mut bank, branch.input().address(), out.address())?;
                let (indices, weights) = ffn.choices().split_at(chosen * 4);
                assert_eq!(
                    indices,
                    &ids[pos * chosen * 4..(pos + 1) * chosen * 4],
                    "expert IDs at {pos}"
                );
                for (i, b) in weights.chunks_exact(4).enumerate() {
                    assert!(
                        (f32::from_ne_bytes(b.try_into().unwrap()) - coeff[pos * chosen + i]).abs()
                            < 2e-5
                    );
                }
                check(
                    "combined experts",
                    &ff[pos * hidden..(pos + 1) * hidden],
                    &out,
                    0,
                );
                branch.scatter(&out)?;
                max_block = max_block.max(check(
                    "block residual",
                    &end[pos * wide..(pos + 1) * wide],
                    &streams,
                    0,
                ));
            }
        }
        eprintln!("block 0: slots={capacity} max residual error={max_block:e} hits={} misses={} expert H2D={}",bank.hits,bank.misses,bank.transferred);
        if capacity == 1 {
            assert_eq!(bank.hits, 0)
        } else {
            assert!(bank.hits > 0)
        }
    }
    let Operator::Attention(attn) = &ops.definition.decoder.blocks[3].sublayers[0].op else {
        panic!("expected attention")
    };
    let a = qsa::AttentionSite::bind(&mut ops.import, &q, attn, 4096)?;
    let input = bytes(&data, "qsa-input.f32");
    let xs = q.allocate(input.len())?;
    xs.write(0, &input)?;
    for segment in [0..2048, 2048..2053] {
        for pos in segment {
            let length = pos + 1;
            a.step(
                &m,
                xs.address().wrapping_byte_add(pos * hidden * 4),
                out.address(),
                pos as u32,
            )?;
            if [1, 2047, 2048, 2049, 2051, 2052, 2053].contains(&length) {
                let error = check(
                    "QSA output",
                    &floats_at(&data, &format!("qsa-{length}")),
                    &out,
                    0,
                );
                let mut visible = vec![1; length];
                let complete = length / a.rate as usize;
                if complete > a.top as usize {
                    let mut keep = vec![0; complete * 4];
                    a.keep.read(0, &mut keep)?;
                    for (b, word) in keep.chunks_exact(4).enumerate() {
                        visible[b * a.rate as usize..(b + 1) * a.rate as usize]
                            .fill(u32::from_ne_bytes(word.try_into().unwrap()) as u8);
                    }
                }
                assert_eq!(
                    visible,
                    bytes(&data, &format!("mask-{length}.bin")),
                    "QSA selected rows at {length}"
                );
                eprintln!(
                    "QSA visible length {length}: {} excluded rows, output max error {error:e}",
                    visible.iter().filter(|x| **x == 0).count()
                );
            }
        }
    }
    Ok(())
}
