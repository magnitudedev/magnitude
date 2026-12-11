#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use magnitude_artifacts::Package;
use magnitude_executor_hip::Qwen4Operators;
use magnitude_family_contracts::{Operator, SublayerIndex};
use seismic_hip::{discover, Buffer, Queue};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

struct Reference {
    values: Vec<u8>,
    row: usize,
    name: &'static str,
    peak: f32,
}

impl Reference {
    fn load(dir: &Path, name: &'static str, steps: usize, row: usize) -> Self {
        let values = fs::read(dir.join(format!("{name}.f32"))).unwrap();
        assert_eq!(values.len(), steps * row);
        Self {
            values,
            row,
            name,
            peak: 0.,
        }
    }

    fn row(&self, step: usize) -> &[u8] {
        &self.values[step * self.row..(step + 1) * self.row]
    }

    fn check(&mut self, step: usize, output: &Buffer) -> Vec<u8> {
        let mut actual = vec![0; self.row];
        output.read(0, &mut actual).unwrap();
        let mut peak = self.peak;
        for (i, (a, b)) in actual
            .chunks_exact(4)
            .zip(self.row(step).chunks_exact(4))
            .enumerate()
        {
            let got = f32::from_le_bytes(a.try_into().unwrap());
            let want = f32::from_le_bytes(b.try_into().unwrap());
            let diff = (got - want).abs();
            peak = peak.max(diff);
            assert!(
                diff <= 2e-5 + 2e-5 * want.abs(),
                "{} step {step} element {i}: HIP {got} vs PyTorch {want}",
                self.name
            );
        }
        self.peak = peak;
        actual
    }
}

#[test]
#[ignore = "requires HIP, Qwen4 GGUF shards and the PyTorch operator reference fixture"]
fn streamed_ple_and_hyper_connections_match_across_wrap_boundary_and_reset() {
    let fixture = PathBuf::from(env::var_os("MAGNITUDE_HIP_PLE_FIXTURE").unwrap());
    let paths: Vec<_> =
        env::split_paths(&env::var_os("MAGNITUDE_HIP_PLE_SHARDS").unwrap()).collect();
    let package = Package::open_target_shards(&paths, None).unwrap();
    let queue = Queue::open(discover().unwrap().remove(0).uuid).unwrap();
    let mut operators = Qwen4Operators::new(&queue, &package, None).unwrap();
    let block: u32 = fs::read_to_string(fixture.join("block.txt"))
        .unwrap()
        .parse()
        .unwrap();
    let (site, _) = operators
        .decoder()
        .sublayers()
        .find(|(_, layer)| matches!(layer.op, Operator::NGramInput(_)))
        .unwrap();
    assert_eq!(site.block + 1, block);
    let mut ple = operators.ple(site).unwrap();
    let mut attention = operators
        .input_mix(SublayerIndex { block, sublayer: 0 })
        .unwrap();
    let mut exit = operators.output_mix().unwrap();
    let row = ple.stream_elements() * 4;
    let single = operators.decoder().hidden as usize * 4;
    let mut streams = queue.allocate(row).unwrap();
    let branch = queue.allocate(single).unwrap();
    let tokens: Vec<u32> = fs::read_to_string(fixture.join("tokens.txt"))
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    let steps = tokens.len();
    assert!(steps > 0);
    let input = Reference::load(&fixture, "inputs", steps, row);
    let branch_ref = Reference::load(&fixture, "branch", steps, single);
    let mut ple_ref = Reference::load(&fixture, "expected", steps, row);
    let mut mixed_ref = Reference::load(&fixture, "mixed", steps, single);
    let mut scattered_ref = Reference::load(&fixture, "scattered", steps, row);
    let mut readout_ref = Reference::load(&fixture, "readout", steps, single);
    let mut short = queue.allocate(row - 1).unwrap();
    assert!(ple.apply(tokens[0], &mut short).is_err());
    assert!(ple.apply(u32::MAX, &mut streams).is_err());
    let mut first = Vec::new();
    for request in 0..2 {
        ple.reset();
        for (step, &token) in tokens.iter().enumerate() {
            streams.write(0, input.row(step)).unwrap();
            ple.apply(token, &mut streams).unwrap();
            let out = ple_ref.check(step, &streams);
            if request == 0 {
                first.push(out);
            } else {
                assert_eq!(out, first[step]);
            }
            let mixed = attention.mix(&mut streams).unwrap();
            mixed_ref.check(step, mixed.input());
            branch.write(0, branch_ref.row(step)).unwrap();
            mixed.scatter(&branch).unwrap();
            scattered_ref.check(step, &streams);
            readout_ref.check(step, exit.mix(&mut streams).unwrap().input());
        }
    }
    for r in [ple_ref, mixed_ref, scattered_ref, readout_ref] {
        eprintln!(
            "{}: {} values per request, 2 requests, maximum absolute difference {:e}",
            r.name,
            r.values.len() / 4,
            r.peak
        );
    }
}
