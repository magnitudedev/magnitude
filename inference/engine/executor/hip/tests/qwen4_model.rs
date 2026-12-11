#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
use magnitude_artifacts::Package;
use magnitude_executor_hip::{MemoryPlan, Qwen4Model};
use seismic_hip::{discover, Queue};
use std::{env, fs, path::PathBuf};
#[test]
#[ignore = "requires a routed Qwen4 GGUF, HIP and independent logit fixtures"]
fn full_qwen_matches_reference() {
    let paths: Vec<_> = env::split_paths(&env::var_os("QWEN_SHARDS").unwrap()).collect();
    let refs = PathBuf::from(env::var_os("QWEN_REFS").unwrap());
    let package = Package::open_target_shards(&paths, None).unwrap();
    let def = magnitude_family_qwen4exp::inspect_package(&package).unwrap();
    let plan = MemoryPlan::from_headers(&def, &package.target().directory().tensors).unwrap();
    let q = Queue::open(discover().unwrap()[0].uuid).unwrap();
    let context = 4096;
    let floor = plan.at_context(context).unwrap().0;
    assert!(plan.bank_slots(context, floor - 1, None).is_err());
    assert_eq!(plan.bank_slots(context, floor, None).unwrap(), 1);
    let mut model = Qwen4Model::load(&q, &package, context as u32, &plan, 16, None).unwrap();
    let prompt =
        fs::read_to_string(refs.join("prompt.txt")).unwrap_or_else(|_| "42 17 900 5".into());
    let prompt: Vec<u32> = prompt
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    for &t in &prompt[..prompt.len() - 1] {
        model.step(t, false).unwrap();
    }
    let mut token = *prompt.last().unwrap();
    let following = fs::read_to_string(refs.join("following.txt"))
        .ok()
        .map(|s| {
            s.split_whitespace()
                .map(|v| v.parse::<u32>().unwrap())
                .collect::<Vec<_>>()
        });
    let mut valid = true;
    for step in 0..4 {
        let logits = model.step(token, true).unwrap().unwrap();
        let bytes = fs::read(refs.join(format!("ref-{step}.f32"))).unwrap();
        let target: Vec<_> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(logits.len(), target.len());
        let argmax = |a: &[f32]| {
            a.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        let lse = |a: &[f32]| {
            let max = a[argmax(a)] as f64;
            max + a
                .iter()
                .map(|x| (f64::from(*x) - max).exp())
                .sum::<f64>()
                .ln()
        };
        let (r, h) = (lse(&target), lse(&logits));
        let kl: f64 = target
            .iter()
            .zip(&logits)
            .map(|(a, b)| {
                let p = f64::from(*a) - r;
                p.exp() * (p - f64::from(*b) + h)
            })
            .sum();
        let diff = target
            .iter()
            .zip(&logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max);
        token = argmax(&target) as u32;
        eprintln!(
            "boundary {step}: reference {token}, HIP {}, KL {kl:e}, max abs {diff:e}",
            argmax(&logits)
        );
        valid &= kl.is_finite() && kl < 1e-7 && diff < 1e-4;
        valid &= argmax(&logits) == token as usize;
        if let Some(next) = following.as_ref().and_then(|f| f.get(step)) {
            token = *next;
        }
    }
    assert!(valid, "divergent logits");
    eprintln!(
        "expert bank (hits, misses, H2D bytes): {:?}",
        model.bank_stats()
    );
}
