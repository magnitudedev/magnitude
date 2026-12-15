//! Checked bindings for the engine's Seismic programs.

pub mod entries {
    #![allow(
        non_snake_case,
        dead_code,
        unused_imports,
        unused_variables,
        unused_mut
    )]
    include!(concat!(env!("OUT_DIR"), "/computations.rs"));
}

#[cfg(test)]
mod tests {
    use super::entries::{attention_output, routed_down};
    use seismic::kernel::CertifiedTensor;
    use seismic::{BackendName, Element, PrecisionContract, Tensor};

    #[test]
    fn metal_routed_down_admissible_for_ds4_shape() {
        let (m, h, e, k, f) = (1, 5120, 4, 3, 2304);
        let formats = [
            Element::stored("iq2xxs", seismic::Layout::Rows16).unwrap(),
            Element::stored("iq1m", seismic::Layout::Rows16).unwrap(),
            Element::stored("iq2xs", seismic::Layout::Rows16).unwrap(),
            Element::stored("q4g32s", seismic::Layout::Rows16).unwrap(),
            Element::bf16(),
        ];
        let specs = formats.map(|edw| routed_down::Spec {
            a: Element::bf16(),
            r: Element::f32(),
            edw,
            has_tier_down: false,
            precision: PrecisionContract::default(),
        });
        let devices = seismic_native_tests::setup(&[BackendName::Metal], |setup| {
            for spec in &specs {
                setup.admit::<routed_down::Entry>(spec);
            }
        });
        for device in devices {
            let charges = seismic::Charges::tally(&device);
            let zeros = |element, shape: &[u64]| Tensor::zeros(&charges, element, shape).unwrap();
            let base = zeros(Element::f32(), &[m, h]);
            let product = zeros(Element::bf16(), &[m, k, f]);
            let sources = zeros(Element::i32(), &[m, k]);
            let weights = zeros(Element::f32(), &[m, k]);
            let mut out = zeros(Element::f32(), &[m, h]);
            for spec in &specs {
                let kernel = device.prepare_kernel::<routed_down::Entry>(spec).unwrap();
                let expert_down = zeros(spec.edw, &[e, h, f]);
                kernel
                    .dispatch_with_dims(
                        &routed_down::Args {
                            base: &base,
                            product: &product,
                            sources: CertifiedTensor::host(&sources),
                            weights: &weights,
                            expert_down: &expert_down,
                            tier_down: None,
                            out: &mut out,
                        },
                        &Default::default(),
                        &[("TR", 0)],
                    )
                    .unwrap();
            }
        }
    }

    #[test]
    fn attention_output_unrounded_partials_and_single_round_witness() {
        let devices = seismic_native_tests::devices(&[
            seismic::BackendName::Metal,
            seismic::BackendName::Cuda,
            seismic::BackendName::Vulkan,
            seismic::BackendName::Cpu,
        ]);
        assert!(!devices.is_empty(), "expected at least one device (CPU)");
        for device in devices {
            attention_output_unrounded_witness_on(&device);
        }
    }

    fn attention_output_unrounded_witness_on(device: &seismic::Device) {
        let charges = seismic::Charges::tally(device);
        let bf16 = seismic::Element::bf16();
        let f32_el = seismic::Element::f32();
        let to_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter()
                .flat_map(|&v| {
                    let bits = v.to_bits();
                    let lsb = (bits >> 16) & 1;
                    let rounded = (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16;
                    rounded.to_le_bytes()
                })
                .collect()
        };
        let round_bf16 = |v: f32| -> f32 {
            let bits = v.to_bits();
            let lsb = (bits >> 16) & 1;
            let rounded = (bits.wrapping_add(0x7FFF + lsb) >> 16) as u32;
            f32::from_bits(rounded << 16)
        };
        let f32_bytes =
            |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let read_f32 = |t: &seismic::Tensor| -> Vec<f32> {
            t.read_to_host()
                .unwrap()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };

        // D = 16, W = 32; full P = 1 has Q = 2 heads (K = 64), P = 2 splits Q = 1 per rank (K = 32).
        let (m, d, w) = (1u64, 16u64, 32u64);
        let run =
            |q: u64, hidden: &[f32], gated: &[f32], weight: &[f32], unrounded: i32| -> Vec<f32> {
                let compiled = device
                    .prepare_kernel::<attention_output::Entry>(&attention_output::Spec {
                        a: bf16,
                        ow: bf16,
                        unrounded: unrounded != 0,
                        has_output_scale: false,
                        has_output_bound: false,
                        precision: PrecisionContract::Exact,
                    })
                    .unwrap();
                let hidden_t =
                    seismic::Tensor::from_host(&charges, f32_el, &[m, d], &f32_bytes(hidden))
                        .unwrap();
                let gated_t =
                    seismic::Tensor::from_host(&charges, bf16, &[m, q, w], &to_bf16_bytes(gated))
                        .unwrap();
                let weight_t =
                    seismic::Tensor::from_host(&charges, bf16, &[d, q * w], &to_bf16_bytes(weight))
                        .unwrap();
                let mut out = Tensor::zeros(&charges, f32_el, &[m, d]).unwrap();
                compiled
                    .dispatch_in_place(&attention_output::Args {
                        hidden: &hidden_t,
                        gated: &gated_t,
                        output_weight: &weight_t,
                        output_scale: None,
                        output_bound: None,
                        out: &mut out,
                    })
                    .unwrap();
                read_f32(&out)
            };

        // Construct gated [1, 2, 32] (head 0 = rank 0, head 1 = rank 1) and weight [16, 64]:
        // - Channel 0: canceling large partials O_0 = +(10.0 + 2^-5 + 2^-10) = +10.0322265625,
        //   O_1 = -(10.0 + 2^-5) + 2^-10 = -10.0302734375.
        //   Exact F32 sum = +2^-9 = 0.001953125; BF16 partial sum = +10.0625 + (-10.0) = +0.0625 (~6e-2 error!).
        // - Channel 1: Exact rounding witness:
        //   p0 = 1.0 + 2^-8, p1 = 2^-9, residual = 2^-10.
        //   Distinguishes per-rank rounding, missing final round, and rounding after residual!
        let mut gated_r0 = vec![0.0f32; w as usize];
        let mut gated_r1 = vec![0.0f32; w as usize];
        // Rank 0 inputs: [10.0, 2^-5, 2^-10, 1.0, 2^-8]
        gated_r0[0] = 10.0;
        gated_r0[1] = 2.0f32.powi(-5);
        gated_r0[2] = 2.0f32.powi(-10);
        gated_r0[3] = 1.0;
        gated_r0[4] = 2.0f32.powi(-8);
        // Rank 1 inputs: [-10.0, -2^-5, 2^-10, 2^-9]
        gated_r1[0] = -10.0;
        gated_r1[1] = -(2.0f32.powi(-5));
        gated_r1[2] = 2.0f32.powi(-10);
        gated_r1[3] = 2.0f32.powi(-9);

        let mut gated_full = Vec::with_capacity(2 * w as usize);
        gated_full.extend_from_slice(&gated_r0);
        gated_full.extend_from_slice(&gated_r1);

        let mut weight_r0 = vec![0.0f32; (d * w) as usize];
        let mut weight_r1 = vec![0.0f32; (d * w) as usize];
        // Channel 0: dot with indices 0, 1, 2
        weight_r0[0] = 1.0;
        weight_r0[1] = 1.0;
        weight_r0[2] = 1.0;
        weight_r1[0] = 1.0;
        weight_r1[1] = 1.0;
        weight_r1[2] = 1.0;
        // Channel 1: rank 0 dot with indices 3, 4 (-> 1 + 2^-8); rank 1 dot with index 3 (-> 2^-9)
        weight_r0[w as usize + 3] = 1.0;
        weight_r0[w as usize + 4] = 1.0;
        weight_r1[w as usize + 3] = 1.0;

        let mut weight_full = vec![0.0f32; (d * 2 * w) as usize];
        for row in 0..d as usize {
            let dst = row * (2 * w as usize);
            let src = row * (w as usize);
            weight_full[dst..dst + w as usize].copy_from_slice(&weight_r0[src..src + w as usize]);
            weight_full[dst + w as usize..dst + 2 * w as usize]
                .copy_from_slice(&weight_r1[src..src + w as usize]);
        }

        let mut residual = vec![0.0f32; d as usize];
        residual[1] = 2.0f32.powi(-10);
        let zeros = vec![0.0f32; d as usize];

        // 1. P = 1 (`unrounded = 0`): rounds scaled projection to BF16 before adding residual.
        let p1_out = run(2, &residual, &gated_full, &weight_full, 0);
        let expected_c0 = 2.0f32.powi(-9);
        let p0_w = 1.0f32 + 2.0f32.powi(-8);
        let p1_w = 2.0f32.powi(-9);
        let res_w = 2.0f32.powi(-10);
        let expected_c1 = res_w + round_bf16(p0_w + p1_w);
        assert_eq!(
            p1_out[0].to_bits(),
            expected_c0.to_bits(),
            "backend={:?} p1_out[0]={} ({:#x}) expected={} ({:#x}) p1_out[1]={} ({:#x}) expected_c1={} ({:#x})",
            device.backend(),
            p1_out[0],
            p1_out[0].to_bits(),
            expected_c0,
            expected_c0.to_bits(),
            p1_out[1],
            p1_out[1].to_bits(),
            expected_c1,
            expected_c1.to_bits(),
        );
        assert_eq!(p1_out[1].to_bits(), expected_c1.to_bits());

        // 2. Old buggy P = 2 (`unrounded = 0` per rank): exhibits ~6e-2 cancellation error on ch 0
        //    and wrong BF16 rounding on ch 1!
        let old_r0 = run(1, &zeros, &gated_r0, &weight_r0, 0);
        let old_r1 = run(1, &zeros, &gated_r1, &weight_r1, 0);
        let old_err_c0 = ((old_r0[0] + old_r1[0]) - expected_c0).abs();
        assert!(
            old_err_c0 > 5.0e-2,
            "expected ~6e-2 BF16 double-rounding cancellation error, got {old_err_c0}"
        );
        assert_ne!(
            (residual[1] + old_r0[1] + old_r1[1]).to_bits(),
            p1_out[1].to_bits(),
            "per-rank BF16 rounding must differ on the witness"
        );

        // 3. Fixed P = 2 (`unrounded = 1` per rank + one round_bf16 after F32 sum, before residual):
        let new_r0 = run(1, &zeros, &gated_r0, &weight_r0, 1);
        let new_r1 = run(1, &zeros, &gated_r1, &weight_r1, 1);
        let new_c0 = residual[0] + round_bf16(new_r0[0] + new_r1[0]);
        let new_c1 = residual[1] + round_bf16(new_r0[1] + new_r1[1]);
        assert!(
            (new_c0 - expected_c0).abs() < 1e-6,
            "unrounded F32 partials must cancel cleanly: got {new_c0} vs {expected_c0}"
        );
        assert_eq!(
            new_c0.to_bits(),
            p1_out[0].to_bits(),
            "P = 2 must match P = 1 bit-for-bit on canceling partials"
        );
        assert_eq!(
            new_c1.to_bits(),
            p1_out[1].to_bits(),
            "P = 2 must match P = 1 bit-for-bit on witness (p0=1+2^-8, p1=2^-9, residual=2^-10)"
        );
        // Verify witness also distinguishes missing final round and rounding after residual:
        assert_ne!(
            (residual[1] + (new_r0[1] + new_r1[1])).to_bits(),
            p1_out[1].to_bits(),
            "missing final round_bf16 must differ on the witness"
        );
        assert_ne!(
            round_bf16(residual[1] + new_r0[1] + new_r1[1]).to_bits(),
            p1_out[1].to_bits(),
            "rounding after residual must differ on the witness"
        );
    }
}
