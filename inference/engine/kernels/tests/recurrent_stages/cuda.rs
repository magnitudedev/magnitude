//! CUDA coverage beyond the recurrent cases shared across all targets.
use super::*;

#[test]
fn every_value_head_group_matches_the_interpreter() {
    for device in seismic_native_tests::devices(&[BackendName::Cuda]) {
        for (value_heads, grouped) in [(4, false), (8, true), (12, false), (12, true), (16, false)]
        {
            let geometry = Geometry {
                key_heads: 4,
                value_heads,
                ..SMALL
            };
            let case = Case::new(geometry, 20, vec![slot(20, 17, 1, 3)], grouped, 5);
            let exact = case.served(&device);
            case.check_fidelity(&device, &exact);
            check(
                &format!("CUDA NV {value_heads} grouped {grouped}"),
                &case,
                &exact,
                &case.oracle(),
                between(step_of(&device), ORACLE),
            );
        }
    }
}

#[test]
fn every_catalog_value_head_count_matches_the_host() {
    for device in seismic_native_tests::devices(&[BackendName::Cuda]) {
        for value_heads in [16, 32, 48, 64] {
            let geometry = Geometry {
                key_heads: 16,
                value_heads,
                width: 128,
                banks: 5,
                ..SMALL
            };
            let case = Case::new(geometry, 128, vec![slot(128, 100, 1, 3)], false, 23)
                .with_bf16_activations();
            let exact = case.served(&device);
            case.check_fidelity(&device, &exact);
            check(
                &format!("CUDA NK 16 NV {value_heads} prefill 128"),
                &case,
                &exact,
                &case.host(),
                against_host(step_of(&device)),
            );
        }
    }
}

#[test]
fn prefill_preserves_published_state_across_specialization_and_slab_reuse() {
    for device in seismic_native_tests::devices(&[BackendName::Cuda]) {
        let wide = Geometry {
            width: 128,
            banks: 5,
            tape: 4,
            ..SMALL
        };
        let long = Case::new(wide, 100, vec![slot(100, 70, 1, 2)], true, 12);
        let qwen = Geometry {
            key_heads: 16,
            value_heads: 32,
            tape: 0,
            ..wide
        };
        let prefill =
            Case::new(qwen, 32, vec![slot(32, 32, 1, 2)], false, 41).with_bf16_activations();
        for case in [long, prefill] {
            let label = format!("CUDA {} rows", case.rows);
            let output = case.served(&device);
            case.check_fidelity(&device, &output);
            let general = case.run(&device, RowRegime::General);
            let reused = case.run_slots(
                &device,
                row_regime(case.rows),
                true,
                case.slots.len(),
                PrecisionContract::Exact,
            );
            exact_outcome(&label, &general, &output);
            exact_outcome(&label, &output, &reused);
            check(
                &label,
                &case,
                &output,
                &case.host(),
                against_host(step_of(&device)),
            );
        }
    }
}
