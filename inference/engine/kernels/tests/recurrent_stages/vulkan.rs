//! Values outside the finite half range must survive recurrence and tape publication.
use super::*;

#[test]
fn large_initial_state_is_preserved_without_narrowing() {
    for device in seismic_native_tests::devices(&[BackendName::Vulkan]) {
        let mut case = Case::new(SMALL, 16, vec![slot(16, 16, 1, 3)], false, 99);
        case.projection.fill(0.0);
        case.window.fill(0.0);
        case.rate.fill(0.0);
        case.time_bias.fill(0.0);
        case.delta.fill(0.0);
        let bank = SMALL.delta_bank();
        let big = 131_072.0_f32;
        case.delta[bank..2 * bank].fill(big);
        let actual = case.served(&device);
        let candidate = case.check_fidelity(&device, &actual);
        for actual in [&actual, &candidate] {
            assert!(actual.gated.iter().all(|&x| x == 0.0));
            assert!(
                actual.delta[3 * bank..4 * bank]
                    .iter()
                    .all(|&x| x.to_bits() == big.to_bits())
            );
        }
        exact_outcome(
            "Vulkan initial state",
            &case.run(&device, RowRegime::General),
            &actual,
        );
    }
}

#[test]
fn state_and_tape_survive_a_large_value_after_the_first_sixteen_rows() {
    for device in seismic_native_tests::devices(&[BackendName::Vulkan]) {
        for (width, stop, seed) in [(32, 32, 107), (96, 16, 113), (96, 32, 119)] {
            let geometry = Geometry {
                width,
                tape: 4,
                ..SMALL
            };
            let rows = stop + geometry.tape;
            let mut case = Case::new(geometry, rows, vec![slot(rows, stop, 1, 3)], false, seed);
            if width == 96 {
                // A distinct row and column signature exposes transposed or stale state.
                let bank = geometry.delta_bank();
                let src = &mut case.delta[bank..2 * bank];
                for h in 0..geometry.value_heads {
                    for r in 0..width {
                        for c in 0..width {
                            src[(h * width + r) * width + c] =
                                0.05 * (h as f32 + 1.0) + 0.003 * r as f32 - 0.002 * c as f32;
                        }
                    }
                }
            }
            if stop == 32 {
                // Guarantee the convolved V, not just its input, exceeds half range.
                let v = 2 * geometry.key_heads * width;
                case.projection[20 * geometry.projection_width() + v] = 100_000.0;
                case.convolution[(v + 1) * geometry.convolution - 1] = 1.0;
            }
            let label = format!("Vulkan W={width} stop={stop}");
            let actual = case.served(&device);
            let host = case.host();
            check(
                &label,
                &case,
                &actual,
                &host,
                against_host(step_of(&device)),
            );
            exact_outcome(&label, &case.run(&device, RowRegime::General), &actual);

            // Retain a direct relative limit even when the large value makes
            // the propagated worst-case roundoff envelope much wider.
            let candidate = case.check_fidelity(&device, &actual);
            if stop == 32 {
                for actual in [&actual, &candidate] {
                    for (name, got, expected) in [
                        ("gated", &actual.gated, &host.gated),
                        ("delta", &actual.delta, &host.delta),
                        ("tape", &actual.tape, &host.tape),
                    ] {
                        for (index, (&g, &w)) in got.iter().zip(expected).enumerate() {
                            assert!(
                                (g - w).abs() <= 5e-3 * w.abs().max(1.0),
                                "{label} {name}[{index}] got {g}, expected {w}"
                            );
                        }
                    }
                }
            }
        }
    }
}
