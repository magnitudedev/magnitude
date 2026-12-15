//! Streamed expert routing uses device-signalled requests and host-published
//! leases. Exercise both sides against the same mapped ring headers.

use super::{f32_tensor, i32_tensor, read_f32, read_i32, read_u32, u32_tensor};
use magnitude_kernels::entries::{
    constants, routed_copy, routed_down, routed_down_sited, routed_land, routed_list_grid, routed_output_project,
    routed_output_sited, routed_output_streamed, routed_pass_map, routed_round, routed_route_streamed,
    routed_scratch_grids, routed_scratch_request, routed_seed_commit, routed_select_streamed, routed_site_request,
    routed_stage_host, routed_step,
};
use seismic::kernel::{
    bind_lease_payload_planes, CertifiedTensor, ChannelAbi, ChannelHeaderWord, ChannelRecordState, DeviceReaper,
    KernelEntry, LeaseHandle, RingHandle,
};
use seismic::{Charges, Device, Element, Tensor};
use seismic_native_tests::every_device;
use std::sync::Arc;

fn ring(records: u32, abi: ChannelAbi) -> RingHandle {
    RingHandle::new(records, abi, Arc::new(DeviceReaper::new())).unwrap()
}

// Lease results belong to the submission's ring reservation. Submit the
// generated arguments in a batch and inspect that exact reservation on return.
fn check_request<'a, E: KernelEntry>(
    device: &Device,
    ring: &RingHandle,
    requested: bool,
    spec: E::Spec,
    dims: &[(&'static str, u64)],
    args: impl FnOnce(u64, u64) -> E::Args<'a>,
) {
    let kernel = device.prepare_kernel::<E>(&spec).unwrap();
    let (lease, _) = ring.instance().reserve_device_signal(Vec::new()).unwrap();
    let key = lease.key();
    let args = args(u64::from(key.physical_record), key.epoch);
    E::validate_optional_ports(&spec, &args).unwrap();
    let mut encoded = E::bind_args(&args, None);
    encoded.push_dim("FLIGHT", u64::from(ring.record_count()));
    encoded.push_dim("LANES", 1);
    for &(name, value) in dims {
        encoded.push_dim(name, value);
    }
    let mut batch = device.batch();
    batch.enqueue_encoded(&kernel.bind_encoded(&encoded).unwrap(), &encoded).unwrap();
    batch.submit().unwrap().wait().unwrap();
    let observed = ring.instance().load_header(key.physical_record).unwrap();
    let expected = if requested {
        ChannelHeaderWord::try_pack(key.epoch, ChannelRecordState::InFlight, 0, false, false).unwrap()
    } else {
        ChannelHeaderWord(0)
    };
    assert_eq!(observed, expected, "{} at {key:?}", E::NAME);
    assert_eq!(ring.instance().complete_device_signal(lease), 1);
}

#[test]
fn front_rows_pack_only_their_preceding_guess_kinds() {
    for device in every_device() {
        let guesses = u32_tensor(&device, &[5, 2], &[11, 2, 22, 1, 33, 3, 44, 1, 55, 3]);
        let mut guess_kinds = u32_tensor(&device, &[1], &[u32::MAX]);
        let kernel = device
            .prepare_kernel::<routed_step::Entry>(&routed_step::Spec {
                precision: Default::default(),
            })
            .unwrap();
        for (front_mask, expected) in [(0b10111, (2 << 2) | (1 << 4) | (1 << 8)), (0, 0)] {
            kernel
                .dispatch_in_place(&routed_step::Args {
                    front_mask,
                    guesses: &guesses,
                    guess_kinds: &mut guess_kinds,
                })
                .unwrap();
            assert_eq!(read_u32(&guess_kinds), [expected]);
        }
    }
}

#[test]
fn scratch_request_counts_every_active_owned_choice() {
    for device in every_device() {
        let scratch = ring(2, routed_scratch_request::Entry::scratch_ring_abi());
        let routes = i32_tensor(&device, &[3, 4], &[2, 0, -1, 3, 2, 3, 0, 1, 3, 2, -1, 1]);
        for (resident, active_rows, expected) in [
            (false, 3, [2, 2, 3, 3, 0]),
            (false, 2, [2, 1, 2, 2, 0]),
            (false, 0, [0; 5]),
            (true, 3, [91; 5]),
        ] {
            let mut flags = u32_tensor(&device, &[5], &[91; 5]);
            check_request::<routed_scratch_request::Entry>(
                &device,
                &scratch,
                !resident,
                routed_scratch_request::Spec {
                    precision: Default::default(),
                },
                &[],
                |slot, epoch| routed_scratch_request::Args {
                    routes: CertifiedTensor::host(&routes),
                    active_rows,
                    resident,
                    flags: &mut flags,
                    scratch_ring: &scratch,
                    slot,
                    ask_lane: 0,
                    epoch,
                },
            );
            assert_eq!(read_u32(&flags), expected);
        }
    }
}

#[test]
fn scratch_windows_park_and_commit_only_their_own_epoch() {
    for device in every_device() {
        let rounds = ring(4, routed_round::Entry::round_ring_abi());
        let grids_kernel = device
            .prepare_kernel::<routed_scratch_grids::Entry>(&routed_scratch_grids::Spec {
                precision: Default::default(),
            })
            .unwrap();
        let commit_kernel = device
            .prepare_kernel::<routed_seed_commit::Entry>(&routed_seed_commit::Spec {
                precision: Default::default(),
            })
            .unwrap();
        let dsts = u32_tensor(&device, &[3], &[4, 1, 0]);
        let dims = &[("FLIGHT", 2), ("LANES", 2)];
        let (other, _) = rounds.instance().signal_record(2, Vec::new()).unwrap();
        rounds.instance().publish_prefix(other.key(), 7, false, true).unwrap();
        // Four records in rounds of two. A following window replaces the
        // empty arrival otherwise needed to prove the last reader finished.
        for (status, parks, answered) in [
            (None, 4, false),
            (Some(ChannelRecordState::Cancelled), 0, false),
            (Some(ChannelRecordState::Ready), 3, true),
            (Some(ChannelRecordState::InFlight), 2, true),
        ] {
            let (lease, _) = rounds.instance().signal_record(3, Vec::new()).unwrap();
            let key = lease.key();
            if let Some(state) = status {
                if answered {
                    let followed = state == ChannelRecordState::InFlight;
                    rounds.instance().publish_prefix(key, 4, followed, !followed).unwrap();
                } else {
                    rounds.instance().mark_terminal(key, state).unwrap();
                }
            }
            let mut grids = u32_tensor(&device, &[4, 3], &[u32::MAX; 12]);
            grids_kernel
                .dispatch_with_dims(
                    &routed_scratch_grids::Args {
                        ring: &rounds,
                        slot: 1,
                        window_base: 1,
                        epoch: key.epoch,
                        round_records: 2,
                        grids: &mut grids,
                    },
                    &Default::default(),
                    dims,
                )
                .unwrap();
            let expected: Vec<_> = (0..4)
                .flat_map(|i| [if i < parks { constants::LAND_GROUPS as u32 } else { 0 }, 1, 1])
                .collect();
            assert_eq!(read_u32(&grids), expected, "{status:?}");
            for (list_epoch, step_epoch) in [
                (key.epoch, key.epoch),
                (key.epoch + (1 << 32), key.epoch),
                (key.epoch + 1, key.epoch + 1),
            ] {
                let mut commits = Tensor::zeros(&Charges::tally(&device), Element::u64(), &[5]).unwrap();
                commit_kernel
                    .dispatch_with_dims(
                        &routed_seed_commit::Args {
                            list_epoch,
                            step_epoch,
                            list_count: 2,
                            list_dsts: CertifiedTensor::host(&dsts),
                            ring: &rounds,
                            slot: 1,
                            last_lane: 1,
                            commits: &mut commits,
                        },
                        &Default::default(),
                        dims,
                    )
                    .unwrap();
                let stamp = if answered && list_epoch == key.epoch && step_epoch == key.epoch {
                    key.epoch
                } else {
                    0
                };
                let expected: Vec<_> = [0, stamp, 0, 0, stamp].into_iter().flat_map(u64::to_le_bytes).collect();
                assert_eq!(commits.read_to_host().unwrap(), expected, "{status:?} at {step_epoch}");
            }
            assert_eq!(rounds.instance().complete_device_signal(lease), 1);
        }
        assert_eq!(rounds.instance().complete_device_signal(other), 1);
    }
}

#[test]
fn list_grid_and_copy_respect_epoch_count_and_duplicate_destination_order() {
    const RECORDS: u64 = 72;
    let from: Vec<u32> = (0..RECORDS as u32).chain([17, 23]).collect();
    let to: Vec<_> = (0..RECORDS as u32).rev().chain([0, 1]).collect();
    let step_epoch = (1_u64 << 32) + 9;
    for device in every_device() {
        let len = from.len() as u64;
        let list_from = u32_tensor(&device, &[len], &from);
        let list_to = u32_tensor(&device, &[len], &to);
        let grid_kernel = device
            .prepare_kernel::<routed_list_grid::Entry>(&routed_list_grid::Spec {
                precision: Default::default(),
            })
            .unwrap();
        let charges = Charges::tally(&device);
        let layout = device.backend().resident_layout();
        for (u, n, k) in [
            (Element::f32(), 3, 5),
            (Element::stored("q4k", layout).unwrap(), 32, 256),
            (Element::stored("q5k", layout).unwrap(), 32, 256),
        ] {
            let bytes = u.canonical_byte_len(&[1, n, k]).unwrap() as usize;
            let raw: Vec<_> = (0..RECORDS as usize * bytes).map(|i| (i % 251) as u8).collect();
            let source = Tensor::from_host(&charges, u, &[RECORDS, n, k], &raw).unwrap();
            let copy_kernel = device
                .prepare_kernel::<routed_copy::Entry>(&routed_copy::Spec {
                    u,
                    precision: Default::default(),
                })
                .unwrap();
            for (list_epoch, list_count) in [(step_epoch, 73), (9, 73), (step_epoch, 0)] {
                let count = if list_epoch == step_epoch {
                    list_count as usize
                } else {
                    0
                };
                let mut grid = u32_tensor(&device, &[3], &[23, 9, 9]);
                let mut staged_from = u32_tensor(&device, &[len], &vec![0; from.len()]);
                let mut staged_to = u32_tensor(&device, &[len], &vec![0; to.len()]);
                grid_kernel
                    .dispatch_with_dims(
                        &routed_list_grid::Args {
                            list_epoch,
                            step_epoch,
                            list_count,
                            list_from: CertifiedTensor::host(&list_from),
                            list_to: CertifiedTensor::host(&list_to),
                            staged_from: &mut staged_from,
                            staged_to: &mut staged_to,
                            grid: &mut grid,
                        },
                        &Default::default(),
                        &[("S", RECORDS), ("D", RECORDS)],
                    )
                    .unwrap();
                assert_eq!(read_u32(&grid), [23, u32::from(count != 0), 1]);
                for (staged, original) in [(&staged_from, &from), (&staged_to, &to)] {
                    let staged = read_u32(staged);
                    assert_eq!(staged[..count], original[..count]);
                    assert!(staged[count..].iter().all(|&v| v == 0));
                }
                let mut destination = Tensor::zeros(&charges, u, &[RECORDS, n, k]).unwrap();
                copy_kernel
                    .dispatch_in_place(&routed_copy::Args {
                        source: &source,
                        list_epoch,
                        step_epoch,
                        list_count,
                        list_from: CertifiedTensor::host(&list_from),
                        list_to: CertifiedTensor::host(&list_to),
                        destination: &mut destination,
                    })
                    .unwrap();
                let mut expected = vec![0u8; raw.len()];
                for (&s, &d) in from.iter().zip(&to).take(count) {
                    let (s, d) = (s as usize * bytes, d as usize * bytes);
                    expected[d..d + bytes].copy_from_slice(&raw[s..s + bytes]);
                }
                let actual = destination.read_to_host().unwrap();
                assert!(actual == expected, "copy {u:?}, count {count}");
            }
        }
    }
}

#[test]
fn windowed_passes_reuse_scratch_and_sum_to_the_resident_projection() {
    // Even experts are resident in reverse order. The odd experts occupy
    // five scratch slots, with three slots reused by the next window.
    let f = Element::f32();
    for device in every_device() {
        let map = device
            .prepare_kernel::<routed_pass_map::Entry>(&routed_pass_map::Spec {
                precision: Default::default(),
            })
            .unwrap();
        let down = device
            .prepare_kernel::<routed_down::Entry>(&routed_down::Spec {
                a: f,
                r: f,
                edw: f,
                has_tier_down: true,
                precision: Default::default(),
            })
            .unwrap();
        let product = f32_tensor(&device, &[1, 16, 1], &[1.; 16]);
        let weights = f32_tensor(&device, &[1, 16], &(1..=16).map(|x| x as f32).collect::<Vec<_>>());
        let bank = f32_tensor(&device, &[8, 1, 1], &[15., 13., 11., 9., 7., 5., 3., 1.]);
        let mut base = f32_tensor(&device, &[1, 1], &[0.]);
        let scratch = f32_tensor(&device, &[5, 1, 1], &[2., 4., 6., 8., 10.]);
        // Include a missing bank hit, an overridden hit, and a row beyond 256.
        let mut records = vec![3; 259];
        let mut placements = vec![-1; 259];
        let mut expected = vec![-1; 259];
        records[256] = -1;
        placements[256..].copy_from_slice(&[-2, 3, -2]);
        expected[256..].copy_from_slice(&[-1, -5, 3]);
        for window in 0..2 {
            if window == 1 {
                scratch
                    .slice_leading(0, 3)
                    .unwrap()
                    .write_from_host(
                        &[12f32, 14., 16.]
                            .into_iter()
                            .flat_map(f32::to_le_bytes)
                            .collect::<Vec<_>>(),
                    )
                    .unwrap();
            }
            for i in 0..16 {
                let row = (i / 2) as i32;
                let in_bank = i % 2 == 0;
                records[i] = if in_bank { 7 - row } else { -1 };
                (placements[i], expected[i]) = if in_bank && window == 0 {
                    (-2, records[i])
                } else if !in_bank && row / 5 == window {
                    (row % 5, -2 - row % 5)
                } else {
                    (-1, -1)
                };
            }
            let bank_map = i32_tensor(&device, &[259], &records);
            let places = i32_tensor(&device, &[259], &placements);
            let mut resolved = i32_tensor(&device, &[259], &[99; 259]);
            map.dispatch_with_dims(
                &routed_pass_map::Args {
                    bank_map: CertifiedTensor::host(&bank_map),
                    window: CertifiedTensor::host(&places),
                    resolved: &mut resolved,
                },
                &Default::default(),
                &[("R", 8), ("S", 5)],
            )
            .unwrap();
            assert_eq!(read_i32(&resolved), expected, "window {window}");

            let sources = resolved.slice_leading(0, 16).unwrap().reshape(&[1, 16]).unwrap();
            let mut out = f32_tensor(&device, &[1, 1], &[f32::NAN]);
            down.dispatch_in_place(&routed_down::Args {
                base: &base,
                product: &product,
                sources: CertifiedTensor::host(&sources),
                weights: &weights,
                expert_down: &bank,
                tier_down: Some(&scratch),
                out: &mut out,
            })
            .unwrap();
            base = out;
        }
        let resident: i32 = (1..=16).map(|v| v * v).sum();
        assert_eq!(read_f32(&base), [resident as f32]);
    }
}

#[test]
fn streamed_routes_rank_ties_resolve_placements_and_request_only_owned_misses() {
    let f = Element::f32();
    let dims = [("S", 3), ("TR", 2), ("L", 6), ("V", 2), ("F", 4), ("EH", 4)];
    for device in every_device() {
        let file = ring(2, routed_route_streamed::Entry::file_ring_abi());
        let rows = [2., 0., 0., 0., 0., 2., 0., 0.];
        let residual = f32_tensor(&device, &[2, 4], &rows);
        let norm = f32_tensor(&device, &[4], &[1.; 4]);
        // The two rows select different columns. At the cutoff the higher
        // expert wins a tie. Slots store the selected experts in reverse rank.
        let router = f32_tensor(
            &device,
            &[6, 4],
            &[
                1., 0., 0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1.5, 1.5, 0., 0., 0., 0., 0., 0., 0., 1., 0., 0.,
            ],
        );
        let shared = f32_tensor(&device, &[4], &[0.; 4]);
        let scale = [1., 2., 3., 4., 5., 6.];
        let scales = f32_tensor(&device, &[6], &scale);
        let bias = f32_tensor(&device, &[6], &[0., 0., 0., 0., 0.45, 0.]);
        let missing = [0, -1, -1, 1, -2, -3];
        let mapped = [2, -1, -3, 1, -2, 0];
        for (e_start, e_end, placement, forced, requested) in [
            (0, 6, missing, None, true),
            (3, 6, missing, None, false),
            (0, 2, missing, None, false),
            (0, 6, mapped, None, false),
            // Forced choices select sources. The router still reports
            // its own top K and their scores.
            (0, 6, mapped, Some([1, 2, 3, 4, 5, 0]), true),
        ] {
            let places = i32_tensor(&device, &[6], &placement);
            let forced_routes = forced.as_ref().map(|ids| u32_tensor(&device, &[2, 3], ids));
            for general in [false, true] {
                let mut routes = u32_tensor(&device, &[2, 3], &[u32::MAX; 6]);
                let mut sources = i32_tensor(&device, &[2, 3], &[99; 6]);
                let mut weights = f32_tensor(&device, &[2, 3], &[f32::NAN; 6]);
                let mut normalized = f32_tensor(&device, &[2, 4], &[f32::NAN; 8]);
                let (selected, scores) = if general {
                    check_request::<routed_select_streamed::Entry>(
                        &device,
                        &file,
                        requested,
                        routed_select_streamed::Spec {
                            k: 3,
                            score: routed_select_streamed::RouterScore::Sigmoid,
                            norm_kind: routed_select_streamed::WeightNorm::Sum,
                            a: f,
                            nw: f,
                            rnw: f,
                            rw: f,
                            sg: f,
                            su: f,
                            sd: f,
                            has_bias: true,
                            has_media_bias: false,
                            has_media_mask: false,
                            has_expert_scale: true,
                            has_norm: true,
                            has_router_norm: true,
                            has_forced_routes: forced.is_some(),
                            precision: Default::default(),
                        },
                        &dims,
                        |slot, epoch| routed_select_streamed::Args {
                            residual: &residual,
                            norm: Some(&norm),
                            router_norm: Some(&norm),
                            router: &router,
                            bias: Some(&bias),
                            media_bias: None,
                            media_mask: None,
                            expert_scale: Some(&scales),
                            e_start,
                            e_end,
                            forced_routes: forced_routes.as_ref().map(CertifiedTensor::host),
                            placement: CertifiedTensor::host(&places),
                            file_ring: &file,
                            slot,
                            lane: 0,
                            epoch,
                            eps: 0.,
                            norm_eps: 0.,
                            scale: 1.,
                            normalized: &mut normalized,
                            routes: &mut routes,
                            weights: &mut weights,
                            sources: &mut sources,
                        },
                    );
                    // The bias affects the chosen expert, never its weight.
                    ([2, 4, 3, 5, 4, 3], [2f32, 0., 3.].map(|x| 1. / (1. + (-x).exp())))
                } else {
                    let mut coefficient = f32_tensor(&device, &[2], &[f32::NAN; 2]);
                    check_request::<routed_route_streamed::Entry>(
                        &device,
                        &file,
                        requested,
                        routed_route_streamed::Spec {
                            k: 3,
                            normalize: true,
                            a: f,
                            nw: f,
                            rw: f,
                            srw: f,
                            sg: f,
                            su: f,
                            sd: f,
                            has_norm: false,
                            has_expert_scale: true,
                            has_forced_routes: forced.is_some(),
                            precision: Default::default(),
                        },
                        &dims[..5],
                        |slot, epoch| routed_route_streamed::Args {
                            residual: &residual,
                            norm: None,
                            router: &router,
                            shared_router: &shared,
                            expert_scale: Some(&scales),
                            e_start,
                            e_end,
                            forced_routes: forced_routes.as_ref().map(CertifiedTensor::host),
                            placement: CertifiedTensor::host(&places),
                            file_ring: &file,
                            slot,
                            lane: 0,
                            epoch,
                            eps: 0.,
                            normalized: &mut normalized,
                            routes: &mut routes,
                            scores: &mut weights,
                            coefficient: &mut coefficient,
                            sources: &mut sources,
                        },
                    );
                    assert_eq!(read_f32(&coefficient), [0.5; 2]);
                    ([0, 2, 3, 2, 5, 3], [2f32, 2., 3.].map(f32::exp))
                };
                assert_eq!(read_u32(&routes), selected);
                assert_eq!(read_f32(&normalized), rows);
                assert_eq!(
                    read_i32(&sources),
                    forced.unwrap_or(selected).map(|e| {
                        if (e_start..e_end).contains(&e) {
                            placement[e as usize]
                        } else {
                            -1
                        }
                    })
                );
                let sum: f32 = scores.iter().sum();
                let expected: Vec<_> = selected
                    .iter()
                    .enumerate()
                    .map(|(i, &e)| scores[i % 3] / sum * scale[e as usize])
                    .collect();
                super::assert_near("streamed weights", &read_f32(&weights), &expected, 1e-6, 0.);
            }
        }
    }
}

#[test]
fn host_staging_preserves_sources_and_copies_only_selected_tiers() {
    let f = Element::f32();
    for device in every_device() {
        let stage = ring(1, routed_stage_host::Entry::stage_ring_abi());
        let placement = [1, -3, -1, -2, 0, 2];
        let front = i32_tensor(&device, &[2, 3], &placement);
        let tiers = i32_tensor(&device, &[4], &[1, -1, 0, 1]);
        let gate = f32_tensor(&device, &[2, 1, 2], &[1., 2., 3., 4.]);
        let up = f32_tensor(&device, &[2, 1, 2], &[5., 6., 7., 8.]);
        let down = f32_tensor(&device, &[2, 2, 1], &[9., 10., 11., 12.]);
        for (stage_count, publish_host) in [(0, false), (0, true), (3, false)] {
            let mut back = i32_tensor(&device, &[2, 3], &[99; 6]);
            let mut expert_gate = f32_tensor(&device, &[4, 1, 2], &[-1.; 8]);
            let mut expert_up = f32_tensor(&device, &[4, 1, 2], &[-1.; 8]);
            let mut expert_down = f32_tensor(&device, &[4, 2, 1], &[-1.; 8]);
            check_request::<routed_stage_host::Entry>(
                &device,
                &stage,
                publish_host,
                routed_stage_host::Spec {
                    ug: f,
                    uu: f,
                    ud: f,
                    has_tier_gate: true,
                    has_expert_gate: true,
                    precision: Default::default(),
                },
                &[],
                |slot, epoch| routed_stage_host::Args {
                    front_sources: CertifiedTensor::host(&front),
                    stage_tiers: CertifiedTensor::host(&tiers),
                    stage_count,
                    publish_host,
                    tier_gate: Some(&gate),
                    tier_up: &up,
                    tier_down: &down,
                    expert_gate: Some(&mut expert_gate),
                    expert_up: &mut expert_up,
                    expert_down: &mut expert_down,
                    back_sources: &mut back,
                    stage_ring: &stage,
                    slot,
                    lane: 0,
                    epoch,
                },
            );
            assert_eq!(read_i32(&back), placement);
            for (plane, v) in [(&expert_gate, 1.), (&expert_up, 5.), (&expert_down, 9.)] {
                let expected = if stage_count == 0 {
                    [-1.; 8]
                } else {
                    [v + 2., v + 3., -1., -1., v, v + 1., -1., -1.]
                };
                assert_eq!(read_f32(plane), expected);
            }
        }
    }
}

// A lease consumed by a generated call seals when its Args drop. Publish
// the host completion fence independently and require both before reuse.
fn with_answer(
    ring: &RingHandle,
    planes: &[(&str, &Tensor)],
    status: Option<ChannelRecordState>,
    count: u16,
    consume: impl FnOnce(Option<LeaseHandle>),
) {
    let Some(state) = status else {
        consume(None);
        return;
    };
    let (ticket, _) = ring.instance().signal_record(0, Vec::new()).unwrap();
    let key = ticket.key();
    bind_lease_payload_planes(&ticket, ring, planes.iter().map(|&(name, t)| (name.to_owned(), t))).unwrap();
    if state == ChannelRecordState::Ready {
        ring.instance().publish_prefix(key, count, false, true).unwrap();
    } else {
        ring.instance().mark_terminal(key, state).unwrap();
    }
    ticket.bind_producer_fence(Arc::new(seismic::kernel::AtomicFence::completed()));
    assert_eq!(ring.poll_reclaim(), 0);
    consume(Some(ticket));
    assert_eq!(ring.poll_reclaim(), 1);
    assert_eq!(ring.instance().load_header(0).unwrap(), ChannelHeaderWord(0));
}

#[test]
fn sited_request_prices_distinct_experts_and_publishes_every_choice_together() {
    for device in every_device() {
        let site = ring(1, routed_site_request::Entry::site_ring_abi());
        let rows = [1., -2., 3., 4., 5., -6.];
        let normalized = super::tensors::tensor(&device, seismic_lang::types::DType::BF16, &[2, 3], &rows);
        let ids = [2, 3, 1, 3, 0, 2];
        let routes = u32_tensor(&device, &[2, 3], &ids);
        let weights = [0.25, 0.5, 0.75, 0.5, 0.125, 0.25];
        let scores = f32_tensor(&device, &[2, 3], &weights);
        let placement = [-4, -2, -3, -2, 1, -4];
        // At 100 ns per link transfer and 80 ns per CPU expert, offload
        // the one-row expert and then the first of two two-row experts.
        // Contention can make the unsplit queue the least expensive again.
        for (priced, cpu, contended, expected) in [
            (0, 1, 0, [-1; 6]),
            (1, 80, 0, [2, -1, 1, -1, -1, 2]),
            (1, 180, 180, [-1; 6]),
            (1, 1, 0, [2, 0, 1, 0, -1, 2]),
        ] {
            let mut words = [0; constants::POLICY_WORDS as usize];
            words[constants::POLICY_PRICED as usize] = priced;
            words[constants::POLICY_CPU_NS as usize] = cpu;
            words[constants::POLICY_LINK_NS as usize] = 100;
            words[constants::POLICY_LINK_CONTENDED_NS as usize] = contended;
            let policy = i32_tensor(&device, &[constants::POLICY_WORDS], &words);
            let mut sources = i32_tensor(&device, &[2, 3], &placement);
            let mut site_rows = f32_tensor(&device, &[2, 3], &[91.; 6]);
            let mut site_assignments = i32_tensor(&device, &[2, 3], &[91; 6]);
            let mut site_routes = i32_tensor(&device, &[2, 3], &[91; 6]);
            let mut site_scores = f32_tensor(&device, &[2, 3], &[91.; 6]);
            check_request::<routed_site_request::Entry>(
                &device,
                &site,
                true,
                routed_site_request::Spec {
                    a: Element::bf16(),
                    precision: Default::default(),
                },
                &[("E", 4), ("S", 2), ("TR", 3)],
                |slot, epoch| routed_site_request::Args {
                    normalized: &normalized,
                    routes: CertifiedTensor::host(&routes),
                    scores: &scores,
                    sources: &mut sources,
                    policy: &policy,
                    site_rows: &mut site_rows,
                    site_assignments: &mut site_assignments,
                    site_routes: &mut site_routes,
                    site_scores: &mut site_scores,
                    site_ring: &site,
                    slot,
                    lane: 0,
                    epoch,
                },
            );
            assert_eq!(read_f32(&site_rows), rows);
            assert_eq!(read_f32(&site_scores), weights);
            assert_eq!(read_i32(&site_routes), ids.map(|v| v as i32));
            assert_eq!(read_i32(&site_assignments), expected);
            assert_eq!(
                read_i32(&sources),
                std::array::from_fn::<_, 6, _>(|i| if expected[i] < 0 { placement[i] } else { -1 })
            );
        }
    }
}

const ANSWERS: [Option<ChannelRecordState>; 4] = [
    None,
    Some(ChannelRecordState::Ready),
    Some(ChannelRecordState::TimedOut),
    Some(ChannelRecordState::Cancelled),
];

#[test]
fn streamed_and_split_projections_join_only_a_ready_site_answer() {
    let f = Element::f32();
    for device in every_device() {
        let site = ring(1, routed_site_request::Entry::site_ring_abi());
        let charges = Charges::tally(&device);
        let site_output = f32_tensor(&device, &[2, 2], &[8., -4., 2., -3.]);
        let planes = [("site_output", &site_output)];
        let base = f32_tensor(&device, &[2, 2], &[2., 3., 4., 5.]);
        let residual = f32_tensor(&device, &[2, 2, 2], &[2., 3., 4., 5., 6., 7., 8., 9.]);
        let inject = f32_tensor(&device, &[2, 2], &[1., 2., -1., 0.5]);
        let expert_product = f32_tensor(&device, &[2, 3, 1], &[1., 2., 99., 3., 4., 99.]);
        let shared_product = f32_tensor(&device, &[2, 1], &[2., 3.]);
        let bank = f32_tensor(&device, &[1, 2, 1], &[2., 4.]);
        let tier = f32_tensor(&device, &[1, 2, 1], &[1., 3.]);
        let shared = f32_tensor(&device, &[2, 1], &[2., 6.]);
        let sources = i32_tensor(&device, &[2, 3], &[0, -2, -1, -2, 0, -1]);
        let weights = f32_tensor(&device, &[2, 3], &[0.5, 0.25, 1., 0.5, 0.25, 1.]);
        let coefficient = f32_tensor(&device, &[2], &[0.5, 1.]);
        let mut published = f32_tensor(&device, &[2, 3, 2], &[f32::NAN; 12]);
        let mut shared_pub = f32_tensor(&device, &[2, 2], &[f32::NAN; 4]);
        device
            .prepare_kernel::<routed_output_project::Entry>(&routed_output_project::Spec {
                a: f,
                edw: f,
                sdw: f,
                has_tier_down: true,
                precision: Default::default(),
            })
            .unwrap()
            .dispatch_in_place(&routed_output_project::Args {
                expert_product: &expert_product,
                shared_product: &shared_product,
                sources: CertifiedTensor::host(&sources),
                expert_down: &bank,
                tier_down: Some(&tier),
                shared_down: &shared,
                published: &mut published,
                shared_pub: &mut shared_pub,
            })
            .unwrap();
        assert_eq!(read_f32(&published), [2., 4., 2., 6., 0., 0., 3., 9., 8., 16., 0., 0.]);
        assert_eq!(read_f32(&shared_pub), [4., 12., 6., 18.]);
        for status in ANSWERS {
            let has_site_ticket = status.is_some();
            let [a, b, c, d] = if status == Some(ChannelRecordState::Ready) {
                [8., -4., 2., -3.]
            } else {
                [0.; 4]
            };
            let mut out = Tensor::zeros(&charges, f, &[2, 2]).unwrap();
            with_answer(&site, &planes, status, 0, |site_ticket| {
                device
                    .prepare_kernel::<routed_down_sited::Entry>(&routed_down_sited::Spec {
                        a: f,
                        r: f,
                        has_site_ticket,
                        precision: Default::default(),
                    })
                    .unwrap()
                    .call(
                        &charges,
                        routed_down_sited::Args {
                            base: &base,
                            published: &published,
                            weights: &weights,
                            site_ticket,
                            out: &mut out,
                        },
                    )
                    .unwrap();
            });
            assert_eq!(read_f32(&out), [3.5 + a, 6.5 + b, 7.5 + c, 13.5 + d]);
            let [p, q, r, s] = [3.5 + a, 9.5 + b, 9.5 + c, 26.5 + d];
            let expected = [
                2. + p,
                3. + q,
                4. + 2. * p,
                5. + 2. * q,
                6. - r,
                7. - s,
                8. + r / 2.,
                9. + s / 2.,
            ];
            let mut split = Tensor::zeros(&charges, f, &[2, 2, 2]).unwrap();
            with_answer(&site, &planes, status, 0, |site_ticket| {
                device
                    .prepare_kernel::<routed_output_sited::Entry>(&routed_output_sited::Spec {
                        a: f,
                        has_inject: true,
                        has_site_ticket,
                        precision: Default::default(),
                    })
                    .unwrap()
                    .call(
                        &charges,
                        routed_output_sited::Args {
                            residual: &residual,
                            inject: Some(&inject),
                            published: &published,
                            shared_pub: &shared_pub,
                            scores: &weights,
                            coefficient: &coefficient,
                            site_ticket,
                            out: &mut split,
                        },
                    )
                    .unwrap();
            });
            assert_eq!(read_f32(&split), expected);
            let mut fused = Tensor::zeros(&charges, f, &[2, 2, 2]).unwrap();
            with_answer(&site, &planes, status, 0, |site_ticket| {
                device
                    .prepare_kernel::<routed_output_streamed::Entry>(&routed_output_streamed::Spec {
                        a: f,
                        edw: f,
                        sdw: f,
                        has_inject: true,
                        has_site_ticket,
                        has_tier_down: true,
                        precision: Default::default(),
                    })
                    .unwrap()
                    .call(
                        &charges,
                        routed_output_streamed::Args {
                            residual: &residual,
                            inject: Some(&inject),
                            expert_product: &expert_product,
                            shared_product: &shared_product,
                            sources: CertifiedTensor::host(&sources),
                            scores: &weights,
                            coefficient: &coefficient,
                            expert_down: &bank,
                            tier_down: Some(&tier),
                            shared_down: &shared,
                            site_ticket,
                            out: &mut fused,
                        },
                    )
                    .unwrap();
            });
            assert_eq!(read_f32(&fused), expected);
        }
    }
}

// Two stored experts land in reverse list order, with a skipped record
// and an unpublished tail. Compare every destination byte to a host import.
fn records(
    charges: &Charges,
    [n, k]: [u64; 2],
    (stored, resident): (Element, Element),
    seed: usize,
) -> (Tensor, Tensor, Vec<u8>) {
    let shape = [2, n, k];
    let raw = if stored == Element::bf16() {
        (0..(2 * n * k) as usize)
            .flat_map(|i| ((((i + seed) as f32 % 97.).to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    } else {
        let bytes = stored.canonical_byte_len(&shape).unwrap() as usize;
        let pattern = (0..bytes).map(|i| ((i + seed) % 251) as u8).collect();
        resident.repack_source(stored, &shape, pattern).unwrap()
    };
    let imported = resident.repack_host(stored, &shape, &raw).unwrap();
    let bytes = imported.len() / 2;
    let mut expected = vec![0; bytes * 4];
    expected[bytes..2 * bytes].copy_from_slice(&imported[..bytes]);
    expected[3 * bytes..].copy_from_slice(&imported[bytes..]);
    (
        Tensor::from_host(charges, stored, &shape, &raw).unwrap(),
        Tensor::zeros(charges, resident, &[4, n, k]).unwrap(),
        expected,
    )
}

#[test]
fn file_landings_patch_only_absent_sources_and_import_only_the_published_prefix() {
    for device in every_device() {
        let file = ring(1, routed_route_streamed::Entry::file_ring_abi());
        let charges = Charges::tally(&device);
        let meta = i32_tensor(&device, &[4, 2], &[1, 3, -1, 2, 0, 1, 1, 0]);
        let landed = i32_tensor(&device, &[2, 3], &[1, 0, 3, -1, -3, -1]);
        let original = [-1, 2, -1, -2, -1, -1];
        let bf16 = Element::bf16();
        let dense = (bf16, bf16);
        let wide = (bf16, Element::f32());
        let conversion = |name| {
            let source = Element::named(name).unwrap();
            (
                source,
                source
                    .converted(device.backend().resident_layout(), seismic::OperandRecipe::Rounded)
                    .unwrap(),
            )
        };
        let mx = conversion("gguf_mxfp4");
        let fp8 = conversion("gguf_f8_e4m3_f32_128x128");
        let mx8 = conversion("gguf_f8_e4m3_e8m0_32x32");
        let row8 = conversion("gguf_f8_e4m3_e8m0_1x32");
        for (gated, f, h, up, down) in [
            (true, 5, 7, wide, wide),
            (false, 13, 19, dense, dense),
            (true, 256, 256, conversion("gguf_q4_k"), conversion("gguf_q5_k")),
            (false, 32, 64, conversion("gguf_q5_0"), conversion("gguf_q8_0")),
            (true, 33, 64, mx, dense),
            (true, 64, 35, dense, mx),
            (true, 128, 128, fp8, fp8),
            (true, 32, 64, mx8, mx8),
            (true, 64, 32, row8, row8),
        ] {
            for status in ANSWERS {
                // Failure handling uses the same protocol for every format.
                if status != Some(ChannelRecordState::Ready) && up != wide {
                    continue;
                }
                let ready = status == Some(ChannelRecordState::Ready);
                let (sg, mut gate_dst, gate) = records(&charges, [f, h], up, 11);
                let (su, mut up_dst, up_bytes) = records(&charges, [f, h], up, 23);
                let (sd, mut down_dst, down_bytes) = records(&charges, [h, f], down, 45);
                let mut sources = i32_tensor(&device, &[2, 3], &original);
                let mut planes = vec![
                    ("staging_up", &su),
                    ("staging_down", &sd),
                    ("landing_meta", &meta),
                    ("landed_slots", &landed),
                ];
                if gated {
                    planes.push(("staging_gate", &sg));
                }
                let kernel = device
                    .prepare_kernel::<routed_land::Entry>(&routed_land::Spec {
                        sg: up.0,
                        su: up.0,
                        sd: down.0,
                        ug: up.1,
                        uu: up.1,
                        ud: down.1,
                        has_file_ticket: status.is_some(),
                        has_gate_dst: gated,
                        precision: Default::default(),
                    })
                    .unwrap();
                with_answer(&file, &planes, status, 3, |file_ticket| {
                    kernel
                        .enqueue_call_with_dims(
                            &charges,
                            routed_land::Args {
                                file_ticket,
                                gate_dst: gated.then_some(&mut gate_dst),
                                up_dst: &mut up_dst,
                                down_dst: &mut down_dst,
                                sources: &mut sources,
                            },
                            &[("TR", 2), ("V", 2), ("L", 4)],
                        )
                        .unwrap()
                        .wait()
                        .unwrap();
                });
                assert_eq!(read_i32(&sources), if ready { [1, 2, 3, -2, -3, -1] } else { original });
                for (plane, mut expected, written) in [
                    (&gate_dst, gate, gated),
                    (&up_dst, up_bytes, true),
                    (&down_dst, down_bytes, true),
                ] {
                    if !ready || !written {
                        expected.fill(0);
                    }
                    let actual = plane.read_to_host().unwrap();
                    assert!(actual == expected, "landing {:?} at {status:?}", plane.element());
                }
            }
        }
    }
}

#[test]
fn scratch_rounds_signal_before_the_host_publishes_and_reuse_only_drained_records() {
    use std::time::{Duration, Instant};
    let device = super::numerical_device();
    let rounds = ring(2, routed_round::Entry::round_ring_abi());
    let (other, _) = rounds.instance().signal_record(0, Vec::new()).unwrap();
    let original = rounds.instance().publish_prefix(other.key(), 1, true, true).unwrap();
    let charges = Charges::tally(&device);
    let b = Element::bf16();
    let u = Element::f32();
    let meta = i32_tensor(&device, &[4, 2], &[1, 3, -1, 2, 0, 1, 1, 0]);
    let kernel = device
        .prepare_kernel::<routed_round::Entry>(&routed_round::Spec {
            sg: b,
            su: b,
            sd: b,
            u,
            has_gate_dst: true,
            has_prev_ready: false,
            has_site_ticket: false,
            precision: Default::default(),
        })
        .unwrap();
    for seed in [1, 9] {
        let before = device.qualification_dispatch_count().unwrap();
        let (gate, mut gate_dst, expected_gate) = records(&charges, [5, 7], (b, u), seed);
        let (up, mut up_dst, expected_up) = records(&charges, [5, 7], (b, u), seed + 1);
        let (down, mut down_dst, expected_down) = records(&charges, [7, 5], (b, u), seed + 2);
        let (lease, _) = rounds.instance().reserve_device_signal(Vec::new()).unwrap();
        let key = lease.key();
        assert_eq!(key.physical_record, 1);
        bind_lease_payload_planes(
            &lease,
            &rounds,
            [
                ("conveyor_gate".into(), &gate),
                ("conveyor_up".into(), &up),
                ("conveyor_down".into(), &down),
                ("landing_meta".into(), &meta),
            ],
        )
        .unwrap();
        let mut batch = device.batch();
        {
            let args = routed_round::Args {
                round_ring: &rounds,
                slot: u64::from(key.physical_record),
                round_lane: 0,
                epoch: key.epoch,
                prev_ready: None,
                site_ticket: None,
                gate_dst: Some(&mut gate_dst),
                up_dst: &mut up_dst,
                down_dst: &mut down_dst,
            };
            let mut encoded = routed_round::Entry::bind_args(&args, None);
            for (name, value) in [("FLIGHT", 2), ("LANES", 1), ("V", 2), ("L", 4), ("M", 1)] {
                encoded.push_dim(name, value);
            }
            batch.enqueue_encoded(&kernel.bind_encoded(&encoded).unwrap(), &encoded).unwrap();
        }

        // CUDA has a second compute stream for fills. Bind both calls
        // before parking it so compilation and allocation cannot order
        // either call against the pending fill.
        let side_queue = device.backend() == seismic::BackendName::Cuda && device.fills_beside_compute();
        let readers = side_queue.then(|| {
            let mut independent = device.batch();
            let mut kinds = u32_tensor(&device, &[1], &[0]);
            independent
                .enqueue(
                    &device
                        .prepare_kernel::<routed_step::Entry>(&routed_step::Spec {
                            precision: Default::default(),
                        })
                        .unwrap(),
                    &routed_step::Args {
                        front_mask: 2,
                        guesses: &u32_tensor(&device, &[2, 2], &[0, 3, 0, 0]),
                        guess_kinds: &mut kinds,
                    },
                    &Default::default(),
                )
                .unwrap();
            let mut reader = device.batch();
            let indices = u32_tensor(&device, &[4], &[0, 1, 2, 3]);
            let mut copied = Tensor::zeros(&charges, u, &[4, 5, 7]).unwrap();
            reader
                .enqueue(
                    &device
                        .prepare_kernel::<routed_copy::Entry>(&routed_copy::Spec {
                            u,
                            precision: Default::default(),
                        })
                        .unwrap(),
                    &routed_copy::Args {
                        source: &gate_dst,
                        list_epoch: key.epoch,
                        step_epoch: key.epoch,
                        list_count: 4,
                        list_from: CertifiedTensor::host(&indices),
                        list_to: CertifiedTensor::host(&indices),
                        destination: &mut copied,
                    },
                    &Default::default(),
                )
                .unwrap();
            (independent, kinds, reader, copied)
        });
        std::thread::scope(|scope| {
            // An early answer would race the device's release store.
            let (release, held) = std::sync::mpsc::channel();
            let host = &rounds;
            scope.spawn(move || {
                let start = Instant::now();
                loop {
                    let header = host.instance().load_header(key.physical_record).unwrap();
                    if header.epoch() == key.epoch && header.state() == Some(ChannelRecordState::InFlight) {
                        break;
                    }
                    assert!(
                        start.elapsed() < Duration::from_secs(10),
                        "missing round signal {key:?}"
                    );
                    std::thread::yield_now();
                }
                let independent = !side_queue || held.recv_timeout(Duration::from_secs(2)).is_ok();
                host.instance().publish_prefix(key, 1, false, false).unwrap();
                host.instance().publish_prefix(key, 3, false, true).unwrap();
                assert!(independent, "unrelated step waited for the fill");
            });
            if let Some((independent, kinds, reader, copied)) = readers {
                let (pending, _) = batch.submit_on_fill(&charges, None).unwrap();
                independent.submit().unwrap().wait().unwrap();
                assert!(!pending.is_completed().unwrap());
                let dependent = reader.submit().unwrap();
                release.send(()).unwrap();
                dependent.wait().unwrap();
                pending.wait().unwrap();
                assert_eq!(read_u32(&kinds), [12]);
                assert_eq!(copied.read_to_host().unwrap(), expected_gate);
            } else {
                batch.submit().unwrap().wait().unwrap();
            }
        });
        assert!(device.qualification_dispatch_count().unwrap() > before);
        assert_eq!(rounds.instance().load_header(0).unwrap(), original);
        assert_eq!(rounds.instance().complete_device_signal(lease), 1);
        assert_eq!(gate_dst.read_to_host().unwrap(), expected_gate);
        assert_eq!(up_dst.read_to_host().unwrap(), expected_up);
        assert_eq!(down_dst.read_to_host().unwrap(), expected_down);
    }
    assert_eq!(rounds.instance().complete_device_signal(other), 1);
    let receipt = device.qualification_receipt().unwrap();
    assert!(receipt.dispatch_count() >= 2);
    eprintln!("numerical qualification: {} submitted invocations", receipt.dispatch_count());
}
