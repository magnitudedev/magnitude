//! Comprehensive tests for Seismic single-owner resident-state hot-reload
//! generation runtime (`seismic_runtime::execution::generation`).
//!
//! Covers:
//! 1. Live generation swap `G1 -> G2` while `G1` has an active in-flight pin and
//!    attached device fence (old `G1` stays alive until pin + fence drain, then
//!    retires immediately; new submissions immediately use `G2`).
//! 2. Private execution through the registry's staged cohort and actual CPU
//!    tensor views. Overlapping state and scratch aliases observe private
//!    writes, immutable mappings stay shared, and diagnostics leave the live
//!    generation and bytes untouched after either success or failure.
//! 3. Incompatible reload `G3` (changed state representation, changed state
//!    semantics with identical shapes, or changed external ABI) rejected
//!    fail-closed with `GenerationError::IncompatibleReload` while `G2` remains
//!    active and live KV bytes remain bit-for-bit untouched.
//! 4. Atomic multi-family publication (`publish_atomic_group`) for coherent
//!    step-boundary swaps across dependent step plans.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use seismic_lang::{
    registry::{dense, BackendName},
    types::DType,
};
use seismic_runtime::api::{
    tensor::{MappedRegionInner, TensorInner},
    HostRegion, TensorError,
};
use seismic_runtime::devices::Devices;
use seismic_runtime::execution::{
    state_semantics_digest, AtomicFence, BindingCompatibilityKey, CandidateGeneration, CandidateId,
    ExternalPortAbi, FamilyId, GenerationError, GenerationId, GenerationRegistry,
    GraphCompatDigest, PortAccess, StateRegionContract, StateRole,
};
use seismic_runtime::memory::Charges;

struct TrackedExecutablePlan {
    tag: &'static str,
    version_bias: u8,
    payload_drops: Arc<AtomicUsize>,
}

impl Drop for TrackedExecutablePlan {
    fn drop(&mut self) {
        self.payload_drops.fetch_add(1, Ordering::AcqRel);
    }
}

struct TrackedCaptureResource {
    resource_drops: Arc<AtomicUsize>,
}

impl Drop for TrackedCaptureResource {
    fn drop(&mut self) {
        self.resource_drops.fetch_add(1, Ordering::AcqRel);
    }
}

fn kv_semantics() -> [u8; 32] {
    state_semantics_digest("paged_kv_rope", &[b"theta=10000", b"neox=false"])
}

fn kv_semantics_incompatible() -> [u8; 32] {
    state_semantics_digest("paged_kv_rope", &[b"theta=500000", b"neox=true"])
}

fn make_compat_key(
    kv_repr: &str,
    kv_elem_bytes: u32,
    kv_semantics: [u8; 32],
    extra_port_layout: &str,
) -> BindingCompatibilityKey {
    let mut states = BTreeMap::new();
    states.insert(
        StateRole::KvKey,
        StateRegionContract {
            role: StateRole::KvKey,
            repr_tag: kv_repr.to_string(),
            layout_tag: "paged_kv_hnd".to_string(),
            semantics_digest: kv_semantics,
            elem_bytes: kv_elem_bytes,
            align_bytes: 64,
            min_bytes: 256,
            alias_group: Some(7),
            exact_state: true,
        },
    );
    states.insert(
        StateRole::KvValue,
        StateRegionContract {
            role: StateRole::KvValue,
            repr_tag: kv_repr.to_string(),
            layout_tag: "paged_kv_hnd".to_string(),
            semantics_digest: kv_semantics,
            elem_bytes: kv_elem_bytes,
            align_bytes: 64,
            min_bytes: 256,
            alias_group: Some(8),
            exact_state: true,
        },
    );

    let ports = vec![
        // Slot 0: purely immutable resident weights (no alias group -> shared zero-copy).
        ExternalPortAbi {
            slot: 0,
            name: "weights".to_string(),
            access: PortAccess::Read,
            repr_tag: "f16".to_string(),
            layout_tag: "row_major".to_string(),
            elem_bytes: 2,
            align_bytes: 64,
            min_bytes: 128,
            alias_group: None,
            state_role: None,
        },
        // Slot 1: mutable KvKey state binding in alias_group 7.
        ExternalPortAbi {
            slot: 1,
            name: "kv_key_rw".to_string(),
            access: PortAccess::ReadWrite,
            repr_tag: kv_repr.to_string(),
            layout_tag: "paged_kv_hnd".to_string(),
            elem_bytes: kv_elem_bytes,
            align_bytes: 64,
            min_bytes: 256,
            alias_group: Some(7),
            state_role: Some(StateRole::KvKey),
        },
        // Slot 2: Read-only alias view of alias_group 7 (MUST redirect with slot 1!).
        ExternalPortAbi {
            slot: 2,
            name: "kv_key_ro_alias".to_string(),
            access: PortAccess::Read,
            repr_tag: kv_repr.to_string(),
            layout_tag: "paged_kv_hnd".to_string(),
            elem_bytes: kv_elem_bytes,
            align_bytes: 64,
            min_bytes: 256,
            alias_group: Some(7),
            state_role: None,
        },
        // Slot 3: mutable KvValue state binding in alias_group 8.
        ExternalPortAbi {
            slot: 3,
            name: "kv_val_rw".to_string(),
            access: PortAccess::ReadWrite,
            repr_tag: kv_repr.to_string(),
            layout_tag: "paged_kv_hnd".to_string(),
            elem_bytes: kv_elem_bytes,
            align_bytes: 64,
            min_bytes: 256,
            alias_group: Some(8),
            state_role: Some(StateRole::KvValue),
        },
        // Slot 4 & 5: non-state mutable alias group 11 (Write + Read alias).
        ExternalPortAbi {
            slot: 4,
            name: "scratch_pub_w".to_string(),
            access: PortAccess::Write,
            repr_tag: "f32".to_string(),
            layout_tag: extra_port_layout.to_string(),
            elem_bytes: 4,
            align_bytes: 64,
            min_bytes: 64,
            alias_group: Some(11),
            state_role: None,
        },
        ExternalPortAbi {
            slot: 5,
            name: "scratch_pub_ro_alias".to_string(),
            access: PortAccess::Read,
            repr_tag: "f32".to_string(),
            layout_tag: extra_port_layout.to_string(),
            elem_bytes: 4,
            align_bytes: 64,
            min_bytes: 64,
            alias_group: Some(11),
            state_role: None,
        },
    ];

    BindingCompatibilityKey::new(1, ports, states, "fp16_accum_f32")
}

fn cpu_charges() -> Charges {
    let device = Devices::discover(&[])
        .unwrap()
        .open_backend(BackendName::Cpu)
        .unwrap();
    Charges::tally(&device)
}

fn kv_plane(charges: &Charges, seed: u8) -> TensorInner {
    let bytes: Vec<u8> = (0..256u32)
        .map(|i| (i.wrapping_mul(13) as u8) ^ seed)
        .collect();
    TensorInner::from_host(charges, dense(DType::F32), &[64], &bytes).unwrap()
}

fn immutable_weights(charges: &Charges) -> MappedRegionInner {
    // Keep an aligned page inside a stable immutable allocation.
    const PAGE: usize = 65536;
    let backing = Arc::new(vec![0x3cu8; 2 * PAGE]);
    let start = backing.as_ptr().align_offset(PAGE);
    let ptr = std::ptr::NonNull::from(&backing[start]);
    // SAFETY: The entire page belongs to the retained allocation. The sole
    // owner moves into the mapping and never mutates or resizes its buffer.
    let region = unsafe { HostRegion::new(ptr, PAGE, backing) };
    MappedRegionInner::new(charges.device(), region).unwrap()
}

#[test]
fn reassociate_preserves_live_generation_and_rejects_stale_or_occupied_scope() {
    let registry = GenerationRegistry::new();
    let prior = FamilyId::new("history_4096");
    let next = FamilyId::new("history_4097");
    let register = || registry.register_family(
        prior.clone(), make_compat_key("f32", 4, kv_semantics(), "row_major"),
        GraphCompatDigest([1; 32]), Arc::new(32u32), None,
    ).unwrap();
    let generation = register();
    let pin = registry.pin_current(&prior).unwrap();
    registry.reassociate(&prior, &pin, next.clone()).unwrap();
    assert!(registry.pin_current(&prior).is_err());
    let active = registry.pin_current(&next).unwrap();
    assert_eq!(active.generation_id(), generation);
    assert!(std::ptr::eq(pin.payload(), active.payload()));
    let replacement = register();
    assert!(registry.reassociate(&prior, &pin, FamilyId::new("another")).is_err());
    assert!(registry.reassociate(&next, &active, prior.clone()).is_err());
    assert_eq!(registry.active_generation_id(&prior).unwrap(), replacement);
    assert_eq!(registry.active_generation_id(&next).unwrap(), generation);
}

#[test]
fn idle_workspace_requires_exclusive_generation_and_payload_ownership() {
    let registry = GenerationRegistry::new();
    let family = FamilyId::new("prefill");
    let payload = Arc::new(32u32);
    registry.register_family(
        family.clone(), make_compat_key("f32", 4, kv_semantics(), "row_major"),
        GraphCompatDigest([1; 32]), Arc::clone(&payload), None,
    ).unwrap();
    let idle = || registry.with_idle_payload(&family, |rows| Some(*rows));
    assert_eq!(idle(), None);
    drop(payload);
    let pin = registry.pin_current(&family).unwrap();
    assert_eq!(idle(), None);
    drop(pin);
    assert_eq!(idle(), Some(32));
}

#[test]
fn lost_observer_callback_cannot_release_an_issued_generation() {
    use seismic_runtime::execution::{DeviceCompletionObserver, FenceSignal};
    struct Lost;
    impl FenceSignal for Lost {
        fn is_complete(&self) -> bool { false }
    }
    impl DeviceCompletionObserver for Lost {
        fn wait_complete(&self) { panic!("lost observation cannot drain") }
        fn on_complete(&self, notify: Box<dyn FnOnce() + Send>) { drop(notify); }
    }
    let registry = GenerationRegistry::new();
    let family = FamilyId::new("decode");
    let compat = make_compat_key("f32", 4, kv_semantics(), "row_major");
    let payload = Arc::new(1u32);
    let retained = Arc::downgrade(&payload);
    registry.register_family(
        family.clone(), compat.clone(), GraphCompatDigest([1; 32]), payload, None,
    ).unwrap();
    registry.pin_current(&family).unwrap().attach_device_observer(Arc::new(Lost));
    let receipt = registry.publish(family, CandidateGeneration::new(
        CandidateId(2), compat, GraphCompatDigest([2; 32]), Arc::new(2u32),
    )).unwrap();
    drop(registry);
    assert!(!receipt.is_superseded_retired());
    assert!(retained.upgrade().is_some());
}

#[test]
fn live_generation_swap_pins_inflight_g1_until_drain_and_immediately_serves_g2() {
    let registry: GenerationRegistry<TrackedExecutablePlan> = GenerationRegistry::new();
    let family = FamilyId::new("decode_m1_kv");
    let compat = make_compat_key("f32", 4, kv_semantics(), "row_major");

    // Distinct GraphCompatDigests (different compiled code / fusion / workspace layout),
    // yet identical BindingCompatibilityKey -> compatible live hot-reload!
    let graph_g1 = GraphCompatDigest([0x11; 32]);
    let graph_g2 = GraphCompatDigest([0x22; 32]);
    assert_ne!(graph_g1, graph_g2);

    let g1_payload_drops = Arc::new(AtomicUsize::new(0));
    let g1_resource_drops = Arc::new(AtomicUsize::new(0));
    let g1_id = registry
        .register_family(
            family.clone(),
            compat.clone(),
            graph_g1,
            Arc::new(TrackedExecutablePlan {
                tag: "G1_baseline",
                version_bias: 1,
                payload_drops: Arc::clone(&g1_payload_drops),
            }),
            Some(Arc::new(TrackedCaptureResource {
                resource_drops: Arc::clone(&g1_resource_drops),
            })),
        )
        .expect("register G1");

    // Populate live KV state under G1 and hold an in-flight pin across the swap.
    let live_key = kv_plane(&cpu_charges(), 0x5a);
    let in_flight_g1 = registry.pin_current(&family).expect("pin G1 in-flight");
    assert_eq!(in_flight_g1.generation_id(), g1_id);
    assert_eq!(in_flight_g1.graph_compat_digest(), graph_g1);
    assert_eq!(in_flight_g1.payload().tag, "G1_baseline");

    // Attach a pending device fence to G1's in-flight submission.
    let device_fence = Arc::new(AtomicFence::pending());
    in_flight_g1.attach_device_observer(device_fence.clone());

    // Publish compatible G2 while G1 is actively pinned in flight.
    let g2_payload_drops = Arc::new(AtomicUsize::new(0));
    let cand_g2 = CandidateGeneration::new(
        CandidateId(2),
        compat.clone(),
        graph_g2,
        Arc::new(TrackedExecutablePlan {
            tag: "G2_optimized",
            version_bias: 2,
            payload_drops: Arc::clone(&g2_payload_drops),
        }),
    );
    let receipt = registry
        .publish(family.clone(), cand_g2)
        .expect("publish G2 while G1 is pinned");
    let g2_id = receipt.primary.new_generation;
    assert_ne!(g2_id, g1_id);
    assert_eq!(registry.active_generation_id(&family).unwrap(), g2_id);

    // G1 MUST NOT retire or drop its executable/resources while in-flight pin is held!
    assert!(!receipt.is_superseded_retired());
    assert_eq!(g1_payload_drops.load(Ordering::Acquire), 0);
    assert_eq!(g1_resource_drops.load(Ordering::Acquire), 0);

    // Cloning an existing G1 pin for a continuation batch still succeeds even after G2 published.
    let continuation_g1 = in_flight_g1.clone_pin();
    assert_eq!(continuation_g1.generation_id(), g1_id);
    assert_eq!(continuation_g1.payload().version_bias, 1);

    // New submissions immediately receive G2 and operate over the live KV state.
    {
        let pin_g2 = registry
            .pin_current(&family)
            .expect("pin newly published G2");
        assert_eq!(pin_g2.generation_id(), g2_id);
        assert_eq!(pin_g2.graph_compat_digest(), graph_g2);
        assert_eq!(pin_g2.payload().tag, "G2_optimized");
        let mut bytes = live_key.read_to_host().unwrap();
        bytes[0] = pin_g2.payload().version_bias;
        live_key.write_from_host(&bytes).unwrap();
    }

    // Drop the first G1 pin: continuation_g1 still keeps G1 alive.
    drop(in_flight_g1);
    assert!(!receipt.is_superseded_retired());
    assert_eq!(g1_payload_drops.load(Ordering::Acquire), 0);
    assert_eq!(g1_resource_drops.load(Ordering::Acquire), 0);

    // Drop the last host G1 pin: pending device fence STILL keeps G1 alive!
    drop(continuation_g1);
    assert!(!receipt.is_superseded_retired());
    assert_eq!(g1_payload_drops.load(Ordering::Acquire), 0);
    assert_eq!(g1_resource_drops.load(Ordering::Acquire), 0);

    // Signal device fence completion -> G1 retires immediately and drops payload + resources!
    device_fence.signal_complete();
    // No poll of the receipt or registry may be needed to release the resources.
    assert_eq!(g1_payload_drops.load(Ordering::Acquire), 1);
    assert_eq!(g1_resource_drops.load(Ordering::Acquire), 1);
    assert!(receipt.is_superseded_retired());
    receipt.wait_superseded_retired();

    // G2 remains live and unaffected.
    assert_eq!(g2_payload_drops.load(Ordering::Acquire), 0);
    assert_eq!(live_key.read_to_host().unwrap()[0], 2);
}

#[test]
fn private_trial_redirects_complete_mutable_alias_groups_without_touching_live_kv() {
    let charges = cpu_charges();
    let key = kv_plane(&charges, 0x5a);
    let value = kv_plane(&charges, 0xa5);
    let key_alias = key.slice_leading(0, 64).unwrap();
    let key_tail = key.slice_leading(32, 64).unwrap();
    let scratch = TensorInner::from_host(&charges, dense(DType::F32), &[16], &[0x55; 64]).unwrap();
    let scratch_alias = scratch.slice_leading(0, 16).unwrap();
    let original_key = key.read_to_host().unwrap();
    let original_value = value.read_to_host().unwrap();

    let mapping = immutable_weights(&charges);
    let plan =
        |tag: &'static str| Arc::new((tag, mapping.tensor(dense(DType::F16), &[64], 0).unwrap()));
    let registry = GenerationRegistry::new();
    let family = FamilyId::new("trial_isolation_family");
    let compat = make_compat_key("f32", 4, kv_semantics(), "row_major");
    let active = registry
        .register_family(
            family.clone(),
            compat.clone(),
            GraphCompatDigest([1; 32]),
            plan("live"),
            None,
        )
        .unwrap();
    let serving = registry.pin_current(&family).unwrap();
    let live_weights = &serving.payload().1;

    for fail_after_writes in [false, true] {
        let candidate = CandidateGeneration::new(
            CandidateId(20),
            compat.clone(),
            GraphCompatDigest([2; 32]),
            plan("trial"),
        );
        let staged = registry
            .stage_atomic_group(vec![(family.clone(), candidate)])
            .unwrap();
        let mut observation = None;
        let result = staged.trial(|pins| {
            let (name, pin) = &pins[0];
            assert_eq!(name, &family);
            assert_ne!(pin.generation_id(), active);
            assert_eq!(pin.candidate_id(), Some(CandidateId(20)));
            assert_eq!(pin.compatibility_key().digest(), compat.digest());
            assert_eq!(pin.graph_compat_digest(), GraphCompatDigest([2; 32]));
            assert_eq!(pin.payload().0, "trial");
            let weights = &pin.payload().1;
            assert!(weights.shares_allocation(live_weights));
            assert_eq!(weights.device_address(), live_weights.device_address());
            assert!(matches!(
                weights.write_from_host(&[0; 128]),
                Err(TensorError::HostRegion(_))
            ));
            // A read-only weight cannot be passed off as writable trial state.
            assert!(matches!(
                TensorInner::isolated_views(&charges, &[&key, weights]),
                Err(TensorError::HostRegion(_))
            ));
            let private = TensorInner::isolated_views(
                &charges,
                &[
                    &key,
                    &key_alias,
                    &value,
                    &scratch,
                    &scratch_alias,
                    &key_tail,
                ],
            )
            .unwrap();
            let [k, read_k, v, out, read_out, tail] = private.as_slice() else {
                panic!("a private binding is required for each input view");
            };
            assert_eq!(k.read_to_host().unwrap(), original_key);
            assert_eq!(v.read_to_host().unwrap(), original_value);
            assert_eq!(out.read_to_host().unwrap(), [0x55; 64]);
            assert_ne!(k.device_address(), key.device_address());
            assert_ne!(v.device_address(), value.device_address());
            assert_ne!(out.device_address(), scratch.device_address());
            assert!(!k.shares_allocation(v));
            assert!(!out.shares_allocation(k));
            assert_eq!(k.device_address(), read_k.device_address());
            assert_eq!(out.device_address(), read_out.device_address());
            assert_eq!(tail.device_address(), k.device_address() + 128);

            k.write_from_host(&[0xde; 256]).unwrap();
            v.write_from_host(&[0xad; 256]).unwrap();
            out.write_from_host(&[0xbe; 64]).unwrap();
            assert_eq!(read_k.read_to_host().unwrap(), [0xde; 256]);
            assert_eq!(v.read_to_host().unwrap(), [0xad; 256]);
            assert_eq!(read_out.read_to_host().unwrap(), [0xbe; 64]);
            assert_eq!(tail.read_to_host().unwrap(), [0xde; 128]);
            tail.write_from_host(&[0x42; 128]).unwrap();
            assert_eq!(&read_k.read_to_host().unwrap()[128..], &[0x42; 128]);
            observation = Some((pin.generation_id(), k.observe_storage()));
            if fail_after_writes {
                return Err((
                    name.clone(),
                    pin.candidate_id().unwrap(),
                    "failed after writes",
                ));
            }
            Ok(())
        });
        if fail_after_writes {
            assert!(
                matches!(result, Err((ref id, CandidateId(20), "failed after writes")) if id == &family)
            );
        } else {
            // A diagnostic can retain its observation and discard the candidate.
            drop(result.unwrap());
        }
        let (tested, storage) = observation.unwrap();
        assert_ne!(tested, active);
        assert!(storage.charged_bytes().is_none());
        assert_eq!(registry.active_generation_id(&family).unwrap(), active);
        assert_eq!(key.read_to_host().unwrap(), original_key);
        assert_eq!(value.read_to_host().unwrap(), original_value);
        assert_eq!(scratch.read_to_host().unwrap(), [0x55; 64]);
        assert_eq!(live_weights.read_to_host().unwrap(), [0x3c; 128]);
    }
}

#[test]
fn incompatible_reload_fails_closed_while_active_g2_and_live_kv_remain_intact() {
    let registry: GenerationRegistry<TrackedExecutablePlan> = GenerationRegistry::new();
    let family = FamilyId::new("incompat_guard_family");
    let compat_f32 = make_compat_key("f32", 4, kv_semantics(), "row_major");

    let _g1_id = registry
        .register_family(
            family.clone(),
            compat_f32.clone(),
            GraphCompatDigest([0x10; 32]),
            Arc::new(TrackedExecutablePlan {
                tag: "G1",
                version_bias: 1,
                payload_drops: Arc::new(AtomicUsize::new(0)),
            }),
            None,
        )
        .expect("register G1");

    // Advance to G2 (compatible).
    let cand_g2 = CandidateGeneration::new(
        CandidateId(2),
        compat_f32.clone(),
        GraphCompatDigest([0x20; 32]),
        Arc::new(TrackedExecutablePlan {
            tag: "G2",
            version_bias: 2,
            payload_drops: Arc::new(AtomicUsize::new(0)),
        }),
    );
    let receipt = registry.publish(family.clone(), cand_g2).unwrap();
    let g2_id: GenerationId = receipt.primary.new_generation;

    let charges = cpu_charges();
    let key = kv_plane(&charges, 0x5a);
    let value = kv_plane(&charges, 0xa5);
    let original_key = key.read_to_host().unwrap();
    let original_value = value.read_to_host().unwrap();

    let mut ports = compat_f32.external_ports().to_vec();
    ports[2].alias_group = Some(8); // The key reader would observe values instead.
    let changed_reader = BindingCompatibilityKey::new(
        compat_f32.abi_version(),
        ports,
        compat_f32.state_regions().clone(),
        compat_f32.precision_tag(),
    );
    let mut state = compat_f32.state_regions().clone();
    state.get_mut(&StateRole::KvValue).unwrap().alias_group = Some(7);
    let merged_state = BindingCompatibilityKey::new(
        compat_f32.abi_version(),
        compat_f32.external_ports().to_vec(),
        state,
        compat_f32.precision_tag(),
    );
    for (id, reason, contract) in [
        (
            31,
            "state representation",
            make_compat_key("k8v4", 1, kv_semantics(), "row_major"),
        ),
        (
            32,
            "state semantics",
            make_compat_key("f32", 4, kv_semantics_incompatible(), "row_major"),
        ),
        (
            33,
            "external ABI",
            make_compat_key("f32", 4, kv_semantics(), "col_major_tiled"),
        ),
        (34, "read alias", changed_reader),
        (35, "state alias", merged_state),
    ] {
        assert_ne!(compat_f32.digest(), contract.digest(), "{reason}");
        let candidate = CandidateGeneration::new(
            CandidateId(id),
            contract,
            GraphCompatDigest([id as u8; 32]),
            Arc::new(TrackedExecutablePlan {
                tag: reason,
                version_bias: 3,
                payload_drops: Arc::new(AtomicUsize::new(0)),
            }),
        );
        assert!(
            matches!(
                registry.publish(family.clone(), candidate.clone()),
                Err(GenerationError::IncompatibleReload { active, .. }) if active == g2_id
            ),
            "publication accepted a different {reason}"
        );
        // The runner cannot receive a private pin if compatibility fails.
        assert!(
            matches!(
                registry.stage_atomic_group(vec![(family.clone(), candidate)]),
                Err(GenerationError::IncompatibleReload { active, .. }) if active == g2_id
            ),
            "staging accepted a different {reason}"
        );
        let current = registry.pin_current(&family).unwrap();
        assert_eq!(current.generation_id(), g2_id);
        assert_eq!(current.payload().tag, "G2");
        assert_eq!(key.read_to_host().unwrap(), original_key);
        assert_eq!(value.read_to_host().unwrap(), original_value);
    }
}

#[test]
fn atomic_group_publication_is_all_or_nothing_across_dependent_step_plans() {
    let registry: GenerationRegistry<TrackedExecutablePlan> = GenerationRegistry::new();
    let fam_prefill = FamilyId::new("prefill_step_plan");
    let fam_decode = FamilyId::new("decode_step_plan");
    let compat = make_compat_key("f32", 4, kv_semantics(), "row_major");

    let prefill_g1 = registry
        .register_family(
            fam_prefill.clone(),
            compat.clone(),
            GraphCompatDigest([0xA1; 32]),
            Arc::new(TrackedExecutablePlan {
                tag: "prefill_G1",
                version_bias: 1,
                payload_drops: Arc::new(AtomicUsize::new(0)),
            }),
            None,
        )
        .unwrap();
    let decode_g1 = registry
        .register_family(
            fam_decode.clone(),
            compat.clone(),
            GraphCompatDigest([0xB1; 32]),
            Arc::new(TrackedExecutablePlan {
                tag: "decode_G1",
                version_bias: 1,
                payload_drops: Arc::new(AtomicUsize::new(0)),
            }),
            None,
        )
        .unwrap();

    let make_candidate = |id, tag, key, drops| CandidateGeneration::new(
        CandidateId(id), key, GraphCompatDigest([id as u8; 32]),
        Arc::new(TrackedExecutablePlan { tag, version_bias: 2, payload_drops: drops }),
    );
    let failed_drops = Arc::new(AtomicUsize::new(0));
    let resource_drops = Arc::new(AtomicUsize::new(0));
    let first = make_candidate(100, "prefill_G2", compat.clone(), failed_drops.clone())
        .with_resources(Arc::new(TrackedCaptureResource { resource_drops: resource_drops.clone() }));
    let incompatible = make_compat_key("f32", 4, kv_semantics_incompatible(), "row_major");
    let second = make_candidate(200, "decode_G2", incompatible, failed_drops.clone());
    let err = registry.publish_atomic_group(vec![
        (fam_prefill.clone(), first),
        (fam_decode.clone(), second),
    ]).err().expect("an incompatible second variant must reject the group");
    assert!(matches!(err, GenerationError::IncompatibleReload { .. }));
    assert_eq!(failed_drops.load(Ordering::Acquire), 2);
    assert_eq!(resource_drops.load(Ordering::Acquire), 1);
    assert_eq!(registry.active_generation_id(&fam_prefill).unwrap(), prefill_g1);
    assert_eq!(registry.active_generation_id(&fam_decode).unwrap(), decode_g1);

    let accepted = Arc::new(AtomicUsize::new(0));
    let dependent_pin = registry.pin_current(&fam_decode).unwrap();
    let receipt = registry.publish_atomic_group(vec![
        (fam_prefill.clone(), make_candidate(100, "prefill_G2", compat.clone(), accepted.clone())),
        (fam_decode.clone(), make_candidate(200, "decode_G2", compat, accepted)),
    ]).expect("a rejected transaction leaves both families available");
    assert_eq!(receipt.primary.superseded_generation(), Some(prefill_g1));
    assert_eq!(receipt.dependents.len(), 1);
    assert_eq!(receipt.dependents[0].superseded_generation(), Some(decode_g1));
    assert!(!receipt.is_superseded_retired());
    drop(dependent_pin);
    receipt.wait_superseded_retired();
    assert!(receipt.is_superseded_retired());
    assert_ne!(registry.active_generation_id(&fam_prefill).unwrap(), prefill_g1);
    assert_ne!(registry.active_generation_id(&fam_decode).unwrap(), decode_g1);
    assert_eq!(registry.pin_current(&fam_prefill).unwrap().payload().tag, "prefill_G2");
    assert_eq!(registry.pin_current(&fam_decode).unwrap().payload().tag, "decode_G2");
}

#[test]
fn rank_group_atomically_installs_evicted_peer_and_replaces_live_peer() {
    // Route and code share the same immutable generation, just as in a
    // compiled row. A failed last masked variant must expose neither.
    struct RankPlan {
        image: u32,
        exchange: Arc<()>,
    }
    let registry: GenerationRegistry<RankPlan> = GenerationRegistry::new();
    let cold = FamilyId::new("cold_rank");
    let warm = FamilyId::new("warm_rank");
    let masked = FamilyId::new("warm_rank_masked");
    let compat = make_compat_key("f32", 4, kv_semantics(), "row_major");
    let old = Arc::new(());
    let original = |family: &FamilyId| registry.register_family(
        family.clone(), compat.clone(), GraphCompatDigest([1; 32]),
        Arc::new(RankPlan { image: 1, exchange: old.clone() }), None,
    ).unwrap();
    let first = original(&warm);
    let first_masked = original(&masked);
    let pin = registry.pin_current(&warm).unwrap();
    let replacement = |exchange: &Arc<()>, final_key| {
        let make = |id, key| CandidateGeneration::new(
            CandidateId(id), key, GraphCompatDigest([id as u8; 32]),
            Arc::new(RankPlan { image: 2, exchange: exchange.clone() }),
        );
        registry.install_atomic_group(vec![
            (cold.clone(), make(2, compat.clone())),
            (warm.clone(), make(3, compat.clone())),
            (masked.clone(), make(4, final_key)),
        ])
    };
    let rejected = Arc::new(());
    let bad = make_compat_key("f32", 4, kv_semantics_incompatible(), "row_major");
    assert!(matches!(replacement(&rejected, bad), Err(GenerationError::IncompatibleReload { .. })));
    assert_eq!(Arc::strong_count(&rejected), 1);
    assert!(matches!(registry.active_generation_id(&cold), Err(GenerationError::UnknownFamily(_))));
    for (family, generation) in [(&warm, first), (&masked, first_masked)] {
        let current = registry.pin_current(family).unwrap();
        assert_eq!(current.generation_id(), generation);
        assert_eq!(current.payload().image, 1);
        assert!(Arc::ptr_eq(&current.payload().exchange, &old));
    }
    let next = Arc::new(());
    let receipt = replacement(&next, compat.clone()).unwrap();
    assert_eq!(receipt.primary.superseded_generation(), None);
    assert_eq!(receipt.dependents[0].superseded_generation(), Some(first));
    assert_eq!(receipt.dependents[1].superseded_generation(), Some(first_masked));
    assert!(!receipt.is_superseded_retired());
    assert_eq!(pin.generation_id(), first);
    assert!(Arc::ptr_eq(&pin.payload().exchange, &old));
    for (family, receipt) in [&cold, &warm, &masked].into_iter()
        .zip(std::iter::once(&receipt.primary).chain(&receipt.dependents))
    {
        let current = registry.pin_current(family).unwrap();
        assert_eq!(current.generation_id(), receipt.new_generation);
        assert_eq!(current.payload().image, 2);
        assert!(Arc::ptr_eq(&current.payload().exchange, &next));
    }
    drop(pin);
    assert!(receipt.is_superseded_retired());
    assert_eq!(Arc::strong_count(&old), 1);
}

#[test]
fn retirement_can_publish_again_without_changing_the_admitted_pin() {
    type Registry = GenerationRegistry<u32>;
    struct Republish {
        registry: std::sync::Weak<Registry>,
        family: FamilyId,
        compat: BindingCompatibilityKey,
    }
    impl Drop for Republish {
        fn drop(&mut self) {
            let registry = self.registry.upgrade().unwrap();
            assert_eq!(*registry.pin_current(&self.family).unwrap().payload(), 2);
            let candidate = CandidateGeneration::new(
                CandidateId(3), self.compat.clone(), GraphCompatDigest([3; 32]), Arc::new(3),
            );
            registry.publish(self.family.clone(), candidate).unwrap();
        }
    }

    let registry = Arc::new(Registry::new());
    let family = FamilyId::new("decode");
    let compat = make_compat_key("f32", 4, kv_semantics(), "row_major");
    let capture = Republish {
        registry: Arc::downgrade(&registry),
        family: family.clone(),
        compat: compat.clone(),
    };
    registry.register_family(
        family.clone(), compat.clone(), GraphCompatDigest([1; 32]), Arc::new(1), Some(Arc::new(capture)),
    ).unwrap();
    let candidate = CandidateGeneration::new(
        CandidateId(2), compat, GraphCompatDigest([2; 32]), Arc::new(2),
    );
    let (receipt, pin) = registry.publish_and_pin(family.clone(), candidate).unwrap();
    assert_eq!(pin.generation_id(), receipt.primary.new_generation);
    assert_eq!(*pin.payload(), 2);
    assert_eq!(*registry.pin_current(&family).unwrap().payload(), 3);
    drop(pin);
    receipt.wait_superseded_retired();
}

fn trial_candidate(id: u64) -> CandidateGeneration<u64> {
    CandidateGeneration::new(
        CandidateId(id),
        make_compat_key("f32", 4, kv_semantics(), "row_major"),
        GraphCompatDigest([id as u8; 32]),
        Arc::new(id),
    )
}

#[test]
fn private_trial_promotes_exact_pins_for_warm_and_cold_ranks_together() {
    let registry = GenerationRegistry::new();
    let warm = FamilyId::new("rank-0");
    let cold = FamilyId::new("rank-1");
    registry
        .install_atomic_group(vec![(warm.clone(), trial_candidate(1))])
        .unwrap();
    let reader = registry.pin_current(&warm).unwrap();
    let staged = registry
        .stage_atomic_group(vec![
            (warm.clone(), trial_candidate(2)),
            (cold.clone(), trial_candidate(3)),
        ])
        .unwrap();
    let mut tested = Vec::new();
    let evaluated = staged
        .trial(|pins| {
            assert_eq!(pins.len(), 2);
            assert_eq!(pins[0].0, warm);
            assert_eq!(pins[1].0, cold);
            assert_eq!(*pins[0].1.payload(), 2);
            assert_eq!(*pins[1].1.payload(), 3);
            assert_eq!(
                registry.pin_current(&warm).unwrap().generation_id(),
                reader.generation_id()
            );
            assert!(matches!(
                registry.pin_current(&cold),
                Err(GenerationError::UnknownFamily(_))
            ));
            tested.extend(pins.iter().map(|(_, pin)| pin.generation_id()));
            Ok::<_, ()>(())
        })
        .unwrap();
    // Trial success alone cannot expose either member.
    assert_eq!(*registry.pin_current(&warm).unwrap().payload(), 1);
    assert!(matches!(
        registry.pin_current(&cold),
        Err(GenerationError::UnknownFamily(_))
    ));
    let receipt = evaluated.publish().unwrap();
    assert_eq!(receipt.primary.new_generation, tested[0]);
    assert_eq!(receipt.dependents[0].new_generation, tested[1]);
    assert_eq!(
        registry.pin_current(&warm).unwrap().generation_id(),
        tested[0]
    );
    assert_eq!(
        registry.pin_current(&cold).unwrap().generation_id(),
        tested[1]
    );
    assert_eq!(*reader.payload(), 1);
    assert!(!receipt.is_superseded_retired());
    drop(reader);
    assert!(receipt.is_superseded_retired());
}

#[test]
fn private_trial_rejects_a_cold_peer_installed_and_evicted_between_snapshots() {
    let registry = GenerationRegistry::new();
    let cold = FamilyId::new("rank-1");
    let tested = registry
        .stage_atomic_group(vec![(cold.clone(), trial_candidate(1))])
        .unwrap()
        .trial(|_| Ok::<_, ()>(()))
        .unwrap();
    let mut replacement = trial_candidate(2);
    replacement.compatibility_key =
        make_compat_key("f32", 4, kv_semantics_incompatible(), "row_major");
    registry.install_atomic_group(vec![(cold.clone(), replacement)]).unwrap();
    let reader = registry.pin_current(&cold).unwrap();
    assert!(registry.remove_family(&cold));
    // The name is absent again but a live reader still uses the other history.
    assert!(matches!(
        tested.publish(),
        Err(GenerationError::TrialMembershipChanged)
    ));
    assert_eq!(*reader.payload(), 2);
    assert!(matches!(registry.pin_current(&cold), Err(GenerationError::UnknownFamily(_))));
}

#[test]
fn private_trial_covers_new_variants_before_and_during_evaluation() {
    let registry = GenerationRegistry::new();
    let ordinary = FamilyId::new("ordinary");
    let masked = FamilyId::new("masked");
    registry.install_atomic_group(vec![(ordinary.clone(), trial_candidate(1))]).unwrap();
    let replacement = || vec![(ordinary.clone(), trial_candidate(2))];
    let evaluated = registry
        .stage_atomic_group(replacement())
        .unwrap()
        .trial(|_| {
            let sibling = trial_candidate(3);
            registry.register_family(
                masked.clone(),
                sibling.compatibility_key,
                sibling.graph_compat_digest,
                sibling.payload,
                None,
            ).map(|_| ())
        })
        .unwrap();
    assert!(matches!(
        evaluated.publish(),
        Err(GenerationError::TrialMembershipChanged)
    ));
    assert!(matches!(
        registry.stage_atomic_group(replacement()),
        Err(GenerationError::MissingTrialMember(key)) if key == masked
    ));
    assert_eq!(*registry.pin_current(&ordinary).unwrap().payload(), 1);
    assert_eq!(*registry.pin_current(&masked).unwrap().payload(), 3);
}

#[test]
fn private_trial_survives_noop_publication_and_an_independent_closure() {
    let registry = GenerationRegistry::new();
    let family = FamilyId::new("decode");
    let active = trial_candidate(1);
    registry.install_atomic_group(vec![(family.clone(), active.clone())]).unwrap();
    let tested = registry
        .stage_atomic_group(vec![(family.clone(), trial_candidate(2))])
        .unwrap()
        .trial(|_| Ok::<_, ()>(()))
        .unwrap();
    registry.publish(family.clone(), active).unwrap();
    assert!(!registry.remove_family(&FamilyId::new("absent")));
    let independent = GenerationRegistry::new();
    independent.install_atomic_group(vec![(family.clone(), trial_candidate(3))]).unwrap();
    tested.publish().unwrap();
    assert_eq!(*registry.pin_current(&family).unwrap().payload(), 2);
    assert_eq!(*independent.pin_current(&family).unwrap().payload(), 3);
}

#[test]
fn private_trial_rejects_a_changed_peer_even_with_identical_abi() {
    let registry = GenerationRegistry::new();
    let first = FamilyId::new("first");
    let second = FamilyId::new("second");
    registry
        .install_atomic_group(vec![
            (first.clone(), trial_candidate(1)),
            (second.clone(), trial_candidate(2)),
        ])
        .unwrap();
    let base = registry.active_generation_id(&second).unwrap();
    let drops = Arc::new(AtomicUsize::new(0));
    let capture = || {
        Arc::new(TrackedCaptureResource {
            resource_drops: drops.clone(),
        })
    };
    let staged = registry
        .stage_atomic_group(vec![
            (first.clone(), trial_candidate(3).with_resources(capture())),
            (second.clone(), trial_candidate(4).with_resources(capture())),
        ])
        .unwrap();
    // A writer can run during the trial. Even an equivalent compatibility
    // digest cannot authorize rolling this newer publication back.
    let evaluated = staged
        .trial(|_| {
            registry
                .publish(second.clone(), trial_candidate(5))
                .map(|_| ())
        })
        .unwrap();
    let replacement = registry.active_generation_id(&second).unwrap();
    assert!(matches!(
        evaluated.publish(),
        Err(GenerationError::TrialInvalidated {
            family, expected: Some(previous), active: Some(current),
        }) if family == second && previous == base && current == replacement
    ));
    assert_eq!(drops.load(Ordering::Acquire), 2);
    assert_eq!(*registry.pin_current(&first).unwrap().payload(), 1);
    assert_eq!(*registry.pin_current(&second).unwrap().payload(), 5);
}

#[test]
fn private_trial_failure_retains_every_rank_until_the_last_device_drains() {
    let registry = GenerationRegistry::new();
    let warm = FamilyId::new("warm");
    let cold = FamilyId::new("cold");
    registry
        .install_atomic_group(vec![(warm.clone(), trial_candidate(1))])
        .unwrap();
    for trial_failed in [true, false] {
        let drops = Arc::new(AtomicUsize::new(0));
        let capture = || {
            Arc::new(TrackedCaptureResource {
                resource_drops: drops.clone(),
            })
        };
        let fence = Arc::new(AtomicFence::pending());
        let staged = registry
            .stage_atomic_group(vec![
                (warm.clone(), trial_candidate(2).with_resources(capture())),
                (cold.clone(), trial_candidate(3).with_resources(capture())),
            ])
            .unwrap();
        let result = staged.trial(|pins| {
            pins[1].1.attach_device_observer(fence.clone());
            if trial_failed {
                Err("second rank failed after issue")
            } else {
                Ok(())
            }
        });
        if trial_failed {
            assert!(matches!(result, Err("second rank failed after issue")));
        } else {
            // A runner cannot release or promote a still-pinned candidate.
            assert!(matches!(
                result.unwrap().publish(),
                Err(GenerationError::TrialInFlight)
            ));
        }
        assert_eq!(drops.load(Ordering::Acquire), 0);
        assert_eq!(*registry.pin_current(&warm).unwrap().payload(), 1);
        assert!(matches!(
            registry.pin_current(&cold),
            Err(GenerationError::UnknownFamily(_))
        ));
        fence.signal_complete();
        assert_eq!(drops.load(Ordering::Acquire), 2);
    }
}

#[test]
fn private_trial_preflights_all_members_before_lending_any_pin() {
    let registry = Arc::new(GenerationRegistry::new());
    let warm = FamilyId::new("warm");
    let cold = FamilyId::new("cold");
    let original = trial_candidate(1);
    registry
        .install_atomic_group(vec![(warm.clone(), original.clone())])
        .unwrap();
    assert!(matches!(
        registry.stage_atomic_group(vec![(warm.clone(), original)]),
        Err(GenerationError::SharedTrialPayload(_))
    ));
    assert!(matches!(
        registry.stage_atomic_group(vec![
            (cold.clone(), trial_candidate(2)),
            (cold.clone(), trial_candidate(3))
        ]),
        Err(GenerationError::DuplicateFamilyInBatch(_))
    ));

    struct ReenterOnDrop(Arc<GenerationRegistry<u64>>, FamilyId);
    impl Drop for ReenterOnDrop {
        fn drop(&mut self) {
            // Cleanup can write to the registry, including after rejection
            // of the final member. No private family ever became visible.
            assert!(!self.0.remove_family(&self.1));
        }
    }
    let cold_candidate =
        trial_candidate(4).with_resources(Arc::new(ReenterOnDrop(registry.clone(), cold.clone())));
    let mut incompatible = trial_candidate(5);
    incompatible.compatibility_key =
        make_compat_key("f32", 4, kv_semantics_incompatible(), "row_major");
    assert!(matches!(
        registry.stage_atomic_group(vec![(cold, cold_candidate), (warm.clone(), incompatible)]),
        Err(GenerationError::IncompatibleReload { .. })
    ));
    assert_eq!(*registry.pin_current(&warm).unwrap().payload(), 1);
}

#[test]
fn private_trial_rolls_back_in_reverse_if_a_cold_peer_becomes_live() {
    struct TrackOrder(u64, Arc<std::sync::Mutex<Vec<u64>>>);
    impl Drop for TrackOrder {
        fn drop(&mut self) {
            self.1.lock().unwrap().push(self.0);
        }
    }
    let registry = GenerationRegistry::new();
    let first = FamilyId::new("first");
    let second = FamilyId::new("second");
    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let member = |id| trial_candidate(id).with_resources(Arc::new(TrackOrder(id, log.clone())));
    let tested = registry
        .stage_atomic_group(vec![
            (first.clone(), member(1)),
            (second.clone(), member(2)),
        ])
        .unwrap()
        .trial(|_| Ok::<_, ()>(()))
        .unwrap();
    let winner = registry
        .install_atomic_group(vec![(second.clone(), trial_candidate(3))])
        .unwrap();
    assert!(matches!(
        tested.publish(),
        Err(GenerationError::TrialInvalidated {
            family, expected: None, active: Some(current),
        }) if family == second && current == winner.primary.new_generation
    ));
    assert!(matches!(
        registry.pin_current(&first),
        Err(GenerationError::UnknownFamily(_))
    ));
    assert_eq!(*registry.pin_current(&second).unwrap().payload(), 3);
    assert_eq!(*log.lock().unwrap(), [2, 1]);
}

#[test]
fn private_trial_retirement_orders_do_not_reclaim_a_peer_or_a_new_publication() {
    // The two trial issues and one host continuation can finish in any order.
    // An accepted replacement has a different generation and retirement.
    for order in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
        for failed in [false, true] {
            let registry = GenerationRegistry::new();
            let warm = FamilyId::new("warm");
            let cold = FamilyId::new("cold");
            registry
                .install_atomic_group(vec![(warm.clone(), trial_candidate(1))])
                .unwrap();
            let original = registry.pin_current(&warm).unwrap();
            let drops = Arc::new(AtomicUsize::new(0));
            let private = |id| {
                trial_candidate(id).with_resources(Arc::new(TrackedCaptureResource {
                    resource_drops: drops.clone(),
                }))
            };
            let trial = registry
                .stage_atomic_group(vec![(warm.clone(), private(2)), (cold.clone(), private(3))])
                .unwrap();
            let fences = [0, 1].map(|_| Arc::new(AtomicFence::pending()));
            let mut host = None;
            let result = trial.trial(|pins| {
                for (rank, (_, pin)) in pins.iter().enumerate() {
                    pin.attach_device_observer(fences[rank].clone());
                }
                host = Some(pins[0].1.clone_pin());
                if failed {
                    Err("failed after both posts")
                } else {
                    Ok(())
                }
            });
            if failed {
                assert!(matches!(result, Err("failed after both posts")));
            } else {
                assert!(matches!(
                    result.unwrap().publish(),
                    Err(GenerationError::TrialInFlight)
                ));
            }
            assert_eq!(drops.load(Ordering::Acquire), 0);
            assert_eq!(
                registry.active_generation_id(&warm).unwrap(),
                original.generation_id()
            );
            assert!(matches!(
                registry.pin_current(&cold),
                Err(GenerationError::UnknownFamily(_))
            ));

            let replacement = registry
                .install_atomic_group(vec![
                    (warm.clone(), trial_candidate(4)),
                    (cold.clone(), trial_candidate(5)),
                ])
                .unwrap();
            for (step, index) in order.into_iter().enumerate() {
                if index == 2 {
                    drop(host.take().unwrap());
                } else {
                    fences[index].signal_complete();
                }
                assert_eq!(drops.load(Ordering::Acquire), if step == 2 { 2 } else { 0 });
                assert_eq!(*registry.pin_current(&warm).unwrap().payload(), 4);
                assert_eq!(*registry.pin_current(&cold).unwrap().payload(), 5);
                assert!(!replacement.is_superseded_retired());
            }
            drop(original);
            assert!(replacement.is_superseded_retired());
        }
    }
}
