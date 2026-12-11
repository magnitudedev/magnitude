//! The native launches of a call: what a backend's compiled entry contract
//! dispatches at the call's rows under the host-written words the call's form
//! states ([`Words`]).

use super::AssessmentError;
use seismic::{BackendName, Element};
use std::fmt;

/// The row dimensions of the engine's entries: the rows a call reads
/// (`M`) and the rows it writes (`O`). A decode step's calls read and write
/// every row of the step.
const ROW_DIMENSIONS: [&str; 2] = ["M", "O"];

/// A native entry a call runs, named by its declared entry name.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Kernel {
    name: &'static str,
}

impl Kernel {
    /// A kernel identified by its entry name (from `SizingDraft`'s census).
    pub(crate) fn named(name: &'static str) -> Self {
        Self { name }
    }

    /// The entry's declared name.
    pub fn name(&self) -> &'static str {
        self.name
    }
}

impl fmt::Debug for Kernel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name)
    }
}

/// The host-written words a form encodes its calls' launches under
/// (`seismic::LaunchCondition`): each by its port's name and word index,
/// with whether the form holds it set. A streamed layer's words are what
/// decides which of its declared launches a run encodes; a form states
/// every word its active launches are conditioned on.
pub type Words = [(&'static str, u64, bool)];

fn launch_error(message: impl Into<String>) -> AssessmentError {
    AssessmentError::Demand(message.into())
}

/// What a call dispatches as a function of its rows.
#[derive(Clone)]
pub struct Launches {
    kernel: Kernel,
    backend: BackendName,
    elements: Vec<(String, Element)>,
    dimensions: Vec<(String, u64)>,
    words: &'static Words,
    eval_launches: crate::programs::graph::sizing::LaunchesEvalFn,
}

impl fmt::Debug for Launches {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Launches")
            .field("kernel", &self.kernel)
            .field("backend", &self.backend)
            .field("elements", &self.elements)
            .field("dimensions", &self.dimensions)
            .field("words", &self.words)
            .finish()
    }
}

impl PartialEq for Launches {
    fn eq(&self, other: &Self) -> bool {
        self.kernel == other.kernel
            && self.backend == other.backend
            && self.elements == other.elements
            && self.dimensions == other.dimensions
            && self.words == other.words
    }
}

impl Launches {
    /// Construct launch evaluator directly from a `SizingDraft` recorded call,
    /// evaluating active launches via the logical compiler estimator without
    /// decoding `.seismicbundle` metadata.
    pub(crate) fn from_sized_call(
        call: &crate::programs::graph::sizing::SizedCall,
        words: &'static Words,
    ) -> Self {
        Self {
            kernel: Kernel::named(call.entry),
            backend: call.backend,
            elements: call.elements.clone(),
            dimensions: call.dimensions.clone(),
            words,
            eval_launches: call.eval_launches,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_contract<E: seismic::EntryContract>(
        backend: BackendName,
        elements: Vec<(String, Element)>,
        dimensions: Vec<(String, u64)>,
        words: &'static Words,
    ) -> Self {
        Self {
            kernel: Kernel::named(E::NAME),
            backend,
            elements,
            dimensions,
            words,
            eval_launches: crate::programs::graph::sizing::eval_contract_launches::<E>,
        }
    }

    /// The entry the call runs.
    pub fn kernel(&self) -> Kernel {
        self.kernel
    }

    /// The launches one call dispatches at `rows` rows.
    pub fn at(&self, rows: u64) -> Result<u64, AssessmentError> {
        let els: Vec<(&str, Element)> = self
            .elements
            .iter()
            .map(|(n, e)| (n.as_str(), *e))
            .collect();
        let dims: Vec<(&str, u64)> = self
            .dimensions
            .iter()
            .map(|(n, v)| {
                let value = if ROW_DIMENSIONS.contains(&n.as_str()) {
                    rows
                } else {
                    *v
                };
                (n.as_str(), value)
            })
            .collect();
        (self.eval_launches)(self.backend, &els, &dims, self.words).map_err(|error| {
            launch_error(format!("`{}` at {rows} rows: {error}", self.kernel.name))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic::{BackendName, Element};

    #[test]
    fn vulkan_attention_project_at_1_row_four_layer() {
        // Reproduces v710-sc LFM3-1.7B-Q8_0 req2 failure: `ExecutorDomain::serving_prior`
        // -> `prices.launch(1, depth)` -> `Launches::at(1)` -> `estimate_logical_entry_launch_count`
        // for `attention_project` at `M = 1` on Vulkan.
        let q8 = Element::named("gguf_q8_0").expect("gguf_q8_0");
        for rows in [1u64, 24u64] {
            let dims = [
                ("M", rows),
                ("D", 2048),
                ("PT", 1),
                ("NM", 2048),
                ("Q", 2048),
                ("GR", 0),
                ("K", 512),
                ("V", 512),
                ("IQ", 0),
                ("IK", 0),
                ("QS", 0),
                ("GS", 0),
                ("KS", 0),
                ("VS", 0),
                ("QB", 0),
                ("GB", 0),
                ("KB", 0),
                ("VB", 0),
            ];
            for act in [Element::f16(), Element::bf16()] {
                let els = [
                    ("NW", Element::f32()),
                    ("QW", q8),
                    ("GW", q8),
                    ("KW", q8),
                    ("VW", q8),
                    ("IQW", q8),
                    ("IKW", q8),
                    ("A", act),
                    ("Y", act),
                    ("IY", act),
                ];
                let count = seismic::contract::estimate_logical_entry_launch_count::<
                    magnitude_kernels::attention_project::Entry,
                >(BackendName::Vulkan, &els, &dims)
                .unwrap_or_else(|err| {
                    panic!("attention_project at {rows} rows ({act:?}) on vulkan failed: {err}")
                });
                assert!(
                    count >= 1,
                    "attention_project at {rows} rows ({act:?}) must report >= 1 launch"
                );
            }
        }
    }

    #[test]
    fn cuda_routed_gate_up_and_routed_land_at_1_row_four_layer() {
        let bf16 = Element::bf16();
        let iq2xs_mma16 = Element::named("iq2xs@mma16").expect("iq2xs@mma16");
        let q4k_mma16 = Element::named("q4k@mma16").expect("q4k@mma16");
        let gguf_q4_k = Element::named("gguf_q4_k").expect("gguf_q4_k");
        let gguf_iq2_xs = Element::named("gguf_iq2_xs").expect("gguf_iq2_xs");

        // 1. routed_gate_up at 1 row on CUDA (UD-Q2_K_XL iq2xs@mma16 & UD-Q4_K_XL q4k@mma16)
        let rgu_dims = [
            ("M", 1u64),
            ("H", 2048),
            ("E", 256),
            ("K", 8),
            ("F", 512),
            ("GS", 0),
            ("US", 0),
            ("XS", 0),
            ("TR", 0),
            ("LB", 0),
        ];
        for w in [iq2xs_mma16, q4k_mma16] {
            let els = [("A", bf16), ("EGW", w), ("EUW", w)];
            let count = seismic::contract::estimate_logical_entry_launch_count::<
                magnitude_kernels::routed_gate_up::Entry,
            >(BackendName::Cuda, &els, &rgu_dims)
            .unwrap_or_else(|err| {
                panic!("routed_gate_up at 1 row ({w:?}) on cuda failed: {err}")
            });
            assert!(
                count >= 1,
                "routed_gate_up at 1 row ({w:?}) must report >= 1 launch"
            );
        }

        // 2. routed_land at 1 row on CUDA (UD-Q4_K_XL gguf_q4_k->q4k@mma16 & UD-Q2_K_XL gguf_iq2_xs->iq2xs@mma16)
        let land_dims = [
            ("M", 1u64),
            ("K", 8),
            ("FW", 26),
            ("FLIGHT", 4),
            ("L", 8),
            ("V", 8),
            ("GV", 8),
            ("S", 32),
            ("GS", 32),
            ("F", 512),
            ("H", 2048),
            ("SM", 0),
            ("SF", 0),
            ("SR", 0),
        ];
        for (src_w, dst_w) in [(gguf_q4_k, q4k_mma16), (gguf_iq2_xs, iq2xs_mma16)] {
            let els = [
                ("A", bf16),
                ("SG", src_w),
                ("SU", src_w),
                ("SD", src_w),
                ("UG", dst_w),
                ("UU", dst_w),
                ("UD", dst_w),
            ];
            let count = seismic::contract::estimate_logical_entry_launch_count::<
                magnitude_kernels::routed_land::Entry,
            >(BackendName::Cuda, &els, &land_dims)
            .unwrap_or_else(|err| {
                panic!("routed_land at 1 row ({src_w:?}->{dst_w:?}) on cuda failed: {err}")
            });
            assert!(
                count >= 1,
                "routed_land at 1 row ({src_w:?}->{dst_w:?}) must report >= 1 launch"
            );
        }
    }

    #[test]
    fn wave9b_routed_output_iq_grids_routed_land_dynamic_fw_and_ngram_gate_cuda() {
        let bf16 = Element::bf16();
        let f32_el = Element::f32();
        let q6k_mma16 = Element::named("q6k@mma16").expect("q6k@mma16");
        let q4k_mma16 = Element::named("q4k@mma16").expect("q4k@mma16");
        let gguf_q4_k = Element::named("gguf_q4_k").expect("gguf_q4_k");

        // 1. P0 #2: routed_output with IQ Grids formats (iq3xxs@mma16, iq3s@mma16, iq2s@mma16, iq1s@mma16)
        let ro_dims = [
            ("M", 1u64),
            ("H", 2048),
            ("SN", 1),
            ("IN", 0),
            ("E", 256),
            ("K", 8),
            ("F", 512),
            ("S", 512),
            ("XS", 0),
            ("TR", 0),
            ("NO", 0),
        ];
        for edw_name in [
            "iq3xxs@mma16",
            "iq3s@mma16",
            "iq2s@mma16",
            "iq2xxs@mma16",
            "iq2xs@mma16",
            "iq1m@mma16",
            "iq1s@mma16",
        ] {
            let edw = Element::named(edw_name).expect(edw_name);
            let els = [
                ("A", bf16),
                ("EDW", edw),
                ("SDW", q6k_mma16),
                ("NW", f32_el),
            ];
            let count = seismic::contract::estimate_logical_entry_launch_count::<
                magnitude_kernels::routed_output::Entry,
            >(BackendName::Cuda, &els, &ro_dims)
            .unwrap_or_else(|err| {
                panic!("routed_output ({edw_name}) on cuda failed: {err}")
            });
            assert!(
                count >= 1,
                "routed_output ({edw_name}) must report >= 1 launch"
            );
        }

        // 2. P0 #3: routed_land with ONLY K=8 static (FW dynamic, matching live CUDA prepare)
        {
            let els = [
                ("A", bf16),
                ("SG", gguf_q4_k),
                ("SU", gguf_q4_k),
                ("SD", gguf_q4_k),
                ("UG", q4k_mma16),
                ("UU", q4k_mma16),
                ("UD", q4k_mma16),
            ];
            let count = seismic::contract::estimate_logical_entry_launch_count::<
                magnitude_kernels::routed_land::Entry,
            >(BackendName::Cuda, &els, &[("M", 1), ("K", 8)])
            .unwrap_or_else(|err| {
                panic!("routed_land (dynamic FW, static K=8) on cuda failed: {err}")
            });
            assert!(count >= 1, "routed_land dynamic FW must report >= 1 launch");
        }

        // 3. P0 #4: ngram_gate at 1 row on CUDA (PR=0 and PR=1)
        for pr in [0u64, 1u64] {
            let els = [("NW", f32_el)];
            let dims = [("M", 1u64), ("H", 2048), ("S", 4), ("PR", pr)];
            let count = seismic::contract::estimate_logical_entry_launch_count::<
                magnitude_kernels::ngram_gate::Entry,
            >(BackendName::Cuda, &els, &dims)
            .unwrap_or_else(|err| {
                panic!("ngram_gate (PR={pr}) at 1 row on cuda failed: {err}")
            });
            assert_eq!(count, 1, "ngram_gate (PR={pr}) must fuse into 1 launch");
        }
    }

    #[test]
    fn wave10b_all_await_slot_entries_compile_to_ptx_cuda() {
        let bf16 = Element::bf16();
        let f32_el = Element::f32();
        let q4k_mma16 = Element::named("q4k@mma16").expect("q4k@mma16");
        let q6k_mma16 = Element::named("q6k@mma16").expect("q6k@mma16");
        let gguf_q4_k = Element::named("gguf_q4_k").expect("gguf_q4_k");

        // 1. routed_round (dynamic FLIGHT, LANES, L, V, S, F, H, E, EL — matching live MoE prepare!)
        {
            let els = [
                ("SG", gguf_q4_k),
                ("SU", gguf_q4_k),
                ("SD", gguf_q4_k),
                ("UG", q4k_mma16),
                ("UU", q4k_mma16),
                ("UD", q4k_mma16),
            ];
            let count = seismic::contract::estimate_logical_entry_launch_count::<
                magnitude_kernels::routed_round::Entry,
            >(BackendName::Cuda, &els, &[])
            .unwrap_or_else(|err| panic!("routed_round (all dynamic) on cuda failed: {err}"));
            assert!(count >= 1, "routed_round must report >= 1 launch");
        }

        // 2. routed_land (dynamic FW, FLIGHT, L, V, S, F, H)
        {
            let els = [
                ("A", bf16),
                ("SG", gguf_q4_k),
                ("SU", gguf_q4_k),
                ("SD", gguf_q4_k),
                ("UG", q4k_mma16),
                ("UU", q4k_mma16),
                ("UD", q4k_mma16),
            ];
            let count = seismic::contract::estimate_logical_entry_launch_count::<
                magnitude_kernels::routed_land::Entry,
            >(BackendName::Cuda, &els, &[("M", 1), ("K", 8)])
            .unwrap_or_else(|err| panic!("routed_land (dynamic FW) on cuda failed: {err}"));
            assert!(count >= 1, "routed_land must report >= 1 launch");
        }

        // 3. routed_output_sited (dynamic FLIGHT, SW)
        {
            let els = [("A", bf16)];
            let dims = [("M", 1u64), ("H", 2048), ("SN", 1), ("IN", 0), ("K", 8)];
            let count = seismic::contract::estimate_logical_entry_launch_count::<
                magnitude_kernels::routed_output_sited::Entry,
            >(BackendName::Cuda, &els, &dims)
            .unwrap_or_else(|err| panic!("routed_output_sited (dynamic SW) on cuda failed: {err}"));
            assert!(count >= 1, "routed_output_sited must report >= 1 launch");
        }

        // 4. routed_output_streamed (dynamic FLIGHT, SW)
        {
            let els = [("A", bf16), ("EDW", q4k_mma16), ("SDW", q6k_mma16)];
            let dims = [
                ("M", 1u64),
                ("H", 2048),
                ("SN", 1),
                ("IN", 0),
                ("E", 256),
                ("K", 8),
                ("F", 512),
                ("S", 512),
                ("TR", 0),
            ];
            let count = seismic::contract::estimate_logical_entry_launch_count::<
                magnitude_kernels::routed_output_streamed::Entry,
            >(BackendName::Cuda, &els, &dims)
            .unwrap_or_else(|err| {
                panic!("routed_output_streamed (dynamic SW) on cuda failed: {err}")
            });
            assert!(count >= 1, "routed_output_streamed must report >= 1 launch");
        }

        // 5. routed_down_sited (FLIGHT=2, dynamic SW — disjunction `(FLIGHT == 0 and SW == 0) or (FLIGHT > 0 and SW % 2 == 0 and SW >= 8)`)
        {
            let els = [("A", bf16), ("R", f32_el)];
            let dims = [("M", 1u64), ("H", 2048), ("K", 8), ("XS", 2), ("FLIGHT", 2)];
            let count = seismic::contract::estimate_logical_entry_launch_count::<
                magnitude_kernels::routed_down_sited::Entry,
            >(BackendName::Cuda, &els, &dims)
            .unwrap_or_else(|err| panic!("routed_down_sited (dynamic SW) on cuda failed: {err}"));
            assert!(count >= 1, "routed_down_sited must report >= 1 launch");
        }
    }

    #[test]
    fn wave11b_routed_round_concrete_region_words_compiles_to_ptx_cuda() {
        use crate::planning::RegionWords;

        let q4k_mma16 = Element::named("q4k@mma16").expect("q4k@mma16");
        let gguf_q4_k = Element::named("gguf_q4_k").expect("gguf_q4_k");
        let els = [
            ("SG", gguf_q4_k),
            ("SU", gguf_q4_k),
            ("SD", gguf_q4_k),
            ("UG", q4k_mma16),
            ("UU", q4k_mma16),
            ("UD", q4k_mma16),
        ];

        // Exact live MoE `RegionWords` configurations (including `extent 650` from
        // `{ choices: 128, rounds: 64, flight: 4, sites: 2 }` -> `FLIGHT=4, LANES=65`).
        for words in [
            RegionWords {
                choices: 128,
                rounds: 64,
                flight: 4,
                sites: 2,
            },
            RegionWords {
                choices: 128,
                rounds: 64,
                flight: 2,
                sites: 1,
            },
            RegionWords {
                choices: 128,
                rounds: 64,
                flight: 16,
                sites: 2,
            },
        ] {
            let table = words.scratch();
            let dims = [("FLIGHT", table.slots()), ("LANES", table.lanes())];
            let count = seismic::contract::estimate_logical_entry_launch_count::<
                magnitude_kernels::routed_round::Entry,
            >(BackendName::Cuda, &els, &dims)
            .unwrap_or_else(|err| {
                panic!(
                    "routed_round concrete {words:?} (FLIGHT={}, LANES={}) on cuda failed: {err}",
                    table.slots(),
                    table.lanes(),
                )
            });
            assert!(
                count >= 1,
                "routed_round concrete {words:?} must report >= 1 launch"
            );
        }
    }

    #[test]
    fn four_layer_launch_count_threads_explicit_route_and_words() {
        let q4k_mma16 = Element::named("q4k@mma16").expect("q4k@mma16");
        let gguf_q4_k = Element::named("gguf_q4_k").expect("gguf_q4_k");
        let elements = vec![
            ("SG".into(), gguf_q4_k),
            ("SU".into(), gguf_q4_k),
            ("SD".into(), gguf_q4_k),
            ("UG".into(), q4k_mma16),
            ("UU".into(), q4k_mma16),
            ("UD".into(), q4k_mma16),
            ("A".into(), Element::bf16()),
        ];
        let dims = vec![("M".into(), 1), ("K".into(), 8)];
        const RESOLVED_WORDS: &Words = &[("policy", magnitude_kernels::constants::POLICY_RESOLVED, true)];
        const RESIDENT_WORDS: &Words = &[("resident", 0, true)];

        let resolved = Launches::from_contract::<magnitude_kernels::routed_land::Entry>(
            BackendName::Cuda,
            elements,
            dims,
            RESOLVED_WORDS,
        );
        assert_eq!(
            resolved.at(1).unwrap(),
            0,
            "FourLayer routed_land must return 0 launches when policy[POLICY_RESOLVED] is set"
        );

        let scratch_resident = Launches::from_contract::<magnitude_kernels::routed_scratch_request::Entry>(
            BackendName::Cuda,
            vec![],
            vec![("M".into(), 1), ("K".into(), 8), ("E".into(), 64)],
            RESIDENT_WORDS,
        );
        assert_eq!(
            scratch_resident.at(1).unwrap(),
            0,
            "FourLayer routed_scratch_request must return 0 launches when resident is set"
        );

        let expand = Launches::from_contract::<magnitude_kernels::dense_expand::Entry>(
            BackendName::Metal,
            vec![
                ("NW".into(), Element::f32()),
                ("GW".into(), Element::bf16()),
                ("UW".into(), Element::bf16()),
                ("A".into(), Element::bf16()),
            ],
            vec![
                ("M".into(), 1),
                ("O".into(), 1),
                ("H".into(), 256),
                ("PT".into(), 1),
                ("NM".into(), 256),
                ("F".into(), 512),
                ("GS".into(), 0),
                ("US".into(), 0),
                ("GB".into(), 0),
                ("UB".into(), 0),
                ("ACT".into(), 0),
            ],
            &[],
        );
        assert!(
            expand.at(1).unwrap() >= 1,
            "FourLayer dense_expand must report >= 1 launch via explicit route without env var"
        );
    }
}
