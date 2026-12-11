//! Generic device, tensor, and prepared-kernel machinery over the frozen
//! backend contracts (spec §2.3, §12, §24.1 R9). No planning lives here.
//!
//! The public surface is [`devices`] (opened execution resources over
//! seismic-discovery's inventory) and [`api`] (the opened device, the
//! tensor, and the call driver) which the public `seismic` crate composes.
//! Everything else is private:
//!
//! - [`memory`]: the embedder's ledger handles a device charges every byte it
//!   takes to, and which store each contract and kind lies in.
//! - [`pool`]: a device's granule pools and the slab stores over them.
//! - `driver`: the backend-generic opened device, preparation cache, and the
//!   narrow primitive that issues one already-admitted node.
//! - `native`: the explicitly selected authored-native route: formation,
//!   graphs, asynchronous submission, measurement and tuning.
//! - `workflow`: pure descriptor binding followed by graph-wide atomic
//!   resource admission.
//! - `execution`: consuming submission and completion ownership for an
//!   already-admitted run, including closed-output decoding.
//! - `backends`: the closed sum over backends, the one place backend crates
//!   are named.
//! - `layout`: the canonical dense layout of a representation.
//! - `telemetry`: OpenTelemetry spans and metrics at the public boundaries.
//!
//! Runtime duties: bind dependency-closed workflows before allocation, retain
//! their admitted resources through completion, evaluate chosen
//! guards/durations/layout/geometry, submit owned
//! asynchronous work, report data checks and external failures, and emit
//! telemetry. It never infers placement, matches
//! value kinds, reconciles joins, clamps copies, validates geometry against
//! limits, chooses an alternative after a failure, compiles on call, or
//! interprets the portable body.

#![cfg_attr(
    test,
    allow(
        clippy::disallowed_methods,
        reason = "tests start threads of their own; the code they test starts its threads through seismic-threads"
    )
)]
#![cfg_attr(
    test,
    allow(
        clippy::large_stack_frames,
        reason = "libtest's generated main holds a description of each of the crate's tests in its one frame"
    )
)]

pub mod api;
pub use backends::unmeasured_graph_cost;
pub use seismic_cuda::{BatchOpKind, DirectExternalOp};
/// What the process's large-page host backing came to (the host pages of
/// host ranges whose granules are whole large pages, backed in them or not),
/// and the time their backing took by phase.
pub use seismic_memory::{large_page_backing, LargePageBacking};
pub mod artifacts;
pub mod compile_bridge;
pub mod compile_cache;
pub mod devices;
pub mod hardware_profile;

mod backends;
mod completion;
mod storage;
pub mod formation;
mod layout;
pub mod memory;
pub mod native;
pub mod pool;
pub mod probes;
pub mod v2;
mod resources;
mod telemetry;
