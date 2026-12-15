//! Run recorded native artifacts through Seismic and compare against independent references.
pub mod replay_bundle;
use std::fmt;

pub use replay_bundle::{
    replay_bundle, BlockedDependency, BufferRole, ColdExecStageReport, CompileStageReport,
    CorrectnessStageReport, LaunchReplayReport, LaunchStatus, OutputBufferDigest, ReplayBackend,
    ReplayBufferV1, ReplayBundleReport, ReplayBundleV1, ReplayLaunchV1, ReplayOptions,
    ReplayOutputExpectationV1, WarmRebindStageReport, REBIND_OFFSET_SHIFT_BYTES,
    REPLAY_BUNDLE_SCHEMA_VERSION_V1,
};
/// Typed errors from live-silicon compilation, ABI binding, execution, or parity checks.
#[derive(Clone, Debug, PartialEq)]
pub enum ExecError {
    DriverUnavailable(String),
    PtxasUnavailable(String),
    CudaDriver {
        op: &'static str,
        code: i32,
        desc: String,
    },
    MetalDriver {
        op: &'static str,
        desc: String,
    },
    VulkanDriver {
        op: &'static str,
        code: i32,
        desc: String,
    },
    Compile(String),
    Abi(String),
    InvalidConfig(String),
    ParityMismatch(String),
    SentinelCorrupted(String),
}

impl fmt::Display for ExecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DriverUnavailable(m) => write!(f, "CUDA driver unavailable: {m}"),
            Self::PtxasUnavailable(m) => write!(f, "ptxas unavailable: {m}"),
            Self::CudaDriver { op, code, desc } => {
                write!(f, "CUDA driver error in `{op}` (code {code}): {desc}")
            }
            Self::MetalDriver { op, desc } => {
                write!(f, "Metal driver error in `{op}`: {desc}")
            }
            Self::VulkanDriver { op, code, desc } => {
                write!(f, "Vulkan driver error in `{op}` (code {code}): {desc}")
            }
            Self::Compile(m) => write!(f, "compile error: {m}"),
            Self::Abi(m) => write!(f, "ABI error: {m}"),
            Self::InvalidConfig(m) => write!(f, "invalid config: {m}"),
            Self::ParityMismatch(m) => write!(f, "parity mismatch: {m}"),
            Self::SentinelCorrupted(m) => write!(f, "output sentinel corrupted (OOB write): {m}"),
        }
    }
}

impl std::error::Error for ExecError {}

/// Compare GPU `actual` outputs element-by-element against `expected` (from the
/// independent `seismic-loop-ir` interpreter) with absolute + relative tolerance.
pub fn verify_f32_parity(
    actual: &[f32],
    expected: &[f32],
    atol: f32,
    rtol: f32,
) -> Result<f32, ExecError> {
    if !atol.is_finite() || !rtol.is_finite() || atol < 0.0 || rtol < 0.0 {
        return Err(ExecError::InvalidConfig("invalid reference tolerance".into()));
    }
    if actual.len() != expected.len() {
        return Err(ExecError::ParityMismatch(format!(
            "output length mismatch: gpu={} vs reference={}",
            actual.len(),
            expected.len()
        )));
    }
    let mut max_abs_err = 0.0f32;
    for (idx, (&got, &want)) in actual.iter().zip(expected.iter()).enumerate() {
        if !got.is_finite() || !want.is_finite() {
            return Err(ExecError::ParityMismatch(format!(
                "non-finite value at element {idx}: gpu={got}, reference={want}"
            )));
        }
        let err = (got - want).abs();
        let tol = atol + rtol * want.abs();
        if err > tol {
            return Err(ExecError::ParityMismatch(format!(
                "element {idx} mismatch: gpu={got}, reference={want}, abs_err={err}, tol={tol}"
            )));
        }
        if err > max_abs_err {
            max_abs_err = err;
        }
    }
    Ok(max_abs_err)
}
