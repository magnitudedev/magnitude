//! The sampling every protocol serves: one set of engine defaults, one
//! validation, and one precedence rule (`request > model defaults > engine
//! defaults`), whichever API a request arrives through.

use std::collections::BTreeSet;
use std::num::NonZeroU32;

use magnitude_chat::request::{GenerationControls, PromptCache, SamplingControls};
use magnitude_chat::{ChatInput, EndOfGeneration, GenerationRequest, TokenId};
use magnitude_engine::mongrelkv::VerifiedMongrelKvPayload;

use crate::error::ApiError;

pub const DEFAULT_TEMPERATURE: f32 = 1.0;
pub const DEFAULT_TOP_P: f32 = 0.95;
pub const DEFAULT_TOP_K: u32 = 20;
pub const DEFAULT_MIN_P: f32 = 0.0;
pub const DEFAULT_REPETITION_PENALTY: f32 = 1.0;
pub const DEFAULT_PRESENCE_PENALTY: f32 = 0.0;
pub const DEFAULT_FREQUENCY_PENALTY: f32 = 0.0;

/// Per-model default sampling parameters applied when a request omits a field.
///
/// Unset fields (`None`) fall back to the engine's standard defaults.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SamplingDefaults {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
}

impl SamplingDefaults {
    /// The engine's standard sampling defaults, with every field populated.
    #[must_use]
    pub const fn engine_defaults() -> Self {
        Self {
            temperature: Some(DEFAULT_TEMPERATURE),
            top_p: Some(DEFAULT_TOP_P),
            top_k: Some(DEFAULT_TOP_K),
            min_p: Some(DEFAULT_MIN_P),
            repetition_penalty: Some(DEFAULT_REPETITION_PENALTY),
            presence_penalty: Some(DEFAULT_PRESENCE_PENALTY),
            frequency_penalty: Some(DEFAULT_FREQUENCY_PENALTY),
        }
    }

    /// True when no per-model overrides are configured.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.temperature.is_none()
            && self.top_p.is_none()
            && self.top_k.is_none()
            && self.min_p.is_none()
            && self.repetition_penalty.is_none()
            && self.presence_penalty.is_none()
            && self.frequency_penalty.is_none()
    }

    /// Validate every present field against the engine's sampling bounds.
    pub fn validate(&self) -> Result<(), &'static str> {
        validate_optional_sampling(
            self.temperature,
            self.top_p,
            self.top_k,
            self.min_p,
            self.repetition_penalty,
            self.presence_penalty,
            self.frequency_penalty,
        )
    }
}

/// The sampling fields a request may set; an unset field takes the model's
/// default, then the engine default.
#[derive(Debug, Default)]
pub(crate) struct SamplingRequest {
    pub(crate) temperature: Option<f32>,
    pub(crate) top_p: Option<f32>,
    pub(crate) top_k: Option<u32>,
    pub(crate) min_p: Option<f32>,
    pub(crate) repetition_penalty: Option<f32>,
    pub(crate) presence_penalty: Option<f32>,
    pub(crate) frequency_penalty: Option<f32>,
    pub(crate) seed: Option<i64>,
}

/// A caller's sampling fields, already validated before model binding.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct ValidatedSamplingRequest {
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    seed: Option<i64>,
}

/// A validated generation request awaiting the bound model's sampling defaults.
///
/// Holding [`ValidatedSamplingRequest`] instead of [`SamplingControls`] ensures
/// no protocol handler can start generation without applying the bound model's
/// [`SamplingDefaults`].
#[derive(Debug)]
pub struct PreparedGenerationRequest {
    pub input: ChatInput,
    pub(crate) max_output_tokens: Option<NonZeroU32>,
    pub(crate) sampling: ValidatedSamplingRequest,
    pub(crate) stops: Vec<String>,
    pub(crate) end_of_generation: EndOfGeneration,
    pub(crate) reasoning_budget: Option<NonZeroU32>,
    pub(crate) suppressed_tokens: BTreeSet<TokenId>,
    pub(crate) prompt_cache: PromptCache,
    pub(crate) mongrel_kv: Option<VerifiedMongrelKvPayload>,
}

impl PreparedGenerationRequest {
    /// Resolve per-model sampling defaults into a concrete [`GenerationRequest`].
    #[must_use]
    pub fn into_generation_request(self, defaults: SamplingDefaults) -> GenerationRequest {
        GenerationRequest {
            input: self.input,
            controls: GenerationControls {
                max_output_tokens: self.max_output_tokens,
                sampling: self.sampling.resolve(defaults),
                stops: self.stops,
                end_of_generation: self.end_of_generation,
                reasoning_budget: self.reasoning_budget,
                suppressed_tokens: self.suppressed_tokens,
                prompt_cache: self.prompt_cache,
                mongrel_kv: self.mongrel_kv,
            },
        }
    }
}

fn finite_in(value: f32, range: std::ops::RangeInclusive<f32>) -> bool {
    value.is_finite() && range.contains(&value)
}

fn validate_optional_sampling(
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
) -> Result<(), &'static str> {
    if let Some(temperature) = temperature
        && !finite_in(temperature, 0.0..=2.0)
    {
        return Err("temperature must be finite and between 0 and 2");
    }
    if let Some(top_p) = top_p
        && (!finite_in(top_p, 0.0..=1.0) || top_p == 0.0)
    {
        return Err("top_p must be finite, greater than 0 and at most 1");
    }
    if let Some(top_k) = top_k
        && top_k > 1 << 24
    {
        return Err("top_k exceeds the supported range");
    }
    if let Some(min_p) = min_p
        && !finite_in(min_p, 0.0..=1.0)
    {
        return Err("min_p must be finite and between 0 and 1");
    }
    if let Some(repetition_penalty) = repetition_penalty
        && (!repetition_penalty.is_finite() || repetition_penalty <= 0.0)
    {
        return Err("repetition_penalty must be finite and positive");
    }
    if let Some(presence_penalty) = presence_penalty
        && !finite_in(presence_penalty, -2.0..=2.0)
    {
        return Err("presence_penalty and frequency_penalty must be finite and between -2 and 2");
    }
    if let Some(frequency_penalty) = frequency_penalty
        && !finite_in(frequency_penalty, -2.0..=2.0)
    {
        return Err("presence_penalty and frequency_penalty must be finite and between -2 and 2");
    }
    Ok(())
}

/// Validate caller-supplied sampling fields upfront (before model binding/load).
pub(crate) fn validate_sampling(
    request: SamplingRequest,
) -> Result<ValidatedSamplingRequest, ApiError> {
    validate_optional_sampling(
        request.temperature,
        request.top_p,
        request.top_k,
        request.min_p,
        request.repetition_penalty,
        request.presence_penalty,
        request.frequency_penalty,
    )
    .map_err(ApiError::invalid)?;
    Ok(ValidatedSamplingRequest {
        temperature: request.temperature,
        top_p: request.top_p,
        top_k: request.top_k,
        min_p: request.min_p,
        repetition_penalty: request.repetition_penalty,
        presence_penalty: request.presence_penalty,
        frequency_penalty: request.frequency_penalty,
        seed: request.seed,
    })
}

impl ValidatedSamplingRequest {
    /// Apply `explicit request > per-model defaults > engine defaults`.
    #[must_use]
    pub(crate) fn resolve(self, defaults: SamplingDefaults) -> SamplingControls {
        SamplingControls {
            temperature: self
                .temperature
                .or(defaults.temperature)
                .unwrap_or(DEFAULT_TEMPERATURE),
            top_p: self.top_p.or(defaults.top_p).unwrap_or(DEFAULT_TOP_P),
            top_k: self.top_k.or(defaults.top_k).unwrap_or(DEFAULT_TOP_K),
            min_p: self.min_p.or(defaults.min_p).unwrap_or(DEFAULT_MIN_P),
            repetition_penalty: self
                .repetition_penalty
                .or(defaults.repetition_penalty)
                .unwrap_or(DEFAULT_REPETITION_PENALTY),
            presence_penalty: self
                .presence_penalty
                .or(defaults.presence_penalty)
                .unwrap_or(DEFAULT_PRESENCE_PENALTY),
            frequency_penalty: self
                .frequency_penalty
                .or(defaults.frequency_penalty)
                .unwrap_or(DEFAULT_FREQUENCY_PENALTY),
            seed: request_seed(self.seed),
        }
    }
}

/// The seed a request samples with: the caller's non-negative seed, or a fresh
/// one (when unset or negative, as OpenAI's signed 64-bit seed allows), so an
/// identical request without a seed samples anew rather than repeating the same
/// draws (and the same failure) on every retry.
fn request_seed(seed: Option<i64>) -> u64 {
    seed.and_then(|value| u64::try_from(value).ok())
        .unwrap_or_else(|| {
            use std::hash::{BuildHasher, Hasher};
            std::collections::hash_map::RandomState::new()
                .build_hasher()
                .finish()
        })
}
