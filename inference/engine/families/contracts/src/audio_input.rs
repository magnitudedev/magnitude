//! Audio input expansion for families whose placeholder is a start, row and
//! end marker triple.

use crate::{
    InputPreparationError, ModelDefinition, ModelInputAdapter, PreparedAudioInput,
    PreparedModelInput, TokenPlan,
};
use magnitude_artifacts::{
    AudioProcessor, BoundaryRule, InputLayout, InputSpan, TokenId,
    media::{DType, PreparedMedia, PreparedTensor},
};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, btree_map::Entry};

/// The three tokens an audio clip renders as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioMarkers {
    start: TokenId,
    row: TokenId,
    end: TokenId,
}

impl AudioMarkers {
    pub fn new(start: TokenId, row: TokenId, end: TokenId) -> Result<Self, InputPreparationError> {
        if [start, row, end]
            .iter()
            .any(|token| token.0 > i32::MAX as u32)
            || start == row
            || start == end
            || row == end
        {
            return Err(InputPreparationError::TokenDomain);
        }
        Ok(Self { start, row, end })
    }

    fn contains(&self, token: TokenId) -> bool {
        token == self.start || token == self.row || token == self.end
    }
}

/// Rows at their absolute positions; audio expanded between its markers.
#[derive(Clone, Debug)]
pub struct SequentialAudioInput {
    family: &'static str,
    markers: AudioMarkers,
    boundaries: BoundaryRule,
}

impl SequentialAudioInput {
    pub fn new(
        family: &'static str,
        markers: AudioMarkers,
        boundaries: BoundaryRule,
    ) -> Self {
        Self {
            family,
            markers,
            boundaries,
        }
    }
}

/// One audio clip's mel features and inference-window lengths.
pub struct AudioClip {
    pub features: PreparedTensor,
    pub window_lengths: Vec<usize>,
}

fn i64s(tensor: &PreparedTensor) -> Result<Vec<i64>, InputPreparationError> {
    if tensor.dtype() != DType::I64 {
        return Err(InputPreparationError::AudioGeometry);
    }
    tensor
        .data()
        .chunks_exact(8)
        .map(|bytes| Ok(i64::from_le_bytes(bytes.try_into().expect("i64 chunk"))))
        .collect()
}

/// The clips of one prepared audio media item, in processor order.
pub fn audio_clips(
    definition: &ModelDefinition,
    media: &PreparedMedia,
) -> Result<(String, Vec<AudioClip>), InputPreparationError> {
    let audio = definition
        .audio
        .as_ref()
        .ok_or(InputPreparationError::UnsupportedMedia)?;
    let processor = AudioProcessor::new(
        audio
            .audio_processor_config()
            .map_err(|_| InputPreparationError::AudioGeometry)?,
    )
    .map_err(|_| InputPreparationError::AudioGeometry)?;
    if media.processor() != processor.identity() || media.tensors().len() != 3 {
        return Err(InputPreparationError::UnsupportedMedia);
    }
    let tensor = |name: &str| {
        media
            .tensors()
            .iter()
            .find(|tensor| tensor.name() == name)
            .ok_or(InputPreparationError::AudioGeometry)
    };
    let (features, window_lengths, clip_windows) = (
        tensor("audio_features")?,
        tensor("audio_window_lengths")?,
        tensor("audio_clip_windows")?,
    );
    let mel_bins = usize::try_from(audio.preprocessing.mel_bins)
        .map_err(|_| InputPreparationError::AudioGeometry)?;
    if features.dtype() != DType::F32
        || features.shape().len() != 2
        || features.shape()[0] != mel_bins
        || features
            .data()
            .chunks_exact(4)
            .any(|bytes| !f32::from_le_bytes(bytes.try_into().expect("f32 chunk")).is_finite())
        || window_lengths.shape().len() != 1
        || clip_windows.shape().len() != 1
    {
        return Err(InputPreparationError::AudioGeometry);
    }
    let window_lengths = i64s(window_lengths)?
        .into_iter()
        .map(usize::try_from)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| InputPreparationError::AudioGeometry)?;
    let clip_windows = i64s(clip_windows)?
        .into_iter()
        .map(usize::try_from)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| InputPreparationError::AudioGeometry)?;
    if clip_windows.is_empty()
        || clip_windows.iter().any(|count| *count == 0)
        || clip_windows.iter().sum::<usize>() != window_lengths.len()
    {
        return Err(InputPreparationError::AudioGeometry);
    }
    let total_frames = features.shape()[1];
    let mut clips = Vec::with_capacity(clip_windows.len());
    let mut first_window = 0usize;
    let mut first_frame = 0usize;
    for windows in clip_windows {
        let lengths = window_lengths
            .get(first_window..first_window + windows)
            .ok_or(InputPreparationError::AudioGeometry)?
            .to_vec();
        first_window += windows;
        let frames = lengths.iter().sum::<usize>();
        let end_frame = first_frame
            .checked_add(frames)
            .filter(|end| *end <= total_frames)
            .ok_or(InputPreparationError::AudioGeometry)?;
        let mut values = Vec::with_capacity(frames * mel_bins * 4);
        for mel in 0..mel_bins {
            let first = (mel * total_frames + first_frame) * 4;
            let end = (mel * total_frames + end_frame) * 4;
            values.extend_from_slice(
                features
                    .data()
                    .get(first..end)
                    .ok_or(InputPreparationError::AudioGeometry)?,
            );
        }
        clips.push(AudioClip {
            features: PreparedTensor::new(
                "audio_features".into(),
                DType::F32,
                vec![mel_bins, frames],
                values,
            )
            .map_err(|_| InputPreparationError::AudioGeometry)?,
            window_lengths: lengths,
        });
        first_frame = end_frame;
    }
    if first_frame != total_frames {
        return Err(InputPreparationError::AudioGeometry);
    }
    Ok((processor.identity().to_owned(), clips))
}

/// The content identity of one clip: its processor, windowing and features.
pub fn audio_clip_identity(processor: &str, clip: &AudioClip) -> String {
    let mut digest = Sha256::new();
    digest.update(processor.as_bytes());
    for value in &clip.window_lengths {
        digest.update((*value as i64).to_le_bytes());
    }
    digest.update(clip.features.data());
    digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

impl ModelInputAdapter for SequentialAudioInput {
    fn prepare(
        &self,
        definition: &ModelDefinition,
        token_plan: TokenPlan,
        media: &[PreparedMedia],
    ) -> Result<PreparedModelInput, InputPreparationError> {
        if definition.family.0 != self.family || !token_plan.layout().spans().is_empty() {
            return Err(InputPreparationError::InputAlignment);
        }
        let (tokens, _) = token_plan.into_parts();
        let (processor, clips) = match media {
            [] => (String::new(), Vec::new()),
            [prepared] => audio_clips(definition, prepared)?,
            _ => return Err(InputPreparationError::UnsupportedMedia),
        };
        let mut expanded = Vec::with_capacity(tokens.len());
        let mut source_boundaries = Vec::with_capacity(tokens.len() + 1);
        let mut spans = Vec::with_capacity(clips.len());
        let mut audio_inputs = BTreeMap::new();
        let mut clips = clips.into_iter();
        let mut source = 0usize;
        while source < tokens.len() {
            let token = tokens[source];
            if token == self.markers.start {
                let clip = clips.next().ok_or(InputPreparationError::InputAlignment)?;
                if tokens.get(source + 1) != Some(&self.markers.row)
                    || tokens.get(source + 2) != Some(&self.markers.end)
                {
                    return Err(InputPreparationError::InputAlignment);
                }
                let identity = audio_clip_identity(&processor, &clip);
                let input = PreparedAudioInput::new(
                    definition,
                    clip.features,
                    clip.window_lengths,
                )?;
                let rows = input.output_rows(definition)?;
                source_boundaries.push(expanded.len());
                expanded.push(self.markers.start);
                let start = expanded.len();
                source_boundaries.push(start);
                expanded.extend(std::iter::repeat_n(self.markers.row, rows));
                source_boundaries.push(expanded.len());
                expanded.push(self.markers.end);
                spans.push(InputSpan {
                    start,
                    end: start + rows,
                    identity: identity.clone(),
                    boundaries: self.boundaries,
                    language_history: false,
                });
                if let Entry::Vacant(entry) = audio_inputs.entry(identity) {
                    entry.insert(input);
                }
                source += 3;
            } else if self.markers.contains(token) {
                return Err(InputPreparationError::InputAlignment);
            } else {
                source_boundaries.push(expanded.len());
                expanded.push(token);
                source += 1;
            }
        }
        source_boundaries.push(expanded.len());
        if clips.next().is_some() || expanded.len() > i32::MAX as usize {
            return Err(InputPreparationError::InputAlignment);
        }
        let continuation = expanded.len();
        let coordinates = (0..continuation)
            .map(|position| [position as i32; 3])
            .collect();
        let layout = InputLayout::new(continuation, spans)
            .map_err(|_| InputPreparationError::InputAlignment)?;
        PreparedModelInput::new(
            definition,
            TokenPlan::new(expanded, layout)?,
            coordinates,
            continuation,
            source_boundaries,
            BTreeMap::new(),
            audio_inputs,
        )
    }
}
