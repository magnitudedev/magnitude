//! Family-neutral host audio preprocessing. Model adapters supply the numeric
//! processor contract; this module owns bounded decoding, resampling and
//! immutable tensor construction.

use crate::media::{DType, PreparedMedia, PreparedTensor, MAX_PREPARED_BYTES};
use sha2::{Digest, Sha256};
use std::f32::consts::PI;

/// Maximum audio clips admitted by one prepared request. Resource planning
/// uses the same bound for output leases retained across a request's lifetime.
pub const MAX_AUDIOS_PER_REQUEST: usize = 16;

/// Numeric contract of the Qwen3-ASR (`qwen3a`) log-mel preprocessor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioProcessorConfig {
    pub sample_rate: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub mel_bins: usize,
    /// Mel frames in one inference window. Longer input is partitioned into
    /// consecutive windows of at most this many frames.
    pub window_frames: usize,
}

impl AudioProcessorConfig {
    /// The contract llama.cpp's `qwen3a` projector uses: 16 kHz mono input,
    /// 400-sample FFT, 160-sample hop, 128 Slaney mel bins and 800-frame
    /// inference windows.
    pub fn qwen3a() -> Self {
        Self {
            sample_rate: 16_000,
            n_fft: 400,
            hop_length: 160,
            mel_bins: 128,
            window_frames: 800,
        }
    }

    fn validate(&self) -> Result<(), String> {
        if self.sample_rate == 0
            || self.n_fft == 0
            || self.n_fft % 2 != 0
            || self.hop_length == 0
            || self.mel_bins == 0
            || self.window_frames == 0
        {
            return Err("invalid audio processor configuration".into());
        }
        self.n_fft
            .checked_div(2)
            .and_then(|half| half.checked_add(1))
            .and_then(|bins| bins.checked_mul(self.mel_bins))
            .ok_or("audio processor geometry overflows")?;
        Ok(())
    }

    fn identity(&self) -> String {
        let mut digest = Sha256::new();
        for field in [
            b"qwen3a-log-mel:v1" as &[u8],
            b"wav:pcm16:mono-stereo:linear-resample" as &[u8],
            b"reflection-pad:center:drop-last:log10:max-8-div-4" as &[u8],
        ] {
            digest.update((field.len() as u64).to_le_bytes());
            digest.update(field);
        }
        for value in [
            self.sample_rate,
            self.n_fft,
            self.hop_length,
            self.mel_bins,
            self.window_frames,
            MAX_AUDIOS_PER_REQUEST,
        ] {
            let bytes = (value as u64).to_le_bytes();
            digest.update((bytes.len() as u64).to_le_bytes());
            digest.update(bytes);
        }
        digest
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }
}

/// Bounded PCM WAV → log-mel processor. The output tensors are:
///
/// - `audio_features`: F32, shape `[mel_bins, total_frames]`, row-major in
///   that shape (mel-major; all frames of one mel bin are contiguous). This is
///   the byte order llama.cpp's `inp_raw [n_frames, n_mel, 1]` consumes.
/// - `audio_window_lengths`: I64, shape `[window_count]`, valid frames in each
///   consecutive inference window.
/// - `audio_clip_windows`: I64, shape `[clip_count]`, how many consecutive
///   windows belong to each input clip.
#[derive(Clone, Debug)]
pub struct AudioProcessor {
    config: AudioProcessorConfig,
    identity: String,
}

impl AudioProcessor {
    pub fn new(config: AudioProcessorConfig) -> Result<Self, String> {
        config.validate()?;
        let identity = config.identity();
        Ok(Self { config, identity })
    }

    pub fn qwen3a() -> Result<Self, String> {
        Self::new(AudioProcessorConfig::qwen3a())
    }

    pub fn identity(&self) -> &str {
        &self.identity
    }

    pub fn config(&self) -> AudioProcessorConfig {
        self.config
    }

    pub fn prepare(&self, encoded_audios: &[Vec<u8>]) -> Result<PreparedMedia, String> {
        if encoded_audios.is_empty() || encoded_audios.len() > MAX_AUDIOS_PER_REQUEST {
            return Err("audio count is outside processor limits".into());
        }
        let mut clips = Vec::with_capacity(encoded_audios.len());
        let mut window_lengths = Vec::new();
        let mut clip_windows = Vec::new();
        let mut total_frames = 0usize;
        let mut window_count = 0usize;
        for encoded in encoded_audios {
            let (samples, source_rate) = read_pcm16_wav(encoded)?;
            let samples = resample_linear(&samples, source_rate, self.config.sample_rate)?;
            let frames = effective_frames(samples.len(), self.config.hop_length);
            total_frames = total_frames
                .checked_add(frames)
                .ok_or("prepared audio frame count overflows")?;
            total_frames
                .checked_mul(self.config.mel_bins)
                .and_then(|values| values.checked_mul(4))
                .filter(|bytes| *bytes <= MAX_PREPARED_BYTES)
                .ok_or("prepared audio features exceed capacity")?;
            let clip = Qwen3aLogMel::new(self.config).compute(&samples)?;
            debug_assert_eq!(clip.len(), frames * self.config.mel_bins * 4);
            clips.push((frames, clip));
            let mut left = frames;
            let mut windows = 0usize;
            while left > 0 {
                let window = left.min(self.config.window_frames);
                window_lengths.extend_from_slice(&(window as i64).to_le_bytes());
                left -= window;
                windows += 1;
            }
            window_count += windows;
            clip_windows.extend_from_slice(&(windows as i64).to_le_bytes());
        }
        let mut features = vec![0; total_frames * self.config.mel_bins * 4];
        let mut first_frame = 0usize;
        for (frames, clip) in clips {
            for mel in 0..self.config.mel_bins {
                let source = mel * frames * 4;
                let target = (mel * total_frames + first_frame) * 4;
                let bytes = frames * 4;
                features[target..target + bytes]
                    .copy_from_slice(&clip[source..source + bytes]);
            }
            first_frame += frames;
        }
        PreparedMedia::new(
            self.identity.clone(),
            vec![
                PreparedTensor::new(
                    "audio_features".into(),
                    DType::F32,
                    vec![self.config.mel_bins, total_frames],
                    features,
                )?,
                PreparedTensor::new(
                    "audio_window_lengths".into(),
                    DType::I64,
                    vec![window_count],
                    window_lengths,
                )?,
                PreparedTensor::new(
                    "audio_clip_windows".into(),
                    DType::I64,
                    vec![encoded_audios.len()],
                    clip_windows,
                )?,
            ],
        )
    }
}

fn effective_frames(samples: usize, hop: usize) -> usize {
    (samples / hop).max(1)
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, String> {
    let end = offset.checked_add(2).ok_or("WAV offset overflows")?;
    let bytes = bytes.get(offset..end).ok_or("truncated WAV metadata")?;
    Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let end = offset.checked_add(4).ok_or("WAV offset overflows")?;
    let bytes = bytes.get(offset..end).ok_or("truncated WAV metadata")?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Decode little-endian RIFF/WAVE PCM16. Stereo is downmixed by averaging;
/// compressed, floating-point, extensible and multichannel (>2) payloads are
/// refused explicitly rather than reinterpreted.
fn read_pcm16_wav(bytes: &[u8]) -> Result<(Vec<f32>, u32), String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("audio input is not little-endian RIFF/WAVE".into());
    }
    let mut offset = 12usize;
    let mut format = None;
    let mut channels = None;
    let mut rate = None;
    let mut bits = None;
    let mut data = None;
    while offset.checked_add(8).is_some_and(|end| end <= bytes.len()) {
        let id = &bytes[offset..offset + 4];
        let size = read_u32(bytes, offset + 4)? as usize;
        let start = offset + 8;
        let end = start.checked_add(size).ok_or("WAV chunk size overflows")?;
        if end > bytes.len() {
            return Err("truncated WAV chunk".into());
        }
        match id {
            b"fmt " => {
                if size < 16 {
                    return Err("truncated WAV format chunk".into());
                }
                format = Some(read_u16(bytes, start)?);
                channels = Some(read_u16(bytes, start + 2)?);
                rate = Some(read_u32(bytes, start + 4)?);
                bits = Some(read_u16(bytes, start + 14)?);
            }
            b"data" => data = Some(&bytes[start..end]),
            _ => {}
        }
        offset = end
            .checked_add(size & 1)
            .ok_or("WAV chunk offset overflows")?;
    }
    if format != Some(1) {
        return Err("audio WAV must be uncompressed PCM".into());
    }
    if bits != Some(16) {
        return Err("audio WAV must be PCM16".into());
    }
    let channels = channels.ok_or("audio WAV has no format chunk")?;
    if !matches!(channels, 1 | 2) {
        return Err("audio WAV must be mono or stereo".into());
    }
    let rate = rate.ok_or("audio WAV has no sample rate")?;
    if rate == 0 {
        return Err("audio WAV sample rate is zero".into());
    }
    let data = data.ok_or("audio WAV has no data chunk")?;
    let frame_bytes = usize::from(channels) * 2;
    if data.is_empty() || data.len() % frame_bytes != 0 {
        return Err("audio WAV PCM data is empty or truncated".into());
    }
    let mut samples = Vec::with_capacity(data.len() / frame_bytes);
    for frame in data.chunks_exact(frame_bytes) {
        let first = i16::from_le_bytes([frame[0], frame[1]]) as f32 / 32768.0;
        let sample = if channels == 1 {
            first
        } else {
            let second = i16::from_le_bytes([frame[2], frame[3]]) as f32 / 32768.0;
            (first + second) * 0.5
        };
        samples.push(sample);
    }
    Ok((samples, rate))
}

/// Linear resampling to the processor rate. This is deliberately simple and
/// part of the processor identity; replacing it with a higher-quality filter
/// is a processor-contract change, not an invisible implementation detail.
fn resample_linear(
    samples: &[f32],
    source_rate: u32,
    target_rate: usize,
) -> Result<Vec<f32>, String> {
    if source_rate as usize == target_rate {
        return Ok(samples.to_vec());
    }
    if samples.len() < 2 {
        return Err("audio is too short to resample".into());
    }
    let output_len = (samples.len() as u64)
        .checked_mul(target_rate as u64)
        .ok_or("resampled audio length overflows")?
        / u64::from(source_rate);
    let output_len = usize::try_from(output_len.max(1))
        .map_err(|_| "resampled audio length exceeds host capacity")?;
    output_len
        .checked_mul(4)
        .filter(|bytes| *bytes <= MAX_PREPARED_BYTES)
        .ok_or("resampled audio exceeds capacity")?;
    let step = f64::from(source_rate) / target_rate as f64;
    let mut output = Vec::with_capacity(output_len);
    for index in 0..output_len {
        let position = index as f64 * step;
        let base = position.floor() as usize;
        let fraction = (position - base as f64) as f32;
        let first = samples[base.min(samples.len() - 1)];
        let second = samples[(base + 1).min(samples.len() - 1)];
        output.push(first + (second - first) * fraction);
    }
    Ok(output)
}

struct Qwen3aLogMel {
    config: AudioProcessorConfig,
    filters: Vec<Vec<f32>>,
    cos_table: Vec<Vec<f32>>,
    sin_table: Vec<Vec<f32>>,
    window: Vec<f32>,
}

impl Qwen3aLogMel {
    fn new(config: AudioProcessorConfig) -> Self {
        let bins = config.n_fft / 2 + 1;
        let filters = mel_filterbank(config.mel_bins, config.n_fft, config.sample_rate);
        let mut cos_table = vec![vec![0.0; config.n_fft]; bins];
        let mut sin_table = vec![vec![0.0; config.n_fft]; bins];
        for bin in 0..bins {
            for n in 0..config.n_fft {
                let angle = -2.0 * PI * bin as f32 * n as f32 / config.n_fft as f32;
                cos_table[bin][n] = angle.cos();
                sin_table[bin][n] = angle.sin();
            }
        }
        let window = (0..config.n_fft)
            .map(|n| 0.5 - 0.5 * (2.0 * PI * n as f32 / config.n_fft as f32).cos())
            .collect();
        Self {
            config,
            filters,
            cos_table,
            sin_table,
            window,
        }
    }

    /// Flat mel-major normalized log-mel features, exactly `mel_bins *
    /// effective_frames` values. Mirrors llama.cpp's qwen3a preprocessor:
    /// reflection center padding, the final STFT frame dropped, log10, then
    /// clamp to `max - 8` and divide the shifted range by 4.
    fn compute(&self, samples: &[f32]) -> Result<Vec<u8>, String> {
        if samples.is_empty() {
            return Err("audio input is empty".into());
        }
        let fft = self.config.n_fft;
        let hop = self.config.hop_length;
        let frames = effective_frames(samples.len(), hop);
        let bins = fft / 2 + 1;
        let pad = fft / 2;
        let mut padded = vec![0.0; samples.len() + 2 * pad];
        for index in 0..pad {
            let source = pad as isize - index as isize;
            padded[index] = if source >= 0 && (source as usize) < samples.len() {
                samples[source as usize]
            } else {
                0.0
            };
        }
        padded[pad..pad + samples.len()].copy_from_slice(samples);
        for index in 0..pad {
            let source = samples.len() as isize - 2 - index as isize;
            padded[pad + samples.len() + index] = if source >= 0 {
                samples[source as usize]
            } else {
                0.0
            };
        }

        let mut mel_frames = vec![vec![0.0f32; frames]; self.config.mel_bins];
        let mut power = vec![0.0f32; bins];
        for frame_index in 0..frames {
            let start = frame_index * hop;
            let frame = &padded[start..start + fft];
            for bin in 0..bins {
                let mut real = 0.0f32;
                let mut imag = 0.0f32;
                for n in 0..fft {
                    let sample = frame[n] * self.window[n];
                    real += sample * self.cos_table[bin][n];
                    imag += sample * self.sin_table[bin][n];
                }
                power[bin] = real * real + imag * imag;
            }
            for mel in 0..self.config.mel_bins {
                let mut sum = 0.0f32;
                for bin in 0..bins {
                    sum += power[bin] * self.filters[mel][bin];
                }
                mel_frames[mel][frame_index] = sum.max(1e-10).log10();
            }
        }

        let mut maximum = f32::NEG_INFINITY;
        for row in &mel_frames {
            for &value in row {
                maximum = maximum.max(value);
            }
        }
        let floor = maximum - 8.0;
        let mut bytes = Vec::with_capacity(self.config.mel_bins * frames * 4);
        for row in &mel_frames {
            for &value in row {
                let normalized = (value.max(floor) + 4.0) / 4.0;
                bytes.extend_from_slice(&normalized.to_le_bytes());
            }
        }
        Ok(bytes)
    }
}

fn hz_to_mel(hz: f32) -> f32 {
    if hz < 1000.0 {
        hz * 3.0 / 200.0
    } else {
        15.0 + (hz / 1000.0).ln() / (6.4f32.ln() / 27.0)
    }
}

fn mel_to_hz(mel: f32) -> f32 {
    if mel < 15.0 {
        mel * 200.0 / 3.0
    } else {
        1000.0 * ((mel - 15.0) * 6.4f32.ln() / 27.0).exp()
    }
}

fn mel_filterbank(mel_bins: usize, fft: usize, sample_rate: usize) -> Vec<Vec<f32>> {
    let bins = fft / 2 + 1;
    let low = hz_to_mel(0.0);
    let high = hz_to_mel(sample_rate as f32 / 2.0);
    let mut points = Vec::with_capacity(mel_bins + 2);
    for index in 0..mel_bins + 2 {
        points.push(mel_to_hz(
            low + (high - low) * index as f32 / (mel_bins + 1) as f32,
        ));
    }
    let mut filters = vec![vec![0.0; bins]; mel_bins];
    for mel in 0..mel_bins {
        let left = points[mel];
        let center = points[mel + 1];
        let right = points[mel + 2];
        let enorm = 2.0 / (right - left).max(1e-30);
        for bin in 0..bins {
            let frequency = bin as f32 * sample_rate as f32 / fft as f32;
            let rising = (frequency - left) / (center - left).max(1e-30);
            let falling = (right - frequency) / (right - center).max(1e-30);
            filters[mel][bin] = rising.min(falling).max(0.0) * enorm;
        }
    }
    filters
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav_pcm16(rate: u32, channels: u16, samples: &[f32]) -> Vec<u8> {
        let data_bytes = samples.len() * usize::from(channels) * 2;
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
        out.extend_from_slice(&(channels * 2).to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data_bytes as u32).to_le_bytes());
        for &sample in samples {
            let pcm = (sample * 32767.0) as i16;
            for _ in 0..channels {
                out.extend_from_slice(&pcm.to_le_bytes());
            }
        }
        out
    }

    fn sine(seconds: usize, rate: u32) -> Vec<f32> {
        (0..seconds * rate as usize)
            .map(|index| (2.0 * PI * 440.0 * index as f32 / rate as f32).sin() * 0.2)
            .collect()
    }

    fn tensor<'a>(media: &'a PreparedMedia, name: &str) -> &'a PreparedTensor {
        media
            .tensors()
            .iter()
            .find(|tensor| tensor.name() == name)
            .unwrap()
    }

    #[test]
    fn qwen3a_prepares_one_second_of_audio() {
        let processor = AudioProcessor::qwen3a().unwrap();
        let wav = wav_pcm16(16_000, 1, &sine(1, 16_000));
        let media = processor.prepare(&[wav]).unwrap();
        let features = tensor(&media, "audio_features");
        assert_eq!(features.shape(), &[128, 100]);
        assert_eq!(features.data().len(), 128 * 100 * 4);
        assert_eq!(tensor(&media, "audio_window_lengths").shape(), &[1]);
        assert_eq!(tensor(&media, "audio_clip_windows").shape(), &[1]);
        assert!(features.data().iter().any(|byte| *byte != 0));
    }

    #[test]
    fn qwen3a_splits_windows_and_counts_clips() {
        let processor = AudioProcessor::qwen3a().unwrap();
        let wav = wav_pcm16(16_000, 1, &sine(9, 16_000));
        let media = processor.prepare(&[wav]).unwrap();
        let windows = tensor(&media, "audio_window_lengths");
        assert_eq!(windows.shape(), &[2]);
        let first = i64::from_le_bytes(windows.data()[0..8].try_into().unwrap());
        let second = i64::from_le_bytes(windows.data()[8..16].try_into().unwrap());
        assert_eq!((first, second), (800, 100));
        assert_eq!(tensor(&media, "audio_features").shape(), &[128, 900]);
    }

    #[test]
    fn qwen3a_concatenates_clips_in_global_mel_major_order() {
        let processor = AudioProcessor::qwen3a().unwrap();
        let wav = wav_pcm16(16_000, 1, &sine(1, 16_000));
        let single = processor.prepare(std::slice::from_ref(&wav)).unwrap();
        let multi = processor.prepare(&[wav.clone(), wav]).unwrap();
        let single = tensor(&single, "audio_features");
        let multi = tensor(&multi, "audio_features");
        assert_eq!(multi.shape(), &[128, 200]);
        for mel in [0, 63, 127] {
            let row_bytes = 100 * 4;
            let expected = &single.data()[mel * row_bytes..(mel + 1) * row_bytes];
            let first = mel * 200 * 4;
            assert_eq!(
                &multi.data()[first..first + row_bytes],
                expected,
                "first copy at mel {mel}"
            );
            assert_eq!(
                &multi.data()[first + row_bytes..first + 2 * row_bytes],
                expected,
                "second copy at mel {mel}"
            );
        }
    }

    #[test]
    fn qwen3a_resamples_before_preparing() {
        let processor = AudioProcessor::qwen3a().unwrap();
        let wav = wav_pcm16(8_000, 1, &sine(1, 8_000));
        let media = processor.prepare(&[wav]).unwrap();
        assert_eq!(tensor(&media, "audio_features").shape(), &[128, 100]);
    }

    #[test]
    fn qwen3a_accepts_stereo_and_short_input() {
        let processor = AudioProcessor::qwen3a().unwrap();
        let wav = wav_pcm16(16_000, 2, &sine(1, 16_000)[..40]);
        let media = processor.prepare(&[wav]).unwrap();
        assert_eq!(tensor(&media, "audio_features").shape(), &[128, 1]);
    }

    #[test]
    fn rejects_non_pcm_and_empty_input() {
        let processor = AudioProcessor::qwen3a().unwrap();
        assert!(processor.prepare(&[]).is_err());
        assert!(processor.prepare(&[Vec::new()]).is_err());
        let mut wav = wav_pcm16(16_000, 1, &sine(1, 16_000)[..160]);
        wav[20] = 3;
        assert!(processor.prepare(&[wav]).is_err());
    }

    #[test]
    fn processor_identity_is_stable() {
        assert_eq!(
            AudioProcessor::qwen3a().unwrap().identity(),
            AudioProcessor::qwen3a().unwrap().identity()
        );
    }
}
