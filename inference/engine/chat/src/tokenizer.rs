use magnitude_artifacts::UnsupportedReason;
use magnitude_generation::TokenId;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokenizers::{
    decoders::DecoderWrapper,
    models::bpe::BPE,
    normalizers::{replace::Replace, unicode::NFC, NormalizerWrapper},
    pre_tokenizers::{
        byte_level::ByteLevel,
        metaspace::{Metaspace, PrependScheme},
        sequence::Sequence,
        split::{Split as SplitStage, SplitPattern},
        PreTokenizerWrapper,
    },
    processors::PostProcessorWrapper,
    AddedToken, Encoding, Model, SplitDelimiterBehavior, Token, TokenizerImpl,
};

/// Shared handle to a single [`BPE`] model so the recognize-special and
/// literal-special encoders share one vocabulary and merge table instead of
/// cloning the full BPE maps.
#[derive(Clone)]
struct SharedBpe(Arc<BPE>);

impl Model for SharedBpe {
    type Trainer = <BPE as Model>::Trainer;

    fn tokenize(&self, sequence: &str) -> tokenizers::Result<Vec<Token>> {
        self.0.tokenize(sequence)
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.0.token_to_id(token)
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.0.id_to_token(id)
    }

    fn get_vocab(&self) -> HashMap<String, u32> {
        self.0.get_vocab()
    }

    fn get_vocab_size(&self) -> usize {
        self.0.get_vocab_size()
    }

    fn save(&self, folder: &Path, prefix: Option<&str>) -> tokenizers::Result<Vec<PathBuf>> {
        self.0.save(folder, prefix)
    }

    fn get_trainer(&self) -> Self::Trainer {
        self.0.get_trainer()
    }
}

type BpeEncoder = TokenizerImpl<
    SharedBpe,
    NormalizerWrapper,
    Sequence,
    PostProcessorWrapper,
    DecoderWrapper,
>;

/// A model input sequence's tokens, and where its added tokens end.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedSequence {
    pub tokens: Vec<TokenId>,
    /// Every added token (a control or user-defined piece), in order. The
    /// text is split at added tokens before anything else is encoded, so
    /// the tokens before an added token's end are the same for every text
    /// sharing the bytes before it.
    pub added_token_ends: Vec<AddedTokenEnd>,
}

/// Where an added token ends: its text's end offset in bytes, and the
/// sequence position after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AddedTokenEnd {
    pub offset: usize,
    pub position: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PieceKind {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecialTokens {
    Recognize,
    Literal,
}

/// Why a container's tokenizer cannot be adapted or constructed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenizerError {
    /// The container declares a tokenizer scheme no implemented profile
    /// defines, or sets metadata whose semantics the engine does not
    /// implement: every such cause at once.
    Unsupported(Vec<UnsupportedReason>),
    /// The tokenizer payload or configuration is malformed or inconsistent.
    Invalid(String),
}

impl std::fmt::Display for TokenizerError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported(reasons) => {
                formatter.write_str("unsupported GGUF tokenizer: ")?;
                for (index, reason) in reasons.iter().enumerate() {
                    if index > 0 {
                        formatter.write_str(", ")?;
                    }
                    reason.fmt(formatter)?;
                }
                Ok(())
            }
            Self::Invalid(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for TokenizerError {}

impl From<&str> for TokenizerError {
    fn from(message: &str) -> Self {
        Self::Invalid(message.into())
    }
}

impl From<String> for TokenizerError {
    fn from(message: String) -> Self {
        Self::Invalid(message)
    }
}

/// Normalization of text outside special tokens, before splitting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Normalization {
    None,
    /// Unicode canonical composition.
    Nfc,
    /// Every space becomes U+2581, the SentencePiece word marker.
    Metaspace,
    /// `Metaspace`, and a space before text that begins the input.
    MetaspacePrefixed,
}

/// How a split pattern's matches become pieces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SplitBehavior {
    /// Each match and each run of text between matches is its own piece.
    Isolated,
    /// Each match joins the text that follows it.
    MergedWithNext,
}

/// One regular-expression split stage. Stages apply in order, each to every
/// piece the previous stage produced.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Split {
    pub pattern: String,
    pub behavior: SplitBehavior,
}

/// How normal vocabulary pieces spell text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PieceEncoding {
    /// The GPT-2 byte-level alphabet: every byte is one printable character,
    /// and every byte is a base piece.
    ByteLevel,
    /// UTF-8 text in which U+2581 spells a space. Text outside the vocabulary
    /// is spelled by the `<0xXX>` byte pieces, which cover every byte.
    MetaspaceByteFallback,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BpeConfig {
    pub artifact_identity: String,
    pub pieces: Vec<String>,
    pub kinds: Vec<PieceKind>,
    pub merges: Vec<(String, String)>,
    pub normalization: Normalization,
    pub splits: Vec<Split>,
    pub encoding: PieceEncoding,
    /// A split piece that is itself a vocabulary piece is one token, without
    /// applying merges.
    pub ignore_merges: bool,
    /// The token every model input sequence begins with. It is part of the
    /// sequence exactly once: inserted unless the encoded text already begins
    /// with it.
    pub implicit_bos: Option<TokenId>,
    pub stop_tokens: BTreeSet<TokenId>,
    /// Tokens the model must never generate.
    pub suppressed_tokens: BTreeSet<TokenId>,
}

pub struct ByteBpeTokenizer {
    encoders: [BpeEncoder; 2],
    pieces: Vec<Vec<u8>>,
    kinds: Vec<PieceKind>,
    implicit_bos: Option<TokenId>,
    stop_tokens: BTreeSet<TokenId>,
    suppressed_tokens: BTreeSet<TokenId>,
    identity: String,
    artifact_identity: String,
}

/// The GPT-2 byte-level alphabet: each byte's printable stand-in character.
fn byte_level_alphabet() -> HashMap<char, u8> {
    let mut values: Vec<u8> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut codes: Vec<u32> = values.iter().map(|&b| u32::from(b)).collect();
    let mut next = 256;
    for byte in 0..=255 {
        if !values.contains(&byte) {
            values.push(byte);
            codes.push(next);
            next += 1;
        }
    }
    codes
        .into_iter()
        .zip(values)
        .map(|(c, b)| (char::from_u32(c).unwrap(), b))
        .collect()
}

/// The byte a byte-fallback piece spells. Only the canonical `<0xXX>` form
/// (uppercase hex) is one, since byte fallback looks pieces up by it.
fn fallback_byte(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    let byte = u8::from_str_radix(hex, 16).ok()?;
    (piece == format!("<0x{byte:02X}>")).then_some(byte)
}

impl ByteBpeTokenizer {
    pub fn new(config: BpeConfig) -> Result<Self, TokenizerError> {
        let pieces = config.checked_pieces()?;
        let identity = Sha256::digest(
            serde_json::to_vec(&config).map_err(|e| TokenizerError::Invalid(e.to_string()))?,
        )
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
        let normalizer: Option<NormalizerWrapper> = match config.normalization {
            Normalization::None | Normalization::MetaspacePrefixed => None,
            Normalization::Nfc => Some(NFC.into()),
            Normalization::Metaspace => Some(
                Replace::new(" ", "\u{2581}")
                    .map_err(|e| TokenizerError::Invalid(e.to_string()))?
                    .into(),
            ),
        };
        let mut stages = config.split_stages()?;
        if config.normalization == Normalization::MetaspacePrefixed {
            stages.push(Metaspace::new('\u{2581}', PrependScheme::First, false).into());
        }
        if config.encoding == PieceEncoding::ByteLevel {
            stages.push(ByteLevel::new(false, false, false).into());
        }
        let model = Arc::new(
            BPE::builder()
                .vocab_and_merges(
                    config
                        .pieces
                        .iter()
                        .enumerate()
                        .map(|(i, s)| (s.clone(), i as u32))
                        .collect::<tokenizers::models::bpe::Vocab>(),
                    config.merges,
                )
                .fuse_unk(false)
                .byte_fallback(config.encoding == PieceEncoding::MetaspaceByteFallback)
                .ignore_merges(config.ignore_merges)
                .build()
                .map_err(|e| TokenizerError::Invalid(e.to_string()))?,
        );
        let make = |recognize, model: Arc<BPE>| -> Result<BpeEncoder, TokenizerError> {
            let mut encoder = BpeEncoder::new(SharedBpe(model));
            encoder.with_normalizer(normalizer.clone());
            if !stages.is_empty() {
                encoder.with_pre_tokenizer(Some(Sequence::new(stages.clone())));
            }
            let mut added_tokens = Vec::new();
            let mut expected_ids = Vec::new();
            for (i, (piece, kind)) in config.pieces.iter().zip(&config.kinds).enumerate() {
                let is_special = matches!(*kind, PieceKind::Control | PieceKind::Unknown);
                if *kind == PieceKind::UserDefined || (recognize && is_special) {
                    let normalized = *kind == PieceKind::UserDefined
                        && config.encoding == PieceEncoding::MetaspaceByteFallback;
                    added_tokens.push(
                        AddedToken::from(piece.clone(), is_special)
                            .normalized(normalized),
                    );
                    expected_ids.push((piece.as_str(), i as u32));
                }
            }
            if !added_tokens.is_empty() {
                encoder.add_tokens(&added_tokens);
                for (piece, id) in expected_ids {
                    if encoder.token_to_id(piece) != Some(id) {
                        return Err("tokenizer construction changed a token ID".into());
                    }
                }
            }
            Ok(encoder)
        };
        let encoders = [make(true, Arc::clone(&model))?, make(false, model)?];
        Ok(Self {
            encoders,
            pieces,
            kinds: config.kinds,
            implicit_bos: config.implicit_bos,
            stop_tokens: config.stop_tokens,
            suppressed_tokens: config.suppressed_tokens,
            identity,
            artifact_identity: config.artifact_identity,
        })
    }
    pub fn identity(&self) -> &str {
        &self.identity
    }
    pub fn artifact_identity(&self) -> &str {
        &self.artifact_identity
    }
    pub fn vocabulary(&self) -> usize {
        self.pieces.len()
    }
}

impl BpeConfig {
    /// The split stages the pre-tokenizer applies before any byte-level
    /// stage.
    fn split_stages(&self) -> Result<Vec<PreTokenizerWrapper>, TokenizerError> {
        self.splits
            .iter()
            .map(|split| {
                SplitStage::new(
                    SplitPattern::Regex(split.pattern.clone()),
                    match split.behavior {
                        SplitBehavior::Isolated => SplitDelimiterBehavior::Isolated,
                        SplitBehavior::MergedWithNext => SplitDelimiterBehavior::MergedWithNext,
                    },
                    false,
                )
                .map(PreTokenizerWrapper::from)
                .map_err(|e| TokenizerError::Invalid(e.to_string()))
            })
            .collect()
    }

    /// Every piece's bytes, after checking the vocabulary and merges: the
    /// artifact identity is named, pieces are nonempty and unique, special
    /// tokens are in the vocabulary, every piece decodes in its encoding,
    /// every byte is spelled, and every merge joins two vocabulary pieces
    /// into a vocabulary piece.
    fn checked_pieces(&self) -> Result<Vec<Vec<u8>>, TokenizerError> {
        let config = self;
        let in_vocabulary = |id: &TokenId| (id.0 as usize) < config.pieces.len();
        let vocabulary = config.pieces.iter().map(String::as_str).collect::<HashSet<_>>();
        if config.artifact_identity.is_empty()
            || config.pieces.is_empty()
            || config.pieces.len() > i32::MAX as usize
            || config.pieces.len() != config.kinds.len()
            || config.pieces.iter().any(String::is_empty)
            || vocabulary.len() != config.pieces.len()
            || !config.stop_tokens.iter().all(in_vocabulary)
            || !config.suppressed_tokens.iter().all(in_vocabulary)
            || !config.implicit_bos.iter().all(in_vocabulary)
        {
            return Err("invalid BPE vocabulary or artifact identity".into());
        }
        let mut merged = String::new();
        for (left, right) in &config.merges {
            merged.clear();
            merged.push_str(left);
            merged.push_str(right);
            if !vocabulary.contains(left.as_str())
                || !vocabulary.contains(right.as_str())
                || !vocabulary.contains(merged.as_str())
            {
                return Err(TokenizerError::Invalid(format!(
                    "BPE merge ({left}, {right}) is outside the vocabulary"
                )));
            }
        }
        let alphabet = byte_level_alphabet();
        let pieces = config
            .pieces
            .iter()
            .zip(&config.kinds)
            .map(|(piece, kind)| match (kind, config.encoding) {
                (PieceKind::Normal, PieceEncoding::ByteLevel) => piece
                    .chars()
                    .map(|c| {
                        alphabet
                            .get(&c)
                            .copied()
                            .ok_or("normal BPE piece is outside the byte alphabet")
                    })
                    .collect(),
                (PieceKind::Normal | PieceKind::UserDefined, PieceEncoding::MetaspaceByteFallback) => {
                    Ok(piece.replace('\u{2581}', " ").into_bytes())
                }
                (PieceKind::Byte, PieceEncoding::MetaspaceByteFallback) => fallback_byte(piece)
                    .map(|byte| vec![byte])
                    .ok_or("byte-fallback piece is not <0xXX>"),
                (PieceKind::Control | PieceKind::Unused | PieceKind::Unknown, _)
                | (PieceKind::UserDefined, PieceEncoding::ByteLevel) => {
                    Ok(piece.as_bytes().to_vec())
                }
                (PieceKind::Byte, PieceEncoding::ByteLevel) => {
                    Err("byte-level BPE does not have byte-fallback pieces")
                }
            })
            .collect::<Result<Vec<Vec<u8>>, &str>>()?;
        // BPE without an unknown token silently omits text its vocabulary
        // cannot spell. Require complete byte coverage before accepting input.
        let spelled_bytes: HashSet<u8> = pieces
            .iter()
            .zip(&config.kinds)
            .filter(|(piece, kind)| {
                piece.len() == 1
                    && **kind
                        == match config.encoding {
                            PieceEncoding::ByteLevel => PieceKind::Normal,
                            PieceEncoding::MetaspaceByteFallback => PieceKind::Byte,
                        }
            })
            .map(|(piece, _)| piece[0])
            .collect();
        if spelled_bytes.len() != 256 {
            return Err("BPE vocabulary must spell every byte".into());
        }
        Ok(pieces)
    }
}

impl ByteBpeTokenizer {
    pub fn kind(&self, token: TokenId) -> Result<PieceKind, String> {
        self.kinds
            .get(token.0 as usize)
            .copied()
            .ok_or_else(|| "token is outside the vocabulary".into())
    }
    pub fn stop_tokens(&self) -> &BTreeSet<TokenId> {
        &self.stop_tokens
    }
    /// Tokens the model must never generate.
    pub fn suppressed_tokens(&self) -> &BTreeSet<TokenId> {
        &self.suppressed_tokens
    }
    /// The token every model input sequence begins with, when the tokenizer
    /// inserts one.
    pub fn implicit_bos(&self) -> Option<TokenId> {
        self.implicit_bos
    }
    /// Encode a text fragment. No sequence-start token is inserted.
    pub fn encode(&self, text: &str, special: SpecialTokens) -> Result<Vec<TokenId>, String> {
        Ok(self
            .encoding(text, special)?
            .get_ids()
            .iter()
            .map(|&id| TokenId(id))
            .collect())
    }

    fn encoding(&self, text: &str, special: SpecialTokens) -> Result<Encoding, String> {
        let index = usize::from(special == SpecialTokens::Literal);
        self.encoders[index]
            .encode(text, false)
            .map_err(|e| e.to_string())
    }
    /// Encode the complete text of a model input sequence, recognizing special
    /// tokens. The implicit BOS is part of the sequence exactly once: a
    /// sequence whose text already begins with it (a chat template that
    /// renders the BOS text) is not given a second one.
    pub fn encode_sequence(&self, text: &str) -> Result<EncodedSequence, String> {
        let encoding = self.encoding(text, SpecialTokens::Recognize)?;
        let mut tokens = encoding
            .get_ids()
            .iter()
            .map(|&id| TokenId(id))
            .collect::<Vec<_>>();
        let inserted = match self.implicit_bos {
            Some(bos) if tokens.first() != Some(&bos) => {
                tokens.insert(0, bos);
                1
            }
            _ => 0,
        };
        let added_token_ends = encoding
            .get_ids()
            .iter()
            .zip(encoding.get_offsets())
            .enumerate()
            .filter(|(_, (&id, _))| {
                matches!(
                    self.kinds[id as usize],
                    PieceKind::Control | PieceKind::UserDefined | PieceKind::Unknown
                )
            })
            .map(|(index, (_, &(_, end)))| AddedTokenEnd {
                offset: end,
                position: inserted + index + 1,
            })
            .collect();
        Ok(EncodedSequence {
            tokens,
            added_token_ends,
        })
    }

    /// Encode a model input sequence containing out-of-band media `sentinel`
    /// markers, replacing each `sentinel` occurrence with the tokenized
    /// `placeholder` and recording its exact token range in `media_slots`.
    ///
    /// Byte offsets in `added_token_ends` remain relative to `text` (with
    /// sentinel bytes intact) so prefix-boundary probes against raw rendered
    /// prompts align exactly.
    pub fn encode_sequence_with_media(
        &self,
        text: &str,
        sentinel: &str,
        placeholder: &str,
    ) -> Result<(EncodedSequence, Vec<Range<usize>>), String> {
        if sentinel.is_empty() || placeholder.is_empty() {
            return Err("media sentinel and placeholder must be nonempty".into());
        }
        let placeholder_encoding = self.encoding(placeholder, SpecialTokens::Recognize)?;
        let placeholder_ids = placeholder_encoding.get_ids();
        if placeholder_ids.is_empty() {
            return Err("media placeholder produced no tokens".into());
        }

        let mut tokens = Vec::new();
        let mut added_token_ends = Vec::new();
        let mut media_slots = Vec::new();

        let mut cursor = 0usize;
        while cursor <= text.len() {
            let rest = &text[cursor..];
            let next = rest.find(sentinel);
            let seg_end = next.map_or(text.len(), |offset| cursor + offset);
            let segment = &text[cursor..seg_end];
            if !segment.is_empty() {
                let base_token = tokens.len();
                let encoding = self.encoding(segment, SpecialTokens::Recognize)?;
                for (index, (&id, &(_, end))) in encoding
                    .get_ids()
                    .iter()
                    .zip(encoding.get_offsets())
                    .enumerate()
                {
                    if matches!(
                        self.kinds[id as usize],
                        PieceKind::Control | PieceKind::UserDefined | PieceKind::Unknown
                    ) {
                        added_token_ends.push(AddedTokenEnd {
                            offset: cursor + end,
                            position: base_token + index + 1,
                        });
                    }
                    tokens.push(TokenId(id));
                }
            }
            let Some(_) = next else {
                break;
            };
            let sentinel_end = seg_end + sentinel.len();
            let slot_start = tokens.len();
            for (index, &id) in placeholder_ids.iter().enumerate() {
                if matches!(
                    self.kinds[id as usize],
                    PieceKind::Control | PieceKind::UserDefined | PieceKind::Unknown
                ) {
                    added_token_ends.push(AddedTokenEnd {
                        offset: sentinel_end,
                        position: slot_start + index + 1,
                    });
                }
                tokens.push(TokenId(id));
            }
            let slot_end = tokens.len();
            media_slots.push(slot_start..slot_end);
            cursor = sentinel_end;
        }

        let inserted = match self.implicit_bos {
            Some(bos) if tokens.first() != Some(&bos) => {
                tokens.insert(0, bos);
                1
            }
            _ => 0,
        };
        if inserted > 0 {
            for end in &mut added_token_ends {
                end.position += inserted;
            }
            for slot in &mut media_slots {
                slot.start += inserted;
                slot.end += inserted;
            }
        }
        Ok((
            EncodedSequence {
                tokens,
                added_token_ends,
            },
            media_slots,
        ))
    }
    pub fn piece(&self, token: TokenId, skip_control: bool) -> Result<&[u8], String> {
        let id = token.0 as usize;
        let piece = self
            .pieces
            .get(id)
            .ok_or("token is outside the vocabulary")?;
        Ok(if skip_control && self.kinds[id] == PieceKind::Control {
            &[]
        } else {
            piece
        })
    }
    pub fn decoder(&self, skip_control: bool) -> TokenDecoder<'_> {
        TokenDecoder {
            tokenizer: self,
            skip_control,
            pending: Vec::new(),
            finished: false,
        }
    }
}

impl magnitude_grammar::TokenTable for ByteBpeTokenizer {
    fn len(&self) -> usize {
        self.vocabulary()
    }
    /// Unused pieces, and pieces containing bytes that can never appear in
    /// valid UTF-8, never spell grammar text.
    fn bytes(&self, token: TokenId) -> Option<&[u8]> {
        let id = token.0 as usize;
        let piece = self.pieces.get(id)?;
        (self.kinds[id] != PieceKind::Unused
            && !piece
                .iter()
                .any(|&byte| matches!(byte, 0xc0 | 0xc1 | 0xf5..=0xff)))
        .then_some(piece)
    }
    fn stop_tokens(&self) -> &BTreeSet<TokenId> {
        &self.stop_tokens
    }
    fn is_special(&self, token: TokenId) -> bool {
        self.kinds
            .get(token.0 as usize)
            .is_some_and(|kind| matches!(kind, PieceKind::Control | PieceKind::UserDefined))
    }
    fn encode(&self, text: &str) -> Result<Vec<TokenId>, String> {
        ByteBpeTokenizer::encode(self, text, SpecialTokens::Recognize)
    }
}

/// Replacement decoding matches V3: incomplete UTF-8 waits for subsequent token
/// bytes; invalid sequences and an incomplete final suffix publish U+FFFD.
pub struct TokenDecoder<'a> {
    tokenizer: &'a ByteBpeTokenizer,
    skip_control: bool,
    pending: Vec<u8>,
    finished: bool,
}
impl TokenDecoder<'_> {
    pub fn push(&mut self, token: TokenId) -> Result<String, String> {
        if self.finished {
            return Err("token decoder is finished".into());
        }
        self.pending
            .extend_from_slice(self.tokenizer.piece(token, self.skip_control)?);
        let mut output = String::new();
        let mut offset = 0;
        while offset < self.pending.len() {
            match std::str::from_utf8(&self.pending[offset..]) {
                Ok(text) => {
                    output.push_str(text);
                    offset = self.pending.len();
                }
                Err(error) => {
                    let valid = offset + error.valid_up_to();
                    output.push_str(std::str::from_utf8(&self.pending[offset..valid]).unwrap());
                    offset = valid;
                    if let Some(length) = error.error_len() {
                        output.push('\u{fffd}');
                        offset += length;
                    } else {
                        break;
                    }
                }
            }
        }
        self.pending.drain(..offset);
        Ok(output)
    }
    pub fn finish(&mut self) -> Result<String, String> {
        if self.finished {
            return Err("token decoder is finished".into());
        }
        self.finished = true;
        Ok(String::from_utf8_lossy(&std::mem::take(&mut self.pending)).into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn byte_fallback_tokenizer() -> ByteBpeTokenizer {
        let mut pieces: Vec<String> = (0..=255u8).map(|b| format!("<0x{b:02X}>")).collect();
        pieces.push("<eos>".into());
        let mut kinds = vec![PieceKind::Byte; 256];
        kinds.push(PieceKind::Control);
        ByteBpeTokenizer::new(BpeConfig {
            artifact_identity: "test".into(),
            pieces,
            kinds,
            merges: vec![],
            normalization: Normalization::None,
            splits: vec![],
            encoding: PieceEncoding::MetaspaceByteFallback,
            ignore_merges: false,
            implicit_bos: None,
            stop_tokens: BTreeSet::from([TokenId(256)]),
            suppressed_tokens: BTreeSet::new(),
        })
        .unwrap()
    }

    #[test]
    fn token_decoder_drains_pending_across_split_utf8_and_invalid_bytes() {
        let tokenizer = byte_fallback_tokenizer();
        let mut decoder = tokenizer.decoder(false);

        // Split 4-byte UTF-8 emoji U+1F600 (F0 9F 98 80) across pushes.
        assert_eq!(decoder.push(TokenId(0xF0)).unwrap(), "");
        assert_eq!(decoder.pending.len(), 1);
        assert_eq!(decoder.push(TokenId(0x9F)).unwrap(), "");
        assert_eq!(decoder.push(TokenId(0x98)).unwrap(), "");
        assert_eq!(decoder.push(TokenId(0x80)).unwrap(), "\u{1F600}");
        assert!(decoder.pending.is_empty());

        // Invalid byte followed by valid ASCII drains both cleanly.
        assert_eq!(decoder.push(TokenId(0xFF)).unwrap(), "\u{FFFD}");
        assert!(decoder.pending.is_empty());
        assert_eq!(decoder.push(TokenId(b'A' as u32)).unwrap(), "A");
        assert!(decoder.pending.is_empty());

        // Incomplete trailing UTF-8 sequence is held until finish().
        assert_eq!(decoder.push(TokenId(0xE2)).unwrap(), "");
        assert_eq!(decoder.pending.len(), 1);
        assert_eq!(decoder.finish().unwrap(), "\u{FFFD}");
        assert!(decoder.pending.is_empty());
    }

    #[test]
    fn token_table_excludes_all_invalid_utf8_bytes() {
        use magnitude_grammar::TokenTable;

        let tokenizer = byte_fallback_tokenizer();
        for byte in 0u8..=255 {
            let expected = (!matches!(byte, 0xc0 | 0xc1 | 0xf5..=0xff)).then_some([byte]);
            assert_eq!(
                tokenizer.bytes(TokenId(u32::from(byte))),
                expected.as_ref().map(|slice| slice.as_slice()),
                "unexpected TokenTable::bytes result for 0x{byte:02X}",
            );
        }
    }

    #[test]
    fn metaspace_byte_fallback_accepts_unknown_piece_and_falls_back_to_bytes() {
        let mut pieces: Vec<String> = vec!["<unk>".into(), "<eos>".into()];
        let mut kinds = vec![PieceKind::Unknown, PieceKind::Control];
        for byte in 0u8..=255 {
            pieces.push(format!("<0x{byte:02X}>"));
            kinds.push(PieceKind::Byte);
        }
        let tokenizer = ByteBpeTokenizer::new(BpeConfig {
            artifact_identity: "test-unk".into(),
            pieces,
            kinds,
            merges: vec![],
            normalization: Normalization::Metaspace,
            splits: vec![],
            encoding: PieceEncoding::MetaspaceByteFallback,
            ignore_merges: false,
            implicit_bos: None,
            stop_tokens: BTreeSet::from([TokenId(1)]),
            suppressed_tokens: BTreeSet::new(),
        })
        .unwrap();

        assert_eq!(
            tokenizer.encode("<unk>", SpecialTokens::Recognize).unwrap(),
            vec![TokenId(0)]
        );
        // Unseen text byte-falls back instead of emitting <unk>.
        let encoded = tokenizer.encode("A", SpecialTokens::Recognize).unwrap();
        assert_eq!(encoded, vec![TokenId(2 + u32::from(b'A'))]);
        assert_eq!(tokenizer.piece(TokenId(0), false).unwrap(), b"<unk>");
    }
}
