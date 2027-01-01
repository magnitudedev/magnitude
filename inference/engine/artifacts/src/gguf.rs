//! Bounded GGUF directory validation and open container ownership.
//!
//! Tensor bytes are not decoded or uploaded here. `TensorSlice` describes the
//! validated stored range; residency code chooses its numerical interpretation.

use crate::{ArtifactIdentity, Error, FileSource, SplitError};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fmt,
    io::{Read, Seek, SeekFrom},
    ops::Range,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock, Weak,
    },
};

mod walk;

pub use walk::{
    walk, Absence, Entry, EntryHead, Header, HeaderBytes, Preamble, Prefix, SharedHeader, Skeleton,
    TensorInfo, Walk, HEADER_LIMIT,
};

/// The `general.architecture` a multimodal projector declares.
pub const PROJECTOR_ARCHITECTURE: &str = "clip";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ByteOrder {
    Little,
    Big,
}

pub use magnitude_ggml::{Encoding, RHT256_FIXED_SEED, RHT256_NEG_MASK};

#[derive(Clone, Debug, PartialEq)]
pub enum Scalar {
    String(String),
    Bool(bool),
    Unsigned(u64),
    Signed(i64),
    Float(f64),
}

#[derive(Clone, Debug)]
#[cfg_attr(any(test, feature = "equality"), derive(PartialEq))]
pub enum Value {
    Scalar(Scalar),
    Array(Array),
}

/// One GGUF metadata array: how many elements it holds, what kind ([`Self::kind`]), and the
/// elements ([`Self::elements`]).
///
/// An array read from a header holds its payload as the bytes it occupies there: a span of the
/// header's bytes shared by every array read from them, or, for an array read from a header
/// skeleton ([`read_skeleton`]), the content-addressed file the skeleton names for it, read and
/// checked against its sha256 when its elements are first needed. It decodes and checks the
/// payload the first time its elements are read, and its clones share that result. An array
/// built in code, or detached from its header ([`Directory::detach`]), holds its elements alone,
/// shared by its clones.
#[derive(Clone)]
pub struct Array(Repr);

#[derive(Clone)]
enum Repr {
    Decoded(Arc<Elements>),
    Stored(Arc<Stored>),
}

/// An array read from a header: `count` elements stored as `stored` in `order`.
struct Stored {
    /// The entry's key, which a payload that can't be read is reported by.
    key: String,
    stored: ValueType,
    order: ByteOrder,
    count: usize,
    payload: Payload,
    decoded: OnceLock<Elements>,
    /// Whether a payload apart from its skeleton failed to read ([`Array::lost_payload`]).
    lost: AtomicBool,
}

/// Where a read array's payload is.
enum Payload {
    /// A range of the header's bytes, shared with every other array read from them.
    Held {
        bytes: Arc<walk::HeaderBacking>,
        range: Range<usize>,
    },
    /// Apart from the skeleton the array was read from ([`Absence`]), read when first needed
    /// ([`verified`]).
    Apart {
        absence: Absence,
        read: OnceLock<Arc<Vec<u8>>>,
    },
}

/// What the elements of an array are, known whether or not its payload has been read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    String,
    Bool,
    Unsigned,
    Signed,
    Float,
}

/// The elements of a GGUF metadata array. A GGUF array has a single element type, so its elements
/// are held unboxed in one buffer of that type rather than as a [`Scalar`] (and, for text, an
/// allocation) apiece: a tokenizer's hundreds of thousands of pieces, merges, scores and kinds then
/// take about the bytes they occupy in the file, where boxed scalars took several times that.
#[derive(Clone, Debug, PartialEq)]
pub enum Elements {
    String(Strings),
    Bool(Vec<bool>),
    Unsigned(Vec<u64>),
    Signed(Vec<i64>),
    Float(Vec<f64>),
}

/// The elements of a text array, concatenated, with where each one ends.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Strings {
    text: String,
    ends: Vec<u32>,
}

/// One element of an [`Elements`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Element<'a> {
    String(&'a str),
    Bool(bool),
    Unsigned(u64),
    Signed(i64),
    Float(f64),
}

impl Strings {
    /// Room for `count` strings of `text` bytes in all.
    fn with_capacity(count: usize, text: usize) -> Self {
        Self {
            text: String::with_capacity(text),
            ends: Vec::with_capacity(count),
        }
    }

    fn push(&mut self, value: &str) -> Result<(), Error> {
        self.text.push_str(value);
        self.ends.push(
            u32::try_from(self.text.len())
                .map_err(|_| invalid("GGUF string array exceeds its addressable length"))?,
        );
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.ends.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    pub fn get(&self, index: usize) -> Option<&str> {
        let end = *self.ends.get(index)? as usize;
        let start = index
            .checked_sub(1)
            .map_or(0, |previous| self.ends[previous] as usize);
        Some(&self.text[start..end])
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = &str> + '_ {
        (0..self.len()).map(|index| self.get(index).expect("an index below the length"))
    }
}

impl<S: AsRef<str>> FromIterator<S> for Strings {
    fn from_iter<I: IntoIterator<Item = S>>(values: I) -> Self {
        let mut strings = Self::default();
        for value in values {
            strings
                .push(value.as_ref())
                .expect("an in-memory string array within its addressable length");
        }
        strings
    }
}

impl Elements {
    pub fn kind(&self) -> Kind {
        match self {
            Self::String(_) => Kind::String,
            Self::Bool(_) => Kind::Bool,
            Self::Unsigned(_) => Kind::Unsigned,
            Self::Signed(_) => Kind::Signed,
            Self::Float(_) => Kind::Float,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::String(values) => values.len(),
            Self::Bool(values) => values.len(),
            Self::Unsigned(values) => values.len(),
            Self::Signed(values) => values.len(),
            Self::Float(values) => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get(&self, index: usize) -> Option<Element<'_>> {
        Some(match self {
            Self::String(values) => Element::String(values.get(index)?),
            Self::Bool(values) => Element::Bool(*values.get(index)?),
            Self::Unsigned(values) => Element::Unsigned(*values.get(index)?),
            Self::Signed(values) => Element::Signed(*values.get(index)?),
            Self::Float(values) => Element::Float(*values.get(index)?),
        })
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = Element<'_>> + '_ {
        (0..self.len()).map(|index| self.get(index).expect("an index below the length"))
    }
}

impl Stored {
    /// The payload's bytes: the header's, or the verified bytes a skeleton names for it
    /// ([`verified`]), fetched once.
    fn payload(&self) -> Result<&[u8], Error> {
        match &self.payload {
            Payload::Held { bytes, range } => Ok(&bytes[range.clone()]),
            Payload::Apart { absence, read } => {
                if let Some(bytes) = read.get() {
                    return Ok(bytes);
                }
                let bytes = verified(&self.key, absence)
                    .inspect_err(|_| self.lost.store(true, Ordering::Relaxed))?;
                Ok(read.get_or_init(|| bytes))
            }
        }
    }
}

/// The bytes `absence` names for the array of `key`: its file's (no more of it read than one byte
/// past its length), checked to be its length and to have its sha256, and so the bytes the header
/// cache wrote ([`Error::PayloadRead`] when they can't be read, [`Error::DamagedPayload`] when
/// they aren't those). Verified bytes are
/// shared by their digest while any array holds them, so another header with the same payload
/// (a tokenizer many models share) reads and hashes nothing; once no array holds them they are
/// freed, and the next reader verifies them again. Nothing is remembered as verified apart from
/// the bytes themselves.
fn verified(key: &str, absence: &Absence) -> Result<Arc<Vec<u8>>, Error> {
    static VERIFIED: OnceLock<Mutex<HashMap<[u8; 32], Weak<Vec<u8>>>>> = OnceLock::new();
    let shared = VERIFIED.get_or_init(Mutex::default);
    let held = |shared: &HashMap<[u8; 32], Weak<Vec<u8>>>| {
        shared
            .get(&absence.digest)
            .and_then(Weak::upgrade)
            .filter(|bytes| bytes.len() == absence.length)
    };
    let lock = || {
        shared
            .lock()
            .expect("no reader panics holding the verified payloads")
    };
    if let Some(bytes) = held(&*lock()) {
        return Ok(bytes);
    }
    let mut bytes = Vec::new();
    std::fs::File::open(&absence.file)
        .and_then(|file| file.take(absence.length as u64 + 1).read_to_end(&mut bytes))
        .map_err(|error| Error::PayloadRead {
            key: key.to_owned(),
            error,
        })?;
    if bytes.len() != absence.length || sha256(&bytes) != absence.digest {
        return Err(Error::DamagedPayload {
            key: key.to_owned(),
        });
    }
    let bytes = Arc::new(bytes);
    let mut verified = lock();
    if let Some(bytes) = held(&*verified) {
        return Ok(bytes);
    }
    verified.retain(|_, bytes| bytes.strong_count() > 0);
    verified.insert(absence.digest, Arc::downgrade(&bytes));
    Ok(bytes)
}

impl Array {
    /// The array of `key`, `count` elements stored as `stored` in `order`, whose payload is
    /// `bytes[range]`, which the walk hopped as that many such elements.
    fn held(
        key: &str,
        stored: ValueType,
        order: ByteOrder,
        count: usize,
        bytes: Arc<walk::HeaderBacking>,
        range: Range<usize>,
    ) -> Self {
        Self::stored(key, stored, order, count, Payload::Held { bytes, range })
    }

    /// The array of `key`, read from a skeleton whose `absence` its payload is, which the walk
    /// passed as `count` elements stored as `stored` in `order`.
    fn apart(
        key: &str,
        stored: ValueType,
        order: ByteOrder,
        count: usize,
        absence: Absence,
    ) -> Self {
        let read = OnceLock::new();
        Self::stored(key, stored, order, count, Payload::Apart { absence, read })
    }

    fn stored(
        key: &str,
        stored: ValueType,
        order: ByteOrder,
        count: usize,
        payload: Payload,
    ) -> Self {
        Self(Repr::Stored(Arc::new(Stored {
            key: key.to_owned(),
            stored,
            order,
            count,
            payload,
            decoded: OnceLock::new(),
            lost: AtomicBool::new(false),
        })))
    }

    /// How many elements the array holds, known whether or not its payload has been read.
    pub fn len(&self) -> usize {
        match &self.0 {
            Repr::Decoded(elements) => elements.len(),
            Repr::Stored(stored) => stored.count,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// What the array's elements are, known whether or not its payload has been read.
    pub fn kind(&self) -> Kind {
        match &self.0 {
            Repr::Decoded(elements) => elements.kind(),
            Repr::Stored(stored) => stored.stored.kind(),
        }
    }

    /// The array's elements, decoded from its payload (and checked: text must be UTF-8 and
    /// booleans 0 or 1) the first time any clone of it reads them. A payload apart from its
    /// skeleton that can't be read is [`Error::PayloadRead`], one that isn't its bytes
    /// [`Error::DamagedPayload`].
    pub fn elements(&self) -> Result<&Elements, Error> {
        match &self.0 {
            Repr::Decoded(elements) => Ok(elements.as_ref()),
            Repr::Stored(stored) => {
                if let Some(elements) = stored.decoded.get() {
                    return Ok(elements);
                }
                let elements =
                    walk::decode(stored.stored, stored.order, stored.count, stored.payload()?)?;
                Ok(stored.decoded.get_or_init(|| elements))
            }
        }
    }

    /// The element at `index`, checked as [`Self::elements`] checks it: from the decoded elements
    /// when they are, else decoded alone from the payload, the elements before it passed by their
    /// lengths. `None` past the end.
    pub fn element(&self, index: usize) -> Result<Option<Element<'_>>, Error> {
        match &self.0 {
            Repr::Decoded(elements) => Ok(elements.get(index)),
            Repr::Stored(stored) => match stored.decoded.get() {
                Some(elements) => Ok(elements.get(index)),
                None if index < stored.count => {
                    walk::element(stored.stored, stored.order, stored.payload()?, index).map(Some)
                }
                None => Ok(None),
            },
        }
    }

    /// The elements at `indices`, in the same order (`None` past the end), checked as
    /// [`Self::elements`] checks them. When stored and not yet decoded, a string array's payload
    /// is walked once up to the largest in-bounds index rather than restarting for each lookup.
    pub fn elements_at(&self, indices: &[usize]) -> Result<Vec<Option<Element<'_>>>, Error> {
        match &self.0 {
            Repr::Decoded(elements) => {
                Ok(indices.iter().map(|&index| elements.get(index)).collect())
            }
            Repr::Stored(stored) => match stored.decoded.get() {
                Some(elements) => Ok(indices.iter().map(|&index| elements.get(index)).collect()),
                None if indices.iter().any(|&index| index < stored.count) => walk::elements_at(
                    stored.stored,
                    stored.order,
                    stored.count,
                    stored.payload()?,
                    indices,
                ),
                None => Ok(vec![None; indices.len()]),
            },
        }
    }

    /// Whether this array was read from a header skeleton and its payload apart from it failed to
    /// read (it was gone or not the bytes its digest names): whatever was concluded from the
    /// header since rests on a read that failed.
    pub fn lost_payload(&self) -> bool {
        matches!(&self.0, Repr::Stored(stored) if stored.lost.load(Ordering::Relaxed))
    }

    /// Makes this array hold its elements alone ([`Directory::detach`]): elements already
    /// decoded are moved out of the payload's holder when no clone shares it, and copied only
    /// when one does.
    fn detach(&mut self) -> Result<(), Error> {
        let Repr::Stored(stored) = &mut self.0 else {
            return Ok(());
        };
        let elements = match Arc::get_mut(stored) {
            Some(owned) => match owned.decoded.take() {
                Some(elements) => elements,
                None => walk::decode(owned.stored, owned.order, owned.count, owned.payload()?)?,
            },
            None => Self(Repr::Stored(Arc::clone(stored))).elements()?.clone(),
        };
        self.0 = Repr::Decoded(Arc::new(elements));
        Ok(())
    }

    /// The sha256 of a text array's payload stored little-endian, so one list of strings has one
    /// digest however it was read or built: a little-endian header's payload is hashed as it is
    /// (and a skeleton's absent one is named by the digest it carries, so nothing is read), any
    /// other is encoded first. A non-text array is [`Error::DigestOfNonText`]: its stored width
    /// is part of its payload, so equal elements could digest differently.
    pub fn digest(&self) -> Result<[u8; 32], Error> {
        if self.kind() != Kind::String {
            return Err(Error::DigestOfNonText);
        }
        if let Repr::Stored(stored) = &self.0 {
            if stored.order == ByteOrder::Little {
                return Ok(match &stored.payload {
                    Payload::Held { bytes, range } => sha256(&bytes[range.clone()]),
                    Payload::Apart { absence, .. } => absence.digest,
                });
            }
        }
        let mut payload = Vec::new();
        self.encode(ValueType::String, &mut payload)?;
        Ok(sha256(&payload))
    }

    /// The array's payload stored as `stored` (little-endian): a payload read from a header of
    /// that type and byte order as it is, else its elements encoded.
    fn encode(&self, stored: ValueType, out: &mut Vec<u8>) -> Result<(), Error> {
        if let Repr::Stored(read) = &self.0 {
            if read.stored == stored && read.order == ByteOrder::Little {
                out.extend_from_slice(read.payload()?);
                return Ok(());
            }
        }
        for element in self.elements()?.iter() {
            stored.encode(element, out)?;
        }
        Ok(())
    }

    /// The array of `values`, which must share one element type.
    pub fn of(values: impl IntoIterator<Item = Scalar>) -> Result<Self, Error> {
        let mut values = values.into_iter().peekable();
        let mismatch = || invalid("GGUF array elements must share one type");
        Ok(Self::from(match values.peek() {
            None | Some(Scalar::Unsigned(_)) => Elements::Unsigned(
                values
                    .map(|value| match value {
                        Scalar::Unsigned(value) => Ok(value),
                        _ => Err(mismatch()),
                    })
                    .collect::<Result<_, _>>()?,
            ),
            Some(Scalar::Signed(_)) => Elements::Signed(
                values
                    .map(|value| match value {
                        Scalar::Signed(value) => Ok(value),
                        _ => Err(mismatch()),
                    })
                    .collect::<Result<_, _>>()?,
            ),
            Some(Scalar::Float(_)) => Elements::Float(
                values
                    .map(|value| match value {
                        Scalar::Float(value) => Ok(value),
                        _ => Err(mismatch()),
                    })
                    .collect::<Result<_, _>>()?,
            ),
            Some(Scalar::Bool(_)) => Elements::Bool(
                values
                    .map(|value| match value {
                        Scalar::Bool(value) => Ok(value),
                        _ => Err(mismatch()),
                    })
                    .collect::<Result<_, _>>()?,
            ),
            Some(Scalar::String(_)) => {
                let mut strings = Strings::default();
                for value in values {
                    match value {
                        Scalar::String(value) => strings.push(&value)?,
                        _ => return Err(mismatch()),
                    }
                }
                Elements::String(strings)
            }
        }))
    }
}

/// Arrays are equal when their elements are; one whose payload can't be read or decoded equals
/// none. Comparing decodes both (and may read a skeleton's payload apart from it), so it is for
/// tests only (feature `equality`).
#[cfg(any(test, feature = "equality"))]
impl PartialEq for Array {
    fn eq(&self, other: &Self) -> bool {
        matches!(
            (self.elements(), other.elements()),
            (Ok(left), Ok(right)) if left == right
        )
    }
}

impl fmt::Debug for Array {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Repr::Decoded(elements) => fmt::Debug::fmt(elements, f),
            Repr::Stored(stored) => {
                let mut debug = f.debug_struct("Array");
                debug
                    .field("key", &stored.key)
                    .field("stored", &stored.stored)
                    .field("count", &stored.count);
                match &stored.payload {
                    Payload::Held { range, .. } => debug.field("payload", range),
                    Payload::Apart { absence, .. } => debug.field("apart", &absence.file),
                };
                debug.finish()
            }
        }
    }
}

/// The sha256 of `bytes`: what a header, and a payload kept apart from its skeleton, is named by.
pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut digest = [0; 32];
    digest.copy_from_slice(&Sha256::digest(bytes));
    digest
}

impl From<Elements> for Array {
    fn from(elements: Elements) -> Self {
        Self(Repr::Decoded(Arc::new(elements)))
    }
}

impl From<Vec<bool>> for Array {
    fn from(values: Vec<bool>) -> Self {
        Self::from(Elements::Bool(values))
    }
}

impl From<Vec<u64>> for Array {
    fn from(values: Vec<u64>) -> Self {
        Self::from(Elements::Unsigned(values))
    }
}

impl From<Vec<i64>> for Array {
    fn from(values: Vec<i64>) -> Self {
        Self::from(Elements::Signed(values))
    }
}

impl From<Vec<f64>> for Array {
    fn from(values: Vec<f64>) -> Self {
        Self::from(Elements::Float(values))
    }
}

impl From<Strings> for Array {
    fn from(values: Strings) -> Self {
        Self::from(Elements::String(values))
    }
}

impl Element<'_> {
    pub fn unsigned(self) -> Option<u64> {
        match self {
            Self::Unsigned(value) => Some(value),
            Self::Signed(value) => u64::try_from(value).ok(),
            _ => None,
        }
    }

    pub fn to_scalar(self) -> Scalar {
        match self {
            Self::String(value) => Scalar::String(value.to_owned()),
            Self::Bool(value) => Scalar::Bool(value),
            Self::Unsigned(value) => Scalar::Unsigned(value),
            Self::Signed(value) => Scalar::Signed(value),
            Self::Float(value) => Scalar::Float(value),
        }
    }
}

impl Value {
    pub fn unsigned(&self) -> Option<u64> {
        match self {
            Self::Scalar(Scalar::Unsigned(value)) => Some(*value),
            Self::Scalar(Scalar::Signed(value)) => u64::try_from(*value).ok(),
            _ => None,
        }
    }

    pub fn string(&self) -> Option<&str> {
        match self {
            Self::Scalar(Scalar::String(value)) => Some(value),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(any(test, feature = "equality"), derive(PartialEq))]
pub struct Metadata {
    pub name: String,
    pub value: Value,
}

/// A GGUF metadata value type (`gguf_type`): how a scalar, or each element of an array, is
/// stored. [`Value`] keeps only the kind of number, so a header keeps these to encode its values
/// back to their bytes ([`StoredHeader`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    Bool,
    String,
    U64,
    I64,
    F64,
}

impl ValueType {
    fn from_id(id: u32) -> Result<Self, Error> {
        Ok(match id {
            0 => Self::U8,
            1 => Self::I8,
            2 => Self::U16,
            3 => Self::I16,
            4 => Self::U32,
            5 => Self::I32,
            6 => Self::F32,
            7 => Self::Bool,
            8 => Self::String,
            10 => Self::U64,
            11 => Self::I64,
            12 => Self::F64,
            _ => return Err(invalid(format!("unsupported GGUF metadata type {id}"))),
        })
    }

    /// What elements of this type are.
    fn kind(self) -> Kind {
        match self {
            Self::String => Kind::String,
            Self::Bool => Kind::Bool,
            Self::U8 | Self::U16 | Self::U32 | Self::U64 => Kind::Unsigned,
            Self::I8 | Self::I16 | Self::I32 | Self::I64 => Kind::Signed,
            Self::F32 | Self::F64 => Kind::Float,
        }
    }

    /// The bytes one value of this type takes; for a string, the least (its length).
    fn width(self) -> usize {
        match self {
            Self::U8 | Self::I8 | Self::Bool => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::String | Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }

    fn id(self) -> u32 {
        match self {
            Self::U8 => 0,
            Self::I8 => 1,
            Self::U16 => 2,
            Self::I16 => 3,
            Self::U32 => 4,
            Self::I32 => 5,
            Self::F32 => 6,
            Self::Bool => 7,
            Self::String => 8,
            Self::U64 => 10,
            Self::I64 => 11,
            Self::F64 => 12,
        }
    }

    /// The bytes of `element` stored as this type (little-endian), or an error when it is
    /// another kind of value or out of this type's range.
    fn encode(self, element: Element<'_>, out: &mut Vec<u8>) -> Result<(), Error> {
        let range = || invalid(format!("GGUF value {element:?} does not fit {self:?}"));
        match (self, element) {
            (Self::U8, Element::Unsigned(value)) => {
                out.push(u8::try_from(value).map_err(|_| range())?);
            }
            (Self::I8, Element::Signed(value)) => {
                out.extend(i8::try_from(value).map_err(|_| range())?.to_le_bytes());
            }
            (Self::U16, Element::Unsigned(value)) => {
                out.extend(u16::try_from(value).map_err(|_| range())?.to_le_bytes());
            }
            (Self::I16, Element::Signed(value)) => {
                out.extend(i16::try_from(value).map_err(|_| range())?.to_le_bytes());
            }
            (Self::U32, Element::Unsigned(value)) => {
                out.extend(u32::try_from(value).map_err(|_| range())?.to_le_bytes());
            }
            (Self::I32, Element::Signed(value)) => {
                out.extend(i32::try_from(value).map_err(|_| range())?.to_le_bytes());
            }
            (Self::F32, Element::Float(value)) => {
                let stored = value as f32;
                if f64::from(stored).to_bits() != value.to_bits() && !value.is_nan() {
                    return Err(range());
                }
                out.extend(stored.to_le_bytes());
            }
            (Self::Bool, Element::Bool(value)) => out.push(u8::from(value)),
            (Self::String, Element::String(value)) => encode_string(value, out),
            (Self::U64, Element::Unsigned(value)) => out.extend(value.to_le_bytes()),
            (Self::I64, Element::Signed(value)) => out.extend(value.to_le_bytes()),
            (Self::F64, Element::Float(value)) => out.extend(value.to_le_bytes()),
            _ => return Err(range()),
        }
        Ok(())
    }
}

/// How one metadata value is stored: a scalar, or an array of elements of one type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoredType {
    Scalar(ValueType),
    Array(ValueType),
}

/// One metadata entry of a [`StoredHeader`].
#[derive(Clone, Debug)]
#[cfg_attr(any(test, feature = "equality"), derive(PartialEq))]
pub struct StoredMetadata {
    pub metadata: Metadata,
    pub stored: StoredType,
}

/// One little-endian GGUF file's header as it is stored: its version, its metadata with each
/// value's stored type, and its tensor directory in stored order, so it encodes back to the bytes
/// it was read from ([`StoredHeader::encode`]) and an edited copy keeps every value's type.
#[derive(Clone, Debug)]
#[cfg_attr(any(test, feature = "equality"), derive(PartialEq))]
pub struct StoredHeader {
    pub version: u32,
    pub metadata: Vec<StoredMetadata>,
    /// Offsets are relative to the data section.
    pub tensors: Vec<TensorDescriptor>,
}

impl StoredHeader {
    /// The header of the GGUF file `source`; tensor payloads need not follow it.
    pub fn read<R: Read + Seek>(source: &mut R) -> Result<Self, Error> {
        let (directory, types) = read_stored_directory(source, false)?;
        if directory.byte_order != ByteOrder::Little {
            return Err(invalid("a stored GGUF header must be little-endian"));
        }
        Ok(Self {
            version: directory.version,
            metadata: directory
                .metadata
                .into_iter()
                .zip(types)
                .map(|(metadata, stored)| StoredMetadata { metadata, stored })
                .collect(),
            tensors: directory.tensors,
        })
    }

    /// A header whose `tensors` (name, outermost-first shape and encoding) are stored in order,
    /// each at the alignment boundary after the one before.
    pub fn new(
        version: u32,
        metadata: Vec<StoredMetadata>,
        tensors: impl IntoIterator<Item = (String, Vec<u64>, Encoding)>,
    ) -> Result<Self, Error> {
        let mut header = Self {
            version,
            metadata,
            tensors: Vec::new(),
        };
        let alignment = header.alignment()?;
        let mut offset = 0u64;
        for (name, shape, encoding) in tensors {
            if shape.contains(&0)
                || shape
                    .last()
                    .is_none_or(|row| row % encoding.block_elements() != 0)
            {
                return Err(invalid(format!(
                    "invalid block geometry on tensor {name:?}"
                )));
            }
            let nbytes = stored_bytes(&name, &shape, encoding)?;
            header.tensors.push(TensorDescriptor {
                name,
                shape,
                encoding,
                offset,
                nbytes,
            });
            offset = aligned(
                offset
                    .checked_add(nbytes)
                    .ok_or_else(|| invalid("GGUF data section overflows"))?,
                alignment,
            )?;
        }
        Ok(header)
    }

    pub fn value(&self, name: &str) -> Option<&Value> {
        self.metadata
            .iter()
            .find(|entry| entry.metadata.name == name)
            .map(|entry| &entry.metadata.value)
    }

    /// `general.alignment`, or GGUF's default of 32.
    pub fn alignment(&self) -> Result<u64, Error> {
        self.value("general.alignment")
            .map_or(Ok(32), |value| alignment(value.unsigned()))
    }

    /// Every byte of the header through its aligned tensor-data offset.
    pub fn encode(&self) -> Result<Vec<u8>, Error> {
        let count = |count: usize| u64::try_from(count).expect("a count fits u64");
        let mut out = b"GGUF".to_vec();
        out.extend(self.version.to_le_bytes());
        out.extend(count(self.tensors.len()).to_le_bytes());
        out.extend(count(self.metadata.len()).to_le_bytes());
        for entry in &self.metadata {
            encode_string(&entry.metadata.name, &mut out);
            match (entry.stored, &entry.metadata.value) {
                (StoredType::Scalar(stored), Value::Scalar(scalar)) => {
                    out.extend(stored.id().to_le_bytes());
                    stored.encode(scalar.element(), &mut out)?;
                }
                (StoredType::Array(stored), Value::Array(array)) => {
                    out.extend(9u32.to_le_bytes());
                    out.extend(stored.id().to_le_bytes());
                    out.extend(count(array.len()).to_le_bytes());
                    array.encode(stored, &mut out)?;
                }
                _ => {
                    return Err(invalid(format!(
                        "metadata {:?} is not stored as {:?}",
                        entry.metadata.name, entry.stored
                    )));
                }
            }
        }
        for tensor in &self.tensors {
            encode_string(&tensor.name, &mut out);
            out.extend(
                u32::try_from(tensor.shape.len())
                    .expect("a tensor rank fits u32")
                    .to_le_bytes(),
            );
            for dimension in tensor.shape.iter().rev() {
                out.extend(dimension.to_le_bytes());
            }
            out.extend(tensor.encoding.ggml_id().to_le_bytes());
            out.extend(tensor.offset.to_le_bytes());
        }
        let length = aligned(count(out.len()), self.alignment()?)?;
        out.resize(
            usize::try_from(length).map_err(|_| invalid("GGUF header exceeds host address range"))?,
            0,
        );
        Ok(out)
    }
}

/// The tensor-data alignment a `general.alignment` value declares: a power of two, stored as an
/// integer of any width.
fn alignment(value: Option<u64>) -> Result<u64, Error> {
    value
        .filter(|alignment| alignment.is_power_of_two())
        .ok_or_else(|| invalid("alignment must be a positive power of two"))
}

impl Scalar {
    /// The scalar as an array element holds it.
    pub fn element(&self) -> Element<'_> {
        match self {
            Self::String(value) => Element::String(value),
            Self::Bool(value) => Element::Bool(*value),
            Self::Unsigned(value) => Element::Unsigned(*value),
            Self::Signed(value) => Element::Signed(*value),
            Self::Float(value) => Element::Float(*value),
        }
    }
}

fn encode_string(value: &str, out: &mut Vec<u8>) {
    out.extend(
        u64::try_from(value.len())
            .expect("a length fits u64")
            .to_le_bytes(),
    );
    out.extend_from_slice(value.as_bytes());
}

fn aligned(offset: u64, alignment: u64) -> Result<u64, Error> {
    offset
        .checked_add(alignment - 1)
        .map(|offset| offset & !(alignment - 1))
        .ok_or_else(|| invalid("GGUF data alignment overflows"))
}

/// The bytes a tensor of `shape` (in either order) stores in `encoding`.
fn stored_bytes(name: &str, shape: &[u64], encoding: Encoding) -> Result<u64, Error> {
    let elements = shape
        .iter()
        .try_fold(1u64, |product, dimension| product.checked_mul(*dimension))
        .ok_or_else(|| invalid(format!("tensor {name:?} element count overflows")))?;
    (elements / encoding.block_elements())
        .checked_mul(encoding.block_bytes())
        .ok_or_else(|| invalid(format!("tensor {name:?} byte size overflows")))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorDescriptor {
    pub name: String,
    /// Outermost-first logical dimensions, reversing GGML storage order.
    pub shape: Vec<u64>,
    pub encoding: Encoding,
    /// Byte offset relative to the data section.
    pub offset: u64,
    pub nbytes: u64,
}

/// The directory of one GGUF component. For a single file it is that
/// file's header. For a split GGUF it is the whole set: the first shard's
/// metadata, every shard's tensors, and one data section that concatenates
/// the shards' data sections in shard order (each starting at the next
/// alignment boundary after the previous shard's last tensor), so
/// `data_offset` is 0 and tensor offsets address that concatenation.
#[derive(Clone, Debug)]
#[cfg_attr(any(test, feature = "equality"), derive(PartialEq))]
pub struct Directory {
    pub version: u32,
    pub byte_order: ByteOrder,
    pub alignment: u64,
    pub data_offset: u64,
    pub metadata: Vec<Metadata>,
    pub tensors: Vec<TensorDescriptor>,
}

impl Directory {
    /// Decodes every metadata array into one that holds its elements alone, so the directory keeps
    /// no header bytes alive: for a directory held as long as its model is loaded, whose arrays
    /// (a tokenizer's above all) would otherwise keep the whole header in memory beside what was
    /// decoded from it.
    pub fn detach(&mut self) -> Result<(), Error> {
        for entry in &mut self.metadata {
            if let Value::Array(array) = &mut entry.value {
                array.detach()?;
            }
        }
        Ok(())
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorDescriptor> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }

    pub fn value(&self, name: &str) -> Option<&Value> {
        self.metadata
            .iter()
            .find(|metadata| metadata.name == name)
            .map(|metadata| &metadata.value)
    }

    pub fn require_execution_byte_order(&self) -> Result<(), Error> {
        if self.byte_order == ByteOrder::Little {
            Ok(())
        } else {
            Err(invalid(
                "encoded kernels require little-endian GGUF weights",
            ))
        }
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}

pub fn read_directory<R: Read + Seek>(source: &mut R) -> Result<Directory, Error> {
    read_stored_directory(source, true).map(|(directory, _)| directory)
}

/// Read a GGUF header held in memory (every byte through the aligned data
/// offset); tensor payloads need not follow it. Its metadata arrays hold their
/// payloads as spans of `bytes`, decoded when read.
pub fn read_header(bytes: impl Into<Arc<Vec<u8>>>) -> Result<Directory, Error> {
    SharedHeader::walk(bytes.into(), Vec::new())?.directory()
}

/// The metadata of a GGUF header's prefix `bytes`: its complete entries, as a header of their own
/// without tensors (its data offset where the last of them ends, aligned), and the head of the
/// entry the bytes end inside, if any. `None` before the preamble and one entry are in hand. Its
/// arrays hold their payloads as spans of `bytes`, decoded when read.
pub fn read_prefix(
    bytes: &Arc<Vec<u8>>,
) -> Result<Option<(Directory, Option<EntryHead<'_>>)>, Error> {
    let (preamble, entries, alignment, open) = match walk(bytes)? {
        Walk::Complete(header) => (header.preamble, header.entries, header.alignment, None),
        Walk::Incomplete(prefix) => match prefix.preamble {
            Some(preamble) => (preamble, prefix.entries, prefix.alignment, prefix.open),
            None => return Ok(None),
        },
    };
    let Some(last) = entries.last() else {
        return Ok(None);
    };
    let backing = Arc::new(walk::HeaderBacking::Owned(Arc::clone(bytes)));
    Ok(Some((
        Directory {
            version: preamble.version,
            byte_order: preamble.byte_order,
            alignment,
            data_offset: (last.end as u64).next_multiple_of(alignment),
            metadata: entries.iter().map(|entry| entry.metadata(&backing)).collect(),
            tensors: Vec::new(),
        },
        open,
    )))
}

/// Read a GGUF header skeleton: the header's directory, each of its arrays
/// whose payload the skeleton lacks holding where that payload is apart, its
/// count, length and digest known without reading it.
pub fn read_skeleton(skeleton: Skeleton) -> Result<Directory, Error> {
    SharedHeader::walk(Arc::new(skeleton.bytes), skeleton.absent)?.directory()
}

impl SharedHeader {
    /// The directory of this header ([`read_header`]).
    pub fn directory(&self) -> Result<Directory, Error> {
        stored_directory(self, None, None).map(|(directory, _)| directory)
    }

    /// The directory of this header, using an optional file length hint solely to
    /// disambiguate legacy `197 B`/`263 B` Elastic blocks on tags `10106`/`10108`
    /// without rejecting truncated files.
    pub fn directory_with_hint_size(&self, hint_size: Option<u64>) -> Result<Directory, Error> {
        stored_directory(self, None, hint_size).map(|(directory, _)| directory)
    }
}

fn open_header_file(path: &Path) -> Result<(std::fs::File, u64), Error> {
    let file = std::fs::File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(Error::Invalid(format!(
            "{} is not a regular file",
            path.display()
        )));
    }
    Ok((file, metadata.len()))
}

/// Inspect one downloaded GGUF file header before weight payloads exist.
/// Header bounds, tensor geometry, offsets, and non-overlap are validated;
/// only the physical presence of declared tensor bytes is deferred.
pub fn inspect_header(path: impl AsRef<Path>) -> Result<Directory, Error> {
    let (mut file, size) = open_header_file(path.as_ref())?;
    let (directory, _) = read_stored_directory_from_file(&mut file, size, None, Some(size))?;
    directory.require_execution_byte_order()?;
    Ok(directory)
}

/// One GGUF file's validated header directory and logical size.
#[derive(Clone, Debug)]
pub struct FileHeader {
    pub directory: Directory,
    pub size: u64,
}

/// Where header-only inspection reads GGUF headers: the files themselves
/// ([`FileHeaders`]), or a host that already holds them, so assessing one
/// file several ways never rereads it. A header is the file's bytes through
/// its aligned tensor-data offset, parsed by [`read_header`].
pub trait HeaderSource: Sync {
    fn header(&self, path: &Path) -> Result<FileHeader, Error>;

    /// Whether `left` and `right` name the same underlying file in this source.
    /// Disk-backed sources compare filesystem identity; in-memory sources
    /// override this without touching the filesystem.
    fn same_file(&self, left: &Path, right: &Path) -> Result<bool, Error> {
        crate::package::same_disk_file(left, right)
    }
}

/// Headers read from the files they describe.
pub struct FileHeaders;

impl HeaderSource for FileHeaders {
    fn header(&self, path: &Path) -> Result<FileHeader, Error> {
        let (mut file, size) = open_header_file(path)?;
        let (directory, _) = read_stored_directory_from_file(&mut file, size, None, Some(size))?;
        directory.require_execution_byte_order()?;
        Ok(FileHeader { directory, size })
    }
}

/// Inspect the headers of one GGUF component whose files are `paths` (in shard
/// order). A single path is either an unsplit GGUF or the first shard of a
/// split GGUF (its sibling shards resolved by [`resolve_shard_paths`]).
/// Multiple paths are validated and merged as the explicit shards of a split
/// GGUF without requiring standard shard filenames or a shared directory.
/// Tensor payloads need not exist. Returns the component directory and its
/// files (absolute, in shard order) with their sizes.
pub fn inspect_component_headers(
    paths: &[PathBuf],
    headers: &dyn HeaderSource,
) -> Result<(Directory, Vec<(PathBuf, u64)>), Error> {
    let read = |path: &Path| -> Result<(Directory, u64, (PathBuf, u64)), Error> {
        let mut header = headers.header(path)?;
        header.directory.require_execution_byte_order()?;
        if directory_elastic_vote(&header.directory, Some(header.size))?
            == Some(ElasticLayoutVote::Legacy)
        {
            apply_legacy_elastic_layout(&mut header.directory)?;
        }
        Ok((
            header.directory,
            header.size,
            (std::path::absolute(path)?, header.size),
        ))
    };
    let (directory, shards) = resolve_and_merge_shards(
        paths,
        read,
        |batch| seismic_threads::pool::par_for_results(batch, |shard| read(shard)),
    )?;
    Ok((directory, shards.into_iter().map(|(file, _, _)| file).collect()))
}

/// Inspect the headers of the GGUF component `path` names: the file itself,
/// or every shard when it is the first shard of a split GGUF (see
/// [`resolve_shard_paths`]). Tensor payloads need not exist. Returns the
/// component directory and its files (absolute, in shard order) with their
/// sizes.
pub fn inspect_component_header(
    path: &Path,
    headers: &dyn HeaderSource,
) -> Result<(Directory, Vec<(PathBuf, u64)>), Error> {
    inspect_component_headers(&[path.to_path_buf()], headers)
}

fn read_file_directory(source: &FileSource, require_payload: bool) -> Result<Directory, Error> {
    let (directory, _) = read_stored_directory(&mut source.reader(), require_payload)?;
    directory.require_execution_byte_order()?;
    Ok(directory)
}

/// Metadata every shard of a llama.cpp `gguf-split` GGUF carries.
const SPLIT_INDEX: &str = "split.no";
const SPLIT_COUNT: &str = "split.count";
const SPLIT_TENSORS: &str = "split.tensors.count";

/// Maximum shards admitted in a single split GGUF. Prevents a crafted
/// `split.count` from triggering an unbounded `Vec<PathBuf>` allocation in
/// [`split_paths`].
const MAX_SPLIT_SHARDS: u64 = 4096;

/// This file's `(index, count)` within a split GGUF, or `None` when it is
/// not split (no split metadata, a count of one, or the count of zero that
/// `gguf-split --merge` leaves in the whole file it writes).
fn split_position(directory: &Directory) -> Result<Option<(u64, u64)>, SplitError> {
    let number = |key: &str| {
        directory
            .value(key)
            .map(|value| {
                value.unsigned().ok_or_else(|| {
                    SplitError::InconsistentMetadata(format!("{key} is not an unsigned integer"))
                })
            })
            .transpose()
    };
    match (number(SPLIT_INDEX)?, number(SPLIT_COUNT)?) {
        (None, None) | (Some(0), Some(0 | 1)) => Ok(None),
        (Some(index), Some(count)) if index < count => {
            if count > MAX_SPLIT_SHARDS {
                return Err(SplitError::InconsistentMetadata(format!(
                    "{SPLIT_COUNT} ({count}) exceeds maximum supported shards ({MAX_SPLIT_SHARDS})"
                )));
            }
            Ok(Some((index, count)))
        }
        _ => Err(SplitError::InconsistentMetadata(
            "inconsistent GGUF split metadata".into(),
        )),
    }
}

/// Every file of the split GGUF whose first shard is `first`, in shard
/// order, by the split naming convention `<prefix>-NNNNN-of-MMMMM.gguf`;
/// `None` when the file is not split. Only a first shard names a split
/// component.
fn split_paths(first: &Path, directory: &Directory) -> Result<Option<Vec<PathBuf>>, SplitError> {
    let Some((index, count)) = split_position(directory)? else {
        return Ok(None);
    };
    if index != 0 {
        return Err(SplitError::NotFirstShard {
            path: first.to_path_buf(),
            index,
            count,
        });
    }
    let name = first
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| SplitError::MisnamedFirstShard {
            path: first.to_path_buf(),
            count,
        })?;
    let suffix = split_file_suffix(1, count);
    let prefix = name
        .strip_suffix(&suffix)
        .filter(|prefix| !prefix.is_empty())
        .ok_or_else(|| SplitError::MisnamedFirstShard {
            path: first.to_path_buf(),
            count,
        })?;
    Ok(Some(
        (1..=count)
            .map(|number| {
                first.with_file_name(format!("{prefix}{}", split_file_suffix(number, count)))
            })
            .collect(),
    ))
}

fn split_file_suffix(number: u64, count: u64) -> String {
    format!("-{number:05}-of-{count:05}.gguf")
}

/// Resolve a component reference (`paths`) into its ordered shard paths.
///
/// A single path is resolved using its parsed header's `split.no`/`split.count`
/// and the `<prefix>-NNNNN-of-MMMMM.gguf` naming convention (matching
/// llama.cpp). An explicit multi-shard list is taken as given (validated later
/// by shard split metadata when merged).
pub fn resolve_shard_paths(
    paths: &[PathBuf],
    first_directory: &Directory,
) -> Result<Vec<PathBuf>, SplitError> {
    match paths {
        [] => Err(SplitError::Empty),
        [first] => Ok(split_paths(first, first_directory)?.unwrap_or_else(|| vec![first.clone()])),
        explicit => Ok(explicit.to_vec()),
    }
}

/// Single owner for resolving a component reference into its ordered shard
/// list, opening each shard once, and validating/merging split metadata.
fn resolve_and_merge_shards<T>(
    paths: &[PathBuf],
    open_one: impl Fn(&Path) -> Result<(Directory, u64, T), Error>,
    open_many: impl Fn(&[PathBuf]) -> Result<Vec<(Directory, u64, T)>, Error>,
) -> Result<(Directory, Vec<(T, u64, u64)>), Error> {
    let loaded = match paths {
        [] => return Err(SplitError::Empty.into()),
        [single] => {
            let (first_dir, first_size, first_item) = open_one(single)?;
            let resolved = resolve_shard_paths(paths, &first_dir)?;
            if resolved.len() == 1 {
                let data_offset = first_dir.data_offset;
                return Ok((first_dir, vec![(first_item, data_offset, 0)]));
            }
            let mut all = Vec::with_capacity(resolved.len());
            all.push((first_dir, first_size, first_item));
            all.extend(open_many(&resolved[1..])?);
            all
        }
        explicit => open_many(explicit)?,
    };
    let mut directories = Vec::with_capacity(loaded.len());
    let mut items = Vec::with_capacity(loaded.len());
    let mut data_offsets = Vec::with_capacity(loaded.len());
    for (dir, size, item) in loaded {
        data_offsets.push(dir.data_offset);
        directories.push((dir, size));
        items.push(item);
    }
    let (merged, bases) = merge_shards(directories)?;
    let shards = items
        .into_iter()
        .zip(data_offsets)
        .zip(bases)
        .map(|((item, data_offset), base)| (item, data_offset, base))
        .collect();
    Ok((merged, shards))
}

/// Merge the shard directories of one split GGUF, in shard order, with
/// where each shard's data section starts in the merged data section.
fn merge_shards(mut shards: Vec<(Directory, u64)>) -> Result<(Directory, Vec<u64>), Error> {
    let count = u64::try_from(shards.len()).map_err(|_| SplitError::OffsetOverflow)?;
    let (first, _) = shards.first().ok_or(SplitError::Empty)?;
    let (version, byte_order, alignment) = (first.version, first.byte_order, first.alignment);
    let declared_tensors = first
        .value(SPLIT_TENSORS)
        .map(|value| {
            value.unsigned().ok_or_else(|| {
                SplitError::InconsistentMetadata(format!(
                    "{SPLIT_TENSORS} is not an unsigned integer"
                ))
            })
        })
        .transpose()?;
    // Propagate unambiguous legacy vs Dual-Bank Elastic `10106`/`10108` layout votes
    // across sibling shards before computing merged tensor sizes and shard bases, and
    // fail closed if sibling shards declare contradictory layouts.
    let mut any_legacy = false;
    let mut any_dual = false;
    for (shard, size) in &shards {
        match directory_elastic_vote(shard, Some(*size))? {
            Some(ElasticLayoutVote::Legacy) => any_legacy = true,
            Some(ElasticLayoutVote::DualBank) => any_dual = true,
            Some(ElasticLayoutVote::Ambiguous) | None => {}
        }
    }
    if any_legacy && any_dual {
        return Err(invalid(
            "conflicting legacy and dual-bank Elastic tensor layouts in GGUF",
        ));
    }
    if any_legacy {
        for (shard, _) in &mut shards {
            apply_legacy_elastic_layout(shard)?;
        }
    }
    let mut bases = Vec::with_capacity(shards.len());
    let mut names = HashSet::new();
    let mut tensors = Vec::new();
    let mut metadata = None;
    let mut base = 0u64;
    for (index, (shard, _)) in shards.into_iter().enumerate() {
        let index = u64::try_from(index).map_err(|_| SplitError::OffsetOverflow)?;
        if split_position(&shard)? != Some((index, count)) {
            return Err(SplitError::ShardPositionMismatch {
                expected: index + 1,
                count,
            }
            .into());
        }
        if (shard.version, shard.byte_order, shard.alignment) != (version, byte_order, alignment) {
            return Err(SplitError::HeaderMismatch.into());
        }
        let mut end = 0u64;
        for tensor in shard.tensors {
            if !names.insert(tensor.name.clone()) {
                return Err(SplitError::DuplicateTensor { name: tensor.name }.into());
            }
            end = end.max(
                tensor
                    .offset
                    .checked_add(tensor.nbytes)
                    .ok_or(SplitError::OffsetOverflow)?,
            );
            tensors.push(TensorDescriptor {
                offset: base
                    .checked_add(tensor.offset)
                    .ok_or(SplitError::OffsetOverflow)?,
                ..tensor
            });
        }
        bases.push(base);
        base = base
            .checked_add(end)
            .and_then(|end| end.checked_add(alignment - 1))
            .map(|end| end & !(alignment - 1))
            .ok_or(SplitError::OffsetOverflow)?;
        if metadata.is_none() {
            metadata = Some(shard.metadata);
        }
    }
    if let Some(declared) = declared_tensors {
        if u64::try_from(tensors.len()).ok() != Some(declared) {
            return Err(SplitError::TensorCountMismatch {
                declared,
                actual: tensors.len(),
            }
            .into());
        }
    }
    Ok((
        Directory {
            version,
            byte_order,
            alignment,
            data_offset: 0,
            metadata: metadata.ok_or(SplitError::Empty)?,
            tensors,
        },
        bases,
    ))
}

/// The directory of a GGUF file with the stored type of each of its metadata values.
fn read_stored_directory<R: Read + Seek>(
    source: &mut R,
    require_payload: bool,
) -> Result<(Directory, Vec<StoredType>), Error> {
    let start = source.stream_position()?;
    let end = source.seek(SeekFrom::End(0))?;
    source.seek(SeekFrom::Start(start))?;
    let size = end.saturating_sub(start);
    let require_size = require_payload.then_some(size);
    read_stored_directory_from_reader(source, require_size, Some(size))
}

fn read_stored_directory_from_file(
    file: &mut std::fs::File,
    #[cfg_attr(not(unix), allow(unused_variables))] file_size: u64,
    require_size: Option<u64>,
    hint_size: Option<u64>,
) -> Result<(Directory, Vec<StoredType>), Error> {
    #[cfg(unix)]
    if let Some(shared) = SharedHeader::read_mapped(file, file_size)? {
        return stored_directory(&shared, require_size, hint_size);
    }
    read_stored_directory_from_reader(file, require_size, hint_size)
}

fn read_stored_directory_from_reader<R: Read>(
    source: &mut R,
    require_size: Option<u64>,
    hint_size: Option<u64>,
) -> Result<(Directory, Vec<StoredType>), Error> {
    let mut bytes = HeaderBytes::new();
    bytes.read(source)?;
    let length = bytes.bytes().len();
    stored_directory(&bytes.into_shared(length)?, require_size, hint_size)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ElasticLayoutVote {
    DualBank,
    Legacy,
    Ambiguous,
}

/// Distinguish canonical Dual-Bank `EQ6`/`EQ8` (`202 B`/`268 B`) from temporary
/// read-only legacy V3 `EQ6`/`EQ8` (`197 B`/`263 B`) on wire tags `10106`/`10108`
/// using the tensor's available byte span to the next tensor (or file end).
fn classify_elastic_layout(
    nbytes_dual: u64,
    nbytes_legacy: u64,
    alignment: u64,
    next_offset: Option<u64>,
    tensor_offset: u64,
    data_offset: u64,
    hint_size: Option<u64>,
) -> ElasticLayoutVote {
    let aligned_dual = aligned(nbytes_dual, alignment).ok();
    let aligned_legacy = aligned(nbytes_legacy, alignment).ok();
    if let Some(avail) = next_offset.and_then(|next| next.checked_sub(tensor_offset)) {
        let exact_dual = aligned_dual == Some(avail);
        let exact_legacy = aligned_legacy == Some(avail);
        if exact_legacy && !exact_dual {
            return ElasticLayoutVote::Legacy;
        }
        if exact_dual && !exact_legacy {
            return ElasticLayoutVote::DualBank;
        }
        return ElasticLayoutVote::Ambiguous;
    }
    if let Some(tail) = hint_size
        .and_then(|file_size| data_offset.checked_add(tensor_offset).and_then(|s| file_size.checked_sub(s)))
    {
        let exact_dual = tail == nbytes_dual || aligned_dual == Some(tail);
        let exact_legacy = tail == nbytes_legacy || aligned_legacy == Some(tail);
        if exact_legacy && !exact_dual {
            return ElasticLayoutVote::Legacy;
        }
        if exact_dual && !exact_legacy {
            return ElasticLayoutVote::DualBank;
        }
    }
    ElasticLayoutVote::Ambiguous
}

/// Canonical Dual-Bank and legacy V3 pair for a tensor stored on wire tags `10106`/`10108`.
fn elastic_compat_pair(encoding: Encoding) -> Option<(Encoding, Encoding)> {
    match encoding {
        Encoding::Elastic6 | Encoding::Elastic6Legacy => {
            Some((Encoding::Elastic6, Encoding::Elastic6Legacy))
        }
        Encoding::Elastic8 | Encoding::Elastic8Legacy => {
            Some((Encoding::Elastic8, Encoding::Elastic8Legacy))
        }
        _ => None,
    }
}

/// Aggregate `ElasticLayoutVote` across every `10106`/`10108` tensor in `directory`.
/// Returns `Ok(None)` when `directory` contains no `10106`/`10108` tensors,
/// `Ok(Some(vote))` otherwise, or `Err(Invalid)` on conflicting unambiguous votes.
fn directory_elastic_vote(
    directory: &Directory,
    hint_size: Option<u64>,
) -> Result<Option<ElasticLayoutVote>, Error> {
    if !directory
        .tensors
        .iter()
        .any(|tensor| elastic_compat_pair(tensor.encoding).is_some())
    {
        return Ok(None);
    }
    let mut all_offsets: Vec<u64> = directory.tensors.iter().map(|t| t.offset).collect();
    all_offsets.sort_unstable();
    let next_offset_after = |offset: u64| -> Option<u64> {
        let idx = all_offsets.partition_point(|&o| o <= offset);
        all_offsets.get(idx).copied()
    };

    let mut any_legacy = false;
    let mut any_dual = false;
    for tensor in &directory.tensors {
        let Some((dual, legacy)) = elastic_compat_pair(tensor.encoding) else {
            continue;
        };
        let nbytes_dual = stored_bytes(&tensor.name, &tensor.shape, dual)?;
        let nbytes_legacy = stored_bytes(&tensor.name, &tensor.shape, legacy)?;
        let vote = classify_elastic_layout(
            nbytes_dual,
            nbytes_legacy,
            directory.alignment,
            next_offset_after(tensor.offset),
            tensor.offset,
            directory.data_offset,
            hint_size,
        );
        match vote {
            ElasticLayoutVote::Legacy => any_legacy = true,
            ElasticLayoutVote::DualBank => any_dual = true,
            ElasticLayoutVote::Ambiguous => {
                if tensor.encoding == legacy {
                    any_legacy = true;
                }
            }
        }
    }
    if any_legacy && any_dual {
        return Err(invalid(
            "conflicting legacy and dual-bank Elastic tensor layouts in GGUF",
        ));
    }
    Ok(Some(if any_legacy {
        ElasticLayoutVote::Legacy
    } else if any_dual {
        ElasticLayoutVote::DualBank
    } else {
        ElasticLayoutVote::Ambiguous
    }))
}

/// Apply a resolved `Legacy` Elastic layout to every `10106`/`10108` tensor in `directory`.
fn apply_legacy_elastic_layout(directory: &mut Directory) -> Result<(), Error> {
    for tensor in &mut directory.tensors {
        let Some((_, legacy)) = elastic_compat_pair(tensor.encoding) else {
            continue;
        };
        if tensor.encoding != legacy {
            tensor.nbytes = stored_bytes(&tensor.name, &tensor.shape, legacy)?;
            tensor.encoding = legacy;
        }
    }
    Ok(())
}

/// The directory of a walked GGUF header, with the stored type of each of its metadata values.
/// With `require_size`, every tensor's bytes must lie within the file; `hint_size` (typically
/// equal to `require_size` or the local file's length) is used only for exact-match legacy
/// Elastic `197 B`/`263 B` disambiguation.
fn stored_directory(
    shared: &SharedHeader,
    require_size: Option<u64>,
    hint_size: Option<u64>,
) -> Result<(Directory, Vec<StoredType>), Error> {
    let header = shared.header();
    let (metadata, types) = header
        .entries
        .iter()
        .map(|entry| (entry.metadata(shared.backing()), entry.head().stored))
        .unzip();
    let alignment = header.alignment;
    let data_offset = header.data_offset as u64;
    let effective_hint = require_size.or(hint_size);

    // Precompute sorted offsets of all header tensors (including unknown types) so
    // any `10106`/`10108` tensor can inspect the exact gap to the following tensor.
    let mut all_offsets: Vec<u64> = header.tensors.iter().map(|t| t.offset).collect();
    all_offsets.sort_unstable();
    let next_offset_after = |offset: u64| -> Option<u64> {
        let idx = all_offsets.partition_point(|&o| o <= offset);
        all_offsets.get(idx).copied()
    };

    let mut tensors = Vec::with_capacity(header.tensors.len());
    let mut compat_candidates: Vec<(usize, Encoding, u64, ElasticLayoutVote)> = Vec::new();
    let mut unknown = std::collections::BTreeMap::<u32, u32>::new();
    let mut names = HashSet::with_capacity(header.tensors.len());
    let mut offsets_sorted = true;
    let mut prev_offset = 0u64;
    for tensor in &header.tensors {
        let name = tensor.name;
        if name.is_empty() || !names.insert(name) {
            return Err(invalid(format!(
                "invalid or duplicate tensor directory entry {name:?}"
            )));
        }
        // A type id this parser doesn't know is a newer quantization, not a damaged header: the
        // rest of the directory is still read, and the ids are reported together.
        let Some(encoding) = Encoding::from_id(tensor.type_id) else {
            *unknown.entry(tensor.type_id).or_default() += 1;
            continue;
        };
        let mut shape = tensor.dimensions().collect::<Vec<_>>();
        if shape.contains(&0) || shape[0] % encoding.block_elements() != 0 {
            return Err(invalid(format!(
                "invalid block geometry on tensor {name:?}"
            )));
        }
        if tensor.offset % alignment != 0 {
            return Err(invalid(format!("misaligned tensor {name:?}")));
        }
        let nbytes = stored_bytes(name, &shape, encoding)?;
        let legacy_candidate = if let Some(legacy) = encoding.legacy_compat() {
            let nbytes_legacy = stored_bytes(name, &shape, legacy)?;
            let vote = classify_elastic_layout(
                nbytes,
                nbytes_legacy,
                alignment,
                next_offset_after(tensor.offset),
                tensor.offset,
                data_offset,
                effective_hint,
            );
            Some((legacy, nbytes_legacy, vote))
        } else {
            None
        };
        // GGML tensors carry a fixed 4-element `ne` array whose unused higher
        // dimensions are 1; `llama.cpp` (`write_tensor_meta`) writes all 4
        // dims with trailing ones (e.g. `[3072, 262144, 1, 1]` for a 2-D
        // matrix or `[3, 1, 1, 1]` for a 1-D vector). Canonicalize trailing
        // unit axes to match `ggml_n_dims` before reversing to outermost-first
        // order.
        while shape.len() > 1 && shape.last() == Some(&1) {
            shape.pop();
        }
        shape.reverse();
        if tensor.offset < prev_offset {
            offsets_sorted = false;
        }
        prev_offset = tensor.offset;
        let idx = tensors.len();
        tensors.push(TensorDescriptor {
            name: name.to_owned(),
            shape,
            encoding,
            offset: tensor.offset,
            nbytes,
        });
        if let Some((legacy, nbytes_legacy, vote)) = legacy_candidate {
            compat_candidates.push((idx, legacy, nbytes_legacy, vote));
        }
    }

    if !compat_candidates.is_empty() {
        let any_legacy = compat_candidates
            .iter()
            .any(|&(_, _, _, v)| v == ElasticLayoutVote::Legacy);
        let any_dual = compat_candidates
            .iter()
            .any(|&(_, _, _, v)| v == ElasticLayoutVote::DualBank);
        if any_legacy && any_dual {
            return Err(invalid(
                "conflicting legacy and dual-bank Elastic tensor layouts in GGUF",
            ));
        }
        if any_legacy {
            for &(idx, legacy, nbytes_legacy, _) in &compat_candidates {
                tensors[idx].encoding = legacy;
                tensors[idx].nbytes = nbytes_legacy;
            }
        }
    }

    let validate_span = |end: &mut u64, tensor: &TensorDescriptor| -> Result<(), Error> {
        let start = data_offset
            .checked_add(tensor.offset)
            .ok_or_else(|| invalid("GGUF tensor offset overflows"))?;
        let next = start
            .checked_add(tensor.nbytes)
            .ok_or_else(|| invalid("GGUF tensor end overflows"))?;
        if start < *end || require_size.is_some_and(|size| next > size) {
            return Err(invalid(format!(
                "overlapping or truncated tensor {:?}",
                tensor.name
            )));
        }
        *end = next;
        Ok(())
    };
    let mut end = data_offset;
    if offsets_sorted {
        for tensor in &tensors {
            validate_span(&mut end, tensor)?;
        }
    } else {
        let mut stored = tensors.iter().collect::<Vec<_>>();
        stored.sort_by_key(|tensor| tensor.offset);
        for tensor in stored {
            validate_span(&mut end, tensor)?;
        }
    }

    let directory = Directory {
        version: header.preamble.version,
        byte_order: header.preamble.byte_order,
        alignment,
        data_offset,
        metadata,
        tensors,
    };
    if !unknown.is_empty() {
        return Err(Error::UnknownTensorTypes {
            types: unknown.into_iter().collect(),
            directory: Box::new(directory),
        });
    }
    Ok((directory, types))
}

#[derive(Clone, Debug)]
pub struct TensorSlice {
    pub source: Arc<FileSource>,
    pub offset: u64,
    pub nbytes: u64,
    pub shape: Vec<u64>,
    pub encoding: Encoding,
}

impl TensorSlice {
    pub fn read(&self) -> Result<Vec<u8>, Error> {
        self.source.read(
            self.offset,
            usize::try_from(self.nbytes)
                .map_err(|_| invalid("tensor exceeds host address range"))?,
        )
    }
}

/// One open file of a GGUF component and where its data section sits in the
/// component directory's data section.
#[derive(Clone, Debug)]
struct Shard {
    source: Arc<FileSource>,
    /// The file's own data section offset.
    data_offset: u64,
    /// Start of this file's data in the directory's data section.
    base: u64,
}

/// A validated GGUF component retaining ownership of its open files: one
/// file, or every shard of a split GGUF under one directory and identity.
#[derive(Debug)]
pub struct GgufArtifact {
    directory: Directory,
    shards: Vec<Shard>,
    identity: ArtifactIdentity,
}

impl GgufArtifact {
    /// Open the GGUF component `path` names: the file, or every shard when
    /// it is the first shard of a split GGUF (see [`resolve_shard_paths`]).
    /// The artifact lives as long as its model is loaded, so its directory is
    /// detached from the header bytes ([`Directory::detach`]).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Error> {
        Self::open_shards(&[path.as_ref().to_path_buf()])
    }

    /// Open a GGUF component from its ordered shard paths (see
    /// [`resolve_shard_paths`]). The artifact lives as long as its model is
    /// loaded, so its directory is detached from the header bytes
    /// ([`Directory::detach`]).
    pub fn open_shards(paths: &[PathBuf]) -> Result<Self, Error> {
        let open = |path: &Path| -> Result<(Directory, u64, Arc<FileSource>), Error> {
            let source = Arc::new(FileSource::open(path)?);
            let directory = read_file_directory(&source, true)?;
            let size = source.size();
            Ok((directory, size, source))
        };
        let (mut directory, resolved) = resolve_and_merge_shards(
            paths,
            open,
            |batch| batch.iter().map(|shard| open(shard)).collect(),
        )?;
        let shards = resolved
            .into_iter()
            .map(|(source, data_offset, base)| Shard {
                source,
                data_offset,
                base,
            })
            .collect();
        directory.detach()?;
        Ok(Self {
            directory,
            shards,
            identity: ArtifactIdentity::for_open(),
        })
    }

    pub(crate) fn without_tokenizer(&self) -> Self {
        let Directory { version, byte_order, alignment, data_offset, metadata, tensors } = &self.directory;
        let metadata = metadata.iter().filter(|entry| !entry.name.starts_with("tokenizer.")).cloned().collect();
        Self {
            directory: Directory {
                version: *version,
                byte_order: *byte_order,
                alignment: *alignment,
                data_offset: *data_offset,
                metadata,
                tensors: tensors.clone(),
            },
            shards: self.shards.clone(),
            identity: self.identity,
        }
    }

    pub fn directory(&self) -> &Directory {
        &self.directory
    }

    /// The component's open files in shard order; one for an unsplit GGUF.
    pub fn sources(&self) -> impl ExactSizeIterator<Item = &Arc<FileSource>> {
        self.shards.iter().map(|shard| &shard.source)
    }

    /// One representative file per storage volume the component's shards lie
    /// on: the largest shard on each volume, in first-seen volume order.
    /// Volume probes and adoption use this so a small metadata shard is never
    /// chosen over the weight shards on the same volume, and each volume is
    /// handled once.
    pub fn volume_sources(&self) -> Vec<Arc<FileSource>> {
        let mut by_volume: Vec<(seismic_io::Volume, Arc<FileSource>)> = Vec::new();
        for shard in &self.shards {
            let volume = shard.source.volume();
            match by_volume.iter_mut().find(|(known, _)| *known == volume) {
                Some((_, best)) if shard.source.size() > best.size() => *best = shard.source.clone(),
                Some(_) => {}
                None => by_volume.push((volume, shard.source.clone())),
            }
        }
        by_volume.into_iter().map(|(_, source)| source).collect()
    }

    pub fn identity(&self) -> ArtifactIdentity {
        self.identity
    }

    /// Carry the identity the admitting process issued for this component.
    pub(crate) fn adopt_identity(&mut self, identity: ArtifactIdentity) {
        self.identity = identity;
    }

    pub fn tensor(&self, name: &str) -> Result<TensorSlice, Error> {
        let tensor = self
            .directory
            .tensor(name)
            .ok_or_else(|| invalid(format!("missing GGUF tensor {name}")))?;
        // Shards are ordered by base and an empty shard shares its base with
        // its successor, so the last shard starting at or before the tensor
        // holds it.
        let shard = self
            .shards
            .iter()
            .rev()
            .find(|shard| shard.base <= tensor.offset)
            .ok_or_else(|| invalid(format!("GGUF tensor {name} lies before every shard")))?;
        let offset = shard
            .data_offset
            .checked_add(tensor.offset - shard.base)
            .ok_or_else(|| invalid("GGUF absolute tensor offset overflows"))?;
        Ok(TensorSlice {
            source: shard.source.clone(),
            offset,
            nbytes: tensor.nbytes,
            shape: tensor.shape.clone(),
            encoding: tensor.encoding,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    fn temporary_directory(tag: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, AtomicOrdering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "magnitude-gguf-{tag}-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_shard(
        path: &Path,
        split_no: u64,
        split_count: u64,
        split_tensors: Option<u64>,
        name: Option<&str>,
        tensors: &[(&str, Vec<u64>, Encoding)],
        fill: u8,
    ) -> PathBuf {
        let mut metadata = vec![
            StoredMetadata {
                metadata: Metadata {
                    name: SPLIT_INDEX.into(),
                    value: Value::Scalar(Scalar::Unsigned(split_no)),
                },
                stored: StoredType::Scalar(ValueType::U16),
            },
            StoredMetadata {
                metadata: Metadata {
                    name: SPLIT_COUNT.into(),
                    value: Value::Scalar(Scalar::Unsigned(split_count)),
                },
                stored: StoredType::Scalar(ValueType::U16),
            },
        ];
        if let Some(count) = split_tensors {
            metadata.push(StoredMetadata {
                metadata: Metadata {
                    name: SPLIT_TENSORS.into(),
                    value: Value::Scalar(Scalar::Unsigned(count)),
                },
                stored: StoredType::Scalar(ValueType::U32),
            });
        }
        if let Some(name) = name {
            metadata.push(StoredMetadata {
                metadata: Metadata {
                    name: "general.name".into(),
                    value: Value::Scalar(Scalar::String(name.into())),
                },
                stored: StoredType::Scalar(ValueType::String),
            });
        }
        let header = StoredHeader::new(
            3,
            metadata,
            tensors
                .iter()
                .map(|(name, shape, encoding)| ((*name).to_owned(), shape.clone(), *encoding)),
        )
        .unwrap();
        let mut bytes = header.encode().unwrap();
        let alignment = header.alignment().unwrap();
        let data_offset = bytes.len() as u64;
        for tensor in &header.tensors {
            let start = (data_offset + tensor.offset) as usize;
            if bytes.len() < start {
                bytes.resize(start, 0);
            }
            bytes.resize(start + tensor.nbytes as usize, fill);
        }
        let end = aligned(bytes.len() as u64, alignment).unwrap() as usize;
        bytes.resize(end, 0);
        std::fs::write(path, bytes).unwrap();
        path.to_path_buf()
    }

    #[test]
    fn open_shards_and_inspect_headers_accept_arbitrary_cross_directory_shards() {
        let root = temporary_directory("explicit-shards");
        let sub = root.join("quant-subdir");
        std::fs::create_dir_all(&sub).unwrap();

        let shard0 = write_shard(
            &sub.join("meta-only.gguf"),
            0,
            3,
            Some(2),
            Some("arbitrary-split"),
            &[],
            0,
        );
        let shard1 = write_shard(
            &sub.join("weights-a.gguf"),
            1,
            3,
            None,
            None,
            &[("first", vec![2, 256], Encoding::Q4K)],
            0x11,
        );
        let shard2 = write_shard(
            &root.join("shared-embedding-shard.gguf"),
            2,
            3,
            None,
            None,
            &[("second", vec![3, 32], Encoding::Q8_0)],
            0x22,
        );
        let paths = vec![shard0, shard1, shard2];

        let artifact = GgufArtifact::open_shards(&paths).unwrap();
        assert_eq!(artifact.sources().len(), 3);
        assert_eq!(
            artifact.directory().value("general.name"),
            Some(&Value::Scalar(Scalar::String("arbitrary-split".into())))
        );
        assert_eq!(
            artifact
                .directory()
                .tensors
                .iter()
                .map(|tensor| tensor.name.as_str())
                .collect::<Vec<_>>(),
            ["first", "second"]
        );
        assert_eq!(artifact.tensor("first").unwrap().read().unwrap(), vec![0x11; 288]);
        assert_eq!(artifact.tensor("second").unwrap().read().unwrap(), vec![0x22; 102]);

        let (inspected, files) = inspect_component_headers(&paths, &FileHeaders).unwrap();
        assert_eq!(inspected.tensors, artifact.directory().tensors);
        assert_eq!(inspected.metadata, artifact.directory().metadata);
        assert_eq!(files.len(), 3);
        for ((file_path, _), expected) in files.iter().zip(&paths) {
            assert_eq!(file_path, &std::path::absolute(expected).unwrap());
        }

        assert!(matches!(
            GgufArtifact::open_shards(&[]),
            Err(Error::Split(SplitError::Empty))
        ));
        assert!(matches!(
            inspect_component_headers(&[], &FileHeaders),
            Err(Error::Split(SplitError::Empty))
        ));

        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn open_shards_and_inspect_headers_reject_mismatched_split_metadata() {
        let root = temporary_directory("explicit-shards-invalid");
        let shard0 = write_shard(
            &root.join("a.gguf"),
            0,
            3,
            Some(2),
            Some("bad-order"),
            &[],
            0,
        );
        let shard1 = write_shard(
            &root.join("b.gguf"),
            1,
            3,
            None,
            None,
            &[("first", vec![2, 256], Encoding::Q4K)],
            0x11,
        );
        let shard2 = write_shard(
            &root.join("c.gguf"),
            2,
            3,
            None,
            None,
            &[("second", vec![3, 32], Encoding::Q8_0)],
            0x22,
        );

        let swapped = vec![shard0.clone(), shard2.clone(), shard1.clone()];
        assert!(matches!(
            GgufArtifact::open_shards(&swapped),
            Err(Error::Split(SplitError::ShardPositionMismatch { expected: 2, count: 3 }))
        ));
        assert!(matches!(
            inspect_component_headers(&swapped, &FileHeaders),
            Err(Error::Split(SplitError::ShardPositionMismatch { expected: 2, count: 3 }))
        ));

        let bad_count = write_shard(
            &root.join("bad-count.gguf"),
            0,
            3,
            Some(5),
            Some("bad-count"),
            &[],
            0,
        );
        let mismatched_tensors = vec![bad_count, shard1, shard2];
        assert!(matches!(
            GgufArtifact::open_shards(&mismatched_tensors),
            Err(Error::Split(SplitError::TensorCountMismatch { declared: 5, actual: 2 }))
        ));
        assert!(matches!(
            inspect_component_headers(&mismatched_tensors, &FileHeaders),
            Err(Error::Split(SplitError::TensorCountMismatch { declared: 5, actual: 2 }))
        ));

        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn split_position_and_resolve_shard_paths_reject_excessive_split_count() {
        let directory_with_split = |index: u64, count: u64| Directory {
            version: 3,
            byte_order: ByteOrder::Little,
            alignment: 32,
            data_offset: 0,
            metadata: vec![
                Metadata {
                    name: SPLIT_INDEX.into(),
                    value: Value::Scalar(Scalar::Unsigned(index)),
                },
                Metadata {
                    name: SPLIT_COUNT.into(),
                    value: Value::Scalar(Scalar::Unsigned(count)),
                },
            ],
            tensors: Vec::new(),
        };

        let at_limit = directory_with_split(0, MAX_SPLIT_SHARDS);
        assert_eq!(split_position(&at_limit), Ok(Some((0, MAX_SPLIT_SHARDS))));

        for excessive in [MAX_SPLIT_SHARDS + 1, 10_000_000_000] {
            let crafted = directory_with_split(0, excessive);
            assert!(matches!(
                split_position(&crafted),
                Err(SplitError::InconsistentMetadata(_))
            ));
            let path = PathBuf::from(format!("model-00001-of-{excessive:05}.gguf"));
            assert!(matches!(
                resolve_shard_paths(&[path], &crafted),
                Err(SplitError::InconsistentMetadata(_))
            ));
        }
    }

    #[test]
    fn volume_sources_selects_largest_shard_per_volume() {
        let root = temporary_directory("volume-sources-largest-shard");
        let shard0 = write_shard(
            &root.join("model-00001-of-00003.gguf"),
            0,
            3,
            Some(2),
            Some("small-first-shard"),
            &[],
            0,
        );
        let shard1 = write_shard(
            &root.join("model-00002-of-00003.gguf"),
            1,
            3,
            None,
            None,
            &[("weights.large", vec![512, 256], Encoding::Q8_0)],
            0x11,
        );
        let shard2 = write_shard(
            &root.join("model-00003-of-00003.gguf"),
            2,
            3,
            None,
            None,
            &[("weights.tail", vec![16, 32], Encoding::Q8_0)],
            0x22,
        );
        let artifact = GgufArtifact::open_shards(&[shard0.clone(), shard1.clone(), shard2.clone()]).unwrap();
        assert_eq!(artifact.sources().len(), 3);
        let first_size = artifact.sources().next().unwrap().size();
        let selected = artifact.volume_sources();
        assert_eq!(selected.len(), 1, "all shards on one volume collapse to one representative");
        assert_eq!(selected[0].path(), std::path::absolute(&shard1).unwrap());
        assert!(selected[0].size() > first_size, "largest weight shard chosen over small metadata shard 1");

        // Probing the representative shard succeeds for a record larger than shard 1.
        let part = (first_size + 4096).min(selected[0].size() / 2);
        let urgent = seismic_io::Urgent { parts: vec![part; 3], records: 2 };
        assert!(urgent.parts.iter().sum::<u64>() > first_size);
        let curve = seismic_io::probe_volume(&*selected[0], Some(&urgent)).unwrap();
        assert!(!curve.points.is_empty());
        assert!(!curve.lone.is_empty());
        assert!(!curve.ranges.is_empty());

        std::fs::remove_dir_all(root).unwrap();
    }
}
