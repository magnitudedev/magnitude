//! Consumer-form admission. Which of a backend's consumer forms a packed
//! row-layout weight takes is decided here, once, and emitted as
//! `<prefix>_FORM_<NAME>`: 0 or 1, and the values an admitted form reads its
//! codes with. Native libraries select on these and assert they implement
//! what is admitted, so a weight never falls back to another form by its
//! decoder's shape; host planning reads the same admission
//! (`metal_packing_of`).
//!
//! A form admits a weight when two independent facts hold:
//! - what the form's arithmetic requires of the weight's profile
//!   (`registry::profile::Profile`: its integer codes and levels), and
//! - that its library's producer delivers the form's operand from how the
//!   weight is stored (its decode axes: code planes, codebooks, grids and
//!   where its local codes live).
//!
//! A form's arithmetic requirements change only with the form, and its
//! producer's reach only with the library's producers. The arithmetic is
//! asked once per question ([`integer_product`], [`local_products`],
//! [`Carrier::holds`], [`lane_entries`], [`runs`]), each backend's form stating
//! only its instruction's parameters, as data ([`KStep`], [`Carrier`]): a
//! form admits a weight where the arithmetic holds at its parameters and its
//! producers read the weight (`producers.decl`).
//!
//! Native declarations read the same admission (`form(W, NAME)`, a
//! [`Form`]), so a configuration names only forms its weights take.
//!
//! The GPUs' forms are of packed rows, a dense weight having one path; the
//! CPU's are of every weight, whose dense rows take its quantized
//! activations too, and so are Vulkan's: `DECODED`, which admits a weight
//! to its natives at all, and the bytes of the table its decoder stages for
//! the weight (`TABLE`).
//!
//! A form whose producer reads every weight admits every weight and has no
//! row here: Metal's tall GEMM (`TALL`), whose staging simdgroups decode
//! any decoder's packets (`packets::Block`, dense rows included) into the
//! same half tiles the default GEMM stages, so its admission is its shape
//! guard alone (`dense.seismic`).

use crate::ids::RepresentationId;
use crate::registry::{self, BackendName, CodeInterpretation, OperandRecipe, RepresentationInfo, ScaleEncoding, ValueCodes};
use crate::producers::{self, Weight};
use crate::registry::profile::{Bias, Domain, LocalScale, Profile, Upper, ValueMap};
use crate::types::DType;

/// CUDA's forms, in emission order: the folded GEMM recipe (`GEMM_FOLD`),
/// the int8 GEMM (`INT8`), the records GEMV (`GEMV_RECORDS`) and the int8
/// GEMM's local scale codes multiplied into the codes (`INT8_LOCAL`), negated
/// (`INT8_LOCAL_NEGATED`), and whether its int8 codes are in entry order
/// (`S8_ENTRIES`). [`cuda_forms`] values them in this order. The int8 GEMM's
/// shared bytes are its declaration's (`dense.seismic`'s `INT8_LAYOUT`, over
/// `row_bytes(W, ..)` and `axis(W, ..)`).
const CUDA_FORMS: [&str; 6] = ["GEMM_FOLD", "INT8", "GEMV_RECORDS", "INT8_LOCAL", "INT8_LOCAL_NEGATED", "S8_ENTRIES"];

/// Vulkan's forms: whether its packet decoder reads the weight (`DECODED`),
/// and the bytes of the table its decoder stages in shared memory for it
/// (`TABLE`). [`vulkan_decoded`] and [`vulkan_table`] value them.
const VULKAN_FORMS: [&str; 2] = ["DECODED", "TABLE"];


/// Metal's forms, in emission order (`packets::Forms` reads those its
/// library selects on). [`metal_forms`] values them in this order.
const METAL_FORMS: [&str; 11] = [
    "PACK",
    "PACK_CENTRE",
    "PACK_OFFSET",
    "PACK_RESIDUE",
    "PACK_FOLDS",
    "PACK_SUMS",
    "INT8",
    "MATRIX_CODES",
    "MATRIX_RUNS",
    "MATRIX_SYMMETRIC",
    "MATRIX",
];

/// The CPU's forms, in emission order: the quantized dot (`INT8`) and its
/// tile products on AMX tiles (`INT8_AMX`). [`cpu_forms`] values them in this
/// order.
const CPU_FORMS: [&str; 2] = ["INT8", "INT8_AMX"];

/// The named constants `backend`'s native declarations may use in their
/// expressions (`scratch quantized bytes (M * ceil_div(H, Q8_VALUES) *
/// Q8_BYTES)`), the facts of its forms they size buffers by.
pub fn constants(backend: BackendName) -> &'static [(&'static str, u64)] {
    match backend {
        BackendName::Cpu => &[
            ("Q8_VALUES", crate::cpu::CPU_Q8_VALUES),
            ("Q8_BYTES", crate::cpu::CPU_Q8_BYTES),
            ("Q8_ROWS", crate::cpu::CPU_Q8_ROWS),
            ("MAX_UNITS", crate::cpu::CPU_MAX_UNITS),
        ],
        BackendName::Vulkan => &[("FLOOR_SHARED_BYTES", crate::device::VULKAN_FLOOR_SHARED_BYTES)],
        BackendName::Cuda | BackendName::Metal => &[],
    }
}

/// The names of `backend`'s forms, in emission order.
pub const fn names(backend: BackendName) -> &'static [&'static str] {
    match backend {
        BackendName::Cuda => &CUDA_FORMS,
        BackendName::Metal => &METAL_FORMS,
        BackendName::Cpu => &CPU_FORMS,
        BackendName::Vulkan => &VULKAN_FORMS,
    }
}

/// The values of `backend`'s forms for representation `id` ([`admitted`]),
/// decided once per backend over the registry's representations: every
/// native node a graph binds reads them, and so does every host query of a
/// form (`metal_packing_of`, `cuda_gemm_fold_of`, `cpu_int8_of`), which
/// planning makes per weight of every model.
fn values(backend: BackendName, id: RepresentationId) -> Option<&'static [u32]> {
    type Table = std::sync::OnceLock<Vec<Option<Vec<u32>>>>;
    static CUDA: Table = Table::new();
    static METAL: Table = Table::new();
    static CPU: Table = Table::new();
    static VULKAN: Table = Table::new();
    let table = match backend {
        BackendName::Cuda => &CUDA,
        BackendName::Metal => &METAL,
        BackendName::Cpu => &CPU,
        BackendName::Vulkan => &VULKAN,
    };
    table.get_or_init(|| {
        let representations = registry::representations();
        let mut values = vec![None; representations.len()];
        for info in representations {
            values[info.id.position()] = admitted(backend, info.id);
        }
        values
    })[id.position()]
    .as_deref()
}

/// The values of `backend`'s forms for representation `id`, in the order of
/// [`names`]; `None` where the backend chooses no form of it: on Metal and
/// CUDA, storage other than packed rows.
fn admitted(backend: BackendName, id: RepresentationId) -> Option<Vec<u32>> {
    let info = registry::representation_info(id);
    if backend == BackendName::Vulkan {
        return Some(vec![u32::from(vulkan_decoded(info)), vulkan_table(info)]);
    }
    if backend == BackendName::Cpu {
        return Some(cpu_forms(info).to_vec());
    }
    let (registry::RepresentationKind::PackedRows(rows), Some(weight)) = (&info.kind, Weight::of(info)) else {
        return None;
    };
    Some(match backend {
        BackendName::Cuda => cuda_forms(rows, &weight, info.operands).to_vec(),
        BackendName::Metal => metal_forms(&weight, info.operands).to_vec(),
        BackendName::Cpu | BackendName::Vulkan => Vec::new(),
    })
}

/// The forms admitted for representation `id` on `backend`, in emission
/// order, with their values; none where the backend chooses no form of it
/// (`values`).
pub fn forms(backend: BackendName, id: RepresentationId) -> Vec<(&'static str, u32)> {
    values(backend, id).map_or_else(Vec::new, |values| names(backend).iter().copied().zip(values.iter().copied()).collect())
}

/// One of a backend's forms, as a native declaration of that backend names
/// it (`form(W, NAME)`): only a name of [`names`] is represented, so its
/// value is defined for every representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "(BackendName, String)", into = "(BackendName, String)")]
pub struct Form {
    backend: BackendName,
    /// Its position in `names(backend)`.
    index: usize,
}

impl Form {
    /// Form `name` of `backend`, where the name is written here: the value
    /// of a constant (`const METAL_PACK: Form = ..`), so a backend without a
    /// form of that name fails the build.
    const fn constant(backend: BackendName, name: &str) -> Self {
        const fn same(a: &str, b: &str) -> bool {
            let (a, b) = (a.as_bytes(), b.as_bytes());
            if a.len() != b.len() {
                return false;
            }
            let mut at = 0;
            while at < a.len() {
                if a[at] != b[at] {
                    return false;
                }
                at += 1;
            }
            true
        }
        let names = names(backend);
        let mut index = 0;
        while index < names.len() {
            if same(names[index], name) {
                return Self { backend, index };
            }
            index += 1;
        }
        panic!("a backend has no form of this name")
    }

    /// Form `name` of `backend`, or `None` when the backend has no form of
    /// that name.
    pub fn named(backend: BackendName, name: &str) -> Option<Self> {
        let index = names(backend).iter().position(|candidate| *candidate == name)?;
        Some(Self { backend, index })
    }

    pub fn name(self) -> &'static str {
        names(self.backend)[self.index]
    }

    pub fn backend(self) -> BackendName {
        self.backend
    }

    /// The form's admitted value for representation `id` (`forms`): 0 where
    /// the backend chooses no form of it.
    pub fn of(self, id: RepresentationId) -> u32 {
        values(self.backend, id).map_or(0, |values| values[self.index])
    }
}

/// The forms whose reach their producers bound (`producers.decl`), as
/// admission asks of them.
const VULKAN_DECODED: Form = Form::constant(BackendName::Vulkan, "DECODED");
const CUDA_INT8_LOCAL: Form = Form::constant(BackendName::Cuda, "INT8_LOCAL");
pub(crate) const METAL_PACK: Form = Form::constant(BackendName::Metal, "PACK");
const METAL_INT8: Form = Form::constant(BackendName::Metal, "INT8");
const METAL_MATRIX_CODES: Form = Form::constant(BackendName::Metal, "MATRIX_CODES");
const METAL_MATRIX_RUNS: Form = Form::constant(BackendName::Metal, "MATRIX_RUNS");
const METAL_MATRIX_SYMMETRIC: Form = Form::constant(BackendName::Metal, "MATRIX_SYMMETRIC");
const CPU_INT8: Form = Form::constant(BackendName::Cpu, "INT8");

/// The integers an instruction's operand, or a type carrying a product,
/// holds exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Carrier {
    /// Signed bytes: an int8 instruction's operand.
    I8,
    /// Unsigned bytes.
    U8,
    /// F16's integers of magnitude below 2^11, its significand's.
    F16,
}

impl Carrier {
    /// Whether every integer of `domain` is one the carrier holds.
    fn holds(self, domain: Domain) -> bool {
        match self {
            Self::I8 => domain.fits_i8(),
            Self::U8 => 0 <= domain.least && domain.greatest <= i32::from(u8::MAX),
            Self::F16 => domain.least.unsigned_abs().max(domain.greatest.unsigned_abs()) < 1 << 11,
        }
    }
}

/// The K step of an integer product instruction: the codes one step
/// multiplies, and the coefficient groups it folds a product under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct KStep {
    codes: u32,
    /// Groups of half a step, the other half masked off.
    halves: bool,
    /// Groups of several whole steps.
    multiples: bool,
}

impl KStep {
    /// Whether the step folds its products under groups of `group` codes.
    fn suits(self, group: u32) -> bool {
        group == self.codes || (self.halves && 2 * group == self.codes) || (self.multiples && group % self.codes == 0)
    }
}

/// Whether an integer product of K step `step` multiplies the weight's codes
/// exactly: integer codes of `i8` under groups the step folds.
fn integer_product(profile: &Profile, step: KStep) -> bool {
    Carrier::I8.holds(profile.codes) && step.suits(profile.local.group)
}

/// Every product of a value of `a` and a value of `b`.
fn products(a: Domain, b: Domain) -> Domain {
    let corners = [a.least * b.least, a.least * b.greatest, a.greatest * b.least, a.greatest * b.greatest];
    Domain {
        least: corners.into_iter().min().expect("four products"),
        greatest: corners.into_iter().max().expect("four products"),
    }
}

/// How `carrier` holds every product of a code and a local code: as they
/// are (`Some(false)`), negated (`Some(true)`), or not at all.
fn local_products(codes: Domain, locals: Domain, carrier: Carrier) -> Option<bool> {
    let products = products(codes, locals);
    let negated = Domain { least: -products.greatest, greatest: -products.least };
    if carrier.holds(products) { Some(false) } else { carrier.holds(negated).then_some(true) }
}

/// CUDA's int8 GEMM: one m16n8k32 MMA per 32 codes, a group of 16 codes the
/// half of one under a mask.
const CUDA_MMA: KStep = KStep { codes: 32, halves: true, multiples: true };
/// CUDA's scaled GEMM, which folds each group's partial product within a
/// 32-code half (`gemm_tile_half`).
const CUDA_FOLD: KStep = KStep { codes: 32, halves: true, multiples: false };
/// CUDA's int8 GEMM multiplying local codes into its codes: one local code a
/// k16 step.
const CUDA_LOCAL: KStep = KStep { codes: 16, halves: false, multiples: true };
/// Metal's int8 GEMM on tensor operations: one coefficient group per 32-code
/// step (16-code half-steps pre-folded into i8 codes, or a whole multiple of
/// 32 columns sharing one stored scale).
const METAL_TENSOR_INT8: KStep = KStep { codes: 32, halves: true, multiples: true };
/// Metal's matrix GEMV products over a 32-column packet: `Codes` one group
/// a packet, `Runs` one or two, `Symmetric` one per whole packets.
const METAL_CODES_STEP: KStep = KStep { codes: 32, halves: false, multiples: false };
const METAL_RUNS_STEP: KStep = KStep { codes: 32, halves: true, multiples: false };
const METAL_SYMMETRIC_STEP: KStep = KStep { codes: 32, halves: false, multiples: true };
/// The CPU's quantized dot: a 32-value packet's exact products, a group of
/// 16 its half.
const CPU_PACKET: KStep = KStep { codes: 32, halves: true, multiples: true };
/// The columns of a Metal factor group (a super block), whose factor its
/// forms fold once.
const METAL_FACTOR_GROUP: u32 = 256;

/// How Metal's int8 GEMM folds a factor times a local code: in F32, exact
/// for factors of at most 16 bits (every encoding but F32) per
/// [`METAL_FACTOR_GROUP`] columns over local codes of a byte (`u8` or `i8`).
struct LocalFold;

impl LocalFold {
    fn exact(self, upper: Upper, locals: Domain) -> bool {
        upper.group == METAL_FACTOR_GROUP
            && upper.factor != registry::ScaleEncoding::F32
            && (Carrier::U8.holds(locals) || Carrier::I8.holds(locals))
    }
}

const METAL_INT8_LOCALS: LocalFold = LocalFold;

impl TryFrom<(BackendName, String)> for Form {
    type Error = String;

    fn try_from((backend, name): (BackendName, String)) -> Result<Self, Self::Error> {
        Self::named(backend, &name).ok_or_else(|| format!("`{}` has no form `{name}`", backend.as_str()))
    }
}

impl From<Form> for (BackendName, String) {
    fn from(form: Form) -> Self {
        (form.backend, form.name().to_owned())
    }
}

/// Whether Vulkan's packet decoder reads weight `info` (`DECODED`): dense
/// rows, and packed rows whose decode axes its producers decode, within
/// their requirements (`vulkan/producers.decl`). It reads neither packet
/// nor external storage, which a Vulkan native never binds.
fn vulkan_decoded(info: &RepresentationInfo) -> bool {
    match &info.kind {
        registry::RepresentationKind::Dense(_) => true,
        _ => Weight::of(info).is_some_and(|weight| producers::covers(VULKAN_DECODED, &weight)),
    }
}

/// The bytes of the table Vulkan's decoder of weight `info` stages in shared
/// memory once a workgroup (`packets_stage_tables`, `vulkan/packets.glsl`):
/// its grid's points as `u32` words (`GRIDS_WORDS_<ID>`), its codebook's
/// values as `f32`s (`CODEBOOKS_WORDS_<ID>`), or 0 for a weight that reads
/// neither. A declaration's launches that decode hold their weights' sum at
/// the end of their shared regions where every device holds the region with
/// it (`dense.seismic`); the library stages each distinct table there once.
fn vulkan_table(info: &RepresentationInfo) -> u32 {
    let Some(weight) = Weight::of(info) else {
        return 0;
    };
    let words = match weight.axes.coding.codes() {
        ValueCodes::Grid(grid) => grid.grid.points.words(),
        ValueCodes::Trellis(trellis) => trellis.grid.points.words(),
        ValueCodes::Fields(CodeInterpretation::Table(codebook)) => codebook.values.len(),
        ValueCodes::Fields(_) | ValueCodes::E4m3 => 0,
    };
    u32::try_from(4 * words).expect("a table of u32 bytes")
}

/// CUDA's forms of a packed-rows weight, in the order of [`CUDA_FORMS`].
fn cuda_forms(rows: &registry::PackedRowLayout, weight: &Weight, operands: OperandRecipe) -> [u32; CUDA_FORMS.len()] {
    let local = cuda_int8_local(weight, operands);
    [
        u32::from(cuda_gemm_fold(&weight.axes)),
        u32::from(cuda_int8(&weight.axes, operands)),
        // The GEMV reads a records layout as records (`gemv_records_group`,
        // `packets::Records`). Its launch keeps the blocks per SM that hold
        // its grid in one wave (`projection::GemvResidency`), so it takes no
        // tuned residency.
        u32::from(rows.records()),
        u32::from(local.is_some()),
        u32::from(local == Some(true)),
        // The int8 producer reads grid codes in entry order (a lane's eight
        // codes of a row are one entry: `GridPlanes::s8_half`), every other
        // weight's in slot order; a launch's int8 weights that share rows
        // share one order (`dense.seismic`, `routed.seismic`).
        u32::from(matches!(
            weight.axes.coding.codes(),
            ValueCodes::Grid(_) | ValueCodes::Trellis(_)
        )),
    ]
}

/// Whether `code * scale` (unbiased) is represented bit-for-bit exactly in
/// both BF16 and F16: E2M1 codes (2-bit significand, [0.5, 6], stored as
/// doubled table values with `code_exponent == -1`) under UE4M3 scales
/// (4-bit significand, [2^-9, 448]) produce <= 6-bit significands in
/// [2^-10, 2688], exact normal values in both BF16 and F16.
fn exact_in_half_operand(axes: &registry::DecodeAxes, profile: &Profile) -> bool {
    profile.map == ValueMap::Table
        && axes.low == 4
        && axes.high == 0
        && profile.code_exponent == -1
        && profile.local.bias == Bias::None
        && matches!(profile.local.scale, LocalScale::Stored(ScaleEncoding::UE4M3))
}

/// Whether CUDA's GEMM multiplies the weight's exact codes and applies each
/// group's coefficients to its F32 partial (`fold`), rather than rounding
/// each value to the operand type first.
///
/// The fold recipe requires groups that split a 32-code half (16 or 32
/// codes) and codes its producer reads as exact operand integers (`q` of at
/// most 8 bits, which BF16 and F16 hold). Of the weights it admits, the fold
/// is chosen for grid codes and for linear/table codes below 8 bits under
/// direct coefficients whose scaled weights would otherwise round in BF16 or
/// F16 (excluding `E2M1 × UE4M3`, which fits bit-for-bit in both).
fn cuda_gemm_fold(axes: &registry::DecodeAxes) -> bool {
    let profile = axes.profile();
    let admitted = integer_product(&profile, CUDA_FOLD);
    let chosen = match profile.map {
        ValueMap::Grid => true,
        ValueMap::Linear | ValueMap::Table => {
            matches!(profile.local.scale, LocalScale::Stored(_))
                && axes.low != 8
                && !exact_in_half_operand(axes, &profile)
        }
        // Floating codes are no operand integers of 8 bits; trellis has group 256.
        ValueMap::Float | ValueMap::Trellis => false,
    };
    admitted && chosen
}

/// Whether CUDA's GEMM folds representation `id`'s codes
/// (`cuda_gemm_fold`, its `GEMM_FOLD` form, [`values`]); false for storage
/// other than packed rows.
pub fn cuda_gemm_fold_of(id: RepresentationId) -> bool {
    values(BackendName::Cuda, id).is_some_and(|values| values[0] == 1)
}

/// Whether CUDA's int8 GEMM (`gemm_tile_s8`, a declaration's `INT8 = 1`)
/// takes the weight: it multiplies the weight's codes as s8 against the
/// activations it quantizes per 32 codes, one m16n8k32 MMA per 32 codes
/// into an exact int32 product, and folds each product under its group's
/// coefficients.
///
/// Its arithmetic requires integer codes of `i8`; groups of 16 codes (half
/// an MMA each) or of 32 and more (whole MMAs); and activations it
/// quantizes itself, so not a weight whose products take NVFP4 operand
/// rows, which its recipe defines (`OperandRecipe`).
///
/// Its producer delivers every packed-rows weight's codes as s8
/// (`packets::Packed::s8`, `packets::Records::s8`).
fn cuda_int8(axes: &registry::DecodeAxes, operands: OperandRecipe) -> bool {
    integer_product(&axes.profile(), CUDA_MMA) && operands == OperandRecipe::Rounded
}

/// Whether CUDA's int8 GEMM multiplies the weight's local scale codes into
/// its codes, and whether negated (`INT8_LOCAL`, `INT8_LOCAL_NEGATED`): each
/// 32-code half's exact product then folds under the upper factor alone, one
/// MMA per 32 codes whatever the local groups.
///
/// Its arithmetic requires the int8 GEMM's admission (`cuda_int8`); local
/// scales that are integer codes without a bias under the upper factor; local
/// groups of whole k16 steps, so each step's codes share one local code; and
/// every product of a code and a local code of `i8`, or every negated product.
///
/// Its producer multiplies the s8 codes of any code planes by a local code
/// (`packets::s8_times`) it reads from the scales plane
/// (`packets::Hier::staged_local`): the weights its declaration covers.
fn cuda_int8_local(weight: &Weight, operands: OperandRecipe) -> Option<bool> {
    let axes = &weight.axes;
    let profile = axes.profile();
    let LocalScale::Code(locals) = profile.local.scale else {
        return None;
    };
    let admitted = cuda_int8(axes, operands)
        && profile.integer_through_upper()
        && profile.local.bias == Bias::None
        && CUDA_LOCAL.suits(profile.local.group)
        && producers::covers(CUDA_INT8_LOCAL, weight);
    if !admitted {
        return None;
    }
    local_products(profile.codes, locals, Carrier::I8)
}

/// Metal's forms, in the order of [`METAL_FORMS`]: the token-packing GEMM
/// with its codes' entry and its operand's layout (`PACK`, `PACK_CENTRE`,
/// `PACK_OFFSET`, `PACK_RESIDUE`, `PACK_FOLDS`, `PACK_SUMS`; 0 where not
/// admitted), the int8 GEMM (`INT8`) and the matrix GEMV, by one of its three
/// products or none (`MATRIX_CODES`, `MATRIX_RUNS` with its operands' type,
/// `MATRIX_SYMMETRIC`; `MATRIX` whether one serves it, which a declaration
/// offers its batched rows as the alternative to). Each admits
/// the weight on any device; whether a device runs the form (tensor
/// operations) is the library's condition. One operand serves several weights of a declaration only
/// where their operand layout (`PACK_FOLDS`, `PACK_RESIDUE`, `PACK_SUMS`)
/// agrees. None of these forms execute explicit non-rounded activation recipes
/// (`OperandRecipe`), so they admit `OperandRecipe::Rounded` only.
fn metal_forms(weight: &Weight, operands: OperandRecipe) -> [u32; METAL_FORMS.len()] {
    let packing = metal_packing(weight, operands);
    let matrix = metal_matrix(weight, operands);
    [
        u32::from(packing.is_some()),
        packing.map_or(0, |packing| packing.centre),
        packing.map_or(0, |packing| packing.offset),
        packing.map_or(0, |packing| u32::from(packing.residue)),
        packing.map_or(0, |packing| packing.folds),
        packing.map_or(0, |packing| u32::from(packing.sums)),
        u32::from(metal_int8(weight, operands)),
        u32::from(matrix == Some(MetalMatrix::Codes)),
        match matrix {
            Some(MetalMatrix::Runs { halves }) => 1 + u32::from(halves),
            _ => 0,
        },
        u32::from(matrix == Some(MetalMatrix::Symmetric)),
        u32::from(matrix.is_some()),
    ]
}

/// Columns of a Metal packet, whose coefficient groups a decoder holds
/// (`packets::Direct::groups`, `packets::Hier::groups`): a `rows32` code
/// chunk.
const METAL_PACKET: u32 = registry::ROWS32_CHUNK as u32;

/// The runs of a `packet`-column block under coefficient groups of `group`
/// columns, each run one group's: the groups of a group shorter than the
/// block, else the whole block. A Metal packet's are two of 16 columns, else
/// one (the lanes layout's run granularity).
fn runs(group: u32, packet: u32) -> u32 {
    if group < packet { packet / group } else { 1 }
}

/// The entries of codes `codes` in a lanes layout: the fewest bits that hold
/// them centred, and the offset they enter at. Unsigned codes enter as
/// themselves, centred at half their range; signed codes at a power of two
/// holding their magnitudes, their centre. `None` for codes no entry of a
/// `u32` holds.
fn lane_entries(codes: Domain) -> Option<(u32, u32)> {
    if codes.least >= 0 {
        Some((u32::BITS - u32::try_from(codes.greatest).ok()?.leading_zeros(), 0))
    } else {
        let reach = u32::try_from((-codes.least).max(codes.greatest + 1)).ok()?;
        let centre = reach.next_power_of_two();
        Some((centre.trailing_zeros() + 1, centre))
    }
}

/// A weight's admission to Metal's token-packing GEMM (`PACK`,
/// `kernels/metal/lib/projection/packing.h`), which multiplies its codes
/// minus their centre against two tokens' packed operand and folds each
/// run's sums under the run's scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetalPacking {
    /// Runs a 32-column block: the coefficient groups of a packet.
    pub folds: u32,
    /// A code enters as its value + `offset`, an unsigned integer of the
    /// entry's width, centred at `centre`, half the entry's range.
    pub centre: u32,
    pub offset: u32,
    /// Whether the packed sums take residue bits beside their 16-bit fields:
    /// the entries are values of 8 bits, whose sums 16 bits a token do not
    /// hold at a useful gain.
    pub residue: bool,
    /// Whether each of a block's two runs folds a min term of its own: the
    /// operand then carries each run's code sums beside its scales, and the
    /// weight's factors are each run's scale and min term.
    pub sums: bool,
}

impl MetalPacking {
    /// The columns of one run, which share a scale: the packing bound holds
    /// one value per run (`packing_bound`).
    pub fn run(self) -> u32 {
        METAL_PACKET / self.folds
    }
}

/// Metal's token-packing admission of representation `id`
/// (`MetalPacking`), as its `PACK` forms value it ([`values`]); `None` for
/// storage other than packed rows, or which the form does not serve.
pub fn metal_packing_of(id: RepresentationId) -> Option<MetalPacking> {
    let values = values(BackendName::Metal, id)?;
    let [pack, centre, offset, residue, folds, sums, ..] = *<&[u32; METAL_FORMS.len()]>::try_from(values)
        .expect("Metal's forms are valued in the order of its names");
    (pack == 1).then_some(MetalPacking {
        folds,
        centre,
        offset,
        residue: residue == 1,
        sums: sums == 1,
    })
}

/// The token-packing GEMM (`packing_layout`, `packing_factors`).
///
/// Its arithmetic requires integer values whose coefficients fold per run
/// of a 32-column block: a factor per 256 columns over local codes, or
/// direct groups of whole runs in 256 columns. A block with a bias term,
/// (centre - offset) scale + bias, folds it per run, so a block of two runs
/// with one carries each run's code sums (`sums`). A power of two scaling
/// the values (E2M1's halves) is in the coefficients, which the decoder
/// folds it into.
///
/// Its producer packs a weight's lane codes (`producers::lanes`) as entries,
/// the values + `offset`, of the fewest bits that hold them centred as the
/// packing bound centres them (`packing_bound`): unsigned codes as
/// themselves, centred at half their range, and signed values at the
/// centre, a power of two holding their magnitudes. Entries below 8 bits pack
/// in runs of 32 or 16 columns (`packing_layout`), entries of 8 bits only as
/// bytes in runs of 32 (the residue bits' layout); local codes come from the
/// scales plane, which its declaration covers.
///
/// Only weights with rounded activations (`OperandRecipe::Rounded`) qualify;
/// packing transforms activations into integer packets rather than executing
/// an activation recipe.
fn metal_packing(weight: &Weight, operands: OperandRecipe) -> Option<MetalPacking> {
    if operands != OperandRecipe::Rounded {
        return None;
    }
    let profile = weight.axes.profile();
    let lanes = producers::lanes(METAL_PACK, weight)?;
    let (bits, offset) = lane_entries(profile.codes)?;
    // 7-bit signed values (`centre = 64`, e.g. `el4p3` `[-56, +56]`) leave only
    // ~4.9-bit activations in 16-bit packed sums without residue bits; promote
    // them to the 8-bit byte residue layout when the producer supports it.
    let (bits, offset) = if bits == 7 && lanes.enter_at(128, true) {
        (8, 128)
    } else {
        (bits, offset)
    };
    let folds = runs(profile.local.group, METAL_PACKET);
    let entries = (bits < 8 || folds == 1) && lanes.enter_at(offset, bits == 8);
    let centre = 1u32 << (bits - 1);
    let biased = profile.local.bias != Bias::None || centre != offset;
    let factors = match profile.upper {
        Some(upper) => upper.group == METAL_FACTOR_GROUP,
        None => METAL_FACTOR_GROUP % profile.local.group == 0,
    };
    (factors && entries).then_some(MetalPacking {
        folds,
        centre,
        offset,
        residue: bits == 8,
        sums: folds == 2 && biased,
    })
}

/// Metal's int8 GEMM (`int8_codes`, on tensor operations), whose operands
/// are the weight's codes as int8 in column order.
///
/// Its arithmetic requires integer codes of `i8` under groups of 32
/// columns (or halves of 16 columns whose products with local codes fit `i8`
/// without bias), not scaled by a power of two of their own: under a factor
/// per 256 columns of at most 16 bits over byte local codes (`u8` or `i8`),
/// so a factor times a local code or pre-folded product is exact in F32, or
/// under a stored scale per whole 32-column group without a bias.
///
/// Its producer (`METAL_INT8`) reads unsigned 4- or 5-bit codes with
/// unsigned local codes, 4-bit table or 3-bit offset codes with offset
/// local codes, or direct 2-/4-bit linear, 4-bit table, or 8-bit two's
/// complement codes. Only `OperandRecipe::Rounded` qualifies, as quantization
/// replaces activation rounding with integer scaling.
fn metal_int8(weight: &Weight, operands: OperandRecipe) -> bool {
    if operands != OperandRecipe::Rounded {
        return false;
    }
    let profile = weight.axes.profile();
    let codes = integer_product(&profile, METAL_TENSOR_INT8)
        && (profile.code_exponent == 0 || profile.upper.is_none());
    let coefficients = match (profile.upper, profile.local.scale, profile.local.bias) {
        (Some(upper), LocalScale::Code(locals), bias) => {
            METAL_INT8_LOCALS.exact(upper, locals)
                && (profile.local.group >= METAL_TENSOR_INT8.codes
                    || (bias == Bias::None && local_products(profile.codes, locals, Carrier::I8).is_some()))
        }
        (None, LocalScale::Stored(_), Bias::None) => profile.local.group >= METAL_TENSOR_INT8.codes,
        _ => false,
    };
    producers::covers(METAL_INT8, weight) && codes && coefficients
}

/// Whether the CPU's quantized dot (`weights::Format::dot_q8`, a
/// declaration's `INT8 = 1`) takes the weight: it multiplies activations
/// quantized to Q8 blocks (`quant::Q8Block`: i8 codes under a scale per
/// block, with their sums per 16 values) by the weight's values, packed
/// rows in exact integer products a packet at a time (AVX2 pair sums, VNNI
/// or SDOT) folded under each coefficient group's scale and bias, dense
/// rows in F32.
///
/// Its arithmetic requires, of packed rows, integer codes of `i8`, so that
/// every tier's products are exact (two products of an AVX2 pair sum are at
/// most 2 · 128 · 127, inside i16; non-negative codes enter the unsigned
/// byte products as themselves, others as magnitudes against sign-adjusted
/// activations); coefficient groups of 16 values (half a
/// packet) or of whole packets; and activations it quantizes itself, so not
/// a weight whose products take NVFP4 operand rows, which its recipe
/// defines (`OperandRecipe`).
///
/// Its producer reads the codes of every packed-rows decode
/// (`weights::Codes`) and widens the floating dense elements
/// (`weights::DenseRows`).
pub fn cpu_int8_of(id: RepresentationId) -> bool {
    values(BackendName::Cpu, id).is_some_and(|values| values[0] == 1)
}

/// The CPU's form values of a representation, in [`CPU_FORMS`] order.
fn cpu_forms(info: &RepresentationInfo) -> [u32; CPU_FORMS.len()] {
    let int8 = cpu_int8(info);
    [u32::from(int8), u32::from(int8 && cpu_int8_amx(info))]
}

/// Whether the CPU's tile products over the weight (`Weights::tile_q8`, the
/// quantized dot of several activation rows) take AMX tiles where the host
/// has them (`INT8_AMX`): sixteen weight rows a tile pair, each a byte tile
/// product of a strip's signed activation codes by unsigned weight bytes,
/// each code times its unit's scale code split as `8 high + low` so that
/// every product stays a byte, giving the same integers as the VNNI tiers.
/// A row range below sixteen rows, or the tail of one, runs the VNNI tier
/// inside the same call, so a declaration offers its sixteen-row block
/// (`ROWS = 16`) only where a weight it multiplies takes this form.
///
/// Its arithmetic requires, of the quantized dot's packed rows, linear
/// integer codes of at most five bits, none negative (`0 ..= 31`, unscaled
/// by a power of two of their own), under integer local scale codes of at
/// most six bits, none negative (`0 ..= 63`, three bits a part), and a
/// minimum code, where the group has one, of the same range; and units of
/// 16 or 32 values (a coefficient group of 16, else a 32-value packet).
/// Q4_K and Q5_K take it; Q3_K's signed scales and Q8_0's byte codes do
/// not.
pub fn cpu_int8_amx_of(id: RepresentationId) -> bool {
    values(BackendName::Cpu, id).is_some_and(|values| values[1] == 1)
}

/// [`cpu_int8_amx_of`]'s rule over the representation's registry record.
fn cpu_int8_amx(info: &RepresentationInfo) -> bool {
    let (registry::RepresentationKind::PackedRows(_), Some(axes)) = (&info.kind, registry::decode_axes(info.id)) else {
        return false;
    };
    let profile = axes.profile();
    let within = |domain: Domain, greatest: i32| 0 <= domain.least && domain.greatest <= greatest;
    let scales = matches!(profile.local.scale, LocalScale::Code(scales) if within(scales, 63));
    let minimums = match profile.local.bias {
        Bias::None => true,
        Bias::Minimum { codes, .. } => within(codes, 63),
        Bias::Stored | Bias::Signed { .. } => false,
    };
    let group = profile.local.group;
    profile.map == ValueMap::Linear
        && profile.code_exponent == 0
        && within(profile.codes, 31)
        && scales
        && minimums
        && (group == 16 || group % 32 == 0)
}

/// [`cpu_int8_of`]'s rule over the representation's registry record.
fn cpu_int8(info: &RepresentationInfo) -> bool {
    if info.operands != OperandRecipe::Rounded {
        return false;
    }
    match &info.kind {
        registry::RepresentationKind::Dense(dtype) => matches!(dtype, DType::F32 | DType::BF16 | DType::F16),
        _ => Weight::of(info).is_some_and(|weight| {
            integer_product(&weight.axes.profile(), CPU_PACKET) && producers::covers(CPU_INT8, &weight)
        }),
    }
}

/// The products of Metal's matrix GEMV (`matrix_form`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MetalMatrix {
    /// Unsigned codes under hierarchical coefficients with a minimum, an
    /// unsigned local scale code per 32 columns and factors per 256, where
    /// a code times a scale code stays below 2048, an exact F16 integer of
    /// the operand's 2^-24 (`matrix_codes`).
    Codes,
    /// Codes under hierarchical coefficients without a minimum, a local
    /// scale code per 16 or 32 columns and factors per 256, a code times a
    /// scale code an exact F32 integer, or, `halves`, below 2048, an exact
    /// F16 integer (`matrix_runs`, `MATRIX_RUNS` 2).
    Runs { halves: bool },
    /// Codes of `i8` under a direct scale per 32 columns or a multiple of
    /// them, with or without a stored bias, exact F16 integers
    /// (`matrix_symmetric`): a bias folds as itself times the activation
    /// rows' block sums.
    Symmetric,
}

/// The matrix GEMV product serving a weight.
///
/// Each product's arithmetic requires integer codes under its levels
/// (`MetalMatrix`), a power of two scaling them folded into their scales
/// (E2M1's halves, `packets::Direct`). Its producer takes
/// the weight's lane codes (`producers::lanes`): unsigned codes with plain
/// unsigned local codes of the scales plane (`Codes`), any lane codes with
/// local codes of the scales plane (`Runs`), or any lane codes
/// (`Symmetric`), as its declaration states. Admits `OperandRecipe::Rounded`
/// only, as matrix GEMV reads raw activations rather than recipe transforms.
fn metal_matrix(weight: &Weight, operands: OperandRecipe) -> Option<MetalMatrix> {
    if operands != OperandRecipe::Rounded {
        return None;
    }
    let profile = weight.axes.profile();
    let factors = profile.upper.is_some_and(|upper| upper.group == METAL_FACTOR_GROUP);
    let group = profile.local.group;
    match (profile.local.scale, profile.local.bias) {
        (LocalScale::Code(locals), Bias::Minimum { .. })
            if factors
                && METAL_CODES_STEP.suits(group)
                && producers::lanes(METAL_MATRIX_CODES, weight).is_some() =>
        {
            Carrier::F16.holds(products(profile.codes, locals)).then_some(MetalMatrix::Codes)
        }
        (LocalScale::Code(locals), Bias::None)
            if factors && METAL_RUNS_STEP.suits(group) && producers::lanes(METAL_MATRIX_RUNS, weight).is_some() =>
        {
            Some(MetalMatrix::Runs {
                halves: Carrier::F16.holds(products(profile.codes, locals)),
            })
        }
        (LocalScale::Stored(_), Bias::None | Bias::Stored)
            if integer_product(&profile, METAL_SYMMETRIC_STEP)
                && producers::lanes(METAL_MATRIX_SYMMETRIC, weight).is_some() =>
        {
            Some(MetalMatrix::Symmetric)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Main's (fd40956c1b) admission, its functions verbatim, which the
    /// forms table is held to (`forms_are_mains`) and the CUDA GEMM's
    /// declared shared bytes (`cuda_int8_layout_is_mains`).
    mod main {
        use super::super::*;

        const CUDA_FORMS: [&str; 7] =
            ["GEMM_FOLD", "INT8", "GEMV_RECORDS", "INT8_LOCAL", "INT8_LOCAL_NEGATED", "S8_ENTRIES", "INT8_SHARED"];

        pub(super) fn admitted(backend: BackendName, id: RepresentationId) -> Option<Vec<u32>> {
            let info = registry::representation_info(id);
            if backend == BackendName::Vulkan {
                return Some(vec![u32::from(vulkan_decoded(info)), vulkan_table(info)]);
            }
            if backend == BackendName::Cpu {
                return Some(cpu_forms(info).to_vec());
            }
            let (registry::RepresentationKind::PackedRows(rows), Some(weight)) = (&info.kind, Weight::of(info)) else {
                return None;
            };
            Some(match backend {
                BackendName::Cuda => cuda_forms(rows, &weight, info.operands).to_vec(),
                BackendName::Metal => metal_forms(&weight, info.operands).to_vec(),
                BackendName::Cpu | BackendName::Vulkan => Vec::new(),
            })
        }

        fn vulkan_decoded(info: &RepresentationInfo) -> bool {
            match &info.kind {
                registry::RepresentationKind::Dense(_) => true,
                _ => Weight::of(info).is_some_and(|weight| producers::covers(VULKAN_DECODED, &weight)),
            }
        }

        fn vulkan_table(info: &RepresentationInfo) -> u32 {
            let Some(weight) = Weight::of(info) else {
                return 0;
            };
            let words = match weight.axes.coding.codes() {
                ValueCodes::Grid(grid) => grid.grid.points.words(),
                ValueCodes::Trellis(trellis) => trellis.grid.points.words(),
                ValueCodes::Fields(CodeInterpretation::Table(codebook)) => codebook.values.len(),
                ValueCodes::Fields(_) | ValueCodes::E4m3 => 0,
            };
            u32::try_from(4 * words).expect("a table of u32 bytes")
        }

        fn cuda_forms(rows: &registry::PackedRowLayout, weight: &Weight, operands: OperandRecipe) -> [u32; CUDA_FORMS.len()] {
            let local = cuda_int8_local(weight, operands);
            [
                u32::from(cuda_gemm_fold(&weight.axes)),
                u32::from(cuda_int8(&weight.axes, operands)),
                u32::from(rows.records()),
                u32::from(local.is_some()),
                u32::from(local == Some(true)),
                u32::from(matches!(
            weight.axes.coding.codes(),
            ValueCodes::Grid(_) | ValueCodes::Trellis(_)
        )),
                cuda_int8_shared(rows, &weight.axes, operands),
            ]
        }

        fn cuda_int8_shared(rows: &registry::PackedRowLayout, axes: &registry::DecodeAxes, operands: OperandRecipe) -> u32 {
            if !cuda_int8(axes, operands) {
                return 0;
            }
            const STAGES: u64 = 2;
            const ROWS: u64 = 128;
            const WARPS: u64 = 8;
            let group = u64::from(rows.packet.group);
            let per = |plane: &registry::RowPlaneInfo, values: u64| (u64::from(plane.bytes_per_group) * values).div_ceil(group);
            let mut codes = 0;
            let mut words = 0;
            for plane in &rows.planes {
                match plane.content {
                    registry::RowPlaneContent::Codes { .. }
                    | registry::RowPlaneContent::Grids { .. }
                    | registry::RowPlaneContent::Trellis { .. }
                    | registry::RowPlaneContent::TrellisResidual { .. }
                    | registry::RowPlaneContent::GridHigh { .. } => codes += per(plane, 64),
                    registry::RowPlaneContent::Groups { .. }
                    | registry::RowPlaneContent::TileFactors { .. } => words += per(plane, 256).div_ceil(4),
                    registry::RowPlaneContent::Records { .. } => {
                        codes += per(plane, 64);
                        words += per(plane, 256).div_ceil(4);
                    }
                }
            }
            let profile = axes.profile();
            let groups = 64 / u64::from(profile.local.group.min(64));
            let single = profile.local.bias == Bias::None && matches!(profile.local.scale, LocalScale::Stored(_));
            let coefficient_row = (groups * if single { 1 } else { 2 } * 4).next_multiple_of(16);
            let stage = ROWS * 96 + 8 * 16 * codes;
            let records = ROWS * (4 * words).next_multiple_of(16);
            let bytes = STAGES * stage + 2 * records + WARPS * 16 * coefficient_row;
            u32::try_from(bytes).expect("a layout of under 4 GiB")
        }

        fn cuda_gemm_fold(axes: &registry::DecodeAxes) -> bool {
            let profile = axes.profile();
            let admitted = matches!(profile.local.group, 16 | 32) && profile.codes.fits_i8();
            let exact_half = profile.map == ValueMap::Table
                && axes.low == 4
                && axes.high == 0
                && profile.code_exponent == -1
                && profile.local.bias == Bias::None
                && matches!(profile.local.scale, LocalScale::Stored(ScaleEncoding::UE4M3));
            let chosen = match profile.map {
                ValueMap::Grid => true,
                ValueMap::Linear | ValueMap::Table => {
                    matches!(profile.local.scale, LocalScale::Stored(_)) && axes.low != 8 && !exact_half
                }
                ValueMap::Float | ValueMap::Trellis => false,
            };
            admitted && chosen
        }

        fn cuda_int8(axes: &registry::DecodeAxes, operands: OperandRecipe) -> bool {
            let profile = axes.profile();
            let group = profile.local.group;
            profile.codes.fits_i8() && (group == 16 || group >= 32) && operands == OperandRecipe::Rounded
        }

        fn cuda_int8_local(weight: &Weight, operands: OperandRecipe) -> Option<bool> {
            let axes = &weight.axes;
            let profile = axes.profile();
            let LocalScale::Code(locals) = profile.local.scale else {
                return None;
            };
            let admitted = cuda_int8(axes, operands)
                && profile.integer_through_upper()
                && profile.local.bias == Bias::None
                && profile.local.group % 16 == 0
                && producers::covers(CUDA_INT8_LOCAL, weight);
            if !admitted {
                return None;
            }
            let codes = profile.codes;
            let products = [
                codes.least * locals.least,
                codes.least * locals.greatest,
                codes.greatest * locals.least,
                codes.greatest * locals.greatest,
            ];
            let least = products.into_iter().min().expect("four products");
            let greatest = products.into_iter().max().expect("four products");
            let fits = |least, greatest| Domain { least, greatest }.fits_i8();
            if fits(least, greatest) {
                Some(false)
            } else {
                fits(-greatest, -least).then_some(true)
            }
        }

        fn metal_forms(weight: &Weight, operands: OperandRecipe) -> [u32; METAL_FORMS.len()] {
            let packing = metal_packing(weight, operands);
            let matrix = metal_matrix(weight, operands);
            [
                u32::from(packing.is_some()),
                packing.map_or(0, |packing| packing.centre),
                packing.map_or(0, |packing| packing.offset),
                packing.map_or(0, |packing| u32::from(packing.residue)),
                packing.map_or(0, |packing| packing.folds),
                packing.map_or(0, |packing| u32::from(packing.sums)),
                u32::from(metal_int8(weight, operands)),
                u32::from(matrix == Some(MetalMatrix::Codes)),
                match matrix {
                    Some(MetalMatrix::Runs { halves }) => 1 + u32::from(halves),
                    _ => 0,
                },
                u32::from(matrix == Some(MetalMatrix::Symmetric)),
                u32::from(matrix.is_some()),
            ]
        }

        const METAL_PACKET: u32 = registry::ROWS32_CHUNK as u32;

        fn metal_packet_groups(profile: &Profile) -> u32 {
            let group = profile.local.group;
            if group < METAL_PACKET { METAL_PACKET / group } else { 1 }
        }

        fn metal_packing(weight: &Weight, operands: OperandRecipe) -> Option<MetalPacking> {
            if operands != OperandRecipe::Rounded {
                return None;
            }
            let profile = weight.axes.profile();
            let lanes = producers::lanes(METAL_PACK, weight)?;
            let (bits, offset) = if profile.codes.least >= 0 {
                (
                    u32::BITS - u32::try_from(profile.codes.greatest).ok()?.leading_zeros(),
                    0,
                )
            } else {
                let reach = u32::try_from((-profile.codes.least).max(profile.codes.greatest + 1)).ok()?;
                let centre = reach.next_power_of_two();
                (centre.trailing_zeros() + 1, centre)
            };
            let (bits, offset) = if bits == 7 && lanes.enter_at(128, true) {
                (8, 128)
            } else {
                (bits, offset)
            };
            let folds = metal_packet_groups(&profile);
            let entries = (bits < 8 || folds == 1) && lanes.enter_at(offset, bits == 8);
            let centre = 1u32 << (bits - 1);
            let biased = profile.local.bias != Bias::None || centre != offset;
            let factors = match profile.upper {
                Some(upper) => upper.group == 256,
                None => 256 % profile.local.group == 0,
            };
            (factors && entries).then_some(MetalPacking {
                folds,
                centre,
                offset,
                residue: bits == 8,
                sums: folds == 2 && biased,
            })
        }

        fn metal_int8(weight: &Weight, operands: OperandRecipe) -> bool {
            if operands != OperandRecipe::Rounded {
                return false;
            }
            let profile = weight.axes.profile();
            let codes = profile.codes.fits_i8()
                && (profile.code_exponent == 0 || profile.upper.is_none())
                && (profile.local.group == 16
                    || (profile.local.group >= 32 && profile.local.group % 32 == 0));
            let coefficients = match (profile.upper, profile.local.scale, profile.local.bias) {
                (Some(upper), LocalScale::Code(locals), bias) => {
                    let narrow = upper.factor != registry::ScaleEncoding::F32;
                    let byte = (0 <= locals.least && locals.greatest <= i32::from(u8::MAX)) || locals.fits_i8();
                    let group = profile.local.group >= 32
                        || (bias == Bias::None && local_products(profile.codes, locals, Carrier::I8).is_some());
                    upper.group == 256 && narrow && byte && group
                }
                (None, LocalScale::Stored(_), Bias::None) => profile.local.group >= 32,
                _ => false,
            };
            producers::covers(METAL_INT8, weight) && codes && coefficients
        }

        fn cpu_forms(info: &RepresentationInfo) -> [u32; CPU_FORMS.len()] {
            let int8 = cpu_int8(info);
            [u32::from(int8), u32::from(int8 && cpu_int8_amx(info))]
        }

        fn cpu_int8_amx(info: &RepresentationInfo) -> bool {
            let (registry::RepresentationKind::PackedRows(_), Some(axes)) = (&info.kind, registry::decode_axes(info.id)) else {
                return false;
            };
            let profile = axes.profile();
            let within = |domain: Domain, greatest: i32| 0 <= domain.least && domain.greatest <= greatest;
            let scales = matches!(profile.local.scale, LocalScale::Code(scales) if within(scales, 63));
            let minimums = match profile.local.bias {
                Bias::None => true,
                Bias::Minimum { codes, .. } => within(codes, 63),
                Bias::Stored | Bias::Signed { .. } => false,
            };
            let group = profile.local.group;
            profile.map == ValueMap::Linear
                && profile.code_exponent == 0
                && within(profile.codes, 31)
                && scales
                && minimums
                && (group == 16 || group % 32 == 0)
        }

        fn cpu_int8(info: &RepresentationInfo) -> bool {
            if info.operands != OperandRecipe::Rounded {
                return false;
            }
            match (&info.kind, registry::decode_axes(info.id)) {
                (registry::RepresentationKind::Dense(dtype), _) => matches!(dtype, DType::F32 | DType::BF16 | DType::F16),
                (registry::RepresentationKind::PackedRows(_), Some(axes)) => {
                    let profile = axes.profile();
                    let group = profile.local.group;
                    profile.codes.fits_i8() && (group == 16 || group % 32 == 0)
                }
                _ => false,
            }
        }

        fn metal_matrix(weight: &Weight, operands: OperandRecipe) -> Option<MetalMatrix> {
            if operands != OperandRecipe::Rounded {
                return None;
            }
            let profile = weight.axes.profile();
            let factors = profile.upper.is_some_and(|upper| upper.group == 256);
            match (profile.local.group, profile.local.scale, profile.local.bias) {
                (32, LocalScale::Code(locals), Bias::Minimum { .. })
                    if factors && producers::lanes(METAL_MATRIX_CODES, weight).is_some() =>
                {
                    (profile.codes.greatest * locals.greatest < 2048).then_some(MetalMatrix::Codes)
                }
                (16 | 32, LocalScale::Code(locals), Bias::None)
                    if factors && producers::lanes(METAL_MATRIX_RUNS, weight).is_some() =>
                {
                    let magnitude = |least: i32, greatest: i32| least.abs().max(greatest.abs());
                    let product = magnitude(profile.codes.least, profile.codes.greatest)
                        * magnitude(locals.least, locals.greatest);
                    Some(MetalMatrix::Runs {
                        halves: product < 2048,
                    })
                }
                (group, LocalScale::Stored(_), Bias::None | Bias::Stored)
                    if group % 32 == 0
                        && profile.codes.fits_i8()
                        && producers::lanes(METAL_MATRIX_SYMMETRIC, weight).is_some() =>
                {
                    Some(MetalMatrix::Symmetric)
                }
                _ => None,
            }
        }
        /// Main's `INT8_SHARED` of a representation: 0 for storage other
        /// than packed rows.
        pub(super) fn cuda_int8_shared_of(info: &RepresentationInfo) -> u32 {
            match (&info.kind, Weight::of(info)) {
                (registry::RepresentationKind::PackedRows(rows), Some(weight)) => {
                    cuda_int8_shared(rows, &weight.axes, info.operands)
                }
                _ => 0,
            }
        }
    }

    /// Every backend's form values of every representation are main's, but
    /// CUDA's `INT8_SHARED`, which the int8 GEMM's declaration states
    /// (`cuda_int8_layout_is_mains`).
    #[test]
    fn forms_are_mains() {
        for backend in BackendName::ALL {
            for info in registry::representations() {
                let mut expected = main::admitted(backend, info.id);
                if let (BackendName::Cuda, Some(forms)) = (backend, &mut expected) {
                    // `INT8_SHARED`, main's last CUDA form.
                    forms.pop();
                }
                assert_eq!(values(backend, info.id).map(<[u32]>::to_vec), expected, "{} {}", backend.as_str(), info.name);
            }
        }
    }

    /// The bytes CUDA's int8 GEMM declares at two blocks an SM
    /// (`dense.seismic`'s `INT8_LAYOUT`, a single weight's) are main's
    /// `INT8_SHARED` of every representation.
    #[test]
    fn cuda_int8_layout_is_mains() {
        let module = crate::analysis::tests::kernels();
        let entry = module.entries().iter().find(|entry| entry.name == "dense_output").expect("the entry");
        let native = module.native_implementation(entry.id, BackendName::Cuda).expect("a CUDA native");
        let gemm = native
            .launches
            .iter()
            .position(|launch| launch.kernel == "dense_output_gemm")
            .expect("the large-band GEMM");
        let activation = registry::representation("bf16").expect("bf16");
        let on_device = native.at_device(&crate::device::BackendFloor(BackendName::Cuda));
        for info in registry::representations() {
            let bound = on_device
                .at_elements(&crate::entry::ElementBindings::new().bind("A", activation).bind("DW", info.id))
                .expect("the weight forms");
            let bytes = bound.launches[gemm]
                .shared_bytes
                .evaluate(&|dim: &str| (dim == "H").then_some(256), &|name: &str| match name {
                    "BLOCKS" => Some(2),
                    "INT8" => Some(1),
                    _ => None,
                })
                .expect("the layout evaluates");
            let expected = match info.kind {
                registry::RepresentationKind::Dense(dtype) => {
                    if dtype.bytes() < 4 {
                        2 * (64 * 128 + 128 * 128)
                    } else {
                        2 * 128 * 144
                    }
                }
                _ => u64::from(main::cuda_int8_shared_of(info)),
            };
            assert_eq!(bytes, expected, "{}", info.name);
        }
    }

    /// Whether packed-rows storage `id`'s value codes are all integers of
    /// `i8`, which an int8 form multiplies (mxfp8g32's E4M3 codes are not).
    fn codes_fit_i8(id: crate::ids::RepresentationId) -> bool {
        registry::decode_axes(id).is_some_and(|axes| axes.profile().codes.fits_i8())
    }

    /// CUDA's int8 GEMM multiplies local scale codes into the codes of q3k's
    /// packed rows alone, negated: its codes and local codes ([-4, 3] and
    /// [-32, 31]) have products in [-124, 128], negated within `i8`; no other
    /// representation's products, or its bias, allow it.
    #[test]
    fn cuda_int8_local_is_q3k_negated() {
        let local = Form::named(BackendName::Cuda, "INT8_LOCAL").unwrap();
        let negated = Form::named(BackendName::Cuda, "INT8_LOCAL_NEGATED").unwrap();
        for info in registry::representations() {
            let packed = matches!(info.kind, registry::RepresentationKind::PackedRows(_));
            let expected = u32::from(packed && info.representation == "q3k");
            assert_eq!((local.of(info.id), negated.of(info.id)), (expected, expected), "{}", info.name);
        }
    }

    /// The CPU's quantized dot admission of every representation: main's
    /// projections quantized their activations for every weight with a CPU
    /// component, the floating dense elements and every packed-rows decode,
    /// except one whose products take NVFP4 operand rows, whose quantized
    /// rows they dropped for the F32 dot (`projection::project_arithmetic`),
    /// and one whose codes do not fit `i8` (none main had), which takes the
    /// F32 dot too.
    #[test]
    fn cpu_int8_is_mains() {
        let admitted = [
            "f32",
            "bf16",
            "f16",
            "q4k@rows16",
            "q5k@rows16",
            "q6k@rows16",
            "q8g32s@rows16",
            "q4g32s@rows16",
            "iq4g32s@rows16",
            "q5g32s@rows16",
            "q5g32@rows16",
            "mxfp4g32@rows16",
            "nvfp4g16@rows16",
            "iq2xs@rows16",
            "iq3xxs@rows16",
            "iq2xxs@rows16",
            "q4g32@rows16",
            "q2k@rows16",
            "q2g256@rows16",
            "q2g64@rows16",
            "q1g128@rows16",
            "iq2s@rows16",
            "iq1s@rows16",
            "iq1m@rows16",
            "q3k@rows16",
            "iq4xs@rows16",
            "iq3s@rows16",
            "q4k@rows8",
        ];
        let excluded = [
            "nvfp4g16a4@rows16",
            "nvfp4g16a4f@rows16",
            "mxfp8g32@rows16",
            "mxfp8g32a8@rows16",
        ];
        let int8 = Form::named(BackendName::Cpu, "INT8").unwrap();
        let expected = admitted.map(|name| (name, 1)).into_iter().chain(excluded.map(|name| (name, 0)));
        for (name, value) in expected {
            let id = registry::representation(name).unwrap_or_else(|| panic!("{name}"));
            assert_eq!(int8.of(id), value, "{name}");
        }
        for info in registry::representations() {
            let main = match info.kind {
                registry::RepresentationKind::Dense(dtype) => matches!(dtype, DType::F32 | DType::BF16 | DType::F16),
                registry::RepresentationKind::PackedRows(_) => {
                    info.operands == OperandRecipe::Rounded && codes_fit_i8(info.id)
                }
                _ => false,
            };
            assert_eq!(int8.of(info.id), u32::from(main), "{}", info.name);
        }
    }

    /// The AMX tile products take the K-quants of unsigned codes under
    /// unsigned six-bit scales, and nothing the quantized dot does not.
    #[test]
    fn cpu_int8_amx_takes_unsigned_k_quants() {
        let amx = Form::named(BackendName::Cpu, "INT8_AMX").unwrap();
        for (name, value) in [
            ("q4k@rows16", 1),
            ("q5k@rows16", 1),
            ("q4k@rows8", 1),
            ("q3k@rows16", 0),
            ("q6k@rows16", 0),
            ("q8g32s@rows16", 0),
            ("q4g32s@rows16", 0),
            ("f16", 0),
        ] {
            let id = registry::representation(name).unwrap_or_else(|| panic!("{name}"));
            assert_eq!(amx.of(id), value, "{name}");
        }
        let int8 = Form::named(BackendName::Cpu, "INT8").unwrap();
        for info in registry::representations() {
            assert!(amx.of(info.id) <= int8.of(info.id), "{}", info.name);
        }
    }

    /// The host's queries of a form read the table the forms are decided in
    /// once (`values`), and take what its rule decides of every
    /// representation of the registry.
    #[test]
    fn form_queries_are_their_rules() {
        for info in registry::representations() {
            let packed = matches!(info.kind, registry::RepresentationKind::PackedRows(_));
            let axes = registry::decode_axes(info.id);
            assert_eq!(
                metal_packing_of(info.id),
                Weight::of(info).and_then(|weight| metal_packing(&weight, info.operands)),
                "{}",
                info.name
            );
            assert_eq!(
                cuda_gemm_fold_of(info.id),
                packed && axes.as_ref().is_some_and(cuda_gemm_fold),
                "{}",
                info.name
            );
            assert_eq!(cpu_int8_of(info.id), cpu_int8(info), "{}", info.name);
            assert_eq!(cpu_int8_amx_of(info.id), cpu_int8(info) && cpu_int8_amx(info), "{}", info.name);
        }
    }

    /// Every backend's forms are its names, valued on Metal and CUDA for
    /// packed rows only and on the CPU and Vulkan for every representation.
    #[test]
    fn forms_are_named_by_their_backend() {
        for backend in BackendName::ALL {
            for info in registry::representations() {
                let forms = forms(backend, info.id);
                let valued = matches!(backend, BackendName::Cpu | BackendName::Vulkan)
                    || matches!(info.kind, registry::RepresentationKind::PackedRows(_));
                let named = forms.iter().map(|(name, _)| *name).collect::<Vec<_>>();
                assert_eq!(named, if valued { names(backend).to_vec() } else { Vec::new() }, "{}", info.name);
                for (name, value) in forms {
                    assert_eq!(Form::named(backend, name).unwrap().of(info.id), value, "{} {name}", info.name);
                }
            }
            assert_eq!(Form::named(backend, "INT9"), None);
        }
    }

    /// The operand layout Metal's library takes for every
    /// representation of the registry, as main's library read them from an
    /// admitted weight's decoder: the token-packing operand's runs a block,
    /// the coefficient groups of a packet (`packing_codes::folds`,
    /// `Packet::groups`), and int8 admission (`INT8`); 0 for weights not
    /// admitted.
    #[test]
    fn metal_operand_layouts_are_mains() {
        let name = |form| Form::named(BackendName::Metal, form).unwrap();
        let (pack, folds, int8) = (name("PACK"), name("PACK_FOLDS"), name("INT8"));
        for info in registry::representations() {
            let groups = registry::decode_axes(info.id).map_or(0, |axes| runs(axes.profile().local.group, METAL_PACKET));
            assert_eq!(folds.of(info.id), pack.of(info.id) * groups, "{}", info.name);
        }
        let expected = [
            ("q4k", 1, 1),
            ("q5k", 1, 1),
            ("iq4xs", 1, 1),
            ("q3k", 2, 1),
            ("q6k", 2, 0),
            ("q8g32s", 1, 1),
            ("q4g32s", 1, 1),
            ("q2g64", 1, 1),
            ("mxfp4g32", 1, 1),
            ("nvfp4g16", 2, 0),
            ("nvfp4g16a4", 0, 0),
            ("nvfp4g16a4f", 0, 0),
            ("mxfp8g32a8", 0, 0),
        ];
        let matrix = name("MATRIX");
        for (storage, runs, int8_ok) in expected {
            let id = registry::storage(storage, registry::Layout::Rows32).unwrap();
            assert_eq!((folds.of(id), int8.of(id)), (runs, int8_ok), "{storage}");
            if registry::representation_info(id).operands != OperandRecipe::Rounded {
                assert_eq!((pack.of(id), matrix.of(id), metal_packing_of(id)), (0, 0, None), "{storage}");
            }
        }
    }

    /// A grid weight's code planes are its entries' whole bytes (the low
    /// plane) and the rest (the high plane), in the bits the native ABI
    /// renders (`CODE_LOW_BITS`, `CODE_HIGH_BITS`, the decode axes' own) and
    /// the producers read (`AxisKey`): the units of Vulkan's grid patterns.
    #[test]
    fn grid_planes_are_an_entrys_whole_bytes_and_the_rest() {
        let mut grids = 0;
        for info in registry::representations() {
            let Some(axes) = registry::decode_axes(info.id) else { continue };
            let registry::ValueCodes::Grid(grid) = axes.coding.codes() else { continue };
            grids += 1;
            let bits = grid.entry_bits();
            assert_eq!((axes.low, axes.high), (bits / 8 * 8, bits % 8), "{}", info.name);
            let key = axes.axis_key();
            assert_eq!((key.low, key.high), (axes.low, axes.high), "{}", info.name);
        }
        assert!(grids > 0, "the registry has grid weights");
    }

    /// Vulkan's decoder reads every packed-rows weight of its resident layout
    /// (`rows16`), within its producers' requirements (`DECODED`, which every
    /// Vulkan native that binds a packed weight declares, `dense.seismic`).
    #[test]
    fn vulkan_decodes_every_rows16_weight() {
        let undecoded: Vec<&str> = registry::representations()
            .iter()
            .filter(|info| {
                matches!(&info.kind, registry::RepresentationKind::PackedRows(rows) if rows.layout == registry::Layout::Rows16)
            })
            .filter(|info| !vulkan_decoded(info))
            .map(|info| info.name)
            .collect();
        assert!(undecoded.is_empty(), "rows16 weights Vulkan's producers do not decode (`vulkan/producers.decl`): {undecoded:?}");
    }
}
