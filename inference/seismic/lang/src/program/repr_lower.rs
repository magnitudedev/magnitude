//! Declarative `repr` lowering engine (Seismic).
//!
//! Lowers parsed declarative [`ReprDecl`] ASTs into the exact descriptor types
//! consumed by `crate::registry::Tables::build()`:
//! - Dense scalar formats (`RepresentationKind::Dense`)
//! - Resident packed formats (`RepresentationKind::Packed`, `PackedPacketLayout`,
//!   `PlaneInfo`, `PlaneEncoding`, `DecodeRecipe`, `DecodeAxes`, `CodingAxes`,
//!   `OperandRecipe`)
//! - Physical row-tile layouts (`RepresentationKind::PackedRows`, `PackedRowLayout`,
//!   `RowGeometry`, `RowPlaneInfo`, `RowPlaneContent`, `RowPlaneRole` for
//!   `Rows16`, `Rows8`, `Mma16`, `Rows32`)
//! - External GGUF wire formats (`RepresentationKind::External`, `ExternalPacketLayout`,
//!   `GridPlanes`, `PacketRepackRecipe`, `PlaneRepackRecipe`, `RepackExpr`,
//!   `ConversionLayout`, `RepresentationConversion`)

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

use magnitude_ggml::tables;

use crate::external_tables::{RepackTable, TQ1_DIGITS};
use crate::ids::{RepresentationConversionId, RepresentationId};
use crate::registry::{
    code_planes, CoefficientLevel, ConversionLayout, ExternalPacketLayout, GridPlanes, Layout,
    PackedPacketLayout, PackedRowLayout, PacketRepackRecipe, PackingAxis, PlaneInfo,
    PlaneRepackRecipe, RepackExpr, RepresentationAccess, RepresentationConversion,
    RepresentationInfo, RepresentationKind, RowPlaneContent, RowPlaneInfo, Table, MMA_KBLOCK,
    ROWS32_CHUNK,
};
use crate::repr::{
    CodeInterpretation, CodeStorage, Coding, DecodeAxes, DecodeRecipe, FloatCodeFormat, GridCodes,
    GridSigns, LocalCodes, MinimumSign, OperandRecipe, PackingAxisRule, PlaneEncoding, PlaneField,
    Repr, Scales, GRID_VALUES, IQ1M_CODES, IQ1S_CODES, IQ2S_CODES, IQ2XS_CODES, IQ2XXS_CODES,
    IQ3S_CODES, IQ3XXS_CODES,
};
use crate::types::DType;

use super::ast::{
    BinaryOp, BitRouteExpr, Block, Expr, ExprKind, FnDecl, GridSignsAst, IndexArg, PackedElemType,
    Pat, PlaneScope, ReprDecl, ReprGridAst, ReprLayoutKind, ReprLutAst, ReprOperandKind,
    ReprPlaneAst, ReprWireAst, Stmt, TypeExpr, UnaryOp, WireGridPlanesAst,
};

/// Owned destination layout descriptor for a lowered external-to-resident conversion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoweredConversionLayout {
    Packet(PackedPacketLayout),
    Rows(PackedRowLayout),
}

impl LoweredConversionLayout {
    pub fn packet(&self) -> &PackedPacketLayout {
        match self {
            Self::Packet(packet) => packet,
            Self::Rows(rows) => &rows.packet,
        }
    }
}

/// Owned representation conversion descriptor lowered from a `wire` block.
///
/// Matches [`RepresentationConversion`] field-for-field; call
/// [`LoweredReprCatalog::into_representation_conversions`] once `representations`
/// are placed in static storage to obtain `&'static` layout references.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweredConversion {
    pub id: RepresentationConversionId,
    pub source: RepresentationId,
    pub source_name: &'static str,
    pub destination: RepresentationId,
    pub destination_name: &'static str,
    pub source_layout: ExternalPacketLayout,
    pub destination_layout: LoweredConversionLayout,
    pub recipe: PacketRepackRecipe,
}

/// Complete lowered representation catalog produced from declarative `repr` ASTs.
#[derive(Clone, Debug)]
pub struct LoweredReprCatalog {
    /// Lowered logical packed representation specs (`crate::repr::Repr`).
    pub(crate) reprs: Vec<Repr>,
    /// All lowered representations: dense, resident packed (`packet`), external
    /// wire formats (`External`), and physical row-tile layouts (`PackedRows`).
    pub representations: Vec<RepresentationInfo>,
    /// All exact conversions from external wire formats into resident packed and
    /// row-tile representations.
    pub conversions: Vec<LoweredConversion>,
    /// Lowered `DecodeAxes` per canonical logical packed representation name.
    pub decode_axes: BTreeMap<String, DecodeAxes>,
    /// Lowered F32 `DecodeRecipe` per canonical logical packed representation name.
    pub decode_recipes: BTreeMap<String, DecodeRecipe>,
}

impl LoweredReprCatalog {
    /// Look up a lowered representation by its unique storage name (e.g. `"q4k"`,
    /// `"q4k@rows16"`, `"nvfp4g16a4@mma16"`, `"gguf_q4_k"`).
    pub fn representation(&self, name: &str) -> Option<&RepresentationInfo> {
        self.representations.iter().find(|info| info.name == name)
    }

    /// Look up a lowered conversion by `(source_name, destination_name)`.
    pub fn conversion(&self, source: &str, destination: &str) -> Option<&LoweredConversion> {
        self.conversions
            .iter()
            .find(|c| c.source_name == source && c.destination_name == destination)
    }

    /// Look up `DecodeAxes` for a logical packed representation name.
    pub fn decode_axes(&self, repr_name: &str) -> Option<&DecodeAxes> {
        self.decode_axes.get(repr_name)
    }

    /// Look up F32 `DecodeRecipe` for a logical packed representation name.
    pub fn decode_recipe(&self, repr_name: &str) -> Option<&DecodeRecipe> {
        self.decode_recipes.get(repr_name)
    }

    /// Bind lowered conversions to a static slice of [`RepresentationInfo`]
    /// (matching `self.representations`), producing registry [`RepresentationConversion`]s.
    pub fn to_representation_conversions(
        &self,
        static_reprs: &'static [RepresentationInfo],
    ) -> Result<Vec<RepresentationConversion>, String> {
        let mut out = Vec::with_capacity(self.conversions.len());
        for conv in &self.conversions {
            let source_info = static_reprs
                .iter()
                .find(|r| r.name == conv.source_name)
                .ok_or_else(|| {
                    format!(
                        "static representations missing external source `{}`",
                        conv.source_name
                    )
                })?;
            let RepresentationKind::External(source_layout) = &source_info.kind else {
                return Err(format!(
                    "conversion source `{}` is not External storage",
                    conv.source_name
                ));
            };
            let dest_info = static_reprs
                .iter()
                .find(|r| r.name == conv.destination_name)
                .ok_or_else(|| {
                    format!(
                        "static representations missing destination `{}`",
                        conv.destination_name
                    )
                })?;
            let destination_layout = ConversionLayout::of(&dest_info.kind).ok_or_else(|| {
                format!(
                    "conversion destination `{}` is not packed storage",
                    conv.destination_name
                )
            })?;
            out.push(RepresentationConversion {
                id: conv.id,
                source: source_info.id,
                destination: dest_info.id,
                source_layout,
                destination_layout,
                recipe: conv.recipe.clone(),
            });
        }
        Ok(out)
    }
}

/// Lower declarative `repr` AST declarations into a complete [`LoweredReprCatalog`].
pub fn lower_repr_decls(decls: &[ReprDecl]) -> Result<LoweredReprCatalog, String> {
    let mut representations = Vec::new();
    let mut decode_axes = BTreeMap::new();
    let mut decode_recipes = BTreeMap::new();

    // Pending packed declarations for phased emission (dense -> packed -> external -> rows -> conversions),
    // matching `Tables::build()` ordering cleanly.
    struct LoweredPackedDecl<'a> {
        decl: &'a ReprDecl,
        repr: Repr,
        layouts: Vec<Layout>,
    }

    let mut packed_decls: Vec<LoweredPackedDecl<'_>> = Vec::new();

    // Pass 1: Classify dense vs packed declarations and emit Dense entries.
    for decl in decls {
        if let Some(dtype) = try_lower_dense(decl)? {
            let name = intern_str(dtype.name());
            let id = make_repr_id(name, representations.len());
            representations.push(RepresentationInfo {
                id,
                name,
                representation: name,
                layout: Layout::Packet,
                kind: RepresentationKind::Dense(dtype),
                decoded: dtype,
                access: RepresentationAccess::ReadWrite,
                operands: OperandRecipe::Rounded,
            });
        } else {
            let (repr, layouts) = lower_packed_decl(decl)?;
            packed_decls.push(LoweredPackedDecl {
                decl,
                repr,
                layouts,
            });
        }
    }

    // Canonical registry order for built-in packed reprs and external GGUF wires.
    // Custom/user-defined reprs and wires sort stably after built-ins in declaration order.
    const CANONICAL_PACKED_ORDER: &[&str] = &[
        "q4g64",
        "q4g32",
        "q4k",
        "q5k",
        "q6k",
        "q8g32s",
        "q8g32",
        "nvfp4_e2m1_block16",
        "q4g32s",
        "iq4g32s",
        "mxfp4g32",
        "mxfp8g32",
        "fp8g128",
        "nvfp4g16",
        "q5g32s",
        "q5g32",
        "iq2xs",
        "iq3xxs",
        "iq2xxs",
        "q2k",
        "q2g256",
        "q2g64",
        "q1g128",
        "iq2s",
        "iq1s",
        "iq1m",
        "q3k",
        "iq4xs",
        "iq3s",
    ];
    const CANONICAL_WIRE_ORDER: &[&str] = &[
        "gguf_q3_k",
        "gguf_iq3_s",
        "gguf_q4_k",
        "gguf_q5_k",
        "gguf_q6_k",
        "gguf_q8_0",
        "gguf_iq4_nl",
        "gguf_iq4_xs",
        "gguf_q4_0",
        "gguf_q5_0",
        "gguf_q5_1",
        "gguf_mxfp4",
        "gguf_nvfp4",
        "gguf_iq2_xs",
        "gguf_iq3_xxs",
        "gguf_iq2_xxs",
        "gguf_q4_1",
        "gguf_q2_k",
        "gguf_tq2_0",
        "gguf_q1_0",
        "gguf_q2_0",
        "gguf_iq2_s",
        "gguf_iq1_s",
        "gguf_iq1_m",
        "gguf_tq1_0",
        "gguf_f8_e4m3_e8m0_1x32",
        "gguf_f8_e4m3_e8m0_32x32",
        "gguf_f8_e4m3_f32_128x128",
    ];

    packed_decls.sort_by_key(|item| {
        CANONICAL_PACKED_ORDER
            .iter()
            .position(|&name| name == item.repr.name)
            .unwrap_or(usize::MAX)
    });

    // Pass 2: Emit resident `Layout::Packet` representations and decode metadata.
    for item in &packed_decls {
        let packet_layout = build_packed_layout(&item.repr)?;
        let axes = item.repr.decode_axes();
        let recipe = item.repr.decode_recipe_to(DType::F32);
        decode_axes.insert(item.repr.name.to_owned(), axes);
        decode_recipes.insert(item.repr.name.to_owned(), recipe);

        if item.layouts.contains(&Layout::Packet) {
            for &operands in item.repr.operands {
                let name = make_element_name(item.repr.name, operands, Layout::Packet);
                let id = make_repr_id(name, representations.len());
                representations.push(RepresentationInfo {
                    id,
                    name,
                    representation: item.repr.name,
                    layout: Layout::Packet,
                    kind: RepresentationKind::Packed(packet_layout.clone()),
                    decoded: DType::F32,
                    access: RepresentationAccess::ReadOnly,
                    operands,
                });
            }
        }
    }

    // Pass 3: Emit External wire representations (in canonical wire order).
    struct PendingWire<'a> {
        wire: &'a ReprWireAst,
        source_name: &'static str,
        source_id: RepresentationId,
        source_layout: ExternalPacketLayout,
        resident_idx: usize,
    }
    let mut wire_specs: Vec<(&ReprWireAst, usize)> = Vec::new();
    for (idx, item) in packed_decls.iter().enumerate() {
        for wire in &item.decl.wires {
            wire_specs.push((wire, idx));
        }
    }
    wire_specs.sort_by_key(|(wire, _)| {
        CANONICAL_WIRE_ORDER
            .iter()
            .position(|&name| name == wire.name.as_str())
            .unwrap_or(usize::MAX)
    });

    let mut pending_wires: Vec<PendingWire<'_>> = Vec::with_capacity(wire_specs.len());
    for (wire, idx) in wire_specs {
        let item = &packed_decls[idx];
        let packet_layout = build_packed_layout(&item.repr)?;
        let source_name = intern_str(&wire.name);
        let source_layout = build_external_layout(wire, &item.repr, &packet_layout)?;
        let source_id = make_repr_id(source_name, representations.len());
        representations.push(RepresentationInfo {
            id: source_id,
            name: source_name,
            representation: source_name,
            layout: Layout::Packet,
            kind: RepresentationKind::External(source_layout.clone()),
            decoded: DType::F32,
            access: RepresentationAccess::ConversionSource,
            operands: OperandRecipe::Rounded,
        });
        pending_wires.push(PendingWire {
            wire,
            source_name,
            source_id,
            source_layout,
            resident_idx: idx,
        });
    }

    // Pass 4: Emit physical row-tile layouts (`Rows16`, `Rows8`, `Mma16`, `Rows32`).
    // Order by first wire appearance (matching registry resident import order),
    // followed by any wire-less packed reprs that explicitly declare row layouts.
    let mut row_order: Vec<usize> = Vec::new();
    for pw in &pending_wires {
        if !row_order.contains(&pw.resident_idx) {
            row_order.push(pw.resident_idx);
        }
    }
    for idx in 0..packed_decls.len() {
        if !row_order.contains(&idx) {
            row_order.push(idx);
        }
    }
    for idx in row_order {
        let item = &packed_decls[idx];
        for &layout in &item.layouts {
            if layout == Layout::Packet {
                continue;
            }
            for &operands in item.repr.operands {
                let name = make_element_name(item.repr.name, operands, layout);
                let id = make_repr_id(name, representations.len());
                let row = build_row_layout(&item.repr, layout, operands)?;
                representations.push(RepresentationInfo {
                    id,
                    name,
                    representation: item.repr.name,
                    layout,
                    kind: RepresentationKind::PackedRows(row),
                    decoded: DType::F32,
                    access: RepresentationAccess::ReadOnly,
                    operands,
                });
            }
        }
    }

    // Pass 5: Emit exact conversions from each external wire into every resident
    // storage form (Packet + PackedRows, across all operand recipes) of its repr.
    let mut conversions = Vec::new();
    for pw in &pending_wires {
        let resident = &packed_decls[pw.resident_idx].repr;
        for dest in representations
            .iter()
            .filter(|r| r.representation == resident.name)
        {
            let dest_layout = match &dest.kind {
                RepresentationKind::Packed(packet) => {
                    LoweredConversionLayout::Packet(packet.clone())
                }
                RepresentationKind::PackedRows(rows) => LoweredConversionLayout::Rows(rows.clone()),
                RepresentationKind::Dense(_) | RepresentationKind::External(_) => continue,
            };
            let recipe = build_repack_recipe(pw.wire, resident, dest_layout.packet())?;
            validate_repack_recipe(&pw.source_layout, dest_layout.packet(), &recipe)?;
            let id = make_conversion_id(pw.source_name, dest.name, conversions.len());
            conversions.push(LoweredConversion {
                id,
                source: pw.source_id,
                source_name: pw.source_name,
                destination: dest.id,
                destination_name: dest.name,
                source_layout: pw.source_layout.clone(),
                destination_layout: dest_layout,
                recipe,
            });
        }
    }

    let reprs = packed_decls.into_iter().map(|item| item.repr).collect();

    Ok(LoweredReprCatalog {
        reprs,
        representations,
        conversions,
        decode_axes,
        decode_recipes,
    })
}

// ===========================================================================
// Interning & Registry ID Helpers
// ===========================================================================

fn intern_str(s: &str) -> &'static str {
    static STRINGS: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    let mut set = STRINGS
        .get_or_init(Default::default)
        .lock()
        .expect("repr_lower string interner lock");
    if let Some(&existing) = set.get(s) {
        return existing;
    }
    let leaked: &'static str = Box::leak(s.to_owned().into_boxed_str());
    set.insert(leaked);
    leaked
}

fn intern_operands(ops: Vec<OperandRecipe>) -> &'static [OperandRecipe] {
    static CANONICAL_ROUNDED: &[OperandRecipe] = &[OperandRecipe::Rounded];
    static CANONICAL_MXFP8: &[OperandRecipe] = &[OperandRecipe::Rounded, OperandRecipe::Mxfp8Rows];
    static CANONICAL_NVFP4: &[OperandRecipe] = &[
        OperandRecipe::Rounded,
        OperandRecipe::Nvfp4Rows,
        OperandRecipe::Nvfp4FourOverSixMae,
    ];
    if ops.as_slice() == CANONICAL_ROUNDED {
        return CANONICAL_ROUNDED;
    }
    if ops.as_slice() == CANONICAL_MXFP8 {
        return CANONICAL_MXFP8;
    }
    if ops.as_slice() == CANONICAL_NVFP4 {
        return CANONICAL_NVFP4;
    }
    static CUSTOM: OnceLock<Mutex<Vec<&'static [OperandRecipe]>>> = OnceLock::new();
    let mut pool = CUSTOM
        .get_or_init(Default::default)
        .lock()
        .expect("repr_lower operands interner lock");
    if let Some(&existing) = pool.iter().find(|s| **s == ops.as_slice()) {
        return existing;
    }
    let leaked: &'static [OperandRecipe] = Box::leak(ops.into_boxed_slice());
    pool.push(leaked);
    leaked
}

fn intern_grid_codes(codes: GridCodes) -> &'static GridCodes {
    const CANONICAL: [&GridCodes; 7] = [
        &IQ2XS_CODES,
        &IQ3XXS_CODES,
        &IQ2XXS_CODES,
        &IQ2S_CODES,
        &IQ1S_CODES,
        &IQ1M_CODES,
        &IQ3S_CODES,
    ];
    for &c in &CANONICAL {
        if *c == codes {
            return c;
        }
    }
    static CUSTOM: OnceLock<Mutex<Vec<&'static GridCodes>>> = OnceLock::new();
    let mut pool = CUSTOM
        .get_or_init(Default::default)
        .lock()
        .expect("repr_lower grid interner lock");
    if let Some(&existing) = pool.iter().find(|g| ***g == codes) {
        return existing;
    }
    let leaked: &'static GridCodes = Box::leak(Box::new(codes));
    pool.push(leaked);
    leaked
}

fn make_repr_id(name: &str, position: usize) -> RepresentationId {
    let key = Table::Representation.key(name);
    let pos = u32::try_from(position).expect("lowered representation table fits u32");
    RepresentationId::new(key, pos)
}

fn make_conversion_id(
    source: &str,
    destination: &str,
    position: usize,
) -> RepresentationConversionId {
    let key = Table::RepresentationConversion.key(&format!("{source}->{destination}"));
    let pos = u32::try_from(position).expect("lowered conversion table fits u32");
    RepresentationConversionId::new(key, pos)
}

fn make_element_name(
    representation: &str,
    operands: OperandRecipe,
    layout: Layout,
) -> &'static str {
    let storage = format!("{representation}{}", operands.suffix());
    let full = match layout {
        Layout::Packet => storage,
        _ => format!("{storage}@{}", layout.as_str()),
    };
    intern_str(&full)
}

// ===========================================================================
// Dense Scalar Lowering
// ===========================================================================

fn parse_dense_dtype(name: &str) -> Option<DType> {
    match name {
        "f32" => Some(DType::F32),
        "f16" => Some(DType::F16),
        "bf16" => Some(DType::BF16),
        "i32" => Some(DType::I32),
        "u32" => Some(DType::U32),
        "u64" => Some(DType::U64),
        "bool" => Some(DType::Bool),
        _ => None,
    }
}

fn try_lower_dense(decl: &ReprDecl) -> Result<Option<DType>, String> {
    if decl.group.is_some()
        || decl.super_block.is_some()
        || decl.sub_block.is_some()
        || !decl.wires.is_empty()
        || !decl.grids.is_empty()
        || !decl.luts.is_empty()
    {
        return Ok(None);
    }
    if decl.planes.is_empty() {
        let lower = decl.name.to_ascii_lowercase();
        if let Some(dtype) = parse_dense_dtype(&lower) {
            return Ok(Some(dtype));
        }
        return Err(format!(
            "repr `{}` has no planes and is not a dense scalar dtype",
            decl.name
        ));
    }
    if decl.planes.len() == 1
        && matches!(decl.planes[0].scope, None | Some(PlaneScope::Elem))
    {
        if let TypeExpr::Scalar(dtype) = decl.planes[0].ty {
            return Ok(Some(dtype));
        }
    }
    Ok(None)
}

// ===========================================================================
// Packed Repr Lowering (`ReprDecl` -> `crate::repr::Repr`)
// ===========================================================================

fn lower_packed_decl(decl: &ReprDecl) -> Result<(Repr, Vec<Layout>), String> {
    let canonical_name = intern_str(&decl.name.to_ascii_lowercase());

    // Resolve grouping.
    let (group, super_block) = match (decl.group, decl.super_block, decl.sub_block) {
        (Some(g), None, None) => (g, g),
        (None, Some(sb), Some(sub)) => {
            if sb == 0 || sub == 0 || sb % sub != 0 {
                return Err(format!(
                    "repr `{}` has invalid super_block={sb}, sub_block={sub}",
                    decl.name
                ));
            }
            (sub, sb)
        }
        _ => {
            return Err(format!(
                "repr `{}` must declare either `group` or both `super_block` and `sub_block`",
                decl.name
            ));
        }
    };

    // Resolve layouts.
    let layouts = match &decl.layouts {
        Some(list) => {
            let mut out = Vec::with_capacity(list.len());
            for item in list {
                let kind = ReprLayoutKind::from_name(&item.name).ok_or_else(|| {
                    format!("repr `{}` has unknown layout `{}`", decl.name, item.name)
                })?;
                out.push(match kind {
                    ReprLayoutKind::Packet => Layout::Packet,
                    ReprLayoutKind::Rows16 => Layout::Rows16,
                    ReprLayoutKind::Rows8 => Layout::Rows8,
                    ReprLayoutKind::Mma16 => Layout::Mma16,
                    ReprLayoutKind::Rows32 => Layout::Rows32,
                });
            }
            out
        }
        None => {
            if decl.wires.is_empty() {
                vec![Layout::Packet]
            } else {
                vec![
                    Layout::Packet,
                    Layout::Rows16,
                    Layout::Rows8,
                    Layout::Mma16,
                    Layout::Rows32,
                ]
            }
        }
    };

    // Resolve operand recipes.
    let operands = match &decl.operands {
        Some(list) => {
            let mut out = Vec::with_capacity(list.len());
            for item in list {
                let kind = ReprOperandKind::from_name(&item.name).ok_or_else(|| {
                    format!(
                        "repr `{}` has unknown operand recipe `{}`",
                        decl.name, item.name
                    )
                })?;
                out.push(match kind {
                    ReprOperandKind::Rounded => OperandRecipe::Rounded,
                    ReprOperandKind::Nvfp4Rows => OperandRecipe::Nvfp4Rows,
                    ReprOperandKind::Nvfp4FourOverSixMae => OperandRecipe::Nvfp4FourOverSixMae,
                    ReprOperandKind::Mxfp8Rows => OperandRecipe::Mxfp8Rows,
                });
            }
            intern_operands(out)
        }
        None => intern_operands(vec![OperandRecipe::Rounded]),
    };

    // Analyze `fn decode(self)` if present to extract offsets, odd-code rules,
    // minimum sign, factor exponent, and signed-bias exponent.
    let decode_hints = decl
        .methods
        .iter()
        .find(|m| m.name == "decode")
        .map(|m| analyze_decode_method(m, &decl.luts))
        .unwrap_or_default();

    // Locate physical planes by canonical name.
    let find_plane = |name: &str| decl.planes.iter().find(|p| p.name == name);
    let words_plane = find_plane("words")
        .ok_or_else(|| format!("repr `{}` must declare a `words` plane", decl.name))?;

    let has_carried_coeff = find_plane("coefficients")
        .is_some_and(|p| p.scope == Some(PlaneScope::Carried));

    // Lower `words` code storage.
    let code_storage = lower_code_storage(
        decl,
        words_plane,
        has_carried_coeff,
        &decode_hints,
    )?;

    // Determine Direct vs Hierarchical coding from declared coefficient planes.
    let coeff_plane = find_plane("coefficients");
    let scale_factor_plane = find_plane("scale_factor");
    let bias_factor_plane = find_plane("bias_factor");
    let scale_plane = find_plane("scale");
    let bias_plane = find_plane("bias");
    let block_scale_plane = find_plane("block_scale");

    let coding = if let (Some(coeff), Some(sf)) = (coeff_plane, scale_factor_plane) {
        let factor_dtype = expect_scalar_dtype(&sf.ty, &decl.name, "scale_factor")?;
        if let Some(bf) = bias_factor_plane {
            let bf_dtype = expect_scalar_dtype(&bf.ty, &decl.name, "bias_factor")?;
            if bf_dtype != factor_dtype {
                return Err(format!(
                    "repr `{}`: `bias_factor` dtype ({bf_dtype:?}) must match `scale_factor` dtype ({factor_dtype:?})",
                    decl.name
                ));
            }
        }
        let (coeff_fields, coeff_elem) = parse_packed_plane_type(&coeff.ty, &decl.name, "coefficients")?;
        if !coeff_elem.is_int() {
            return Err(format!(
                "repr `{}`: `coefficients` plane must have an integer element type, found `{}`",
                decl.name,
                coeff_elem.name()
            ));
        }
        let coeff_bits = coeff_elem.bits();
        let coeff_interp = resolve_coeff_interpretation(
            coeff_elem,
            &code_storage,
            &decode_hints,
        );

        // Determine `factor_exponent`:
        // 1. Explicit from `fn decode` if present.
        // 2. Else if `factor_dtype == F16`, infer from any wire's `route scale_factor = f16(..., exp = E)`.
        // 3. Else 0 (for F32 `scale_factor`, wire `exp` is folded during repack `ScaleF32`).
        let factor_exponent = if let Some(exp) = decode_hints.factor_exponent {
            exp
        } else if factor_dtype == DType::F16 {
            wire_f16_exponent(&decl.wires, "scale_factor").unwrap_or(0)
        } else {
            0
        };

        let locals = if coeff.scope == Some(PlaneScope::Carried) {
            let CodeStorage::Grid(grid) = code_storage else {
                return Err(format!(
                    "repr `{}`: `@carried` coefficients require a `grid` declaration",
                    decl.name
                ));
            };
            let signed_bias = if let Some(exp) = decode_hints.signed_bias_exponent {
                Some(exp)
            } else if grid.signs == GridSigns::None && grid.delta.is_none() {
                // Canonical IQ1_S carried signed bias (`±2^-3`).
                Some(-3)
            } else {
                None
            };
            LocalCodes::Carried { grid, signed_bias }
        } else {
            let has_minimum = bias_factor_plane.is_some() || coeff_fields == 2;
            let minimum = if has_minimum {
                Some(decode_hints.minimum_sign.unwrap_or(MinimumSign::Subtract))
            } else {
                None
            };
            LocalCodes::Plane {
                codes: code_storage,
                minimum,
            }
        };

        Coding::Hierarchical {
            factor_group: super_block,
            factor_dtype,
            factor_exponent,
            bits: coeff_bits,
            interpretation: coeff_interp,
            locals,
        }
    } else if let Some(bs) = block_scale_plane {
        let format = expect_float_code_format(&bs.ty, &decl.name, "block_scale")?;
        Coding::Direct {
            codes: code_storage,
            scales: Scales::BlockFloat {
                format,
                packet_group: super_block,
            },
        }
    } else if let Some(sc) = scale_plane {
        let dtype = expect_scalar_dtype(&sc.ty, &decl.name, "scale")?;
        if let Some(b) = bias_plane {
            let b_dtype = expect_scalar_dtype(&b.ty, &decl.name, "bias")?;
            if b_dtype != dtype {
                return Err(format!(
                    "repr `{}`: `bias` dtype ({b_dtype:?}) must match `scale` dtype ({dtype:?})",
                    decl.name
                ));
            }
        }
        Coding::Direct {
            codes: code_storage,
            scales: Scales::Stored {
                dtype,
                bias: bias_plane.is_some(),
                packet_group: super_block,
            },
        }
    } else {
        return Err(format!(
            "repr `{}` must declare either `scale`, `block_scale`, or (`coefficients` + `scale_factor`)",
            decl.name
        ));
    };

    let repr = Repr {
        name: canonical_name,
        packing_axis: PackingAxisRule::Last,
        group,
        coding,
        operands,
    };

    Ok((repr, layouts))
}

fn lower_code_storage(
    decl: &ReprDecl,
    words_plane: &ReprPlaneAst,
    has_carried_coeff: bool,
    decode_hints: &DecodeHints,
) -> Result<CodeStorage, String> {
    if let Some(grid_ast) = decl.grids.first() {
        let grid_codes = lower_grid_codes(decl, grid_ast, has_carried_coeff)?;
        return Ok(CodeStorage::Grid(grid_codes));
    }

    let (_, elem) = parse_packed_plane_type(&words_plane.ty, &decl.name, "words")?;
    if elem.is_float() {
        let format = match elem {
            PackedElemType::E2M1 => FloatCodeFormat::E2M1,
            PackedElemType::E4M3 => FloatCodeFormat::E4M3,
            other => {
                return Err(format!(
                    "repr `{}`: `{}` is a scale code format, not a value code format",
                    decl.name,
                    other.name()
                ));
            }
        };
        return Ok(CodeStorage::Float(format));
    }

    let bits = elem.bits();
    let interpretation = if let Some(table_name) = &decode_hints.words_lut {
        let lut = decl
            .luts
            .iter()
            .find(|l| l.name == *table_name)
            .ok_or_else(|| {
                format!(
                    "repr `{}`: decode references undeclared lut `{table_name}`",
                    decl.name
                )
            })?;
        CodeInterpretation::Table(resolve_codebook(&lut.table_ref)?)
    } else if let Some(lut) = decl.luts.first() {
        CodeInterpretation::Table(resolve_codebook(&lut.table_ref)?)
    } else if let Some(interp) = &decode_hints.words_interp {
        interp.clone()
    } else if matches!(elem, PackedElemType::I4 | PackedElemType::I8) {
        CodeInterpretation::TwosComplement
    } else {
        CodeInterpretation::Unsigned
    };

    Ok(CodeStorage::Fields {
        bits,
        interpretation,
    })
}

fn lower_grid_codes(
    decl: &ReprDecl,
    grid_ast: &ReprGridAst,
    has_carried_coeff: bool,
) -> Result<&'static GridCodes, String> {
    let grid = resolve_grid_table(&grid_ast.table_ref)?;
    if grid.points.lanes() != grid_ast.lanes {
        return Err(format!(
            "repr `{}`: grid `{}` declares lanes = {}, but table `{}` has lanes = {}",
            decl.name,
            grid_ast.name,
            grid_ast.lanes,
            grid_ast.table_ref,
            grid.points.lanes()
        ));
    }
    let signs = match grid_ast.signs {
        GridSignsAst::Parity7 => GridSigns::ParityPlus7,
        GridSignsAst::Explicit8 => GridSigns::Explicit8,
        GridSignsAst::None => GridSigns::None,
    };
    let delta = if grid_ast.has_delta {
        Some(grid_ast.delta_shift.unwrap_or(3))
    } else {
        None
    };
    let index_bits = grid.points.len().trailing_zeros();
    let indices = GRID_VALUES / grid.points.lanes();
    let min_bits = indices * index_bits + signs.bits() + u32::from(delta.is_some());
    let entry_bits = grid_ast
        .entry_bits
        .unwrap_or(min_bits + u32::from(has_carried_coeff));
    if entry_bits < min_bits {
        return Err(format!(
            "repr `{}`: grid `{}` entry_bits ({entry_bits}) < required bits ({min_bits})",
            decl.name, grid_ast.name
        ));
    }
    Ok(intern_grid_codes(GridCodes {
        entry_bits,
        grid,
        signs,
        delta,
    }))
}

fn resolve_codebook(table_ref: &str) -> Result<&'static tables::Codebook, String> {
    let key = table_ref
        .rsplit("::")
        .next()
        .unwrap_or(table_ref)
        .to_ascii_uppercase();
    match key.as_str() {
        "IQ4NL" => Ok(&tables::IQ4NL),
        "MXFP4" => Ok(&tables::MXFP4),
        _ => Err(format!("unknown codebook table `{table_ref}`")),
    }
}

fn resolve_grid_table(table_ref: &str) -> Result<&'static tables::Grid, String> {
    let key = table_ref
        .rsplit("::")
        .next()
        .unwrap_or(table_ref)
        .to_ascii_uppercase();
    match key.as_str() {
        "IQ2XXS" => Ok(&tables::IQ2XXS),
        "IQ2XS" => Ok(&tables::IQ2XS),
        "IQ3XXS" => Ok(&tables::IQ3XXS),
        "IQ3S" => Ok(&tables::IQ3S),
        "IQ2S" => Ok(&tables::IQ2S),
        "IQ1S" => Ok(&tables::IQ1S),
        _ => Err(format!("unknown grid table `{table_ref}`")),
    }
}

fn resolve_coeff_interpretation(
    elem: PackedElemType,
    code_storage: &CodeStorage,
    decode_hints: &DecodeHints,
) -> CodeInterpretation {
    if let Some(interp) = &decode_hints.coeff_interp {
        return interp.clone();
    }
    if matches!(elem, PackedElemType::I4 | PackedElemType::I8) {
        return CodeInterpretation::TwosComplement;
    }
    if matches!(code_storage, CodeStorage::Grid(_)) {
        return CodeInterpretation::Odd(0);
    }
    CodeInterpretation::Unsigned
}

fn expect_scalar_dtype(ty: &TypeExpr, repr_name: &str, plane_name: &str) -> Result<DType, String> {
    match ty {
        TypeExpr::Scalar(dtype) => Ok(*dtype),
        other => Err(format!(
            "repr `{repr_name}`: plane `{plane_name}` expected scalar dtype, found `{other:?}`"
        )),
    }
}

fn expect_float_code_format(
    ty: &TypeExpr,
    repr_name: &str,
    plane_name: &str,
) -> Result<FloatCodeFormat, String> {
    match ty {
        TypeExpr::PackedElem(PackedElemType::UE4M3) => Ok(FloatCodeFormat::UE4M3),
        TypeExpr::PackedElem(PackedElemType::E8M0) => Ok(FloatCodeFormat::E8M0),
        TypeExpr::PackedElem(PackedElemType::E4M3) => Ok(FloatCodeFormat::E4M3),
        TypeExpr::PackedElem(PackedElemType::E2M1) => Ok(FloatCodeFormat::E2M1),
        other => Err(format!(
            "repr `{repr_name}`: plane `{plane_name}` expected block float scale type (`ue4m3` or `e8m0`), found `{other:?}`"
        )),
    }
}

fn parse_packed_plane_type(
    ty: &TypeExpr,
    repr_name: &str,
    plane_name: &str,
) -> Result<(u32, PackedElemType), String> {
    match ty {
        TypeExpr::PackedElem(elem) => Ok((1, *elem)),
        TypeExpr::Shaped { shape, elem } => {
            if shape.len() != 1 {
                return Err(format!(
                    "repr `{repr_name}`: plane `{plane_name}` shaped type must be 1D `[fields] elem`"
                ));
            }
            let fields = match &shape[0].kind {
                ExprKind::IntLit(v, _) => u32::try_from(*v).map_err(|_| {
                    format!("repr `{repr_name}`: plane `{plane_name}` field count overflows u32")
                })?,
                _ => {
                    return Err(format!(
                        "repr `{repr_name}`: plane `{plane_name}` field count must be an integer literal"
                    ));
                }
            };
            let TypeExpr::PackedElem(elem) = elem.as_ref() else {
                return Err(format!(
                    "repr `{repr_name}`: plane `{plane_name}` shaped element must be a packed element type"
                ));
            };
            Ok((fields, *elem))
        }
        other => Err(format!(
            "repr `{repr_name}`: plane `{plane_name}` expected packed element type, found `{other:?}`"
        )),
    }
}

fn wire_f16_exponent(wires: &[ReprWireAst], plane_name: &str) -> Option<i32> {
    for wire in wires {
        for route in &wire.routes {
            if route.plane == plane_name {
                if let BitRouteExpr::F16 { exponent, .. } = route.route {
                    return Some(exponent);
                }
            }
        }
    }
    None
}

// ===========================================================================
// `fn decode(self)` AST Semantic Extraction
// ===========================================================================

#[derive(Default, Debug)]
struct DecodeHints {
    words_interp: Option<CodeInterpretation>,
    words_lut: Option<String>,
    coeff_interp: Option<CodeInterpretation>,
    minimum_sign: Option<MinimumSign>,
    factor_exponent: Option<i32>,
    signed_bias_exponent: Option<i32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum TrackedPlane {
    Words,
    Coefficients,
    ScaleFactor,
    BiasFactor,
}

fn analyze_decode_method(method: &FnDecl, luts: &[ReprLutAst]) -> DecodeHints {
    let lut_names: HashSet<&str> = luts.iter().map(|l| l.name.as_str()).collect();
    let mut env: HashMap<String, TrackedPlane> = HashMap::new();
    let mut hints = DecodeHints::default();
    walk_block(&method.body, &lut_names, &mut env, &mut hints);
    hints
}

fn walk_block(
    block: &Block,
    lut_names: &HashSet<&str>,
    env: &mut HashMap<String, TrackedPlane>,
    hints: &mut DecodeHints,
) {
    for stmt in &block.stmts {
        match stmt {
            Stmt::Let { pat, value, .. } => {
                walk_expr(value, lut_names, env, hints);
                if let Pat::Ident(name, _) = pat {
                    if let Some(plane) = tracked_plane_of(value, env) {
                        env.insert(name.clone(), plane);
                    }
                }
            }
            Stmt::ParFor { body, .. }
            | Stmt::SeqFor { body, .. }
            | Stmt::ReduceByIndex { body, .. } => {
                let mut inner_env = env.clone();
                walk_block(body, lut_names, &mut inner_env, hints);
            }
            Stmt::Expr { expr, .. } | Stmt::Assign { value: expr, .. } => {
                walk_expr(expr, lut_names, env, hints);
            }
            Stmt::Return {
                value: Some(expr), ..
            } => {
                walk_expr(expr, lut_names, env, hints);
            }
            _ => {}
        }
    }
    if let Some(tail) = &block.tail {
        walk_expr(tail, lut_names, env, hints);
    }
}

fn walk_expr(
    expr: &Expr,
    lut_names: &HashSet<&str>,
    env: &HashMap<String, TrackedPlane>,
    hints: &mut DecodeHints,
) {
    match &expr.kind {
        ExprKind::Index { receiver, indices } => {
            if let ExprKind::Ident(name) = &receiver.kind {
                if lut_names.contains(name.as_str()) {
                    if let Some(IndexArg::Expr(idx)) = indices.first() {
                        if tracked_plane_of(idx, env) == Some(TrackedPlane::Words) {
                            hints.words_lut = Some(name.clone());
                        }
                    }
                }
            }
            walk_expr(receiver, lut_names, env, hints);
            for idx in indices {
                match idx {
                    IndexArg::Expr(e) => walk_expr(e, lut_names, env, hints),
                    IndexArg::RangeSlice(a, b) => {
                        walk_expr(a, lut_names, env, hints);
                        walk_expr(b, lut_names, env, hints);
                    }
                    IndexArg::FullSlice => {}
                }
            }
        }
        ExprKind::Binary { op, lhs, rhs } => {
            // Check odd patterns: `2 * x + 1`, `1 + 2 * x`, `2 * x - 1`, `2 * (x - k) + 1`, `0.5 + x`
            if let Some((plane, interp)) = match_odd_expr(*op, lhs, rhs, env) {
                set_plane_interp(plane, interp, hints);
            } else if *op == BinaryOp::Sub {
                // Check offset pattern: `x - K`
                if let (Some(plane), Some(offset)) = (tracked_plane_of(lhs, env), const_i32_value(rhs)) {
                    if offset > 0 {
                        set_plane_interp(plane, CodeInterpretation::Offset(offset), hints);
                    }
                }
                // Check minimum subtraction: `... - (dmin * mn)`
                if mentions_plane(rhs, TrackedPlane::BiasFactor, env) {
                    hints.minimum_sign = Some(MinimumSign::Subtract);
                }
            } else if *op == BinaryOp::Add {
                if mentions_plane(rhs, TrackedPlane::BiasFactor, env)
                    || mentions_plane(lhs, TrackedPlane::BiasFactor, env)
                {
                    hints.minimum_sign = Some(MinimumSign::Add);
                }
            } else if *op == BinaryOp::Mul || *op == BinaryOp::Div {
                // Check factor exponent on `scale_factor`: `d * 0.125` or `d / 8.0`
                if tracked_plane_of(lhs, env) == Some(TrackedPlane::ScaleFactor) {
                    if let Some(exp) = const_pow2_exponent(rhs, *op == BinaryOp::Div) {
                        hints.factor_exponent = Some(exp);
                    }
                }
            }
            walk_expr(lhs, lut_names, env, hints);
            walk_expr(rhs, lut_names, env, hints);
        }
        ExprKind::If {
            cond,
            then_branch,
            else_branch,
        } => {
            // Detect signed-bias conditional on `coefficients`: `if (c >> 3) == 0 { 0.125 } else { -0.125 }`
            if mentions_plane(cond, TrackedPlane::Coefficients, env) {
                if let Some(tail) = &then_branch.tail {
                    if let Some(exp) = const_pow2_exponent(tail, false) {
                        if exp < 0 {
                            hints.signed_bias_exponent = Some(exp);
                        }
                    }
                }
            }
            walk_expr(cond, lut_names, env, hints);
            let mut then_env = env.clone();
            walk_block(then_branch, lut_names, &mut then_env, hints);
            if let Some(eb) = else_branch {
                walk_expr(eb, lut_names, env, hints);
            }
        }
        ExprKind::Block(b) | ExprKind::ParFor { body: b, .. } | ExprKind::StreamFor { body: b, .. } => {
            let mut inner = env.clone();
            walk_block(b, lut_names, &mut inner, hints);
        }
        ExprKind::Call { callee, args, .. } => {
            walk_expr(callee, lut_names, env, hints);
            for arg in args {
                walk_expr(arg, lut_names, env, hints);
            }
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            walk_expr(receiver, lut_names, env, hints);
            for arg in args {
                walk_expr(arg, lut_names, env, hints);
            }
        }
        ExprKind::Unary { expr: inner, .. } => walk_expr(inner, lut_names, env, hints),
        ExprKind::Tuple(elems) => {
            for e in elems {
                walk_expr(e, lut_names, env, hints);
            }
        }
        _ => {}
    }
}

fn set_plane_interp(plane: TrackedPlane, interp: CodeInterpretation, hints: &mut DecodeHints) {
    match plane {
        TrackedPlane::Words => {
            if hints.words_interp.is_none() {
                hints.words_interp = Some(interp);
            }
        }
        TrackedPlane::Coefficients => {
            if hints.coeff_interp.is_none() {
                hints.coeff_interp = Some(interp);
            }
        }
        TrackedPlane::ScaleFactor | TrackedPlane::BiasFactor => {}
    }
}

fn match_odd_expr(
    op: BinaryOp,
    lhs: &Expr,
    rhs: &Expr,
    env: &HashMap<String, TrackedPlane>,
) -> Option<(TrackedPlane, CodeInterpretation)> {
    // Match `2 * x + 1` or `2 * x - 1` or `1 + 2 * x` or `2 * (x - k) + 1`.
    let extract_scaled_2 = |e: &Expr| -> Option<(TrackedPlane, i32)> {
        if let ExprKind::Binary {
            op: BinaryOp::Mul,
            lhs: a,
            rhs: b,
        } = &e.kind
        {
            let other = if const_i32_value(a) == Some(2) {
                b
            } else if const_i32_value(b) == Some(2) {
                a
            } else {
                return None;
            };
            if let Some(p) = tracked_plane_of(other, env) {
                return Some((p, 0));
            }
            if let ExprKind::Binary {
                op: BinaryOp::Sub,
                lhs: inner_l,
                rhs: inner_r,
            } = &other.kind
            {
                if let (Some(p), Some(k)) = (tracked_plane_of(inner_l, env), const_i32_value(inner_r)) {
                    return Some((p, k));
                }
            }
        }
        None
    };

    match op {
        BinaryOp::Add => {
            if const_i32_value(rhs) == Some(1) {
                if let Some((p, k)) = extract_scaled_2(lhs) {
                    return Some((p, CodeInterpretation::Odd(k)));
                }
            }
            if const_i32_value(lhs) == Some(1) {
                if let Some((p, k)) = extract_scaled_2(rhs) {
                    return Some((p, CodeInterpretation::Odd(k)));
                }
            }
            // `0.5 + x` or `x + 0.5`
            if const_f64_value(lhs) == Some(0.5) {
                if let Some(p) = tracked_plane_of(rhs, env) {
                    return Some((p, CodeInterpretation::Odd(0)));
                }
            }
            if const_f64_value(rhs) == Some(0.5) {
                if let Some(p) = tracked_plane_of(lhs, env) {
                    return Some((p, CodeInterpretation::Odd(0)));
                }
            }
            None
        }
        BinaryOp::Sub => {
            if const_i32_value(rhs) == Some(1) {
                if let Some((p, 0)) = extract_scaled_2(lhs) {
                    return Some((p, CodeInterpretation::Odd(1)));
                }
            }
            None
        }
        _ => None,
    }
}

fn tracked_plane_of(expr: &Expr, env: &HashMap<String, TrackedPlane>) -> Option<TrackedPlane> {
    match &expr.kind {
        ExprKind::Ident(name) => env.get(name).cloned(),
        ExprKind::Field { receiver, field } => {
            if matches!(&receiver.kind, ExprKind::Ident(s) if s == "self") {
                match field.as_str() {
                    "words" => Some(TrackedPlane::Words),
                    "coefficients" => Some(TrackedPlane::Coefficients),
                    "scale_factor" => Some(TrackedPlane::ScaleFactor),
                    "bias_factor" => Some(TrackedPlane::BiasFactor),
                    _ => None,
                }
            } else {
                None
            }
        }
        ExprKind::Index { receiver, .. } => tracked_plane_of(receiver, env),
        ExprKind::Call { callee, args, .. } => {
            // Unwrap scalar cast `f32(x)` / `i32(x)`
            if args.len() == 1 {
                if let ExprKind::Ident(name) = &callee.kind {
                    if matches!(name.as_str(), "f32" | "f16" | "bf16" | "i32" | "u32") {
                        return tracked_plane_of(&args[0], env);
                    }
                }
            }
            None
        }
        ExprKind::Binary {
            op: BinaryOp::BitAnd,
            lhs,
            ..
        } => tracked_plane_of(lhs, env),
        _ => None,
    }
}

fn mentions_plane(
    expr: &Expr,
    target: TrackedPlane,
    env: &HashMap<String, TrackedPlane>,
) -> bool {
    if tracked_plane_of(expr, env) == Some(target.clone()) {
        return true;
    }
    match &expr.kind {
        ExprKind::Binary { lhs, rhs, .. } => {
            mentions_plane(lhs, target.clone(), env) || mentions_plane(rhs, target, env)
        }
        ExprKind::Unary { expr: inner, .. } => mentions_plane(inner, target, env),
        ExprKind::Call { args, .. } => args.iter().any(|a| mentions_plane(a, target.clone(), env)),
        ExprKind::Index { receiver, indices } => {
            mentions_plane(receiver, target.clone(), env)
                || indices.iter().any(|i| match i {
                    IndexArg::Expr(e) => mentions_plane(e, target.clone(), env),
                    _ => false,
                })
        }
        _ => false,
    }
}

fn const_f64_value(expr: &Expr) -> Option<f64> {
    match &expr.kind {
        ExprKind::IntLit(v, _) => Some(*v as f64),
        ExprKind::FloatLit(s, _) => s.parse::<f64>().ok(),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr: inner,
        } => const_f64_value(inner).map(|v| -v),
        _ => None,
    }
}

fn const_i32_value(expr: &Expr) -> Option<i32> {
    let v = const_f64_value(expr)?;
    if v.fract() == 0.0 && v >= f64::from(i32::MIN) && v <= f64::from(i32::MAX) {
        Some(v as i32)
    } else {
        None
    }
}

fn const_pow2_exponent(expr: &Expr, invert: bool) -> Option<i32> {
    let v = const_f64_value(expr)?;
    if v <= 0.0 || !v.is_finite() {
        return None;
    }
    let exp = v.log2();
    if exp.fract() == 0.0 {
        let e = exp as i32;
        Some(if invert { -e } else { e })
    } else {
        None
    }
}

// ===========================================================================
// Packed Packet Layout & Physical Row-Tile Layouts
// ===========================================================================

fn build_packed_layout(repr: &Repr) -> Result<PackedPacketLayout, String> {
    let group = u64::from(repr.storage_group());
    let mut offset = 0u64;
    let mut packet_alignment = 1u32;
    let mut planes = Vec::new();
    for plane in repr.planes() {
        let plane_group = u64::from(plane.group);
        if !group.is_multiple_of(plane_group) {
            return Err(format!(
                "repr `{}`: plane `{}` group ({plane_group}) does not divide packet group ({group})",
                repr.name, plane.name
            ));
        }
        let bits = u64::from(plane.entry_bits())
            .checked_mul(u64::from(plane.fields))
            .and_then(|v| v.checked_mul(group / plane_group))
            .ok_or_else(|| format!("repr `{}`: plane `{}` size overflow", repr.name, plane.name))?;
        let alignment = match plane.encoding {
            PlaneEncoding::Dense(dtype) => dtype.bytes(),
            PlaneEncoding::Packed { .. }
            | PlaneEncoding::Grid(_)
            | PlaneEncoding::SignedLocal { .. } => 4,
            PlaneEncoding::FloatCode { .. } => 1,
        };
        let align64 = u64::from(alignment);
        offset = offset
            .checked_add(align64 - 1)
            .and_then(|v| v.checked_div(align64))
            .and_then(|v| v.checked_mul(align64))
            .ok_or_else(|| format!("repr `{}`: packet offset overflow", repr.name))?;
        let bytes_per_group = bits.div_ceil(8);
        planes.push(PlaneInfo {
            name: plane.name,
            offset: u32::try_from(offset)
                .map_err(|_| format!("repr `{}`: plane offset overflows u32", repr.name))?,
            bytes_per_group: u32::try_from(bytes_per_group)
                .map_err(|_| format!("repr `{}`: plane bytes_per_group overflows u32", repr.name))?,
            alignment,
            encoding: plane.encoding.clone(),
            group: plane.group,
            fields: plane.fields,
            entry_bits: plane.entry_bits(),
            storage_dtype: plane.dtype(),
        });
        offset = offset
            .checked_add(bytes_per_group)
            .ok_or_else(|| format!("repr `{}`: packet size overflow", repr.name))?;
        packet_alignment = packet_alignment.max(alignment);
    }
    let align64 = u64::from(packet_alignment);
    let packet_size = offset
        .checked_add(align64 - 1)
        .and_then(|v| v.checked_div(align64))
        .and_then(|v| v.checked_mul(align64))
        .ok_or_else(|| format!("repr `{}`: packet size overflow", repr.name))?;
    Ok(PackedPacketLayout {
        planes,
        group: repr.storage_group(),
        packing_axis: PackingAxis::Last,
        packet_size: u32::try_from(packet_size)
            .map_err(|_| format!("repr `{}`: packet_size overflows u32", repr.name))?,
        packet_alignment,
    })
}

fn build_row_layout(
    repr: &Repr,
    layout: Layout,
    operands: OperandRecipe,
) -> Result<PackedRowLayout, String> {
    let packet = build_packed_layout(repr)?;
    let words = packet
        .planes
        .first()
        .ok_or_else(|| format!("repr `{}` has no planes", repr.name))?;
    if words.name != "words" {
        return Err(format!(
            "repr `{}`: packet plane 0 must be `words`, found `{}`",
            repr.name, words.name
        ));
    }
    let group = packet.group;
    let coefficients = |names: &[&str]| -> Vec<u32> {
        packet
            .planes
            .iter()
            .enumerate()
            .filter(|(_, p)| names.contains(&p.name))
            .map(|(i, _)| i as u32)
            .collect()
    };
    let group_bytes = |members: &[u32]| -> u32 {
        members
            .iter()
            .map(|m| packet.planes[*m as usize].bytes_per_group)
            .sum()
    };
    let scales = coefficients(&["coefficients"]);
    let supers = coefficients(&[
        "scale_factor",
        "bias_factor",
        "scale",
        "bias",
        "block_scale",
    ]);
    if supers.is_empty() {
        return Err(format!("repr `{}` has no super coefficients", repr.name));
    }
    let carried = match &repr.coding {
        Coding::Hierarchical {
            locals: LocalCodes::Carried { grid, .. },
            ..
        } => {
            let [plane] = scales[..] else {
                return Err(format!(
                    "repr `{}`: carried layout requires exactly one `coefficients` plane",
                    repr.name
                ));
            };
            let codes = &packet.planes[plane as usize];
            if !(codes.entry_bits == codes.group / GRID_VALUES
                && grid.carried_bit() < grid.entry_bits())
            {
                return Err(format!(
                    "repr `{}`: carried plane geometry invalid",
                    repr.name
                ));
            }
            Some(plane)
        }
        _ => None,
    };

    let code_plane = |name, shift, bits: u32| RowPlaneInfo {
        name,
        bytes_per_group: group * bits / 8,
        content: RowPlaneContent::Codes { shift, bits },
    };

    let mut planes = match (&words.encoding, words.entry_bits) {
        (PlaneEncoding::Grid(grid), bits)
            if layout == Layout::Mma16
                && ((carried.is_some() && bits == 16)
                    || (carried.is_none() && repr.group == 16 && matches!(bits, 12 | 16))) =>
        {
            if !(group == 256
                && ((carried.is_some() && repr.group == 32)
                    || (carried.is_none() && repr.group == 16)))
            {
                return Err(format!(
                    "repr `{}`: records layout requires 256-value superblock",
                    repr.name
                ));
            }
            let mut factors = Vec::new();
            if carried.is_none() {
                factors.extend_from_slice(&scales);
            }
            factors.extend_from_slice(&supers);
            vec![RowPlaneInfo {
                name: "records",
                bytes_per_group: words.bytes_per_group + group_bytes(&factors),
                content: RowPlaneContent::Records {
                    grid,
                    carried,
                    group: repr.group,
                    entry_bits: bits,
                    factors,
                },
            }]
        }
        (PlaneEncoding::Grid(grid), bits) => {
            let (low, high) = (bits / 8 * 8, bits % 8);
            let entries = group / GRID_VALUES;
            if low == 0 || !(entries * high).is_multiple_of(8) {
                return Err(format!(
                    "repr `{}`: grid entries must hold whole bytes and byte-aligned high bits",
                    repr.name
                ));
            }
            let mut out = vec![RowPlaneInfo {
                name: "grids",
                bytes_per_group: entries * low / 8,
                content: RowPlaneContent::Grids {
                    bits: low / GRID_VALUES,
                    grid,
                    carried,
                },
            }];
            if high > 0 {
                out.push(RowPlaneInfo {
                    name: "grid_high",
                    bytes_per_group: entries * high / 8,
                    content: RowPlaneContent::GridHigh {
                        shift: low,
                        bits: high,
                    },
                });
            }
            out
        }
        (_, bits) => {
            let (low, high) = code_planes(bits).ok_or_else(|| {
                format!(
                    "repr `{}`: no row layout split for {bits}-bit codes",
                    repr.name
                )
            })?;
            match (low, high) {
                (8, 0) => vec![code_plane("codes", 0, 8)],
                (_, 0) => vec![code_plane("codes_lo", 0, low)],
                _ => vec![
                    code_plane("codes_lo", 0, low),
                    code_plane("codes_hi", low, high),
                ],
            }
        }
    };

    if !matches!(planes[0].content, RowPlaneContent::Records { .. }) {
        if layout == Layout::Mma16 {
            if !256u32.is_multiple_of(group) {
                return Err(format!(
                    "repr `{}`: mma16 storage group {group} does not divide 256",
                    repr.name
                ));
            }
            let scales_planes = if carried.is_none() {
                scales
            } else {
                Vec::new()
            };
            planes.push(RowPlaneInfo {
                name: "factors",
                bytes_per_group: group_bytes(&scales_planes) + group_bytes(&supers),
                content: RowPlaneContent::TileFactors {
                    scales: scales_planes,
                    supers,
                },
            });
        } else {
            if !scales.is_empty() && carried.is_none() {
                planes.push(RowPlaneInfo {
                    name: CoefficientLevel::Local.plane(),
                    bytes_per_group: group_bytes(&scales),
                    content: RowPlaneContent::Groups {
                        level: CoefficientLevel::Local,
                        planes: scales,
                    },
                });
            }
            planes.push(RowPlaneInfo {
                name: CoefficientLevel::Super.plane(),
                bytes_per_group: group_bytes(&supers),
                content: RowPlaneContent::Groups {
                    level: CoefficientLevel::Super,
                    planes: supers,
                },
            });
        }
    }

    // Verify every packet plane is covered exactly once.
    let mut covered: Vec<u32> = planes
        .iter()
        .flat_map(|plane| match &plane.content {
            RowPlaneContent::Groups { planes, .. } => planes.clone(),
            RowPlaneContent::TileFactors { scales, supers } => {
                scales.iter().chain(supers.iter()).copied().collect()
            }
            RowPlaneContent::Codes { .. }
            | RowPlaneContent::Grids { carried: None, .. }
            | RowPlaneContent::GridHigh { .. } => Vec::new(),
            RowPlaneContent::Grids {
                carried: Some(carried),
                ..
            } => vec![*carried],
            RowPlaneContent::Records {
                carried, factors, ..
            } => carried
                .into_iter()
                .copied()
                .chain(factors.iter().copied())
                .collect(),
        })
        .collect();
    if planes.iter().any(|p| {
        matches!(
            p.content,
            RowPlaneContent::Codes { .. }
                | RowPlaneContent::Grids { .. }
                | RowPlaneContent::Records { .. }
        )
    }) {
        covered.push(0);
    }
    covered.sort_unstable();
    if !covered.iter().copied().eq(0..packet.planes.len() as u32) {
        return Err(format!(
            "repr `{}`: row layout does not cover every packet plane exactly once",
            repr.name
        ));
    }

    if layout == Layout::Rows8 {
        for plane in &planes {
            if let RowPlaneContent::Codes { bits, .. } = plane.content {
                if !(matches!(bits, 1 | 2 | 4 | 8) && plane.bytes_per_group % 4 == 0) {
                    return Err(format!(
                        "repr `{}`: rows8 code plane `{}` does not hold whole panel units",
                        repr.name, plane.name
                    ));
                }
            }
        }
    }

    let group_multiple = match layout {
        Layout::Rows16 | Layout::Rows8 => 1,
        Layout::Rows32 => {
            if !group.is_multiple_of(ROWS32_CHUNK as u32) {
                return Err(format!(
                    "repr `{}`: rows32 group ({group}) must be a multiple of {}",
                    repr.name, ROWS32_CHUNK
                ));
            }
            1
        }
        Layout::Mma16 => {
            let block = MMA_KBLOCK as u32;
            if !(block.is_multiple_of(group) || group.is_multiple_of(block)) {
                return Err(format!(
                    "repr `{}`: mma16 group ({group}) does not tile {block}-column k-blocks",
                    repr.name
                ));
            }
            let gcd = |mut a: u32, mut b: u32| {
                while b != 0 {
                    (a, b) = (b, a % b);
                }
                a
            };
            planes
                .iter()
                .fold((block / group).max(1), |multiple, plane| {
                    let chunk = 16 / gcd(16, plane.bytes_per_group);
                    match plane.content {
                        RowPlaneContent::Codes { .. } => multiple / gcd(multiple, chunk) * chunk,
                        RowPlaneContent::Grids { .. }
                        | RowPlaneContent::GridHigh { .. }
                        | RowPlaneContent::Groups { .. }
                        | RowPlaneContent::TileFactors { .. }
                        | RowPlaneContent::Records { .. } => multiple,
                    }
                })
        }
        Layout::Packet => {
            return Err(format!("repr `{}`: row_layout called for Packet", repr.name));
        }
    };

    let fp4_mma = layout == Layout::Mma16
        && matches!(
            operands,
            OperandRecipe::Nvfp4Rows | OperandRecipe::Nvfp4FourOverSixMae
        );

    Ok(PackedRowLayout {
        layout,
        packet,
        planes,
        group_multiple,
        fp4_mma,
    })
}

// ===========================================================================
// External Wire Format & Repack Recipe Lowering
// ===========================================================================

fn build_external_layout(
    wire: &ReprWireAst,
    repr: &Repr,
    packet: &PackedPacketLayout,
) -> Result<ExternalPacketLayout, String> {
    let packet_size = wire.packet_bytes;
    let logical_group = repr.storage_group();
    let planes = match &wire.grid_planes {
        None => None,
        Some(gp) => {
            if !gp.cols.is_multiple_of(logical_group) {
                return Err(format!(
                    "wire `{}`: grid_planes cols ({}) must be a multiple of logical_group ({logical_group})",
                    wire.name, gp.cols
                ));
            }
            if !(gp.rows == 1 || gp.rows.is_multiple_of(16)) {
                return Err(format!(
                    "wire `{}`: grid_planes rows ({}) must be 1 or a multiple of 16",
                    wire.name, gp.rows
                ));
            }
            let scale_bytes = resolve_grid_scale_bytes(gp, packet, &wire.name)?;
            Some(GridPlanes {
                scale_bytes,
                tile: [gp.rows, gp.cols],
            })
        }
    };
    Ok(ExternalPacketLayout {
        packet_size,
        packet_alignment: crate::repack::alignment(packet_size).min(4),
        logical_group,
        packing_axis: PackingAxis::Last,
        planes,
    })
}

fn resolve_grid_scale_bytes(
    gp: &WireGridPlanesAst,
    packet: &PackedPacketLayout,
    wire_name: &str,
) -> Result<u32, String> {
    if let Some(scale_name) = &gp.scale {
        return match scale_name.as_str() {
            "e8m0" | "ue4m3" | "e4m3" | "u8" | "i8" => Ok(1),
            "f16" | "bf16" | "u16" => Ok(2),
            "f32" | "u32" | "i32" => Ok(4),
            other => Err(format!(
                "wire `{wire_name}`: unknown grid_planes scale type `{other}`"
            )),
        };
    }
    let scale_plane = packet.planes.get(1).ok_or_else(|| {
        format!("wire `{wire_name}`: grid_planes requires a resident scale plane")
    })?;
    Ok(scale_plane.entry_bits.div_ceil(8))
}

#[derive(Clone, Copy, Debug)]
struct Part {
    bits: u32,
    base: u32,
    dims: [(u32, u32); 3],
}

impl Part {
    const ONE: (u32, u32) = (1, 0);

    const fn run(base: u32, bits: u32) -> Self {
        Self::strided(base, bits, bits)
    }

    const fn strided(base: u32, bits: u32, stride: u32) -> Self {
        Self {
            bits,
            base,
            dims: [(u32::MAX, stride), Self::ONE, Self::ONE],
        }
    }

    const fn grouped(base: u32, bits: u32, per: u32, step: u32, stride: u32) -> Self {
        Self {
            bits,
            base,
            dims: [(per, step), (u32::MAX, stride), Self::ONE],
        }
    }

    fn split(base: u32, bits: u32, span: u32) -> Result<Self, String> {
        let bytes = span * bits / 8;
        if bytes * 8 != span * bits || bits == 0 || 8 % bits != 0 {
            return Err(format!(
                "invalid split(base={base}, bits={bits}, span={span}): must be whole bytes of whole codes"
            ));
        }
        Ok(Self {
            bits,
            base,
            dims: [(bytes, 8), (8 / bits, bits), (u32::MAX, span * bits)],
        })
    }

    const fn tiled(base: u32, bits: u32, dims: [(u32, u32); 2]) -> Self {
        Self {
            bits,
            base,
            dims: [dims[0], dims[1], Self::ONE],
        }
    }

    fn at(&self, entry: u32) -> Result<u32, String> {
        let (mut rest, mut bit) = (entry, self.base);
        for (extent, stride) in self.dims {
            bit += (rest % extent) * stride;
            rest /= extent;
        }
        if rest != 0 {
            return Err(format!("entry {entry} lies past its part's layout"));
        }
        Ok(bit)
    }
}

struct OwnedSegment {
    from: u32,
    parts: Vec<Part>,
}

fn lower_parts(expr: &BitRouteExpr) -> Result<Vec<Part>, String> {
    match expr {
        BitRouteExpr::Run { base, bits, .. } => Ok(vec![Part::run(*base, *bits)]),
        BitRouteExpr::Split {
            base,
            bits,
            span_elems,
            ..
        } => Ok(vec![Part::split(*base, *bits, *span_elems)?]),
        BitRouteExpr::Strided {
            base, bits, stride, ..
        } => Ok(vec![Part::strided(*base, *bits, *stride)]),
        BitRouteExpr::Grouped {
            base,
            bits,
            per,
            step,
            stride,
            ..
        } => Ok(vec![Part::grouped(*base, *bits, *per, *step, *stride)]),
        BitRouteExpr::Tiled {
            base, bits, dims, ..
        } => Ok(vec![Part::tiled(*base, *bits, *dims)]),
        BitRouteExpr::Concat { parts, .. } => {
            let mut out = Vec::new();
            for p in parts {
                out.extend(lower_parts(p)?);
            }
            Ok(out)
        }
        other => Err(format!(
            "expected bit-part expression (run/split/strided/grouped/tiled/concat), found `{other:?}`"
        )),
    }
}

fn build_repack_recipe(
    wire: &ReprWireAst,
    resident: &Repr,
    destination: &PackedPacketLayout,
) -> Result<PacketRepackRecipe, String> {
    let schemas = resident.plane_schemas();
    if schemas.len() != destination.planes.len() {
        return Err(format!(
            "wire `{}`: schema count mismatch with destination packet",
            wire.name
        ));
    }

    // Companion scale-grid wire with implicit routes: [scale_bytes | code_bytes].
    if let Some(gp) = &wire.grid_planes {
        if wire.routes.is_empty() {
            if schemas.len() != 2 || schemas[0].field != PlaneField::Words {
                return Err(format!(
                    "wire `{}`: companion grid_planes requires [words, scale] resident planes",
                    wire.name
                ));
            }
            let scale_bytes = resolve_grid_scale_bytes(gp, destination, &wire.name)?;
            let scale_bits = scale_bytes * 8;
            let words_plane = &destination.planes[0];
            let scale_plane = &destination.planes[1];
            let words_entries = words_plane.fields * (destination.group / words_plane.group);
            let scale_entries = scale_plane.fields * (destination.group / scale_plane.group);
            let words_recipe = lower_bit_segments(
                words_plane,
                words_entries,
                0,
                &[OwnedSegment {
                    from: 0,
                    parts: vec![Part::run(scale_bits, words_plane.entry_bits)],
                }],
            )?;
            let scale_recipe = lower_bit_segments(
                scale_plane,
                scale_entries,
                0,
                &[OwnedSegment {
                    from: 0,
                    parts: vec![Part::run(0, scale_bits)],
                }],
            )?;
            return Ok(PacketRepackRecipe {
                planes: vec![words_recipe, scale_recipe],
            });
        }
    }

    let mut plane_recipes = Vec::with_capacity(schemas.len());
    for (schema, plane) in schemas.iter().zip(&destination.planes) {
        let mut matches = wire.routes.iter().filter(|r| r.plane == plane.name);
        let (Some(route), None) = (matches.next(), matches.next()) else {
            return Err(format!(
                "wire `{}`: expected exactly one route for plane `{}`",
                wire.name, plane.name
            ));
        };
        let entries = plane.fields * (destination.group / plane.group);
        let exponent = resident.plane_exponent(schema.field);
        plane_recipes.push(lower_plane_route(&route.route, plane, entries, exponent)?);
    }

    Ok(PacketRepackRecipe {
        planes: plane_recipes,
    })
}

fn lower_plane_route(
    expr: &BitRouteExpr,
    plane: &PlaneInfo,
    entries: u32,
    exponent: i32,
) -> Result<PlaneRepackRecipe, String> {
    match expr {
        BitRouteExpr::KScales { .. } => {
            let segments = [
                OwnedSegment {
                    from: 0,
                    parts: vec![Part::tiled(4 * 8, 6, [(2, 32), (4, 8)])],
                },
                OwnedSegment {
                    from: 8,
                    parts: vec![
                        Part::tiled(12 * 8, 4, [(2, 4), (4, 8)]),
                        Part::tiled(4 * 8 + 6, 2, [(2, 32), (4, 8)]),
                    ],
                },
            ];
            lower_bit_segments(plane, entries, exponent, &segments)
        }
        BitRouteExpr::Segments { segments, .. } => {
            let owned: Vec<OwnedSegment> = segments
                .iter()
                .map(|s| {
                    Ok(OwnedSegment {
                        from: s.from,
                        parts: lower_parts(&s.route)?,
                    })
                })
                .collect::<Result<_, String>>()?;
            lower_bit_segments(plane, entries, exponent, &owned)
        }
        BitRouteExpr::F16 {
            parts,
            exponent: own,
            ..
        } => {
            let parts = lower_parts(parts)?;
            let scale = *own - exponent;
            match plane.encoding {
                PlaneEncoding::Dense(DType::F16) => {
                    let width: u32 = parts.iter().map(|p| p.bits).sum();
                    if scale != 0 || width != 16 {
                        return Err(format!(
                            "plane `{}`: f16 route requires scale=0 (got {scale}) and width=16 (got {width})",
                            plane.name
                        ));
                    }
                    build_routes(plane, entries, |entry, bit| part_bit(&parts, entry, bit))
                }
                PlaneEncoding::Dense(DType::F32) => {
                    let [part] = parts.as_slice() else {
                        return Err(format!(
                            "plane `{}`: f16->f32 widening requires a single 16-bit part",
                            plane.name
                        ));
                    };
                    if part.bits != 16 {
                        return Err(format!(
                            "plane `{}`: f16->f32 widening requires 16-bit part, got {}",
                            plane.name, part.bits
                        ));
                    }
                    let scale = i8::try_from(scale).map_err(|_| {
                        format!("plane `{}`: f16 exponent {scale} overflows i8", plane.name)
                    })?;
                    let mut values = Vec::with_capacity(entries as usize);
                    for entry in 0..entries {
                        let base = RepackExpr::F16ToF32(Box::new(RepackExpr::SourceBits {
                            bit: part.at(entry)?,
                            width: 16,
                        }));
                        values.push(if scale == 0 {
                            base
                        } else {
                            RepackExpr::ScaleF32 {
                                value: Box::new(base),
                                exponent: scale,
                            }
                        });
                    }
                    Ok(PlaneRepackRecipe::DenseValues(values))
                }
                _ => Err(format!(
                    "plane `{}`: f16 route targets non-float dense plane `{:?}`",
                    plane.name, plane.encoding
                )),
            }
        }
        BitRouteExpr::Lookup { table, part, .. } => {
            let repack_table = resolve_repack_table(table)?;
            let parts = lower_parts(part)?;
            let [p] = parts.as_slice() else {
                return Err(format!(
                    "plane `{}`: lookup route requires a single bit part",
                    plane.name
                ));
            };
            let width = u8::try_from(p.bits)
                .map_err(|_| format!("plane `{}`: lookup index width overflows u8", plane.name))?;
            let mut values = Vec::with_capacity(entries as usize);
            for entry in 0..entries {
                values.push(RepackExpr::Lookup {
                    index: Box::new(RepackExpr::SourceBits {
                        bit: p.at(entry)?,
                        width,
                    }),
                    table: repack_table,
                });
            }
            Ok(PlaneRepackRecipe::PackedEntries(values))
        }
        BitRouteExpr::Tq1Digits { byte, .. } => {
            let mut values = Vec::with_capacity(entries as usize);
            for entry in 0..entries {
                let (at, place) = TQ1_DIGITS.place(entry);
                values.push(RepackExpr::Lookup {
                    index: Box::new(RepackExpr::SourceBits {
                        bit: (*byte + at) * 8,
                        width: 8,
                    }),
                    table: RepackTable::Digit(place),
                });
            }
            Ok(PlaneRepackRecipe::PackedEntries(values))
        }
        other => {
            let parts = lower_parts(other)?;
            lower_bit_segments(
                plane,
                entries,
                exponent,
                &[OwnedSegment { from: 0, parts }],
            )
        }
    }
}

fn resolve_repack_table(name: &str) -> Result<RepackTable, String> {
    let key = name.rsplit("::").next().unwrap_or(name);
    match key {
        "e2m1_pos_zero" | "E2m1PositiveZero" => Ok(RepackTable::E2m1PositiveZero),
        _ => Err(format!("unknown repack lookup table `{name}`")),
    }
}

fn lower_bit_segments(
    plane: &PlaneInfo,
    entries: u32,
    exponent: i32,
    segments: &[OwnedSegment],
) -> Result<PlaneRepackRecipe, String> {
    if let PlaneEncoding::Dense(dtype) = plane.encoding {
        if dtype == DType::F16 || exponent != 0 {
            return Err(format!(
                "plane `{}`: dense f16 or scaled plane must use `f16(...)` route",
                plane.name
            ));
        }
    }
    if !segments.first().is_some_and(|s| s.from == 0)
        || !segments.windows(2).all(|w| w[0].from < w[1].from)
        || !segments.iter().all(|s| s.from < entries)
    {
        return Err(format!(
            "plane `{}`: route segments do not partition 0..{entries}",
            plane.name
        ));
    }
    let carried = match plane.encoding {
        PlaneEncoding::Grid(grid) => Some(grid.carried_bit()),
        _ => None,
    };
    for seg in segments {
        let width: u32 = seg.parts.iter().map(|p| p.bits).sum();
        if width != plane.entry_bits && Some(width) != carried {
            return Err(format!(
                "plane `{}`: route width ({width}) does not match entry_bits ({})",
                plane.name, plane.entry_bits
            ));
        }
    }
    build_routes(plane, entries, |entry, bit| {
        let seg = segments
            .iter()
            .rev()
            .find(|s| s.from <= entry)
            .ok_or_else(|| format!("plane `{}`: no segment covers entry {entry}", plane.name))?;
        part_bit(&seg.parts, entry - seg.from, bit)
    })
}

fn build_routes(
    plane: &PlaneInfo,
    entries: u32,
    entry_bit: impl Fn(u32, u32) -> Result<Option<u32>, String>,
) -> Result<PlaneRepackRecipe, String> {
    let bits = plane.entry_bits;
    let total_bits = plane.bytes_per_group * 8;
    let mut out = Vec::with_capacity(total_bits as usize);
    for bit in 0..total_bits {
        let (entry, b) = (bit / bits, bit % bits);
        if entry < entries {
            out.push(entry_bit(entry, b)?);
        } else {
            out.push(None);
        }
    }
    Ok(PlaneRepackRecipe::BitRoutes(out))
}

fn part_bit(parts: &[Part], entry: u32, bit: u32) -> Result<Option<u32>, String> {
    let mut first = 0;
    for part in parts {
        if bit < first + part.bits {
            return Ok(Some(part.at(entry)? + bit - first));
        }
        first += part.bits;
    }
    Ok(None)
}

fn validate_repack_recipe(
    source: &ExternalPacketLayout,
    destination: &PackedPacketLayout,
    recipe: &PacketRepackRecipe,
) -> Result<(), String> {
    if source.packet_size == 0 {
        return Err("external packet size is zero".into());
    }
    if source.logical_group != destination.group {
        return Err(format!(
            "external logical_group ({}) != destination group ({})",
            source.logical_group, destination.group
        ));
    }
    if recipe.planes.len() != destination.planes.len() {
        return Err("repack recipe plane count mismatch".into());
    }
    let source_bits = source
        .packet_size
        .checked_mul(8)
        .ok_or_else(|| "external packet bit count overflows u32".to_owned())?;

    fn validate_expr(expr: &RepackExpr, source_bits: u32) -> Result<(), String> {
        match expr {
            RepackExpr::SourceBits { bit, width } => {
                let w = u32::from(*width);
                if !(1..=32).contains(&w) {
                    return Err(format!("SourceBits width {w} out of 1..=32"));
                }
                if !bit.checked_add(w).is_some_and(|end| end <= source_bits) {
                    return Err(format!(
                        "SourceBits [{bit}..{}) exceeds source packet ({source_bits} bits)",
                        bit + w
                    ));
                }
                Ok(())
            }
            RepackExpr::F16ToF32(inner) => {
                if !matches!(**inner, RepackExpr::SourceBits { width: 16, .. }) {
                    return Err("F16ToF32 must wrap a 16-bit SourceBits".into());
                }
                validate_expr(inner, source_bits)
            }
            RepackExpr::ScaleF32 { value, exponent } => {
                if !matches!(**value, RepackExpr::F16ToF32(_)) || exponent.unsigned_abs() > 8 {
                    return Err("ScaleF32 must scale an F16ToF32 with |exponent| <= 8".into());
                }
                validate_expr(value, source_bits)
            }
            RepackExpr::Lookup { index, table } => {
                validate_expr(index, source_bits)?;
                let (min, max) = integer_range(index);
                if min < 0 || max >= table.values().len() as i64 {
                    return Err(format!(
                        "Lookup index range [{min}, {max}] out of bounds for table len {}",
                        table.values().len()
                    ));
                }
                Ok(())
            }
        }
    }

    for (plane, plane_recipe) in destination.planes.iter().zip(&recipe.planes) {
        let plane_bits = plane
            .bytes_per_group
            .checked_mul(8)
            .ok_or_else(|| "destination plane bit count overflows u32".to_owned())?;
        match plane_recipe {
            PlaneRepackRecipe::BitRoutes(routes) => {
                if routes.len() as u32 != plane_bits {
                    return Err(format!(
                        "plane `{}`: BitRoutes len ({}) != plane bits ({plane_bits})",
                        plane.name,
                        routes.len()
                    ));
                }
                if let Some(&bad) = routes.iter().flatten().find(|&&s| s >= source_bits) {
                    return Err(format!(
                        "plane `{}`: bit route reads bit {bad} >= source_bits ({source_bits})",
                        plane.name
                    ));
                }
            }
            PlaneRepackRecipe::DenseValues(values) => {
                let PlaneEncoding::Dense(dtype) = plane.encoding else {
                    return Err(format!(
                        "plane `{}`: DenseValues targets non-dense plane",
                        plane.name
                    ));
                };
                let elements = plane.bytes_per_group / dtype.bytes();
                if values.len() as u32 != elements {
                    return Err(format!(
                        "plane `{}`: DenseValues len ({}) != elements ({elements})",
                        plane.name,
                        values.len()
                    ));
                }
                for expr in values {
                    validate_expr(expr, source_bits)?;
                }
            }
            PlaneRepackRecipe::PackedEntries(values) => {
                if values
                    .len()
                    .checked_mul(plane.entry_bits as usize)
                    != Some(plane_bits as usize)
                {
                    return Err(format!(
                        "plane `{}`: PackedEntries len ({}) * entry_bits ({}) != plane_bits ({plane_bits})",
                        plane.name,
                        values.len(),
                        plane.entry_bits
                    ));
                }
                let (low, high) = match &plane.encoding {
                    PlaneEncoding::Packed {
                        bits,
                        interpretation: CodeInterpretation::TwosComplement,
                    } => (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1),
                    PlaneEncoding::Packed { .. } | PlaneEncoding::SignedLocal { .. } => {
                        let bits = plane.encoding.entry_bits();
                        (0, (1i64 << bits) - 1)
                    }
                    PlaneEncoding::Grid(grid) => (0, (1i64 << grid.entry_bits()) - 1),
                    PlaneEncoding::FloatCode { format } => (0, (1i64 << format.bits()) - 1),
                    PlaneEncoding::Dense(_) => {
                        return Err(format!(
                            "plane `{}`: PackedEntries targets dense plane",
                            plane.name
                        ));
                    }
                };
                for expr in values {
                    validate_expr(expr, source_bits)?;
                    let (min, max) = integer_range(expr);
                    if min < low || max > high {
                        return Err(format!(
                            "plane `{}`: PackedEntries value range [{min}, {max}] exceeds [{low}, {high}]",
                            plane.name
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

fn integer_range(expr: &RepackExpr) -> (i64, i64) {
    match expr {
        RepackExpr::SourceBits { width, .. } => (0, (1i64 << width) - 1),
        RepackExpr::Lookup { table, .. } => (
            i64::from(*table.values().iter().min().expect("lookup table nonempty")),
            i64::from(*table.values().iter().max().expect("lookup table nonempty")),
        ),
        RepackExpr::F16ToF32(_) | RepackExpr::ScaleF32 { .. } => {
            unreachable!("float expression in integer repack context")
        }
    }
}

// ===========================================================================
// Parity Unit Tests against `crate::registry::*`
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry;
    use crate::program::ast::Item;
    use crate::program::parser::parse_module;

    fn parse_and_lower(src: &str) -> LoweredReprCatalog {
        let module = parse_module(src).expect("declarative repr source must parse");
        let decls: Vec<ReprDecl> = module
            .items
            .into_iter()
            .filter_map(|item| match item {
                Item::Repr(r) => Some(r),
                _ => None,
            })
            .collect();
        lower_repr_decls(&decls).expect("lower_repr_decls must succeed")
    }

    /// Assert exact field-by-field parity between a lowered `RepresentationInfo`
    /// and the authoritative `crate::registry::representation_info`.
    fn assert_repr_parity(catalog: &LoweredReprCatalog, storage_name: &str) {
        let lowered = catalog
            .representation(storage_name)
            .unwrap_or_else(|| panic!("lowered catalog missing `{storage_name}`"));
        let reg_id = registry::representation(storage_name)
            .unwrap_or_else(|| panic!("registry missing `{storage_name}`"));
        let expected = registry::representation_info(reg_id);

        assert_eq!(
            lowered.id.key(),
            expected.id.key(),
            "`{storage_name}`: RepresentationId key mismatch"
        );
        assert_eq!(lowered.name, expected.name, "`{storage_name}`: name mismatch");
        assert_eq!(
            lowered.representation, expected.representation,
            "`{storage_name}`: representation mismatch"
        );
        assert_eq!(
            lowered.layout, expected.layout,
            "`{storage_name}`: layout mismatch"
        );
        assert_eq!(
            lowered.kind, expected.kind,
            "`{storage_name}`: RepresentationKind mismatch"
        );
        assert_eq!(
            lowered.decoded, expected.decoded,
            "`{storage_name}`: decoded dtype mismatch"
        );
        assert_eq!(
            lowered.access, expected.access,
            "`{storage_name}`: access mismatch"
        );
        assert_eq!(
            lowered.operands, expected.operands,
            "`{storage_name}`: operands mismatch"
        );

        // Verify relative_rounding_noise parity.
        let lowered_noise = lowered.relative_rounding_noise();
        let expected_noise = expected.relative_rounding_noise();
        match (lowered_noise, expected_noise) {
            (Some(a), Some(b)) => assert!(
                (a - b).abs() <= 1e-15,
                "`{storage_name}`: relative_rounding_noise mismatch: {a} vs {b}"
            ),
            (a, b) => assert_eq!(
                a, b,
                "`{storage_name}`: relative_rounding_noise presence mismatch"
            ),
        }

        // Verify RowGeometry and RowPlaneRole parity for row-tile layouts.
        if let (
            RepresentationKind::PackedRows(l_rows),
            RepresentationKind::PackedRows(e_rows),
        ) = (&lowered.kind, &expected.kind)
        {
            for &k in &[64u64, 256, 1024] {
                assert_eq!(
                    l_rows.geometry(k),
                    e_rows.geometry(k),
                    "`{storage_name}`: RowGeometry({k}) mismatch"
                );
            }
            let l_roles: Vec<_> = l_rows.planes.iter().map(|p| p.role()).collect();
            let e_roles: Vec<_> = e_rows.planes.iter().map(|p| p.role()).collect();
            assert_eq!(l_roles, e_roles, "`{storage_name}`: RowPlaneRole mismatch");
        }
    }

    /// Assert exact parity for DecodeAxes and DecodeRecipe against `crate::registry`.
    fn assert_decode_parity(catalog: &LoweredReprCatalog, repr_name: &str) {
        let reg_id = registry::representation(repr_name)
            .unwrap_or_else(|| panic!("registry missing `{repr_name}`"));
        let expected_axes = registry::coding_axes(reg_id)
            .unwrap_or_else(|| panic!("registry missing coding_axes for `{repr_name}`"));
        let lowered_axes = catalog
            .decode_axes(repr_name)
            .unwrap_or_else(|| panic!("lowered catalog missing decode_axes for `{repr_name}`"));
        assert_eq!(
            lowered_axes, &expected_axes,
            "`{repr_name}`: DecodeAxes mismatch"
        );

        let expected_recipe = registry::decode_recipe(reg_id, DType::F32)
            .unwrap_or_else(|| panic!("registry missing decode_recipe for `{repr_name}`"));
        let lowered_recipe = catalog
            .decode_recipe(repr_name)
            .unwrap_or_else(|| panic!("lowered catalog missing decode_recipe for `{repr_name}`"));
        assert_eq!(
            lowered_recipe, &expected_recipe,
            "`{repr_name}`: DecodeRecipe mismatch"
        );
    }

    /// Assert exact parity for an external-to-resident conversion against `crate::registry`.
    fn assert_conversion_parity(catalog: &LoweredReprCatalog, source: &str, destination: &str) {
        let lowered = catalog
            .conversion(source, destination)
            .unwrap_or_else(|| panic!("lowered catalog missing conversion `{source}->{destination}`"));
        let src_id = registry::representation(source)
            .unwrap_or_else(|| panic!("registry missing source `{source}`"));
        let dst_id = registry::representation(destination)
            .unwrap_or_else(|| panic!("registry missing destination `{destination}`"));
        let expected = registry::representation_conversion(src_id, dst_id)
            .unwrap_or_else(|| panic!("registry missing conversion `{source}->{destination}`"));

        assert_eq!(
            lowered.id.key(),
            expected.id.key(),
            "`{source}->{destination}`: conversion id key mismatch"
        );
        assert_eq!(
            lowered.source.key(),
            expected.source.key(),
            "`{source}->{destination}`: source id key mismatch"
        );
        assert_eq!(
            lowered.destination.key(),
            expected.destination.key(),
            "`{source}->{destination}`: destination id key mismatch"
        );
        assert_eq!(
            &lowered.source_layout, expected.source_layout,
            "`{source}->{destination}`: ExternalPacketLayout mismatch"
        );
        match (&lowered.destination_layout, expected.destination_layout) {
            (LoweredConversionLayout::Packet(l), ConversionLayout::Packet(e)) => {
                assert_eq!(l, e, "`{source}->{destination}`: destination Packet layout mismatch");
            }
            (LoweredConversionLayout::Rows(l), ConversionLayout::Rows(e)) => {
                assert_eq!(l, e, "`{source}->{destination}`: destination Rows layout mismatch");
            }
            (l, e) => panic!(
                "`{source}->{destination}`: destination layout kind mismatch: {l:?} vs {e:?}"
            ),
        }
        assert_eq!(
            lowered.recipe, expected.recipe,
            "`{source}->{destination}`: PacketRepackRecipe mismatch"
        );
    }

    #[test]
    fn parity_dense_scalar_formats() {
        let src = r#"
            repr f32: Float {}
            repr f16: Float {}
            repr bf16: Float {}
            repr i32: Numeric {}
            repr u32: Numeric {}
            repr u64: Numeric {}
            repr bool: Repr {}
        "#;
        let catalog = parse_and_lower(src);
        for name in ["f32", "f16", "bf16", "i32", "u32", "u64", "bool"] {
            assert_repr_parity(&catalog, name);
        }
    }

    #[test]
    fn parity_direct_affine_q4g32s() {
        let src = r#"
            repr Q4G32S: Numeric {
                group = 32;
                plane words: u4 @elem;
                plane scale: f16 @sub;
                layouts = [packet, rows16, rows8, mma16, rows32];
                operands = [rounded];

                wire gguf_q4_0(packet_bytes = 18) {
                    route words = split(2 * 8, 4, 32);
                    route scale = f16(run(0, 16));
                }

                fn decode(self) -> [32] f32 {
                    let s = f32(self.scale);
                    par for i in 0..32 {
                        (f32(self.words[i]) - 8.0) * s
                    }
                }
            }
        "#;
        let catalog = parse_and_lower(src);
        assert_decode_parity(&catalog, "q4g32s");
        assert_repr_parity(&catalog, "gguf_q4_0");
        for dst in [
            "q4g32s",
            "q4g32s@rows16",
            "q4g32s@rows8",
            "q4g32s@mma16",
            "q4g32s@rows32",
        ] {
            assert_repr_parity(&catalog, dst);
            assert_conversion_parity(&catalog, "gguf_q4_0", dst);
        }
    }

    #[test]
    fn parity_k_quant_q4k() {
        let src = r#"
            repr Q4K: Numeric {
                super_block = 256;
                sub_block = 32;
                plane words: u4 @elem;
                plane coefficients: [2] u6 @sub;
                plane scale_factor: f16 @super;
                plane bias_factor: f16 @super;
                layouts = [packet, rows16, rows8, mma16, rows32];
                operands = [rounded];

                wire gguf_q4_k(packet_bytes = 144) {
                    route words = split(16 * 8, 4, 64);
                    route coefficients = k_scales;
                    route scale_factor = f16(run(0, 16));
                    route bias_factor = f16(run(2 * 8, 16));
                }

                fn decode(self) -> [256] f32 {
                    let d = f32(self.scale_factor);
                    let dmin = f32(self.bias_factor);
                    par for i in 0..256 {
                        let sb = i / 32;
                        let sc = f32(self.coefficients[sb, 0]);
                        let mn = f32(self.coefficients[sb, 1]);
                        d * sc * f32(self.words[i]) - dmin * mn
                    }
                }
            }
        "#;
        let catalog = parse_and_lower(src);
        assert_decode_parity(&catalog, "q4k");
        assert_repr_parity(&catalog, "gguf_q4_k");
        for dst in [
            "q4k",
            "q4k@rows16",
            "q4k@rows8",
            "q4k@mma16",
            "q4k@rows32",
        ] {
            assert_repr_parity(&catalog, dst);
            assert_conversion_parity(&catalog, "gguf_q4_k", dst);
        }
    }

    #[test]
    fn parity_iq_codebook_iq4xs() {
        let src = r#"
            repr IQ4XS: Numeric {
                super_block = 256;
                sub_block = 32;
                lut codebook = IQ4NL;
                plane words: u4 @elem;
                plane coefficients: u6 @sub;
                plane scale_factor: f16 @super;
                layouts = [packet, rows16, rows8, mma16, rows32];

                wire gguf_iq4_xs(packet_bytes = 136) {
                    route words = split(8 * 8, 4, 32);
                    route coefficients = run(4 * 8, 4) | run(2 * 8, 2);
                    route scale_factor = f16(run(0, 16));
                }

                fn decode(self) -> [256] f32 {
                    let d = f32(self.scale_factor);
                    par for i in 0..256 {
                        let s = f32(self.coefficients[i / 32]) - 32.0;
                        d * s * codebook[self.words[i]]
                    }
                }
            }
        "#;
        let catalog = parse_and_lower(src);
        assert_decode_parity(&catalog, "iq4xs");
        assert_repr_parity(&catalog, "gguf_iq4_xs");
        for dst in [
            "iq4xs",
            "iq4xs@rows16",
            "iq4xs@rows8",
            "iq4xs@mma16",
            "iq4xs@rows32",
        ] {
            assert_repr_parity(&catalog, dst);
            assert_conversion_parity(&catalog, "gguf_iq4_xs", dst);
        }
    }

    #[test]
    fn parity_iq_vector_grids_iq2xxs_iq1s_iq1m() {
        let src = r#"
            repr IQ2XXS: Numeric {
                super_block = 256;
                sub_block = 32;
                grid entries = IQ2XXS(lanes = 8, signs = parity7, entry_bits = 16);
                plane words: u16 @elem;
                plane coefficients: u4 @carried;
                plane scale_factor: f16 @super;
                layouts = [packet, rows16, rows8, mma16, rows32];

                wire gguf_iq2_xxs(packet_bytes = 66) {
                    route words = grouped(2 * 8, 8, 4, 8, 64) | grouped(6 * 8, 7, 4, 7, 64);
                    route coefficients = strided(9 * 8 + 4, 4, 64);
                    route scale_factor = f16(run(0, 16), exp = -3);
                }
            }

            repr IQ1S: Numeric {
                super_block = 256;
                sub_block = 32;
                grid entries = IQ1S(lanes = 8, signs = none, entry_bits = 12);
                plane words: u16 @elem;
                plane coefficients: u4 @carried;
                plane scale_factor: f16 @super;

                wire gguf_iq1_s(packet_bytes = 50) {
                    route words = run(2 * 8, 8) | grouped(34 * 8, 3, 4, 3, 16);
                    route coefficients = strided(35 * 8 + 4, 4, 16);
                    route scale_factor = f16(run(0, 16));
                }
            }

            repr IQ1M: Numeric {
                super_block = 256;
                sub_block = 16;
                grid entries = IQ1S(lanes = 8, signs = none, delta);
                plane words: u16 @elem;
                plane coefficients: u3 @sub;
                plane scale_factor: f16 @super;

                wire gguf_iq1_m(packet_bytes = 56) {
                    route words = run(0, 8) | run(32 * 8, 4);
                    route coefficients = grouped(48 * 8, 3, 4, 3, 16);
                    route scale_factor = f16(
                        run(49 * 8 + 4, 4) | run(51 * 8 + 4, 4) | run(53 * 8 + 4, 4) | run(55 * 8 + 4, 4),
                        exp = -3
                    );
                }
            }
        "#;
        let catalog = parse_and_lower(src);

        for (repr_name, wire_name) in [
            ("iq2xxs", "gguf_iq2_xxs"),
            ("iq1s", "gguf_iq1_s"),
            ("iq1m", "gguf_iq1_m"),
        ] {
            assert_decode_parity(&catalog, repr_name);
            assert_repr_parity(&catalog, wire_name);
            for suffix in ["", "@rows16", "@rows8", "@mma16", "@rows32"] {
                let dst = format!("{repr_name}{suffix}");
                assert_repr_parity(&catalog, &dst);
                assert_conversion_parity(&catalog, wire_name, &dst);
            }
        }
    }

    #[test]
    fn parity_minifloat_nvfp4g16_mxfp8g32_fp8g128() {
        let src = r#"
            repr NVFP4G16: Numeric {
                super_block = 64;
                sub_block = 16;
                lut fp4_codebook = MXFP4;
                plane words: e2m1 @elem;
                plane block_scale: ue4m3 @sub;
                layouts = [packet, rows16, rows8, mma16, rows32];
                operands = [rounded, nvfp4_rows, nvfp4_four_over_six_mae];

                wire gguf_nvfp4(packet_bytes = 36) {
                    route words = e2m1_pos_zero(split(4 * 8, 4, 16));
                    route block_scale = run(0, 8);
                }
            }

            repr MXFP8G32: Numeric {
                group = 32;
                plane words: e4m3 @elem;
                plane block_scale: e8m0 @sub;
                layouts = [packet, rows16, rows8, mma16, rows32];
                operands = [rounded, mxfp8_rows];

                wire gguf_f8_e4m3_e8m0_1x32(packet_bytes = 33, grid_planes = 1x32);
                wire gguf_f8_e4m3_e8m0_32x32(packet_bytes = 33, grid_planes = 32x32);
            }

            repr FP8G128: Numeric {
                group = 128;
                plane words: e4m3 @elem;
                plane scale: f32 @sub;
                layouts = [packet, rows16, rows8, mma16, rows32];
                operands = [rounded];

                wire gguf_f8_e4m3_f32_128x128(packet_bytes = 132, grid_planes = 128x128) {}
            }
        "#;
        let catalog = parse_and_lower(src);

        // NVFP4G16 (including W4A16, W4A4, W4A4-4/6 operand variants across all 5 layouts).
        assert_decode_parity(&catalog, "nvfp4g16");
        assert_repr_parity(&catalog, "gguf_nvfp4");
        for op_suffix in ["", "a4", "a4f"] {
            for layout_suffix in ["", "@rows16", "@rows8", "@mma16", "@rows32"] {
                let dst = format!("nvfp4g16{op_suffix}{layout_suffix}");
                assert_repr_parity(&catalog, &dst);
                assert_conversion_parity(&catalog, "gguf_nvfp4", &dst);
            }
        }

        // MXFP8G32 (both 1x32 and 32x32 companion scale grids, rounded + mxfp8_rows operands).
        assert_decode_parity(&catalog, "mxfp8g32");
        for wire in ["gguf_f8_e4m3_e8m0_1x32", "gguf_f8_e4m3_e8m0_32x32"] {
            assert_repr_parity(&catalog, wire);
            for op_suffix in ["", "a8"] {
                for layout_suffix in ["", "@rows16", "@rows8", "@mma16", "@rows32"] {
                    let dst = format!("mxfp8g32{op_suffix}{layout_suffix}");
                    assert_repr_parity(&catalog, &dst);
                    assert_conversion_parity(&catalog, wire, &dst);
                }
            }
        }

        // FP8G128 (128x128 F32 companion scale grid).
        assert_decode_parity(&catalog, "fp8g128");
        assert_repr_parity(&catalog, "gguf_f8_e4m3_f32_128x128");
        for layout_suffix in ["", "@rows16", "@rows8", "@mma16", "@rows32"] {
            let dst = format!("fp8g128{layout_suffix}");
            assert_repr_parity(&catalog, &dst);
            assert_conversion_parity(&catalog, "gguf_f8_e4m3_f32_128x128", &dst);
        }
    }

    #[test]
    fn parity_tq1_digits_and_f16_to_f32_widening() {
        let src = r#"
            repr Q2G256: Numeric {
                group = 256;
                plane words: u2 @elem;
                plane scale: f16 @sub;

                wire gguf_tq1_0(packet_bytes = 54) {
                    route words = tq1_digits(0);
                    route scale = f16(run(52 * 8, 16));
                }

                fn decode(self) -> [256] f32 {
                    let s = f32(self.scale);
                    par for i in 0..256 {
                        (f32(self.words[i]) - 1.0) * s
                    }
                }
            }

            repr IQ2XS: Numeric {
                super_block = 256;
                sub_block = 16;
                grid entries = IQ2XS(lanes = 8, signs = parity7, entry_bits = 16);
                plane words: u16 @elem;
                plane coefficients: u4 @sub;
                plane scale_factor: f32 @super;

                wire gguf_iq2_xs(packet_bytes = 74) {
                    route words = run(2 * 8, 16);
                    route coefficients = run(66 * 8, 4);
                    route scale_factor = f16(run(0, 16), exp = -3);
                }
            }
        "#;
        let catalog = parse_and_lower(src);

        assert_decode_parity(&catalog, "q2g256");
        assert_repr_parity(&catalog, "gguf_tq1_0");
        for suffix in ["", "@rows16", "@rows8", "@mma16", "@rows32"] {
            let dst = format!("q2g256{suffix}");
            assert_repr_parity(&catalog, &dst);
            assert_conversion_parity(&catalog, "gguf_tq1_0", &dst);
        }

        assert_decode_parity(&catalog, "iq2xs");
        assert_repr_parity(&catalog, "gguf_iq2_xs");
        for suffix in ["", "@rows16", "@rows8", "@mma16", "@rows32"] {
            let dst = format!("iq2xs{suffix}");
            assert_repr_parity(&catalog, &dst);
            assert_conversion_parity(&catalog, "gguf_iq2_xs", &dst);
        }
    }
}
