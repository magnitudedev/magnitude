//! Exact import-time operations on stored tensors (model-family plan §2.3).
//!
//! A family names them in `WeightDescriptor::transforms`. They run on the
//! host over the stored bytes before the ordinary dense or repack import, so
//! the device importers only ever see a plain tensor of the logical shape.
//! Row operations move whole encoded rows and are exact for every encoding;
//! a scale multiplies F32 values once in F32. A second-level scale
//! (`ScaleByTensor`) leaves the stored bytes as they are: it becomes resident
//! beside the weight (`WeightPlan::scale`) and entries apply it to their F32
//! accumulator. A grid of block scales (`ScaleBlocks`) is the source's
//! second plane: every later transform moves its rows with the rows of
//! codes they scale, and the source's bytes are planar as the file stores
//! them, each matrix's codes then its grid (`seismic::GgufScales::Grid`). A
//! weight stored in parts (`AppendRows`) appends each part's rows, each under
//! its own grid, next.

use crate::residency::Stored;
use magnitude_family_contracts::{
    ImportTransform, ProgressiveCodeDepth, ProgressivePlane, RowPart, ScaleCodes,
    ScaledActivations, WeightDescriptor,
};
use seismic::{Element, GgufScales, Grid, GridScale, memory::TransientBuffer};

/// Whether the importer can apply `descriptor`'s transforms to a tensor
/// stored as `source` with `stored` shape, making the shape `descriptor`
/// declares: [`admit_transforms`], checked against it.
pub(crate) fn admit(
    descriptor: &WeightDescriptor,
    stored: &[u64],
    source: Element,
) -> Result<Vec<u64>, String> {
    let shape = admit_transforms(descriptor, stored, source)?;
    if shape != descriptor.shape {
        return Err(format!(
            "{:?}: stored shape {stored:?} transforms to {shape:?}, not {:?}",
            descriptor.name, descriptor.shape
        ));
    }
    Ok(shape)
}

/// Whether the importer can apply `descriptor`'s transforms to a tensor
/// stored as `source` with `stored` shape (whatever shape `descriptor`
/// declares), and the logical shape they produce. Checked at plan time, so
/// an unsupported transform makes the model's plan fail rather than its
/// load.
pub(crate) fn admit_transforms(
    descriptor: &WeightDescriptor,
    stored: &[u64],
    source: Element,
) -> Result<Vec<u64>, String> {
    let dense = source.dtype().is_some();
    // Under a grid a row of its scales scales this many rows of codes.
    let tile_rows = grid(descriptor).map_or(1, |(_, grid)| grid.tile[0]);
    let mut shape = stored.to_vec();
    for (index, transform) in descriptor.transforms.iter().enumerate() {
        match transform {
            ImportTransform::ScaleBlocks { tensor, .. } if index != 0 => {
                return Err(format!(
                    "{:?}: scale grid {tensor:?} scales the tensor as stored, so it is its \
                     first transform",
                    descriptor.name
                ));
            }
            // The grid's rows move with the rows of codes they scale.
            ImportTransform::Rows(range)
                if !(range.start.is_multiple_of(tile_rows) && range.rows.is_multiple_of(tile_rows)) =>
            {
                return Err(format!(
                    "{:?}: rows {}..{} do not start and end on its scale grid's tiles of \
                     {tile_rows} rows",
                    descriptor.name,
                    range.start,
                    range.start + range.rows
                ));
            }
            // Each part's grid follows the grid before it, so the rows before
            // and in every part are whole tile rows.
            ImportTransform::AppendRows { parts }
                if shape.len() >= 2
                    && !std::iter::once(shape[shape.len() - 2])
                        .chain(parts.iter().map(|part| part.rows))
                        .all(|rows| rows.is_multiple_of(tile_rows)) =>
            {
                return Err(format!(
                    "{:?}: the rows {}, then {:?}, of its stored parts are not whole tiles of \
                     {tile_rows} rows of its scale grid",
                    descriptor.name,
                    shape[shape.len() - 2],
                    parts.iter().map(|part| part.rows).collect::<Vec<_>>()
                ));
            }
            ImportTransform::PermuteRows { .. } if tile_rows != 1 => {
                return Err(format!(
                    "{:?}: its rows share scales in tiles of {tile_rows} rows, so they cannot be \
                     permuted",
                    descriptor.name
                ));
            }
            ImportTransform::Rows(_)
            | ImportTransform::PermuteRows { .. }
            | ImportTransform::AppendRows { .. }
                if shape.len() == 1 && !dense =>
            {
                return Err(format!(
                    "{:?}: element rows of a packed vector cannot be selected",
                    descriptor.name
                ));
            }
            ImportTransform::MergeTrailingAxes if !dense || descriptor.transforms.len() != 1 => {
                return Err(format!(
                    "{:?}: trailing axes merge only in dense storage, as the weight's only \
                     transform",
                    descriptor.name
                ));
            }
            ImportTransform::Scale { .. } if source != Element::f32() => {
                return Err(format!(
                    "{:?}: a scale is exact only on F32 storage, not {}",
                    descriptor.name,
                    source.name()
                ));
            }
            ImportTransform::ScaleByTensor { tensor, .. }
            | ImportTransform::ScaleBlocks { tensor, .. }
                if descriptor
                    .transforms
                    .iter()
                    .filter(|other| {
                        matches!(
                            other,
                            ImportTransform::Flatten
                                | ImportTransform::ScaleByTensor { .. }
                                | ImportTransform::ScaleBlocks { .. }
                        )
                    })
                    .count()
                    > 1 =>
            {
                return Err(format!(
                    "{:?}: companion scale tensor {tensor:?} must be the weight's only scale \
                     of its matrices",
                    descriptor.name
                ));
            }
            ImportTransform::ScaleByRow { tensor } => {
                if descriptor
                    .transforms
                    .iter()
                    .filter(|other| {
                        matches!(
                            other,
                            ImportTransform::Flatten
                                | ImportTransform::ScaleByRow { .. }
                                | ImportTransform::ScaleBlocks { .. }
                        )
                    })
                    .count()
                    > 1
                {
                    return Err(format!(
                        "{:?}: companion row scale tensor {tensor:?} cannot combine with Flatten, \
                         ScaleBlocks, or another ScaleByRow",
                        descriptor.name
                    ));
                }
                let mut perm_period: Option<u64> = None;
                for other in &descriptor.transforms {
                    if let ImportTransform::PermuteRows { order } = other {
                        if perm_period.is_some() {
                            return Err(format!(
                                "{:?}: companion row scale tensor {tensor:?} supports at most one \
                                 PermuteRows transform",
                                descriptor.name
                            ));
                        }
                        perm_period = Some(order.len() as u64);
                    }
                }
                if let Some(period) = perm_period {
                    for other in &descriptor.transforms {
                        if let ImportTransform::Rows(range) = other {
                            if !range.start.is_multiple_of(period)
                                || !range.rows.is_multiple_of(period)
                            {
                                return Err(format!(
                                    "{:?}: companion row scale tensor {tensor:?} requires Rows slices \
                                     to align with PermuteRows period {period}",
                                    descriptor.name
                                ));
                            }
                        }
                    }
                }
            }
            // A second-level scale multiplies each stored matrix of a stack;
            // merged, a stack of several has no matrices left to scale.
            ImportTransform::MergeLeadingAxes
                if stored.iter().rev().skip(2).product::<u64>() > 1
                    && descriptor.transforms.iter().any(|other| {
                        matches!(
                            other,
                            ImportTransform::ScaleByTensor { .. }
                                | ImportTransform::ScaleByRow { .. }
                        )
                    }) =>
            {
                return Err(format!(
                    "{:?}: a stack of matrices scaled one by one cannot merge into one matrix",
                    descriptor.name
                ));
            }
            ImportTransform::Progressive { .. } => {
                if placement(descriptor, stored, source)?.is_none() {
                    return Err(format!(
                        "{:?}: a progressive plane must be its descriptor's only transform",
                        descriptor.name
                    ));
                }
            }
            ImportTransform::Shortlist => {
                if !descriptor.is_shortlist() || !crate::shortlist::admits_matrix(source, &shape) {
                    return Err(format!(
                        "{:?}: a shortlist projection must be its descriptor's only transform \
                         or follow a single row slice on a decodable 64-aligned matrix",
                        descriptor.name
                    ));
                }
            }
            ImportTransform::DraftQ4_0 => {
                if !descriptor.is_draft_q4_0() || !crate::shortlist::admits_draft_q4_0(source, stored) {
                    return Err(format!(
                        "{:?}: a draft q4_0 weight must be its descriptor's only transform on a decodable 32-aligned 2D/3D tensor",
                        descriptor.name
                    ));
                }
            }
            ImportTransform::DraftQ8_0 => {
                if !descriptor.is_draft_q8_0() || !crate::shortlist::admits_draft_q8_0(source, stored) {
                    return Err(format!(
                        "{:?}: a draft q8_0 weight must be its descriptor's only transform on a dense 32-aligned 2D/3D tensor",
                        descriptor.name
                    ));
                }
            }
            ImportTransform::SphericalResidualSkip => {
                if !dense
                    || shape.len() != 1
                    || !matches!(
                        descriptor.transforms.as_slice(),
                        [ImportTransform::SphericalResidualSkip]
                            | [ImportTransform::Flatten, ImportTransform::SphericalResidualSkip]
                    )
                {
                    return Err(format!(
                        "{:?}: spherical residual skip requires a 1D dense vector as the weight's only transform (optionally after Flatten)",
                        descriptor.name
                    ));
                }
            }
            ImportTransform::MultiplyBySigmoid { .. } => {
                if !dense
                    || shape.len() != 1
                    || !matches!(
                        descriptor.transforms.as_slice(),
                        [ImportTransform::MultiplyBySigmoid { .. }]
                            | [ImportTransform::Flatten, ImportTransform::MultiplyBySigmoid { .. }]
                    )
                {
                    return Err(format!(
                        "{:?}: multiply-by-sigmoid requires a 1D dense vector as the weight's only transform (optionally after Flatten)",
                        descriptor.name
                    ));
                }
            }
            ImportTransform::SigmoidScale { .. } => {
                if !dense
                    || shape.len() != 1
                    || !matches!(
                        descriptor.transforms.as_slice(),
                        [ImportTransform::SigmoidScale { .. }]
                            | [ImportTransform::Flatten, ImportTransform::SigmoidScale { .. }]
                    )
                {
                    return Err(format!(
                        "{:?}: sigmoid scale requires a 1D dense vector as the weight's only transform (optionally after Flatten)",
                        descriptor.name
                    ));
                }
            }
            ImportTransform::DiagonalRetention { .. } => {
                if !dense
                    || shape.len() != 1
                    || !matches!(
                        descriptor.transforms.as_slice(),
                        [ImportTransform::DiagonalRetention { .. }]
                            | [ImportTransform::Flatten, ImportTransform::DiagonalRetention { .. }]
                    )
                {
                    return Err(format!(
                        "{:?}: diagonal retention requires a 1D dense vector as the weight's only transform (optionally after Flatten)",
                        descriptor.name
                    ));
                }
            }
            _ => {}
        }
        // The shape after this transform: its prefix's, which also checks
        // where in the order it stands.
        shape = WeightDescriptor {
            transforms: descriptor.transforms[..=index].to_vec(),
            ..descriptor.clone()
        }
        .transformed_shape(stored)
        .map_err(|error| error.to_string())?;
    }
    Ok(shape)
}

/// The progressive placement at `depth` of a tensor stored as `source` with
/// `stored` shape: the one admission of a progressive matrix. `None` unless
/// it is a matrix whose columns are nonzero and fit `u32`, and whose rows
/// are whole packets of codes of `depth` that every plane's placement
/// places ([`Placement::of`](crate::progressive::Placement::of)).
pub(crate) fn progressive_matrix(
    depth: ProgressiveCodeDepth,
    stored: &[u64],
    source: Element,
) -> Option<crate::progressive::Placement> {
    let [_, columns] = stored else {
        return None;
    };
    let columns = std::num::NonZeroU32::new(u32::try_from(*columns).ok()?)?;
    crate::progressive::Placement::of(depth, source, columns)
}

/// The progressive plane `descriptor` places
/// ([`WeightDescriptor::progressive`]) of a matrix stored as `source` with
/// `stored` shape, and its placement, if it places one, as
/// [`admit_transforms`] admits it at plan time.
pub(crate) fn placement(
    descriptor: &WeightDescriptor,
    stored: &[u64],
    source: Element,
) -> Result<Option<(ProgressivePlane, crate::progressive::Placement)>, String> {
    let Some((plane, depth)) = descriptor.progressive() else {
        return Ok(None);
    };
    let placement = progressive_matrix(depth, stored, source).ok_or_else(|| {
        format!(
            "{:?}: a progressive plane must place a matrix (columns nonzero and within \
             u32) of whole packets of codes of its depth, whose placed rows' bit \
             positions are within u32",
            descriptor.name
        )
    })?;
    Ok(Some((plane, placement)))
}

/// The stored bytes of one part a weight appends
/// (`ImportTransform::AppendRows`): its own, and its grid's of block scales
/// where it is under one.
pub(crate) struct PartBytes {
    pub bytes: TransientBuffer,
    pub grid: Option<TransientBuffer>,
}

/// The logical source bytes of a tensor with `stored` shape, after
/// `descriptor`'s transforms (admitted by [`admit`]); `grid` is the stored
/// bytes of its grid of block scales, where it has one, and the result then
/// planar: each matrix's codes, then its grid ([`Planes::planar`]).
/// `parts` are those of the parts it appends, in order.
pub(crate) fn apply(
    descriptor: &WeightDescriptor,
    stored: &[u64],
    bytes: TransientBuffer,
    grid: Option<TransientBuffer>,
    parts: &[PartBytes],
) -> Result<TransientBuffer, String> {
    let mut shape = stored.to_vec();
    let mut planes = Planes { own: bytes, grid: None };
    let mut grid = grid;
    let mut scale_codes = None;
    for transform in &descriptor.transforms {
        match transform {
            ImportTransform::AppendRows { parts: appended } => {
                if appended.len() != parts.len() {
                    return Err(format!(
                        "{:?}: {} parts read for {} appended",
                        descriptor.name,
                        parts.len(),
                        appended.len()
                    ));
                }
                let axis = shape.len().saturating_sub(2);
                // A part's codes follow the codes before them, its grid the
                // grid before it: whole tile rows each (`admit`).
                for (RowPart { rows, .. }, part) in appended.iter().zip(parts) {
                    planes
                        .own
                        .extend_from_slice(&part.bytes)
                        .map_err(|error| format!("{:?}: append part bytes: {error}", descriptor.name))?;
                    match (&mut planes.grid, &part.grid, scale_codes) {
                        (Some((grid, _)), Some(added), Some(codes)) => {
                            check_scales(codes, added)?;
                            grid.extend_from_slice(added).map_err(|error| {
                                format!("{:?}: append part grid: {error}", descriptor.name)
                            })?;
                        }
                        (None, None, _) => {}
                        _ => unreachable!("an admitted part is under a grid exactly when its tensor is"),
                    }
                    shape[axis] += rows;
                }
            }
            ImportTransform::ScaleBlocks { tile, codes, .. } => {
                let grid = grid
                    .take()
                    .expect("a weight under a scale grid is stored with it");
                check_scales(*codes, &grid)?;
                scale_codes = Some(*codes);
                planes.grid = Some((grid, to_usize(tile[0])?));
            }
            ImportTransform::Rows(range) => {
                let rows = RowLayout::of(&shape)?;
                let (start, count) = (to_usize(range.start)?, to_usize(range.rows)?);
                for (plane, per) in planes.each() {
                    *plane = rows.select(plane, per, start, count)?;
                }
                *shape
                    .iter_mut()
                    .rev()
                    .nth(rows.axis_from_end)
                    .expect("the row axis exists") = range.rows;
            }
            ImportTransform::PermuteRows { order } => {
                let rows = RowLayout::of(&shape)?;
                let order = order.iter().map(|&row| to_usize(row)).collect::<Result<Vec<_>, _>>()?;
                for (plane, per) in planes.each() {
                    assert_eq!(per, 1, "an admitted permutation moves rows of their own scales");
                    *plane = rows.permute(plane, &order)?;
                }
            }
            ImportTransform::Flatten => shape = vec![shape.iter().product()],
            ImportTransform::MergeTrailingAxes => {
                let (rows, rest) =
                    shape.split_first().expect("admission holds a merged tensor to rank 3 or more");
                shape = vec![*rows, rest.iter().product()];
            }
            ImportTransform::MergeLeadingAxes => {
                let (columns, leading) =
                    shape.split_last().expect("admission holds a merged stack to a matrix or more");
                shape = vec![leading.iter().product(), *columns];
            }
            ImportTransform::Scale { factor } => {
                let factor = *factor as f32;
                for word in planes.own.chunks_exact_mut(4) {
                    let value = f32::from_le_bytes(word.try_into().expect("four bytes"));
                    word.copy_from_slice(&(value * factor).to_le_bytes());
                }
            }
            // Resident beside the weight, not applied to its bytes.
            ImportTransform::ScaleByTensor { .. } | ImportTransform::ScaleByRow { .. } => {}
            ImportTransform::Progressive { .. } => {
                return Err(format!(
                    "{:?}: a progressive plane is placed by `upload_bytes`",
                    descriptor.name
                ));
            }
            ImportTransform::Shortlist | ImportTransform::DraftQ4_0 | ImportTransform::DraftQ8_0 => {
                return Err(format!(
                    "{:?}: a quantized draft weight is quantized by `upload_bytes`",
                    descriptor.name
                ));
            }
            ImportTransform::SphericalResidualSkip
            | ImportTransform::MultiplyBySigmoid { .. }
            | ImportTransform::SigmoidScale { .. }
            | ImportTransform::DiagonalRetention { .. } => {
                return Err(format!(
                    "{:?}: host elementwise transform is computed by `upload_bytes`",
                    descriptor.name
                ));
            }
        }
    }
    planes.planar(&shape)
}

/// Whether the F32 scales of `grid` (`codes`) are ones the engine reads
/// ([`f32_scale`]); an E8M0 scale is any byte.
fn check_scales(codes: ScaleCodes, grid: &[u8]) -> Result<(), String> {
    if codes == ScaleCodes::F32 {
        for (at, value) in grid.chunks_exact(4).enumerate() {
            f32_scale(f32::from_le_bytes(value.try_into().expect("four bytes")))
                .map_err(|reason| format!("scale {at} of the grid: {reason}"))?;
        }
    }
    Ok(())
}

/// A tensor's bytes as [`apply`] moves them: its own, and under a grid of
/// block scales the grid's, each of whose rows scales a tile's rows of the
/// tensor (the count beside it).
struct Planes {
    own: TransientBuffer,
    grid: Option<(TransientBuffer, usize)>,
}

impl Planes {
    /// Each plane, with the rows of the tensor each of its rows covers.
    fn each(&mut self) -> impl Iterator<Item = (&mut TransientBuffer, usize)> {
        std::iter::once((&mut self.own, 1))
            .chain(self.grid.as_mut().map(|(grid, rows)| (grid, *rows)))
    }

    /// The bytes of the tensor of `shape`: its own, or under a grid planar,
    /// as the source lays them (`seismic::GgufScales::Grid`): each matrix's
    /// (every axis before the last two counts matrices) codes, then its
    /// grid.
    fn planar(self, shape: &[u64]) -> Result<TransientBuffer, String> {
        let Some((grid, _)) = self.grid else {
            return Ok(self.own);
        };
        if self.own.is_empty() && grid.is_empty() {
            return Ok(TransientBuffer::new());
        }
        let matrices = shape[..shape.len().saturating_sub(2)].iter().product::<u64>() as usize;
        let (codes, scales) = (self.own.len() / matrices, grid.len() / matrices);
        assert!(
            self.own.len() == codes * matrices && grid.len() == scales * matrices,
            "a stack's codes and grid are its matrices'"
        );
        let total = self
            .own
            .len()
            .checked_add(grid.len())
            .ok_or("planar output byte length overflows usize")?;
        let mut out = TransientBuffer::zeroed(total)
            .map_err(|error| format!("planar output buffer of {total} bytes: {error}"))?;
        let stride = codes + scales;
        for (index, (c, g)) in self
            .own
            .chunks_exact(codes)
            .zip(grid.chunks_exact(scales))
            .enumerate()
        {
            let base = index * stride;
            out[base..base + codes].copy_from_slice(c);
            out[base + codes..base + stride].copy_from_slice(g);
        }
        Ok(out)
    }
}

/// The bytes the importer uploads for `plan`'s weight, `bytes` the stored
/// range of `stored` (its grid's and parts' ranges it reads itself): the
/// transformed bytes in the plan's upload representation. A packed weight
/// whose upload differs from its source is dequantized exactly to F32; a
/// progressive plane is placed from the codes of the stored rows
/// ([`placement`]).
pub(crate) fn upload_bytes(
    plan: &crate::WeightPlan,
    stored: &Stored,
    bytes: TransientBuffer,
) -> Result<TransientBuffer, String> {
    let shape = stored.shape();
    if let Some((plane, placement)) = placement(&plan.descriptor, shape, plan.source)? {
        return crate::progressive::plane(plane, &placement, &bytes);
    }
    if plan.descriptor.is_shortlist() {
        return upload_shortlist_bytes(&plan.descriptor, shape, plan.source, &bytes);
    }
    if plan.descriptor.is_draft_q4_0() {
        return crate::shortlist::quantize_q4_0(plan.source, shape, &bytes);
    }
    if plan.descriptor.is_draft_q8_0() {
        return crate::shortlist::quantize_q8_0(plan.source, shape, &bytes);
    }
    match plan.descriptor.transforms.as_slice() {
        [ImportTransform::SphericalResidualSkip]
        | [ImportTransform::Flatten, ImportTransform::SphericalResidualSkip] => {
            let dtype = plan.source.dtype().ok_or_else(|| {
                format!(
                    "{:?}: spherical residual skip requires dense storage, not {}",
                    plan.descriptor.name,
                    plan.source.name()
                )
            })?;
            return transform_spherical_residual_skip(dtype, &bytes);
        }
        [ImportTransform::MultiplyBySigmoid { tensor }]
        | [ImportTransform::Flatten, ImportTransform::MultiplyBySigmoid { tensor }] => {
            let dtype = plan.source.dtype().ok_or_else(|| {
                format!(
                    "{:?}: multiply-by-sigmoid requires dense storage, not {}",
                    plan.descriptor.name,
                    plan.source.name()
                )
            })?;
            let companion = stored.companion().ok_or_else(|| {
                format!(
                    "{:?}: companion sigmoid tensor {tensor:?} was not loaded",
                    plan.descriptor.name
                )
            })?;
            let companion_bytes = companion.read().map_err(|error| error.to_string())?;
            return transform_multiply_by_sigmoid(dtype, &bytes, companion.dtype, &companion_bytes);
        }
        [ImportTransform::SigmoidScale { scale }]
        | [ImportTransform::Flatten, ImportTransform::SigmoidScale { scale }] => {
            let dtype = plan.source.dtype().ok_or_else(|| {
                format!(
                    "{:?}: sigmoid scale requires dense storage, not {}",
                    plan.descriptor.name,
                    plan.source.name()
                )
            })?;
            return transform_sigmoid_scale(dtype, &bytes, *scale);
        }
        [ImportTransform::DiagonalRetention { max_forget }]
        | [ImportTransform::Flatten, ImportTransform::DiagonalRetention { max_forget }] => {
            let dtype = plan.source.dtype().ok_or_else(|| {
                format!(
                    "{:?}: diagonal retention requires dense storage, not {}",
                    plan.descriptor.name,
                    plan.source.name()
                )
            })?;
            return transform_diagonal_retention(dtype, &bytes, *max_forget);
        }
        _ => {}
    }
    let grid = stored
        .grid()
        .map(|grid| grid.read().map_err(|error| error.to_string()))
        .transpose()?;
    let parts = stored
        .parts()
        .iter()
        .map(|part| part.read().map_err(|error| error.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let (descriptor, source, upload) = (&plan.descriptor, plan.source, plan.upload);
    let transformed = apply(descriptor, shape, bytes, grid, &parts)?;
    if upload == source {
        return Ok(transformed);
    }
    dequantize(source, &descriptor.shape, &transformed)
}

/// As [`upload_bytes`], writing directly into caller-owned `dst` (e.g. a
/// unified-memory upload tensor's `shared_address()`) to avoid double-buffering
/// large transformed outputs whenever the transform produces its result into a
/// pre-sized slice.
pub(crate) fn upload_bytes_into(
    plan: &crate::WeightPlan,
    stored: &Stored,
    bytes: TransientBuffer,
    dst: &mut [u8],
) -> Result<(), String> {
    let shape = stored.shape();
    if let Some((plane, placement)) = placement(&plan.descriptor, shape, plan.source)? {
        return crate::progressive::plane_into(plane, &placement, &bytes, dst);
    }
    if plan.descriptor.is_shortlist() {
        return upload_shortlist_bytes_into(&plan.descriptor, shape, plan.source, &bytes, dst);
    }
    if plan.descriptor.is_draft_q4_0() {
        return crate::shortlist::quantize_q4_0_into(plan.source, shape, &bytes, dst);
    }
    if plan.descriptor.is_draft_q8_0() {
        return crate::shortlist::quantize_q8_0_into(plan.source, shape, &bytes, dst);
    }
    if plan.upload != plan.source
        && plan.descriptor.transforms.iter().all(|t| {
            matches!(
                t,
                ImportTransform::ScaleByTensor { .. } | ImportTransform::ScaleByRow { .. }
            )
        })
    {
        return dequantize_into(plan.source, &plan.descriptor.shape, &bytes, dst);
    }
    let produced = upload_bytes(plan, stored, bytes)?;
    if dst.len() != produced.len() {
        return Err("transformed source byte length differs from its tensor".into());
    }
    dst.copy_from_slice(&produced);
    Ok(())
}

/// Produce the `gguf_q2_0` upload bytes for a shortlist descriptor (`[Shortlist]`
/// or `[Rows(range), Shortlist]`), slicing the stored matrix zero-copy via
/// [`RowLayout`] before quantizing the resolved logical rows.
fn upload_shortlist_bytes(
    descriptor: &WeightDescriptor,
    stored_shape: &[u64],
    source: Element,
    bytes: &[u8],
) -> Result<TransientBuffer, String> {
    let logical_shape = admit(descriptor, stored_shape, source)?;
    let slice = match descriptor.transforms[..] {
        [ImportTransform::Shortlist] => bytes,
        [ImportTransform::Rows(range), ImportTransform::Shortlist] => {
            let rows = RowLayout::of(stored_shape)?;
            let (start, count) = (to_usize(range.start)?, to_usize(range.rows)?);
            rows.select_matrix_slice(bytes, 1, start, count)
        }
        _ => unreachable!("is_shortlist only admits [Shortlist] or [Rows, Shortlist]"),
    };
    crate::shortlist::quantize(source, &logical_shape, slice)
}

fn upload_shortlist_bytes_into(
    descriptor: &WeightDescriptor,
    stored_shape: &[u64],
    source: Element,
    bytes: &[u8],
    dst: &mut [u8],
) -> Result<(), String> {
    let logical_shape = admit(descriptor, stored_shape, source)?;
    let slice = match descriptor.transforms[..] {
        [ImportTransform::Shortlist] => bytes,
        [ImportTransform::Rows(range), ImportTransform::Shortlist] => {
            let rows = RowLayout::of(stored_shape)?;
            let (start, count) = (to_usize(range.start)?, to_usize(range.rows)?);
            rows.select_matrix_slice(bytes, 1, start, count)
        }
        _ => unreachable!("is_shortlist only admits [Shortlist] or [Rows, Shortlist]"),
    };
    crate::shortlist::quantize_into(source, &logical_shape, slice, dst)
}

/// Where the scales of a weight `descriptor` names are
/// (`seismic::GgufScales`): in its stored tensor's own blocks, or under its
/// grid of block scales.
pub(crate) fn stored_scales(descriptor: &WeightDescriptor) -> GgufScales {
    grid(descriptor).map_or(GgufScales::Own, |(_, grid)| GgufScales::Grid(grid))
}

/// The grid of block scales of `codes` tiling a matrix by `tile`: the one
/// map from a family's grid (`ImportTransform::ScaleBlocks`) to the
/// registry's (`seismic::Grid`), whose source a weight under it is read as
/// when the registry registers one.
pub(crate) fn scale_grid(codes: ScaleCodes, tile: [u64; 2]) -> Grid {
    let scale = match codes {
        ScaleCodes::Ue8m0 => GridScale::E8m0,
        ScaleCodes::F32 => GridScale::F32,
    };
    Grid { scale, tile }
}

/// The parts whose rows `descriptor` appends (`ImportTransform::AppendRows`),
/// in order: none unless it appends some.
pub(crate) fn appended(descriptor: &WeightDescriptor) -> &[RowPart] {
    descriptor
        .transforms
        .iter()
        .find_map(|transform| match transform {
            ImportTransform::AppendRows { parts } => Some(&parts[..]),
            _ => None,
        })
        .unwrap_or(&[])
}

/// The shape a part `descriptor` appends, stored with `stored` shape, has
/// as it is read: through the transforms before `AppendRows`, as the
/// tensor's own.
pub(crate) fn read_part(descriptor: &WeightDescriptor, stored: &[u64]) -> Result<Vec<u64>, String> {
    let before = descriptor
        .transforms
        .iter()
        .take_while(|transform| !matches!(transform, ImportTransform::AppendRows { .. }))
        .cloned()
        .collect();
    WeightDescriptor { transforms: before, ..descriptor.clone() }
        .transformed_shape(stored)
        .map_err(|error| error.to_string())
}

/// The stored grid of block scales `descriptor` names
/// (`ImportTransform::ScaleBlocks`), with what it is ([`scale_grid`]), when
/// it has one (at most one, [`admit`]).
pub(crate) fn grid(descriptor: &WeightDescriptor) -> Option<(&str, Grid)> {
    descriptor
        .transforms
        .iter()
        .find_map(|transform| match transform {
            ImportTransform::ScaleBlocks {
                tensor,
                tile,
                codes,
                ..
            } => Some((tensor.as_str(), scale_grid(*codes, *tile))),
            _ => None,
        })
}

/// The stored tensors one row of `descriptor`'s matrix is read from, in the
/// order [`assemble_row`] takes their ranges: its own tensor, then its grid
/// of block scales where it has one (the importer's two inputs, `Stored`).
pub(crate) fn row_tensors(descriptor: &WeightDescriptor) -> Vec<&str> {
    std::iter::once(descriptor.name.as_str())
        .chain(grid(descriptor).map(|(name, _)| name))
        .collect()
}

/// One row of `width` values of `descriptor`'s matrix as its source holds
/// it, from `ranges`, that row's range of each of its [`row_tensors`] in
/// order: the importer's own transforms ([`apply`]) over a `[1, width]`
/// matrix, under a grid planar (the row's codes, then its row of the grid).
/// The plan admitted only transforms that act within a row, so a row's
/// ranges are its whole input.
pub(crate) fn assemble_row(
    descriptor: &WeightDescriptor,
    width: u64,
    ranges: &[&[u8]],
) -> Result<Vec<u8>, String> {
    let [own, grid @ ..] = ranges else {
        return Err(format!("{:?}: a row is read from no range", descriptor.name));
    };
    if ranges.len() != row_tensors(descriptor).len() {
        return Err(format!(
            "{:?}: {} ranges of a row read from {} tensors",
            descriptor.name,
            ranges.len(),
            row_tensors(descriptor).len()
        ));
    }
    // A stored table appends no parts (`push_stored_table`).
    let own = TransientBuffer::from_slice(own)
        .map_err(|error| format!("{:?}: row bytes: {error}", descriptor.name))?;
    let grid = grid
        .first()
        .copied()
        .map(|g| {
            TransientBuffer::from_slice(g)
                .map_err(|error| format!("{:?}: row grid: {error}", descriptor.name))
        })
        .transpose()?;
    apply(descriptor, &[1, width], own, grid, &[]).map(TransientBuffer::into_vec)
}

/// Whether `scale`, an F32 block scale (`ScaleCodes::F32`), is one the
/// engine reads: finite, and zero or of magnitude at least 2^-117. A
/// value is the code times its scale, one F32 product (`fp8g128`), which
/// every decoder forms exactly; the bound keeps every nonzero product, at
/// least `2^-117 · 2^-9` (E4M3's least value), an F32 normal, which a
/// device that flushes subnormals keeps too. A checkpoint's scales are
/// amax / 448, far above it.
fn f32_scale(scale: f32) -> Result<(), String> {
    // 2^-117: biased exponent 127 - 117, no mantissa.
    const LEAST: f32 = f32::from_bits((127 - 117) << 23);
    if !scale.is_finite() {
        return Err(format!("{scale} is not finite"));
    }
    if scale != 0.0 && scale.abs() < LEAST {
        return Err(format!(
            "{scale:e} is below 2^-117, where a code's value under it can be an F32 subnormal"
        ));
    }
    Ok(())
}

/// Whether `descriptor`'s host transform outputs F32 values regardless of its
/// stored dense dtype (`SphericalResidualSkip` or `MultiplyBySigmoid`).
pub(crate) fn produces_f32(descriptor: &WeightDescriptor) -> bool {
    matches!(
        descriptor.transforms.as_slice(),
        [ImportTransform::SphericalResidualSkip]
            | [ImportTransform::Flatten, ImportTransform::SphericalResidualSkip]
            | [ImportTransform::MultiplyBySigmoid { .. }]
            | [ImportTransform::Flatten, ImportTransform::MultiplyBySigmoid { .. }]
            | [ImportTransform::SigmoidScale { .. }]
            | [ImportTransform::Flatten, ImportTransform::SigmoidScale { .. }]
            | [ImportTransform::DiagonalRetention { .. }]
            | [ImportTransform::Flatten, ImportTransform::DiagonalRetention { .. }]
    )
}

/// The stored companion tensor whose sigmoid scales `descriptor`
/// (`ImportTransform::MultiplyBySigmoid`), when it has one.
pub(crate) fn companion_sigmoid(descriptor: &WeightDescriptor) -> Option<&str> {
    match descriptor.transforms.as_slice() {
        [ImportTransform::MultiplyBySigmoid { tensor }]
        | [ImportTransform::Flatten, ImportTransform::MultiplyBySigmoid { tensor }] => {
            Some(tensor.as_str())
        }
        _ => None,
    }
}

/// Decode a dense F32/F16/BF16 byte slice into exact F64 values.
fn decode_dense_f64(dtype: seismic::DType, bytes: &[u8]) -> Result<Vec<f64>, String> {
    match dtype {
        seismic::DType::F32 => {
            if !bytes.len().is_multiple_of(4) {
                return Err("F32 vector byte length is not a multiple of 4".into());
            }
            Ok(bytes
                .chunks_exact(4)
                .map(|word| f64::from(f32::from_le_bytes(word.try_into().expect("four bytes"))))
                .collect())
        }
        seismic::DType::F16 | seismic::DType::BF16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(format!("{dtype:?} vector byte length is not a multiple of 2"));
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|word| {
                    let bits = u16::from_le_bytes(word.try_into().expect("two bytes"));
                    seismic::exact_f64(dtype, u32::from(bits))
                })
                .collect())
        }
        other => Err(format!("unsupported dense floating dtype {other:?}")),
    }
}

/// Map each element `g` of a dense 1D vector to `sqrt(1 - sigmoid(g)^2)` in
/// F64, stably avoiding cancellation for large positive `g`, rounded to F32.
fn transform_spherical_residual_skip(
    dtype: seismic::DType,
    bytes: &[u8],
) -> Result<TransientBuffer, String> {
    let values = decode_dense_f64(dtype, bytes)?;
    let mut out = TransientBuffer::with_capacity(values.len() * 4)
        .map_err(|error| format!("spherical residual skip output buffer: {error}"))?;
    for g in values {
        let s = 1.0 / (1.0 + (-g).exp());
        let r = if g < 1.0 {
            (1.0 - s * s).sqrt()
        } else {
            s * (2.0 * (-g).exp() + (-2.0 * g).exp()).sqrt()
        };
        out.extend_from_slice(&(r as f32).to_le_bytes())
            .map_err(|error| format!("spherical residual skip output buffer: {error}"))?;
    }
    Ok(out)
}

/// Map each element `x` of a dense 1D vector to `scale * sigmoid(x)` in F64,
/// rounded to F32.
fn transform_sigmoid_scale(
    dtype: seismic::DType,
    bytes: &[u8],
    scale: f64,
) -> Result<TransientBuffer, String> {
    let values = decode_dense_f64(dtype, bytes)?;
    let mut out = TransientBuffer::with_capacity(values.len() * 4)
        .map_err(|error| format!("sigmoid scale output buffer: {error}"))?;
    for x in values {
        let y = scale / (1.0 + (-x).exp());
        out.extend_from_slice(&(y as f32).to_le_bytes())
            .map_err(|error| format!("sigmoid scale output buffer: {error}"))?;
    }
    Ok(out)
}

/// Map a dense 1D vector `[s]` of retention logits to the `[s, s]` diagonal
/// F32 matrix `diag(1 - max_forget * sigmoid(-x))`.
fn transform_diagonal_retention(
    dtype: seismic::DType,
    bytes: &[u8],
    max_forget: f64,
) -> Result<TransientBuffer, String> {
    let values = decode_dense_f64(dtype, bytes)?;
    let s = values.len();
    let total = s
        .checked_mul(s)
        .and_then(|n| n.checked_mul(4))
        .ok_or("diagonal retention output byte length overflows usize")?;
    let mut out = TransientBuffer::zeroed(total)
        .map_err(|error| format!("diagonal retention output buffer: {error}"))?;
    for (i, x) in values.into_iter().enumerate() {
        let diag = (1.0 - max_forget / (1.0 + x.exp())) as f32;
        let offset = (i * s + i) * 4;
        out[offset..offset + 4].copy_from_slice(&diag.to_le_bytes());
    }
    Ok(out)
}

/// Multiply each element `w` of a dense 1D vector by `sigmoid(g)` from a
/// companion dense 1D vector in F64, rounded to F32.
fn transform_multiply_by_sigmoid(
    dtype: seismic::DType,
    bytes: &[u8],
    companion_dtype: seismic::DType,
    companion_bytes: &[u8],
) -> Result<TransientBuffer, String> {
    let weights = decode_dense_f64(dtype, bytes)?;
    let gates = decode_dense_f64(companion_dtype, companion_bytes)?;
    if weights.len() != gates.len() {
        return Err(format!(
            "multiply-by-sigmoid length mismatch: weight has {} elements, gate has {}",
            weights.len(),
            gates.len()
        ));
    }
    let mut out = TransientBuffer::with_capacity(weights.len() * 4)
        .map_err(|error| format!("multiply-by-sigmoid output buffer: {error}"))?;
    for (w, g) in weights.into_iter().zip(gates) {
        let s = 1.0 / (1.0 + (-g).exp());
        out.extend_from_slice(&((w * s) as f32).to_le_bytes())
            .map_err(|error| format!("multiply-by-sigmoid output buffer: {error}"))?;
    }
    Ok(out)
}

/// The stored tensor holding `descriptor`'s second-level scale, when it has
/// one (at most one, [`admit`]).
pub(crate) fn scale_tensor(descriptor: &WeightDescriptor) -> Option<&str> {
    descriptor
        .transforms
        .iter()
        .find_map(|transform| match transform {
            ImportTransform::ScaleByTensor { tensor, .. } => Some(tensor.as_str()),
            _ => None,
        })
}

/// The stored tensor holding `descriptor`'s per-row F16 epilogue scale, when
/// it has one (at most one, [`admit`]).
pub(crate) fn row_scale_tensor(descriptor: &WeightDescriptor) -> Option<&str> {
    descriptor
        .transforms
        .iter()
        .find_map(|transform| match transform {
            ImportTransform::ScaleByRow { tensor } => Some(tensor.as_str()),
            _ => None,
        })
}

/// The starting row offset produced by any `ImportTransform::Rows` slices on
/// `descriptor` (for slicing a companion `ScaleByRow` tensor in lockstep).
pub(crate) fn row_scale_offset(descriptor: &WeightDescriptor) -> u64 {
    descriptor
        .transforms
        .iter()
        .filter_map(|transform| match transform {
            ImportTransform::Rows(range) => Some(range.start),
            _ => None,
        })
        .sum()
}

/// The periodic row permutation (`ImportTransform::PermuteRows`) on
/// `descriptor` (empty when absent), applied to a companion `ScaleByRow`
/// tensor in lockstep with the weight's rows (`dst[g*P + i] = src[g*P + order[i]]`).
pub(crate) fn row_scale_permutation(descriptor: &WeightDescriptor) -> Vec<u64> {
    descriptor
        .transforms
        .iter()
        .find_map(|transform| match transform {
            ImportTransform::PermuteRows { order } => Some(order.clone()),
            _ => None,
        })
        .unwrap_or_default()
}

/// The activations `descriptor`'s products take: its companion scale's
/// (`ScaleByTensor` or `ScaleBlocks`), or the rounded activation without one.
pub(crate) fn scaled_activations(descriptor: &WeightDescriptor) -> ScaledActivations {
    descriptor
        .transforms
        .iter()
        .find_map(|transform| match transform {
            ImportTransform::ScaleByTensor { activations, .. }
            | ImportTransform::ScaleBlocks { activations, .. } => Some(*activations),
            _ => None,
        })
        .unwrap_or(ScaledActivations::Rounded)
}

/// How a tensor's rows divide into matrices, which its row transforms
/// address.
struct RowLayout {
    /// Matrices of a stack (1 for a matrix or vector).
    matrices: usize,
    /// Rows of each matrix.
    rows: usize,
    /// The row axis counted from the last axis.
    axis_from_end: usize,
}

impl RowLayout {
    fn of(shape: &[u64]) -> Result<Self, String> {
        let (matrices, rows, axis_from_end) = match shape {
            [elements] => (1, *elements, 0),
            [leading @ .., rows, _] => (leading.iter().product(), *rows, 1),
            [] => return Err("a scalar has no rows".into()),
        };
        Ok(Self {
            matrices: to_usize(matrices)?,
            rows: to_usize(rows)?,
            axis_from_end,
        })
    }

    /// The bytes of a row of `plane`, a row of whose covers `per` of the
    /// tensor's rows: its every matrix's rows' bytes, divided evenly.
    fn row_bytes(&self, plane: &[u8], per: usize) -> usize {
        let rows = self.matrices * self.rows / per;
        let bytes = plane.len().checked_div(rows).unwrap_or(0);
        assert_eq!(bytes * rows, plane.len(), "a plane is whole rows");
        bytes
    }

    /// Byte range of rows `start..start + count` of `matrix` within `plane`,
    /// where each row of `plane` covers `per` tensor rows (`admit_transforms`
    /// ensures `start` and `count` are multiples of `per`).
    fn matrix_range(
        &self,
        plane: &[u8],
        per: usize,
        matrix: usize,
        start: usize,
        count: usize,
    ) -> std::ops::Range<usize> {
        assert!(
            start.is_multiple_of(per) && count.is_multiple_of(per),
            "an admitted range of rows starts and ends on a plane's rows"
        );
        let row_bytes = self.row_bytes(plane, per);
        let (rows, start, count) = (self.rows / per, start / per, count / per);
        let first = (matrix * rows + start) * row_bytes;
        first..first + count * row_bytes
    }

    /// Borrow rows `start..start + count` of a single matrix (`self.matrices == 1`)
    /// without copying.
    fn select_matrix_slice<'a>(
        &self,
        plane: &'a [u8],
        per: usize,
        start: usize,
        count: usize,
    ) -> &'a [u8] {
        assert_eq!(self.matrices, 1, "contiguous row slice requires a single matrix");
        &plane[self.matrix_range(plane, per, 0, start, count)]
    }

    /// Rows `start..start + count` of each matrix of `plane`, a row of
    /// whose covers `per` of the tensor's rows, which the range starts and
    /// ends on ([`admit_transforms`]).
    fn select(
        &self,
        plane: &[u8],
        per: usize,
        start: usize,
        count: usize,
    ) -> Result<TransientBuffer, String> {
        let total = self.matrices * (count / per) * self.row_bytes(plane, per);
        let mut selected = TransientBuffer::with_capacity(total)
            .map_err(|error| format!("row selection buffer of {total} bytes: {error}"))?;
        for matrix in 0..self.matrices {
            selected
                .extend_from_slice(&plane[self.matrix_range(plane, per, matrix, start, count)])
                .map_err(|error| format!("row selection buffer: {error}"))?;
        }
        Ok(selected)
    }

    /// `plane`'s rows, each a row of the tensor, each group of
    /// `order.len()` of them in `order`.
    fn permute(&self, plane: &[u8], order: &[usize]) -> Result<TransientBuffer, String> {
        let row_bytes = self.row_bytes(plane, 1);
        let period = order.len();
        let mut permuted = TransientBuffer::with_capacity(plane.len())
            .map_err(|error| format!("row permutation buffer of {} bytes: {error}", plane.len()))?;
        for group in 0..self.matrices * self.rows / period {
            for &stored_row in order {
                let first = (group * period + stored_row) * row_bytes;
                permuted
                    .extend_from_slice(&plane[first..first + row_bytes])
                    .map_err(|error| format!("row permutation buffer: {error}"))?;
            }
        }
        Ok(permuted)
    }
}

fn to_usize(value: u64) -> Result<usize, String> {
    usize::try_from(value).map_err(|_| "tensor extent exceeds the host address range".into())
}

/// The F32 little-endian values of a `shape` tensor stored as `source`
/// (`bytes`): fast native SIMD decode via the registered `rows16` conversion
/// and CPU row-decode components (`Element::decode_f32_bytes_into_host`). Exact:
/// a packed value (a scale times a code, plus optional bias) is an F32 value.
pub(crate) fn dequantize(
    source: Element,
    shape: &[u64],
    bytes: &[u8],
) -> Result<TransientBuffer, String> {
    let elements = crate::planning::elements(shape)
        .and_then(|count| usize::try_from(count).ok())
        .and_then(|count| count.checked_mul(4))
        .ok_or_else(|| format!("dequantize byte length overflows for shape {shape:?}"))?;
    let mut out = TransientBuffer::zeroed(elements)
        .map_err(|error| format!("dequantize output buffer of {elements} bytes: {error}"))?;
    dequantize_into(source, shape, bytes, &mut out)?;
    Ok(out)
}

/// As [`dequantize`], writing directly into caller-owned `out`.
pub(crate) fn dequantize_into(
    source: Element,
    shape: &[u64],
    bytes: &[u8],
    out: &mut [u8],
) -> Result<(), String> {
    source
        .decode_f32_bytes_into_host(shape, bytes, out)
        .ok_or_else(|| {
            format!(
                "{} cannot be dequantized on the host for shape {shape:?}",
                source.name()
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_family_contracts::RowRange;

    fn descriptor(shape: &[u64], transforms: Vec<ImportTransform>) -> WeightDescriptor {
        WeightDescriptor {
            name: "w".into(),
            shape: shape.to_vec(),
            transforms,
        }
    }

    fn tb(bytes: impl AsRef<[u8]>) -> TransientBuffer {
        TransientBuffer::from_slice(bytes.as_ref()).unwrap()
    }

    fn f32s(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    #[test]
    fn row_ranges_select_rows_of_every_stacked_matrix() {
        // Two stacked [3, 2] matrices; keep rows 1..3 of each.
        let stored = [2, 3, 2];
        let transforms = vec![ImportTransform::Rows(RowRange { start: 1, rows: 2 })];
        let weight = descriptor(&[2, 2, 2], transforms);
        assert_eq!(admit(&weight, &stored, Element::f32()).unwrap(), [2, 2, 2]);
        let values = (0..12).map(|value| value as f32).collect::<Vec<_>>();
        let out = apply(&weight, &stored, tb(f32s(&values)), None, &[]).unwrap();
        assert_eq!(out, f32s(&[2., 3., 4., 5., 8., 9., 10., 11.]));
    }

    #[test]
    fn permutations_reorder_rows_within_each_group_and_move_packed_rows_whole() {
        let stored = [4, 32];
        let weight = descriptor(
            &[4, 32],
            vec![ImportTransform::PermuteRows { order: vec![1, 0] }],
        );
        let q8 = Element::named("gguf_q8_0").unwrap();
        admit(&weight, &stored, q8).unwrap();
        // One Q8_0 block (34 bytes) per row; rows tagged by their first byte.
        let bytes = (0..4u8).flat_map(|row| vec![row; 34]).collect::<Vec<_>>();
        let out = apply(&weight, &stored, tb(bytes), None, &[]).unwrap();
        let tags = out.chunks(34).map(|row| row[0]).collect::<Vec<_>>();
        assert_eq!(tags, [1, 0, 3, 2]);
    }

    #[test]
    fn scales_multiply_f32_once_and_reject_other_storage() {
        let weight = descriptor(&[2], vec![ImportTransform::Scale { factor: 0.5 }]);
        assert!(admit(&weight, &[2], Element::bf16()).is_err());
        admit(&weight, &[2], Element::f32()).unwrap();
        let out = apply(&weight, &[2], tb(f32s(&[3.0, -1.0])), None, &[]).unwrap();
        assert_eq!(out, f32s(&[1.5, -0.5]));
    }

    #[test]
    fn flattening_keeps_bytes_and_second_level_scales_stay_apart_from_them() {
        let flat = descriptor(&[8], vec![ImportTransform::Flatten]);
        assert_eq!(admit(&flat, &[2, 4], Element::f32()).unwrap(), [8]);
        // A stack reads as one matrix of its rows: a table stored with a
        // unit axis, depthwise planes, per-head stacks; a vector is refused.
        let table = descriptor(&[2, 4], vec![ImportTransform::MergeLeadingAxes]);
        assert_eq!(admit(&table, &[1, 2, 4], Element::f32()).unwrap(), [2, 4]);
        assert!(admit(&table, &[2, 2, 4], Element::f32()).is_err());
        assert_eq!(admit(&table, &[1, 2, 1, 4], Element::bf16()).unwrap(), [2, 4]);
        let heads = descriptor(&[8, 4], vec![ImportTransform::MergeLeadingAxes]);
        assert_eq!(admit(&heads, &[2, 4, 4], Element::bf16()).unwrap(), [8, 4]);
        let vector = descriptor(&[4], vec![ImportTransform::MergeLeadingAxes]);
        assert!(admit(&vector, &[4], Element::f32()).is_err());
        let values = f32s(&[1., 2., 3., 4., 5., 6., 7., 8.]);
        assert_eq!(
            apply(&table, &[1, 2, 4], tb(&values), None, &[]).unwrap(),
            values
        );
        let scale = || ImportTransform::ScaleByTensor {
            tensor: "w.scale".into(),
            activations: ScaledActivations::Rounded,
        };
        let scaled = descriptor(&[2, 32], vec![scale()]);
        let q8 = Element::named("gguf_q8_0").unwrap();
        assert_eq!(admit(&scaled, &[2, 32], q8).unwrap(), [2, 32]);
        assert_eq!(scale_tensor(&scaled), Some("w.scale"));
        let bytes = vec![7u8; 68];
        assert_eq!(apply(&scaled, &[2, 32], tb(&bytes), None, &[]).unwrap(), bytes);
        // A flattened matrix has no matrices to scale; one scale per weight.
        let flattened = descriptor(&[64], vec![scale(), ImportTransform::Flatten]);
        assert!(admit(&flattened, &[2, 32], Element::f32()).is_err());
        // Nor has a merged stack of several; a stack of one stays scaled.
        let merged = |shape: &[u64]| descriptor(shape, vec![scale(), ImportTransform::MergeLeadingAxes]);
        assert!(admit(&merged(&[4, 32]), &[2, 2, 32], q8).is_err());
        assert_eq!(admit(&merged(&[2, 32]), &[1, 2, 32], q8).unwrap(), [2, 32]);
        let twice = descriptor(
            &[2, 32],
            vec![
                scale(),
                ImportTransform::ScaleByTensor {
                    tensor: "w.other".into(),
                    activations: ScaledActivations::Rounded,
                },
            ],
        );
        assert!(admit(&twice, &[2, 32], q8).is_err());
    }

    /// A weight stored in parts is its tensor's rows, then each part's, in
    /// order, bytes as stored: of a matrix, and of a vector (elements). The
    /// parts must be read: as many as appended.
    #[test]
    fn appended_parts_follow_the_tensor_rows_as_stored() {
        let part = |tensor: &str, rows| RowPart { tensor: tensor.into(), rows, grid: None };
        let matrix = descriptor(
            &[4, 2],
            vec![ImportTransform::AppendRows { parts: vec![part("k", 2), part("v", 1)] }],
        );
        assert_eq!(admit(&matrix, &[1, 2], Element::bf16()).unwrap(), [4, 2]);
        let bytes = |values: std::ops::Range<u8>| values.flat_map(|value| [value, 0x3f]).collect::<Vec<_>>();
        let parts = [
            PartBytes { bytes: tb(bytes(2..6)), grid: None },
            PartBytes { bytes: tb(bytes(6..8)), grid: None },
        ];
        let out = apply(&matrix, &[1, 2], tb(bytes(0..2)), None, &parts).unwrap();
        assert_eq!(out, bytes(0..8));
        assert!(apply(&matrix, &[1, 2], tb(bytes(0..2)), None, &parts[..1]).is_err());
        let vector = descriptor(&[3], vec![ImportTransform::AppendRows { parts: vec![part("b", 2)] }]);
        assert_eq!(admit(&vector, &[1], Element::f32()).unwrap(), [3]);
        let tail = [PartBytes { bytes: tb(f32s(&[2., 3.])), grid: None }];
        assert_eq!(apply(&vector, &[1], tb(f32s(&[1.])), None, &tail).unwrap(), f32s(&[1., 2., 3.]));
        // A packed vector's elements are no whole blocks to move.
        let q8 = Element::named("gguf_q8_0").unwrap();
        let packed = descriptor(&[64], vec![ImportTransform::AppendRows { parts: vec![part("b", 32)] }]);
        assert!(admit(&packed, &[32], q8).is_err());
    }

    /// Under a grid a weight's bytes are planar, as the file stores them:
    /// each matrix's codes, then its grid, moved as read. A range of rows
    /// takes each matrix's rows of codes and the grid's rows of their
    /// tiles, and so starts and ends on tile rows, or is refused.
    #[test]
    fn a_gridded_weight_is_planar_and_its_row_ranges_take_whole_tile_rows() {
        let grid = |tile| ImportTransform::ScaleBlocks {
            tensor: "w.scale".into(),
            tile,
            codes: ScaleCodes::Ue8m0,
            activations: ScaledActivations::Rounded,
        };
        // Two [2, 64] matrices under [1, 32] tiles: each row's codes its
        // index, each tile's scale its own.
        let stack = descriptor(&[2, 2, 64], vec![grid([1, 32])]);
        let source = Element::named("gguf_f8_e4m3_e8m0_1x32").unwrap();
        admit(&stack, &[2, 2, 64], source).unwrap();
        let codes = (0..4u8).flat_map(|row| [row; 64]).collect::<Vec<_>>();
        let scales = (100..108u8).collect::<Vec<_>>();
        let planar = apply(&stack, &[2, 2, 64], tb(&codes), Some(tb(&scales)), &[]).unwrap();
        assert_eq!(planar, [&codes[..128], &scales[..4], &codes[128..], &scales[4..]].concat());
        assert_eq!(planar.len() as u64, source.canonical_byte_len(&[2, 2, 64]).unwrap());
        // A [96, 32] matrix under [32, 32] tiles: rows 32..96 are its codes'
        // and its grid's tile rows 1..3.
        let rows = |start, rows| {
            descriptor(&[rows, 32], vec![grid([32, 32]), ImportTransform::Rows(RowRange { start, rows })])
        };
        let source = Element::named("gguf_f8_e4m3_e8m0_32x32").unwrap();
        let codes = (0..96u8).flat_map(|row| [row; 32]).collect::<Vec<_>>();
        let scales = [7u8, 8, 9];
        let taken = rows(32, 64);
        assert_eq!(admit(&taken, &[96, 32], source).unwrap(), [64, 32]);
        assert_eq!(apply(&taken, &[96, 32], tb(&codes), Some(tb(scales)), &[]).unwrap(), [&codes[32 * 32..], &scales[1..]].concat());
        let error = admit(&rows(16, 32), &[96, 32], source).unwrap_err();
        assert!(error.contains("tiles of 32 rows"), "{error}");
    }

    /// Parts under grids of their own append their codes, then their grids,
    /// as one planar matrix; a part (or the rows before it) that is not
    /// whole tile rows is refused with its shape, never padded.
    #[test]
    fn appended_parts_under_grids_stay_planar_and_whole_tiles() {
        let part = |tensor: &str, rows| RowPart { tensor: tensor.into(), rows, grid: Some(format!("{tensor}.scale")) };
        let grid = ImportTransform::ScaleBlocks {
            tensor: "q.scale".into(),
            tile: [32, 32],
            codes: ScaleCodes::Ue8m0,
            activations: ScaledActivations::Rounded,
        };
        let source = Element::named("gguf_f8_e4m3_e8m0_32x32").unwrap();
        let weight = |rows, parts| {
            descriptor(&[rows, 32], vec![grid.clone(), ImportTransform::AppendRows { parts }])
        };
        let codes = |rows: u8, tag: u8| vec![tag; rows as usize * 32];
        let stored = weight(96, vec![part("k", 32), part("v", 32)]);
        assert_eq!(admit(&stored, &[32, 32], source).unwrap(), [96, 32]);
        let parts = [
            PartBytes { bytes: tb(codes(32, 2)), grid: Some(tb([12])) },
            PartBytes { bytes: tb(codes(32, 3)), grid: Some(tb([13])) },
        ];
        let out = apply(&stored, &[32, 32], tb(codes(32, 1)), Some(tb([11])), &parts).unwrap();
        assert_eq!(out, [codes(32, 1), codes(32, 2), codes(32, 3), vec![11, 12, 13]].concat());
        assert_eq!(out.len() as u64, source.canonical_byte_len(&[96, 32]).unwrap());
        let error = admit(&weight(80, vec![part("k", 16), part("v", 32)]), &[32, 32], source).unwrap_err();
        assert!(error.contains("[16, 32]") && error.contains("tiles of 32 rows"), "{error}");
    }

    /// A Q8_0 block (an f16 scale, then 32 int8 codes) dequantizes to the
    /// scale times each code, exactly.
    #[test]
    fn q8_0_dequantizes_exactly_to_f32() {
        let mut bytes = 0x3800_u16.to_le_bytes().to_vec(); // 0.5
        bytes.extend((-16i8..16).map(|code| code as u8));
        let source = Element::named("gguf_q8_0").unwrap();
        let values = dequantize(source, &[1, 32], &bytes).unwrap();
        let values = values
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(
            values,
            (-16..16).map(|code| code as f32 * 0.5).collect::<Vec<_>>()
        );
    }

    /// Large Q8_0 vision projector weight matrices (e.g. 4096x4096 = 16.78M
    /// weights, as in `mmproj-LFM3-VL-2B-Q8_0.gguf`) dequantize via the native
    /// multi-threaded SIMD path with exact values across every row and block.
    #[test]
    fn large_q8_0_matrix_dequantizes_fast_and_exactly() {
        let (rows, cols) = (4096usize, 4096usize);
        let blocks_per_row = cols / 32;
        let mut bytes = vec![0u8; rows * blocks_per_row * 34];
        let scale_half = 0x3800_u16.to_le_bytes(); // 0.5
        let scale_quarter = 0x3400_u16.to_le_bytes(); // 0.25
        for r in 0..rows {
            let row_bytes = &mut bytes[r * blocks_per_row * 34..(r + 1) * blocks_per_row * 34];
            let scale = if r % 2 == 0 { scale_half } else { scale_quarter };
            for b in 0..blocks_per_row {
                let block = &mut row_bytes[b * 34..(b + 1) * 34];
                block[0..2].copy_from_slice(&scale);
                let base = ((r + b) % 100) as i8 - 50;
                for i in 0..32 {
                    block[2 + i] = base.wrapping_add(i as i8) as u8;
                }
            }
        }
        let source = Element::named("gguf_q8_0").unwrap();
        let out = dequantize(source, &[rows as u64, cols as u64], &bytes).unwrap();
        assert_eq!(out.len(), rows * cols * 4);
        for &(r, b, i) in &[
            (0, 0, 0),
            (0, 127, 31),
            (1, 0, 15),
            (2047, 64, 17),
            (4095, 127, 31),
        ] {
            let idx = (r * cols + b * 32 + i) * 4;
            let got = f32::from_le_bytes(out[idx..idx + 4].try_into().unwrap());
            let scale = if r % 2 == 0 { 0.5f32 } else { 0.25f32 };
            let code = (((r + b) % 100) as i8 - 50).wrapping_add(i as i8);
            assert_eq!(got, scale * f32::from(code), "mismatch at ({r}, {b}, {i})");
        }
    }

    /// Ordered `Rows(start..start+count) -> Shortlist` with a nonzero row start:
    /// - excludes adversarial padded rows outside the slice (even with huge winning logits),
    /// - keeps the last legal token ID (`count - 1`) selectable, and
    /// - preserves exact compact-head scores matching full-head scores gathered by tokenizer ID.
    #[test]
    fn rows_then_shortlist_excludes_adversarial_padded_rows_and_preserves_last_legal_token() {
        let (stored_rows, cols) = (12usize, 64usize);
        let (start, count) = (3usize, 6usize); // legal stored rows 3..9 -> compact IDs 0..6
        let stored_shape = [stored_rows as u64, cols as u64];
        let logical_shape = [count as u64, cols as u64];

        // Query hidden vector: all ones.
        let hidden = vec![1.0f32; cols];

        // Build full stored matrix:
        // - Prefix rows 0..start and suffix rows (start+count)..stored_rows have HUGE
        //   adversarial weights (+1000.0 => dot = +64_000.0) that would win if leaked.
        // - Legal rows start..start+count have ascending weights so the last legal
        //   token ID (`count - 1 = 5`, stored row 8) has the highest legal score.
        let mut full_matrix = vec![0.0f32; stored_rows * cols];
        for r in 0..stored_rows {
            let val = if r < start || r >= start + count {
                1000.0
            } else {
                let tok = r - start;
                // Distinct values across the legal slice, strictly increasing so
                // `tok = count - 1` is the unique winner.
                -2.0 + (tok as f32) * 1.5
            };
            full_matrix[r * cols..(r + 1) * cols].fill(val);
        }
        let stored_bytes = f32s(&full_matrix);

        let range = RowRange {
            start: start as u64,
            rows: count as u64,
        };
        let shortlist_desc = descriptor(
            &logical_shape,
            vec![ImportTransform::Rows(range), ImportTransform::Shortlist],
        );
        assert!(shortlist_desc.is_shortlist());
        assert_eq!(
            admit(&shortlist_desc, &stored_shape, Element::f32()).unwrap(),
            logical_shape
        );

        let q2_bytes =
            upload_shortlist_bytes(&shortlist_desc, &stored_shape, Element::f32(), &stored_bytes)
                .unwrap();
        let q2 = crate::shortlist::upload_element();
        assert_eq!(
            q2_bytes.len() as u64,
            q2.canonical_byte_len(&logical_shape).unwrap(),
            "shortlist upload must cover only the sliced rows"
        );

        // Decode the 2-bit shortlist rows and score against `hidden`.
        let decoded_bytes = dequantize(q2, &logical_shape, &q2_bytes).unwrap();
        let decoded: Vec<f32> = decoded_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let coarse_scores: Vec<f32> = (0..count)
            .map(|tok| {
                decoded[tok * cols..(tok + 1) * cols]
                    .iter()
                    .zip(&hidden)
                    .map(|(w, h)| w * h)
                    .sum()
            })
            .collect();

        // Adversarial padded rows (score 64_000.0) must never appear in coarse scores.
        for (tok, &score) in coarse_scores.iter().enumerate() {
            assert!(
                score.abs() < 1000.0,
                "adversarial padded row leaked into token {tok}: coarse_score={score}"
            );
        }
        // Last legal token ID (`count - 1`) must be the top coarse selection.
        let (winner, _) = coarse_scores
            .iter()
            .copied()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap();
        assert_eq!(winner, count - 1, "last legal token ID must be selectable");

        // Exact compact head (`Rows(start..start+count)` alone) must match full-head
        // scores gathered by actual stored row ID (`start + tok`) for every legal token.
        let exact_desc = descriptor(&logical_shape, vec![ImportTransform::Rows(range)]);
        let compact_bytes = apply(&exact_desc, &stored_shape, tb(stored_bytes), None, &[]).unwrap();
        let compact: Vec<f32> = compact_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for tok in 0..count {
            let compact_score: f32 = compact[tok * cols..(tok + 1) * cols]
                .iter()
                .zip(&hidden)
                .map(|(w, h)| w * h)
                .sum();
            let full_score: f32 = full_matrix[(start + tok) * cols..(start + tok + 1) * cols]
                .iter()
                .zip(&hidden)
                .map(|(w, h)| w * h)
                .sum();
            assert_eq!(
                compact_score.to_bits(),
                full_score.to_bits(),
                "exact compact score for token {tok} must equal full-head score at row {}",
                start + tok
            );
        }
    }

    /// `admit_transforms` accepts only `[Shortlist]` and `[Rows(range), Shortlist]`,
    /// rejecting reversed orders and any other transform combination.
    #[test]
    fn shortlist_rejects_unsupported_transform_orders_and_combinations() {
        let stored = [8u64, 64];
        let range = RowRange { start: 2, rows: 4 };

        // Admitted patterns:
        let sole = descriptor(&stored, vec![ImportTransform::Shortlist]);
        assert_eq!(admit_transforms(&sole, &stored, Element::f32()).unwrap(), stored);

        let sliced = descriptor(
            &[4, 64],
            vec![ImportTransform::Rows(range), ImportTransform::Shortlist],
        );
        assert_eq!(admit_transforms(&sliced, &stored, Element::f32()).unwrap(), [4, 64]);

        // Out-of-bounds row slice before Shortlist is rejected.
        let oob = descriptor(
            &[4, 64],
            vec![
                ImportTransform::Rows(RowRange { start: 6, rows: 4 }),
                ImportTransform::Shortlist,
            ],
        );
        assert!(admit_transforms(&oob, &stored, Element::f32()).is_err());

        // Disallowed orders and combinations:
        let disallowed: Vec<(&str, Vec<ImportTransform>, Element)> = vec![
            (
                "Shortlist before Rows",
                vec![ImportTransform::Shortlist, ImportTransform::Rows(range)],
                Element::f32(),
            ),
            (
                "double Rows before Shortlist",
                vec![
                    ImportTransform::Rows(RowRange { start: 0, rows: 6 }),
                    ImportTransform::Rows(RowRange { start: 1, rows: 4 }),
                    ImportTransform::Shortlist,
                ],
                Element::f32(),
            ),
            (
                "duplicate Shortlist",
                vec![ImportTransform::Shortlist, ImportTransform::Shortlist],
                Element::f32(),
            ),
            (
                "PermuteRows before Shortlist",
                vec![
                    ImportTransform::PermuteRows { order: vec![1, 0] },
                    ImportTransform::Shortlist,
                ],
                Element::f32(),
            ),
            (
                "Scale before Shortlist",
                vec![
                    ImportTransform::Scale { factor: 0.5 },
                    ImportTransform::Shortlist,
                ],
                Element::f32(),
            ),
            (
                "Scale after Rows -> Shortlist",
                vec![
                    ImportTransform::Rows(range),
                    ImportTransform::Shortlist,
                    ImportTransform::Scale { factor: 0.5 },
                ],
                Element::f32(),
            ),
            (
                "ScaleBlocks before Shortlist",
                vec![
                    ImportTransform::ScaleBlocks {
                        tensor: "w.scale".into(),
                        tile: [1, 32],
                        codes: ScaleCodes::Ue8m0,
                        activations: ScaledActivations::Rounded,
                    },
                    ImportTransform::Shortlist,
                ],
                Element::named("gguf_f8_e4m3_e8m0_1x32").unwrap(),
            ),
        ];

        for (label, transforms, source) in disallowed {
            let desc = descriptor(&[4, 64], transforms);
            assert!(
                !desc.is_shortlist(),
                "{label}: descriptor.is_shortlist() must be false"
            );
            assert!(
                admit_transforms(&desc, &stored, source).is_err(),
                "{label}: admit_transforms must reject unsupported shortlist composition"
            );
        }
    }

    #[test]
    fn spherical_residual_skip_and_multiply_by_sigmoid_transform_dense_vectors_in_f64() {
        let skip_desc = descriptor(&[5], vec![ImportTransform::SphericalResidualSkip]);
        assert!(produces_f32(&skip_desc));
        assert_eq!(companion_sigmoid(&skip_desc), None);
        assert_eq!(admit(&skip_desc, &[5], Element::bf16()).unwrap(), [5]);
        assert_eq!(admit(&skip_desc, &[5], Element::f32()).unwrap(), [5]);
        assert!(admit(&skip_desc, &[5], Element::named("gguf_q8_0").unwrap()).is_err());
        assert!(admit(&skip_desc, &[2, 5], Element::f32()).is_err());

        let gs = [-20.0f32, -1.0, 0.0, 1.0, 15.0];
        let skip_bytes = transform_spherical_residual_skip(seismic::DType::F32, &f32s(&gs)).unwrap();
        let skip_vals: Vec<f32> = skip_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for (&g, &r) in gs.iter().zip(&skip_vals) {
            let g64 = f64::from(g);
            let s = 1.0 / (1.0 + (-g64).exp());
            let expected = if g64 < 1.0 {
                (1.0 - s * s).sqrt()
            } else {
                s * (2.0 * (-g64).exp() + (-2.0 * g64).exp()).sqrt()
            } as f32;
            assert_eq!(r.to_bits(), expected.to_bits(), "g={g}");
        }
        assert!(skip_vals[4] > 0.0 && skip_vals[4].is_finite(), "large g stays positive and finite");

        let mul_desc = descriptor(
            &[5],
            vec![ImportTransform::MultiplyBySigmoid {
                tensor: "gate".into(),
            }],
        );
        assert!(produces_f32(&mul_desc));
        assert_eq!(companion_sigmoid(&mul_desc), Some("gate"));
        assert_eq!(admit(&mul_desc, &[5], Element::bf16()).unwrap(), [5]);

        let ws = [1.5f32, -2.0, 0.5, 3.0, 4.0];
        // Also verify BF16 decoding round-trip (top 16 bits of F32).
        let bf16_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect()
        };
        let mul_bytes = transform_multiply_by_sigmoid(
            seismic::DType::BF16,
            &bf16_bytes(&ws),
            seismic::DType::BF16,
            &bf16_bytes(&gs),
        )
        .unwrap();
        let mul_vals: Vec<f32> = mul_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for ((&w, &g), &out) in ws.iter().zip(&gs).zip(&mul_vals) {
            let w64 = f64::from(f32::from_bits(w.to_bits() & 0xffff_0000));
            let g64 = f64::from(f32::from_bits(g.to_bits() & 0xffff_0000));
            let expected = (w64 / (1.0 + (-g64).exp())) as f32;
            assert_eq!(out.to_bits(), expected.to_bits(), "w={w}, g={g}");
        }
    }

    #[test]
    fn spherical_residual_skip_and_multiply_by_sigmoid_accept_preceding_flatten() {
        let skip_flat = descriptor(
            &[5],
            vec![
                ImportTransform::Flatten,
                ImportTransform::SphericalResidualSkip,
            ],
        );
        assert!(produces_f32(&skip_flat));
        assert_eq!(companion_sigmoid(&skip_flat), None);
        assert_eq!(admit(&skip_flat, &[1, 5], Element::bf16()).unwrap(), [5]);
        assert_eq!(admit(&skip_flat, &[5, 1], Element::f32()).unwrap(), [5]);
        assert_eq!(admit(&skip_flat, &[5], Element::f32()).unwrap(), [5]);
        assert!(admit(&skip_flat, &[1, 5], Element::named("gguf_q8_0").unwrap()).is_err());

        let mul_flat = descriptor(
            &[5],
            vec![
                ImportTransform::Flatten,
                ImportTransform::MultiplyBySigmoid {
                    tensor: "gate".into(),
                },
            ],
        );
        assert!(produces_f32(&mul_flat));
        assert_eq!(companion_sigmoid(&mul_flat), Some("gate"));
        assert_eq!(admit(&mul_flat, &[1, 5], Element::bf16()).unwrap(), [5]);
        assert_eq!(admit(&mul_flat, &[5, 1], Element::f32()).unwrap(), [5]);
        assert_eq!(admit(&mul_flat, &[5], Element::f32()).unwrap(), [5]);
        // Reject unsupported compositions (e.g. Scale before SphericalResidualSkip).
        let bad_skip = descriptor(
            &[5],
            vec![
                ImportTransform::Scale { factor: 2.0 },
                ImportTransform::SphericalResidualSkip,
            ],
        );
        assert!(!produces_f32(&bad_skip));
        assert!(admit(&bad_skip, &[5], Element::f32()).is_err());
    }

    #[test]
    fn sigmoid_scale_and_diagonal_retention_match_mistral5_wide_residual_math() {
        let read_desc = descriptor(&[3], vec![ImportTransform::SigmoidScale { scale: 1.0 }]);
        assert!(produces_f32(&read_desc));
        assert_eq!(admit(&read_desc, &[3], Element::f32()).unwrap(), [3]);
        assert!(admit(&read_desc, &[3], Element::named("gguf_q8_0").unwrap()).is_err());
        assert!(admit(&read_desc, &[1, 3], Element::f32()).is_err());

        // Real NemoChonk Nano wide_res_readout logits vs pre-activated hc_head_read.
        let readout_logits = [1.2734375f32, -2.84375, 0.07861328];
        let readout_bytes =
            transform_sigmoid_scale(seismic::DType::F32, &f32s(&readout_logits), 1.0).unwrap();
        let readout_vals: Vec<f32> = readout_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for (got, expected) in readout_vals.iter().zip([0.781331f32, 0.055005, 0.519643]) {
            assert!((got - expected).abs() < 1e-5, "got {got}, expected {expected}");
        }

        // Real NemoChonk Nano blk.0 attn_wide_res_write logits vs 2 * sigmoid(x).
        let write_logits = [-4.65625f32, -19.375, -3.421875];
        let write_bytes =
            transform_sigmoid_scale(seismic::DType::F32, &f32s(&write_logits), 2.0).unwrap();
        let write_vals: Vec<f32> = write_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for (got, expected) in write_vals.iter().zip([0.018825f32, 0.0, 0.063238]) {
            assert!((got - expected).abs() < 1e-5, "got {got}, expected {expected}");
        }

        // Real NemoChonk Nano blk.0 attn_wide_res_retention logits vs diag(1 - 0.1 * sigmoid(-x)).
        let mix_desc = descriptor(
            &[3, 3],
            vec![ImportTransform::DiagonalRetention { max_forget: 0.1 }],
        );
        assert!(produces_f32(&mix_desc));
        assert_eq!(admit(&mix_desc, &[3], Element::f32()).unwrap(), [3, 3]);
        assert!(admit(&mix_desc, &[3, 3], Element::f32()).is_err());

        let ret_logits = [-5.3125f32, -5.75, -0.92578125];
        let mix_bytes =
            transform_diagonal_retention(seismic::DType::F32, &f32s(&ret_logits), 0.1).unwrap();
        let mix_vals: Vec<f32> = mix_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let expected_mix = [
            0.900491f32, 0.0, 0.0, //
            0.0, 0.900317, 0.0, //
            0.0, 0.0, 0.928378,
        ];
        for (got, expected) in mix_vals.iter().zip(expected_mix) {
            assert!((got - expected).abs() < 1e-5, "got {got}, expected {expected}");
        }
    }
}
