//! The strict tensor binder: every weight a definition names is bound by its
//! exact stored name and shape, and at the end every stored tensor must have
//! been bound.

use crate::{CompanionForm, HeaderError, Metadata, OperandRecipes};
use magnitude_artifacts::gguf::{Directory, Encoding, TensorDescriptor};
use magnitude_family_contracts::{
    checked_product, DefinitionError, ImportTransform, RowPart, ScaleCodes, ScaledActivations,
    WeightDescriptor,
};
use std::collections::{HashMap, HashSet};

/// Whether `name` is a companion scale (`<stem>.scale`, `<stem>.row_scale`, or
/// `<stem>.input_scale`) of a weight `<stem>.weight` admitted by `admits_weight`.
pub fn is_companion_scale(name: &str, admits_weight: impl FnOnce(&str) -> bool) -> bool {
    name.strip_suffix(".scale")
        .or_else(|| name.strip_suffix(".row_scale"))
        .or_else(|| name.strip_suffix(".input_scale"))
        .is_some_and(|stem| admits_weight(&format!("{stem}.weight")))
}

pub struct Tensors<'a> {
    directory: &'a Directory,
    by_name: HashMap<&'a str, &'a TensorDescriptor>,
    bound: HashSet<&'a str>,
    /// Companion scale tensors claimed implicitly by `companion_scale` / `scale_grid`.
    /// Prevents a family from silently double-binding an architectural `.scale` tensor
    /// after its `.weight` counterpart already consumed it as a quantization scale.
    companion_bound: HashSet<&'a str>,
    recipes: OperandRecipes,
    applied_recipes: HashSet<&'a str>,
}

impl<'a> Tensors<'a> {
    /// Opens a strict tensor binder over `metadata`'s directory, parsing and
    /// accounting for any `<arch>.operand_recipe.{version,tensors,recipes}`
    /// declarations from `metadata`.
    pub fn new(metadata: &Metadata<'a>) -> Result<Self, HeaderError> {
        let recipes = metadata.operand_recipes()?;
        let directory = metadata.directory();
        let mut by_name = HashMap::with_capacity(directory.tensors.len());
        for tensor in &directory.tensors {
            by_name.entry(tensor.name.as_str()).or_insert(tensor);
        }
        Ok(Self {
            directory,
            by_name,
            bound: HashSet::with_capacity(directory.tensors.len()),
            companion_bound: HashSet::new(),
            recipes,
            applied_recipes: HashSet::new(),
        })
    }

    fn lookup(&self, name: &str) -> Option<&'a TensorDescriptor> {
        self.by_name.get(name).copied()
    }

    fn stored(&self, name: &str) -> Result<&'a TensorDescriptor, HeaderError> {
        self.lookup(name)
            .ok_or_else(|| HeaderError::MissingWeight(name.to_owned()))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }

    /// The stored GGUF encoding of `name`.
    pub fn encoding(&self, name: &str) -> Result<Encoding, HeaderError> {
        Ok(self.stored(name)?.encoding)
    }

    /// The stored shape of `name`, outermost first.
    pub fn shape(&self, name: &str) -> Result<&'a [u64], HeaderError> {
        Ok(&self.stored(name)?.shape)
    }

    /// The outermost extent of a stored matrix.
    pub fn rows(&self, name: &str) -> Result<u64, HeaderError> {
        match self.shape(name)? {
            [rows, _] => Ok(*rows),
            shape => Err(HeaderError::NotMatrix {
                name: name.to_owned(),
                shape: shape.to_vec(),
            }),
        }
    }

    /// Binds `name` as stored, automatically attaching its stored companion
    /// scale when its encoding carries one (`F8E4M3` block scale grid or
    /// `Nvfp4` per-tensor/per-matrix scale); its stored shape must be `shape`.
    pub fn bind(&mut self, name: &str, shape: &[u64]) -> Result<WeightDescriptor, HeaderError> {
        // A vector stored with a unit axis (`[1, n]` or `[n, 1]`, as some converters write a
        // parameter vector) holds the same elements in the same order as `[n]`.
        if let [length] = *shape {
            let stored = self.stored(name)?.shape.as_slice();
            if stored == [1, length] || stored == [length, 1] {
                return self.bind_transformed(name, stored, vec![ImportTransform::Flatten]);
            }
        }
        self.bind_transformed(name, shape, Vec::new())
    }

    /// Binds a depthwise 1-D convolution kernel of `channels` × `taps`,
    /// accepting 2-D `[channels, taps]`, 3-D `[channels, 1, taps]`, and 4-D
    /// `[1, channels, 1, taps]` layouts and normalizing higher ranks to
    /// `[channels, taps]` via [`ImportTransform::MergeLeadingAxes`].
    pub fn bind_conv1d(
        &mut self,
        name: &str,
        channels: u64,
        taps: u64,
    ) -> Result<WeightDescriptor, HeaderError> {
        match self.stored(name)?.shape.as_slice() {
            [c, 1, k] if *c == channels && *k == taps => self.bind_transformed(
                name,
                &[channels, 1, taps],
                vec![ImportTransform::MergeLeadingAxes],
            ),
            [1, c, 1, k] if *c == channels && *k == taps => self.bind_transformed(
                name,
                &[1, channels, 1, taps],
                vec![ImportTransform::MergeLeadingAxes],
            ),
            _ => self.bind_transformed(name, &[channels, taps], Vec::new()),
        }
    }

    /// The `(rows, cols)` of a matrix stored as `[rows, cols]` or batched with
    /// a leading singleton axis as `[1, rows, cols]`.
    pub fn matrix_or_batched_shape(&self, name: &str) -> Result<(u64, u64), HeaderError> {
        match self.shape(name)? {
            [rows, cols] | [1, rows, cols] => Ok((*rows, *cols)),
            shape => Err(HeaderError::NotMatrix {
                name: name.to_owned(),
                shape: shape.to_vec(),
            }),
        }
    }

    /// Binds a `[rows, cols]` matrix, also accepting a leading singleton axis
    /// `[1, rows, cols]` normalized via [`ImportTransform::MergeLeadingAxes`].
    pub fn bind_matrix_or_batched(
        &mut self,
        name: &str,
        rows: u64,
        cols: u64,
    ) -> Result<WeightDescriptor, HeaderError> {
        match self.stored(name)?.shape.as_slice() {
            [1, r, c] if *r == rows && *c == cols => self.bind_transformed(
                name,
                &[1, rows, cols],
                vec![ImportTransform::MergeLeadingAxes],
            ),
            _ => self.bind_transformed(name, &[rows, cols], Vec::new()),
        }
    }

    /// Accepts `name`, when stored, as a weight the model never reads: its
    /// stored shape must be `shape`, it counts as bound, and no descriptor
    /// names it, so it is never planned or imported.
    pub fn bind_unused(&mut self, name: &str, shape: &[u64]) -> Result<(), HeaderError> {
        if self.contains(name) {
            self.bind(name, shape)?;
        }
        Ok(())
    }

    /// Binds `name`, stored exactly as `stored`, automatically attaching its
    /// encoding-driven companion scale (if any) before applying `transforms`;
    /// the descriptor's shape is the one they produce.
    pub fn bind_transformed(
        &mut self,
        name: &str,
        stored: &[u64],
        transforms: Vec<ImportTransform>,
    ) -> Result<WeightDescriptor, HeaderError> {
        let tensor = self.stored(name)?;
        assert!(
            !self.companion_bound.contains(tensor.name.as_str()),
            "tensor {:?} was already bound as a companion quantization scale; bind architectural `.scale` tensors before their `.weight`",
            tensor.name
        );
        if tensor.shape != stored {
            return Err(HeaderError::WeightShape {
                name: name.to_owned(),
                expected: stored.to_vec(),
                received: tensor.shape.clone(),
            });
        }
        checked_product(stored)?;
        let matrices = match stored {
            [stack, _, _] => *stack,
            _ => 1,
        };
        let mut all_transforms = Vec::with_capacity(transforms.len() + 2);
        if let Some(scale) = self.companion_scale(name, matrices)? {
            all_transforms.push(scale);
        }
        if let Some(row_scale) = self.companion_row_scale(name, stored)? {
            all_transforms.push(row_scale);
        }
        all_transforms.extend(transforms);
        let mut descriptor = WeightDescriptor {
            name: name.to_owned(),
            shape: stored.to_vec(),
            transforms: all_transforms,
        };
        descriptor.shape = descriptor.transformed_shape(stored)?;
        self.bound.insert(tensor.name.as_str());
        Ok(descriptor)
    }

    /// Binds one weight stored in parts: `first`, then the rows of each of
    /// `appended` in order (`ImportTransform::AppendRows`), each `(name,
    /// stored shape)`. Every part is bound as [`Self::bind`] binds it
    /// and read after its scale as stored or, under `merge_leading_axes`,
    /// with its leading axes merged (`MergeLeadingAxes`), to a matrix or
    /// vector of `first`'s row width: under no scale, or under its own grid
    /// of block scales of `first`'s tile and codes.
    pub fn bind_rows(
        &mut self,
        first: (&str, &[u64]),
        appended: &[(&str, &[u64])],
        merge_leading_axes: bool,
    ) -> Result<WeightDescriptor, HeaderError> {
        let read: &[ImportTransform] = if merge_leading_axes { &[ImportTransform::MergeLeadingAxes] } else { &[] };
        let (name, shape) = first;
        let mut weight = self.bind(name, shape)?;
        let scale = weight.transforms.clone();
        weight.transforms.extend_from_slice(read);
        let width = weight.transformed_shape(shape)?.get(1..).unwrap_or_default().to_vec();
        let mut parts = Vec::with_capacity(appended.len());
        for &(part, stored) in appended {
            let mut bound = self.bind(part, stored)?;
            let grid = match (&scale[..], &bound.transforms[..]) {
                ([], []) => None,
                (
                    [ImportTransform::ScaleBlocks {
                        tile,
                        codes,
                        activations,
                        ..
                    }],
                    [ImportTransform::ScaleBlocks {
                        tensor,
                        tile: part_tile,
                        codes: part_codes,
                        activations: part_activations,
                    }],
                ) if tile == part_tile
                    && codes == part_codes
                    && activations == part_activations =>
                {
                    Some(tensor.clone())
                }
                _ => {
                    return Err(DefinitionError::new(format!(
                        "{part:?} is no rows of {name:?}: it is scaled otherwise"
                    ))
                    .into());
                }
            };
            bound.transforms.extend_from_slice(read);
            let rows = bound.transformed_shape(stored)?;
            if rows.get(1..) != Some(&width[..]) {
                let mut expected = vec![rows.first().copied().unwrap_or(0)];
                expected.extend_from_slice(&width);
                return Err(HeaderError::WeightShape {
                    name: part.to_owned(),
                    expected,
                    received: rows,
                });
            }
            parts.push(RowPart {
                tensor: part.to_owned(),
                // A part of no rows the definition refuses.
                rows: rows.first().copied().unwrap_or(0),
                grid,
            });
        }
        weight.transforms.push(ImportTransform::AppendRows { parts });
        weight.shape = weight.transformed_shape(shape)?;
        Ok(weight)
    }

    /// Binds the stored companion `<stem>.scale` of `<stem>.weight` as the
    /// weight's scale: of an F8_E4M3 matrix or stack, which takes one, its
    /// grid of block scales ([`Self::scale_grid`]); of any other weight,
    /// NVFP4's per-tensor or per-matrix second-level scale, one F32 value
    /// per matrix, as its `ScaleByTensor`. `None` when the file stores none
    /// for a weight that takes none.
    ///
    /// A scaled weight whose producer calibrated it for FP4 activations
    /// (W4A4) also stores `<stem>.input_scale`, its static activation scale:
    /// its products take NVFP4 operands. The operand recipe scales each row
    /// by its own power of two, so the stored value is checked and
    /// acknowledged, not applied.
    pub fn companion_scale(
        &mut self,
        weight: &str,
        matrices: u64,
    ) -> Result<Option<ImportTransform>, HeaderError> {
        let declared = self.recipes.get(weight);
        let (Some(stem), Some(name)) = (
            weight.strip_suffix(".weight"),
            ImportTransform::companion_scale(weight),
        ) else {
            if let Some(recipe) = declared {
                return Err(HeaderError::OperandRecipe {
                    tensor: weight.to_owned(),
                    detail: format!(
                        "recipe {:?} requires a companion-scaled `.weight` tensor",
                        recipe.v1_recipe().unwrap_or("rounded")
                    ),
                });
            }
            return Ok(None);
        };
        let stored = self.stored(weight)?;
        if let Some(grid) = ImportTransform::scale_grid(weight, stored.encoding) {
            let scale = self.lookup(&grid).ok_or(HeaderError::MissingWeight(grid))?;
            return self.scale_grid(stored, scale, declared).map(Some);
        }
        // A `<stem>.scale` already bound explicitly by the family is an
        // architectural parameter (such as Gemma 4's `ffn_gate_inp.scale` and
        // `ffn_down_exps.scale`), never a quantization companion scale. A scale
        // already claimed as a companion scale (e.g. tied `token_embd.weight`
        // bound for both `embedding` and `output`) still attaches on re-bind.
        let Some(scale) = self.lookup(&name).filter(|scale| {
            !self.bound.contains(scale.name.as_str())
                || self.companion_bound.contains(scale.name.as_str())
        }) else {
            if let Some(recipe) = declared {
                return Err(HeaderError::OperandRecipe {
                    tensor: weight.to_owned(),
                    detail: format!(
                        "recipe {:?} requires companion scale tensor {name:?} (encoding {:?})",
                        recipe.v1_recipe().unwrap_or("rounded"),
                        stored.encoding
                    ),
                });
            }
            return Ok(None);
        };
        let input = (stored.encoding == Encoding::Nvfp4)
            .then(|| self.lookup(&format!("{stem}.input_scale")))
            .flatten();
        if declared.is_some() && input.is_some() {
            return Err(HeaderError::OperandRecipe {
                tensor: weight.to_owned(),
                detail: format!("conflicts with legacy companion tensor \"{stem}.input_scale\""),
            });
        }
        let activations = match (declared, input) {
            (
                Some(recipe @ (ScaledActivations::Nvfp4 | ScaledActivations::Nvfp4FourOverSixMae)),
                None,
            ) if stored.encoding == Encoding::Nvfp4 => recipe,
            (Some(other), None) => {
                return Err(HeaderError::OperandRecipe {
                    tensor: weight.to_owned(),
                    detail: format!(
                        "recipe {:?} is incompatible with {:?} weight",
                        other.v1_recipe().unwrap_or("rounded"),
                        stored.encoding
                    ),
                });
            }
            (None, Some(_)) => ScaledActivations::Nvfp4,
            (None, None) => ScaledActivations::Rounded,
            (Some(_), Some(_)) => unreachable!("conflict checked above"),
        };
        for companion in std::iter::once(scale).chain(input) {
            if companion.encoding != Encoding::F32 || companion.shape != [matrices] {
                return Err(HeaderError::CompanionScale {
                    name: companion.name.clone(),
                    expected: CompanionForm::PerMatrix { matrices },
                    encoding: companion.encoding,
                    shape: companion.shape.clone(),
                });
            }
            self.bound.insert(companion.name.as_str());
            self.companion_bound.insert(companion.name.as_str());
        }
        if declared.is_some() {
            self.applied_recipes.insert(stored.name.as_str());
        }
        Ok(Some(ImportTransform::ScaleByTensor {
            tensor: scale.name.clone(),
            activations,
        }))
    }

    /// Binds an optional stored companion `<stem>.row_scale` of `<stem>.weight`
    /// as the weight's per-row F16 epilogue scale (`ImportTransform::ScaleByRow`):
    /// shaped `[rows]` for a `[rows, columns]` matrix or `[stack, rows]` for a
    /// `[stack, rows, columns]` stack (GGUF on-disk `ne = [rows]` or
    /// `[rows, stack]`). `None` when the file stores no `<stem>.row_scale`.
    pub fn companion_row_scale(
        &mut self,
        weight: &str,
        stored_shape: &[u64],
    ) -> Result<Option<ImportTransform>, HeaderError> {
        let Some(name) = ImportTransform::companion_row_scale(weight) else {
            return Ok(None);
        };
        let Some(row_scale) = self.lookup(&name).filter(|scale| {
            !self.bound.contains(scale.name.as_str())
                || self.companion_bound.contains(scale.name.as_str())
        }) else {
            return Ok(None);
        };
        let stored = self.stored(weight)?;
        if ImportTransform::scale_grid(weight, stored.encoding).is_some() {
            return Err(DefinitionError::new(format!(
                "row scale {:?} is incompatible with gridded F8_E4M3 weight {weight:?}",
                row_scale.name
            ))
            .into());
        }
        let (stack, rows, expected_shape): (Option<u64>, u64, Vec<u64>) = match *stored_shape {
            [rows, _] => (None, rows, vec![rows]),
            [stack, rows, _] => (Some(stack), rows, vec![stack, rows]),
            _ => {
                return Err(HeaderError::NotMatrix {
                    name: weight.to_owned(),
                    shape: stored_shape.to_vec(),
                });
            }
        };
        if row_scale.encoding != Encoding::F16 || row_scale.shape != expected_shape {
            return Err(HeaderError::CompanionScale {
                name: row_scale.name.clone(),
                expected: CompanionForm::PerRow { stack, rows },
                encoding: row_scale.encoding,
                shape: row_scale.shape.clone(),
            });
        }
        self.bound.insert(row_scale.name.as_str());
        self.companion_bound.insert(row_scale.name.as_str());
        Ok(Some(ImportTransform::ScaleByRow {
            tensor: row_scale.name.clone(),
        }))
    }

    /// Binds `scale` as the grid of block scales of the F8_E4M3 matrix, or
    /// stack of matrices, `weight` (`ImportTransform::ScaleBlocks`): `[rows
    /// / r, columns / c]` (after the stack's extent) for the tiles `[r, c]`
    /// it tiles each matrix by (`ImportTransform::grid_tile`), of the codes
    /// its stored type names (`ScaleCodes::of_stored`: I8 UE8M0 bytes, F32
    /// scales), so each grid of a file is read in its own codes. Any other
    /// scale is refused, naming it.
    fn scale_grid(
        &mut self,
        weight: &'a TensorDescriptor,
        scale: &'a TensorDescriptor,
        declared: Option<ScaledActivations>,
    ) -> Result<ImportTransform, HeaderError> {
        let (stack, rows, columns) = match weight.shape[..] {
            [rows, columns] => (None, rows, columns),
            [stack, rows, columns] => (Some(stack), rows, columns),
            _ => {
                return Err(HeaderError::NotMatrix {
                    name: weight.name.clone(),
                    shape: weight.shape.clone(),
                });
            }
        };
        let (Some(codes), Some(tile)) = (
            ScaleCodes::of_stored(scale.encoding),
            ImportTransform::grid_tile(&weight.shape, &scale.shape),
        ) else {
            return Err(HeaderError::CompanionScale {
                name: scale.name.clone(),
                expected: CompanionForm::Grid { stack, rows, columns },
                encoding: scale.encoding,
                shape: scale.shape.clone(),
            });
        };
        let activations = match declared {
            None => ScaledActivations::Rounded,
            Some(ScaledActivations::Mxfp8) if codes == ScaleCodes::Ue8m0 && tile[1] == 32 => {
                ScaledActivations::Mxfp8
            }
            Some(other) => {
                return Err(HeaderError::OperandRecipe {
                    tensor: weight.name.clone(),
                    detail: format!(
                        "recipe {:?} is incompatible with F8_E4M3 {codes:?} {tile:?} weight",
                        other.v1_recipe().unwrap_or("rounded")
                    ),
                });
            }
        };
        self.bound.insert(scale.name.as_str());
        self.companion_bound.insert(scale.name.as_str());
        if declared.is_some() {
            self.applied_recipes.insert(weight.name.as_str());
        }
        Ok(ImportTransform::ScaleBlocks {
            tensor: scale.name.clone(),
            tile,
            codes,
            activations,
        })
    }

    /// The stored tensors bound by no role, in directory order.
    pub fn unbound(&self) -> impl Iterator<Item = &'a str> + '_ {
        self.directory
            .tensors
            .iter()
            .map(|tensor| tensor.name.as_str())
            .filter(|name| !self.bound.contains(name))
    }

    /// Proves every stored tensor was bound and every declared operand recipe
    /// was applied to a recipe-bearing weight transform, naming any that was not.
    pub fn finish(self) -> Result<(), HeaderError> {
        for tensor in self.recipes.tensors() {
            if !self.applied_recipes.contains(tensor) {
                return Err(HeaderError::OperandRecipe {
                    tensor: tensor.to_owned(),
                    detail: "declared operand recipe was not applied to a weight transform"
                        .into(),
                });
            }
        }
        let unbound = self.unbound().map(str::to_owned).collect::<Vec<_>>();
        if unbound.is_empty() {
            Ok(())
        } else {
            Err(HeaderError::UnboundWeights(unbound))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_artifacts::gguf::ByteOrder;

    const WEIGHT: &str = "blk.0.attn_q_b.weight";
    const SCALE: &str = "blk.0.attn_q_b.scale";

    const SHAPE: [u64; 2] = [64, 256];

    /// A file of an F8_E4M3 [`SHAPE`] weight and, when `scale` gives it,
    /// its `.scale`.
    fn directory(scale: Option<(Encoding, Vec<u64>)>) -> Directory {
        shaped(&SHAPE, scale)
    }

    fn shaped(weight: &[u64], scale: Option<(Encoding, Vec<u64>)>) -> Directory {
        stored(
            std::iter::once((WEIGHT, weight.to_vec(), Encoding::F8E4M3))
                .chain(scale.map(|(encoding, shape)| (SCALE, shape, encoding)))
                .collect(),
        )
    }

    /// A file of `tensors` (name, shape, encoding), with no metadata.
    fn stored(tensors: Vec<(&str, Vec<u64>, Encoding)>) -> Directory {
        Directory {
            version: 3,
            byte_order: ByteOrder::Little,
            alignment: 32,
            data_offset: 0,
            metadata: Vec::new(),
            tensors: tensors
                .into_iter()
                .map(|(name, shape, encoding)| TensorDescriptor {
                    name: name.into(),
                    shape,
                    encoding,
                    offset: 0,
                    nbytes: 0,
                })
                .collect(),
        }
    }

    /// A vector stored with a leading or trailing unit axis binds as the
    fn open_tensors(directory: &Directory) -> Tensors<'_> {
        Tensors::new(&Metadata::new(directory, "arch")).unwrap()
    }

    /// vector, read flattened; any other stored shape is still refused.
    #[test]
    fn a_vector_stored_with_a_leading_unit_axis_binds_flattened() {
        let directory = stored(vec![
            ("row", vec![1, 8], Encoding::F32),
            ("col", vec![8, 1], Encoding::F32),
            ("plain", vec![8], Encoding::F32),
            ("wide", vec![2, 8], Encoding::F32),
        ]);
        let mut tensors = open_tensors(&directory);
        let row = tensors.bind("row", &[8]).unwrap();
        assert_eq!((row.shape, row.transforms), (vec![8], vec![ImportTransform::Flatten]));
        let col = tensors.bind("col", &[8]).unwrap();
        assert_eq!((col.shape, col.transforms), (vec![8], vec![ImportTransform::Flatten]));
        let plain = tensors.bind("plain", &[8]).unwrap();
        assert_eq!((plain.shape, plain.transforms), (vec![8], Vec::new()));
        assert!(matches!(tensors.bind("wide", &[8]), Err(HeaderError::WeightShape { .. })));
    }

    #[test]
    fn conv1d_and_batched_matrix_bind_canonical_shapes() {
        let directory = stored(vec![
            ("conv2d", vec![16, 4], Encoding::F32),
            ("conv3d", vec![16, 1, 4], Encoding::F32),
            ("conv4d", vec![1, 16, 1, 4], Encoding::F32),
            ("conv_bad", vec![2, 16, 1, 4], Encoding::F32),
            ("mat2d", vec![64, 128], Encoding::F32),
            ("mat3d", vec![1, 64, 128], Encoding::F32),
            ("mat_bad", vec![2, 64, 128], Encoding::F32),
        ]);
        let mut tensors = open_tensors(&directory);
        let c2 = tensors.bind_conv1d("conv2d", 16, 4).unwrap();
        assert_eq!((c2.shape, c2.transforms), (vec![16, 4], Vec::new()));
        let c3 = tensors.bind_conv1d("conv3d", 16, 4).unwrap();
        assert_eq!((c3.shape, c3.transforms), (vec![16, 4], vec![ImportTransform::MergeLeadingAxes]));
        let c4 = tensors.bind_conv1d("conv4d", 16, 4).unwrap();
        assert_eq!((c4.shape, c4.transforms), (vec![16, 4], vec![ImportTransform::MergeLeadingAxes]));
        assert!(matches!(
            tensors.bind_conv1d("conv_bad", 16, 4),
            Err(HeaderError::WeightShape { .. })
        ));

        assert_eq!(tensors.matrix_or_batched_shape("mat2d"), Ok((64, 128)));
        assert_eq!(tensors.matrix_or_batched_shape("mat3d"), Ok((64, 128)));
        assert!(matches!(
            tensors.matrix_or_batched_shape("mat_bad"),
            Err(HeaderError::NotMatrix { .. })
        ));
        let m2 = tensors.bind_matrix_or_batched("mat2d", 64, 128).unwrap();
        assert_eq!((m2.shape, m2.transforms), (vec![64, 128], Vec::new()));
        let m3 = tensors.bind_matrix_or_batched("mat3d", 64, 128).unwrap();
        assert_eq!((m3.shape, m3.transforms), (vec![64, 128], vec![ImportTransform::MergeLeadingAxes]));
        assert!(matches!(
            tensors.bind_matrix_or_batched("mat_bad", 64, 128),
            Err(HeaderError::WeightShape { .. })
        ));
    }

    /// GLM's KDA q, k and v projections, stored apart as F8_E4M3 under F32
    /// 128×128 grids, bind as one weight: q's rows, then k's and v's, each
    /// under its own grid, and every tensor bound. A part of another row
    /// width, or not under a grid of q's tile, is refused, naming it.
    #[test]
    fn a_projection_stored_in_parts_binds_as_one_weight_of_their_rows() {
        let directory = |v_columns: u64, v_grid: &[u64]| {
            stored(vec![
                ("blk.0.attn_q.weight", vec![256, 512], Encoding::F8E4M3),
                ("blk.0.attn_q.scale", vec![2, 4], Encoding::F32),
                ("blk.0.attn_k.weight", vec![256, 512], Encoding::F8E4M3),
                ("blk.0.attn_k.scale", vec![2, 4], Encoding::F32),
                ("blk.0.attn_v.weight", vec![128, v_columns], Encoding::F8E4M3),
                ("blk.0.attn_v.scale", v_grid.to_vec(), Encoding::F32),
            ])
        };
        let bind = |directory: &Directory, v: &[u64]| {
            let mut tensors = open_tensors(directory);
            let weight = tensors.bind_rows(
                ("blk.0.attn_q.weight", &[256, 512][..]),
                &[("blk.0.attn_k.weight", &[256, 512][..]), ("blk.0.attn_v.weight", v)],
                false,
            )?;
            tensors.finish()?;
            Ok::<_, HeaderError>(weight)
        };
        let weight = bind(&directory(512, &[1, 4]), &[128, 512]).unwrap();
        assert_eq!(weight.name, "blk.0.attn_q.weight");
        assert_eq!(weight.shape, [640, 512]);
        let grid = |name: &str| Some(name.to_owned());
        assert_eq!(
            weight.transforms,
            [
                ImportTransform::ScaleBlocks {
                    tensor: "blk.0.attn_q.scale".into(),
                    tile: [128, 128],
                    codes: ScaleCodes::F32,
                    activations: ScaledActivations::Rounded,
                },
                ImportTransform::AppendRows {
                    parts: vec![
                        RowPart { tensor: "blk.0.attn_k.weight".into(), rows: 256, grid: grid("blk.0.attn_k.scale") },
                        RowPart { tensor: "blk.0.attn_v.weight".into(), rows: 128, grid: grid("blk.0.attn_v.scale") },
                    ],
                },
            ]
        );
        // v of another row width; v under a grid of 128×256 tiles.
        assert!(matches!(
            bind(&directory(256, &[1, 2]), &[128, 256]),
            Err(HeaderError::WeightShape { name, .. }) if name == "blk.0.attn_v.weight"
        ));
        let error = bind(&directory(512, &[1, 2]), &[128, 512]).unwrap_err();
        assert!(error.to_string().contains("blk.0.attn_v.weight"), "{error}");
    }

    /// GLM's KDA convolution planes, stored apart as BF16 `[1, 8192, 1, 4]`
    /// (upstream's depthwise layout), bind as one `[3·8192, 4]` weight:
    /// each read with its leading axes merged, then k's and v's rows after
    /// q's.
    #[test]
    fn convolution_planes_bind_as_one_matrix_of_their_rows() {
        const PLANES: [&str; 3] =
            ["blk.0.ssm_conv1d_q.weight", "blk.0.ssm_conv1d_k.weight", "blk.0.ssm_conv1d_v.weight"];
        const STORED: [u64; 4] = [1, 8192, 1, 4];
        let directory = Directory {
            version: 3,
            byte_order: ByteOrder::Little,
            alignment: 32,
            data_offset: 0,
            metadata: Vec::new(),
            tensors: PLANES
                .iter()
                .map(|name| TensorDescriptor {
                    name: (*name).into(),
                    shape: STORED.to_vec(),
                    encoding: Encoding::BF16,
                    offset: 0,
                    nbytes: 0,
                })
                .collect(),
        };
        let mut tensors = open_tensors(&directory);
        let weight = tensors
            .bind_rows(
                (PLANES[0], &STORED[..]),
                &[(PLANES[1], &STORED[..]), (PLANES[2], &STORED[..])],
                true,
            )
            .unwrap();
        tensors.finish().unwrap();
        assert_eq!(weight.name, PLANES[0]);
        assert_eq!(weight.shape, [3 * 8192, 4]);
        let part = |tensor: &str| RowPart { tensor: tensor.into(), rows: 8192, grid: None };
        assert_eq!(
            weight.transforms,
            [
                ImportTransform::MergeLeadingAxes,
                ImportTransform::AppendRows { parts: vec![part(PLANES[1]), part(PLANES[2])] },
            ]
        );
        // A plane of other taps is no rows of the weight.
        let mut directory = directory;
        directory.tensors[2].shape = vec![1, 8192, 1, 3];
        let error = open_tensors(&directory)
            .bind_rows(
                (PLANES[0], &STORED[..]),
                &[(PLANES[1], &STORED[..]), (PLANES[2], &[1, 8192, 1, 3][..])],
                true,
            )
            .unwrap_err();
        assert!(matches!(&error, HeaderError::WeightShape { name, .. } if name == PLANES[2]), "{error}");
    }

    /// A grid binds as block scales of its tile in the codes its stored
    /// type names: an I8 grid UE8M0 bytes, an F32 grid F32 scales.
    #[test]
    fn a_grid_binds_as_block_scales_of_its_tile_in_its_types_codes() {
        for codes in ScaleCodes::ALL {
            for (shape, tile) in [(vec![2, 8], [32, 32]), (vec![64, 8], [1, 32]), (vec![1, 2], [64, 128])] {
                let directory = directory(Some((codes.stored(), shape)));
                let mut tensors = open_tensors(&directory);
                let weight = tensors.bind(WEIGHT, &SHAPE).unwrap();
                assert_eq!(
                    weight.transforms,
                    [ImportTransform::ScaleBlocks {
                        tensor: SCALE.into(),
                        tile,
                        codes,
                        activations: ScaledActivations::Rounded,
                    }]
                );
                tensors.finish().unwrap();
            }
        }
    }

    /// One file holds an I8-gridded and an F32-gridded weight, and each
    /// binds in its own grid's codes.
    #[test]
    fn one_file_binds_ue8m0_and_f32_grids_together() {
        let directory = stored(vec![
            (WEIGHT, SHAPE.to_vec(), Encoding::F8E4M3),
            (SCALE, vec![2, 8], Encoding::I8),
            ("blk.0.ffn_down.weight", vec![256, 512], Encoding::F8E4M3),
            ("blk.0.ffn_down.scale", vec![2, 4], Encoding::F32),
        ]);
        let mut tensors = open_tensors(&directory);
        let ue8m0 = tensors.bind(WEIGHT, &SHAPE).unwrap();
        let f32 = tensors.bind("blk.0.ffn_down.weight", &[256, 512]).unwrap();
        tensors.finish().unwrap();
        assert_eq!(
            ue8m0.transforms,
            [ImportTransform::ScaleBlocks {
                tensor: SCALE.into(),
                tile: [32, 32],
                codes: ScaleCodes::Ue8m0,
                activations: ScaledActivations::Rounded,
            }]
        );
        assert_eq!(
            f32.transforms,
            [ImportTransform::ScaleBlocks {
                tensor: "blk.0.ffn_down.scale".into(),
                tile: [128, 128],
                codes: ScaleCodes::F32,
                activations: ScaledActivations::Rounded,
            }]
        );
    }

    /// A stack of F8_E4M3 matrices binds with a grid of its matrices' grids,
    /// one tile for all of them; a grid over other matrices is refused.
    #[test]
    fn a_stacked_weight_binds_with_its_matrices_grids() {
        let stack = [3, 64, 256];
        let directory = shaped(&stack, Some((Encoding::F32, vec![3, 2, 8])));
        let mut tensors = open_tensors(&directory);
        let weight = tensors.bind(WEIGHT, &stack).unwrap();
        assert_eq!(weight.shape, stack);
        assert_eq!(
            weight.transforms,
            [ImportTransform::ScaleBlocks {
                tensor: SCALE.into(),
                tile: [32, 32],
                codes: ScaleCodes::F32,
                activations: ScaledActivations::Rounded,
            }]
        );
        tensors.finish().unwrap();
        for grid in [vec![2, 2, 8], vec![2, 8], vec![3, 3, 8]] {
            let directory = shaped(&stack, Some((Encoding::F32, grid)));
            let error = open_tensors(&directory).bind(WEIGHT, &stack).unwrap_err();
            assert!(error.to_string().contains(SCALE), "{error}");
        }
    }

    /// A grid of a type that holds no codes, a grid that does not divide
    /// the matrix into power-of-two tiles, and no scale at all are each
    /// refused, naming the tensor and the grid types that hold codes.
    #[test]
    fn any_other_scale_of_an_f8_e4m3_weight_is_refused_naming_it() {
        for scale in [
            Some((Encoding::F16, vec![2, 8])),
            Some((Encoding::BF16, vec![2, 8])),
            Some((Encoding::F32, vec![1])),
            Some((Encoding::I8, vec![3, 8])),
            Some((Encoding::I8, vec![2, 8, 1])),
            Some((Encoding::I8, vec![0, 8])),
            Some((Encoding::F32, vec![3, 8])),
            None,
        ] {
            let error = open_tensors(&directory(scale.clone())).bind(WEIGHT, &SHAPE).unwrap_err();
            assert!(error.to_string().contains(SCALE), "{error}");
            if scale.is_some() {
                assert!(error.to_string().contains("an I8 or F32 grid"), "{error}");
            }
        }
    }

    /// A grid whose inferred tile could be wrong is refused, naming it,
    /// under either codes:
    /// `[300, 4096]` under `[10, 128]` (a partial last 32-row tile, inferred
    /// 30) and `[192, 256]` under `[2, 8]` (128-row tiles, inferred 96).
    #[test]
    fn a_grid_inferring_no_power_of_two_tile_is_refused_naming_it() {
        for codes in ScaleCodes::ALL {
            for (weight, grid) in [([300, 4096], vec![10, 128]), ([192, 256], vec![2, 8])] {
                let directory = shaped(&weight, Some((codes.stored(), grid)));
                let error = open_tensors(&directory).bind(WEIGHT, &weight).unwrap_err();
                assert!(error.to_string().contains(SCALE), "{error}");
            }
        }
    }

    #[test]
    fn operand_recipes_bind_exact_activations_and_reject_malformed_or_conflicting() {
        use magnitude_artifacts::gguf::{Metadata as Entry, Scalar, Strings, Value};

        let meta_entry = |name: &str, value: Value| Entry {
            name: name.into(),
            value,
        };
        let str_arr = |items: &[&str]| {
            Value::Array(Strings::from_iter(items.iter().copied()).into())
        };

        // (a) Annotated file binds exact ScaledActivations for all three v1 recipes,
        // while unlisted weights stay Rounded.
        let mut dir = stored(vec![
            ("blk.0.ffn_gate_up_exps.weight", vec![4, 64, 128], Encoding::Nvfp4),
            ("blk.0.ffn_gate_up_exps.scale", vec![4], Encoding::F32),
            ("blk.1.ffn_gate_up_exps.weight", vec![4, 64, 128], Encoding::Nvfp4),
            ("blk.1.ffn_gate_up_exps.scale", vec![4], Encoding::F32),
            ("blk.2.ffn_gate_up_exps.weight", vec![4, 64, 128], Encoding::F8E4M3),
            ("blk.2.ffn_gate_up_exps.scale", vec![4, 64, 4], Encoding::I8),
            ("blk.3.ffn_gate_up_exps.weight", vec![4, 64, 128], Encoding::Nvfp4),
            ("blk.3.ffn_gate_up_exps.scale", vec![4], Encoding::F32),
        ]);
        dir.metadata = vec![
            meta_entry("arch.operand_recipe.version", Value::Scalar(Scalar::Unsigned(1))),
            meta_entry(
                "arch.operand_recipe.tensors",
                str_arr(&[
                    "blk.0.ffn_gate_up_exps.weight",
                    "blk.1.ffn_gate_up_exps.weight",
                    "blk.2.ffn_gate_up_exps.weight",
                ]),
            ),
            meta_entry(
                "arch.operand_recipe.recipes",
                str_arr(&[
                    ScaledActivations::V1_NVFP4_FOUROVERSIX_MAE,
                    ScaledActivations::V1_NVFP4_AMAX6,
                    ScaledActivations::V1_MXFP8_UE8M0,
                ]),
            ),
        ];

        // (d) An unmarked reader that does not open `Tensors::new(&m)` rejects the metadata
        // via `UnknownMetadata`, preventing silent downgrade to W4A16/W8A16.
        let old_reader = Metadata::new(&dir, "arch");
        assert!(matches!(
            old_reader.finish(),
            Err(HeaderError::UnknownMetadata(keys)) if keys.len() == 3
        ));

        let m = Metadata::new(&dir, "arch");
        let mut tensors = Tensors::new(&m).unwrap();
        let w0 = tensors.bind("blk.0.ffn_gate_up_exps.weight", &[4, 64, 128]).unwrap();
        let w1 = tensors.bind("blk.1.ffn_gate_up_exps.weight", &[4, 64, 128]).unwrap();
        let w2 = tensors.bind("blk.2.ffn_gate_up_exps.weight", &[4, 64, 128]).unwrap();
        let w3 = tensors.bind("blk.3.ffn_gate_up_exps.weight", &[4, 64, 128]).unwrap();
        tensors.finish().unwrap();
        m.finish().unwrap();

        assert_eq!(
            w0.transforms,
            [ImportTransform::ScaleByTensor {
                tensor: "blk.0.ffn_gate_up_exps.scale".into(),
                activations: ScaledActivations::Nvfp4FourOverSixMae,
            }]
        );
        assert_eq!(
            w1.transforms,
            [ImportTransform::ScaleByTensor {
                tensor: "blk.1.ffn_gate_up_exps.scale".into(),
                activations: ScaledActivations::Nvfp4,
            }]
        );
        assert_eq!(
            w2.transforms,
            [ImportTransform::ScaleBlocks {
                tensor: "blk.2.ffn_gate_up_exps.scale".into(),
                tile: [1, 32],
                codes: ScaleCodes::Ue8m0,
                activations: ScaledActivations::Mxfp8,
            }]
        );
        assert_eq!(
            w3.transforms,
            [ImportTransform::ScaleByTensor {
                tensor: "blk.3.ffn_gate_up_exps.scale".into(),
                activations: ScaledActivations::Rounded,
            }]
        );

        // (b) Legacy unmarked file keeps Rounded and legacy `.input_scale` -> Nvfp4.
        let legacy = stored(vec![
            ("blk.0.w.weight", vec![64, 128], Encoding::Nvfp4),
            ("blk.0.w.scale", vec![1], Encoding::F32),
            ("blk.0.w.input_scale", vec![1], Encoding::F32),
            ("blk.1.w.weight", vec![64, 128], Encoding::Nvfp4),
            ("blk.1.w.scale", vec![1], Encoding::F32),
        ]);
        let m = Metadata::new(&legacy, "arch");
        let mut tensors = Tensors::new(&m).unwrap();
        assert_eq!(
            tensors.bind("blk.0.w.weight", &[64, 128]).unwrap().transforms,
            [ImportTransform::ScaleByTensor {
                tensor: "blk.0.w.scale".into(),
                activations: ScaledActivations::Nvfp4,
            }]
        );
        assert_eq!(
            tensors.bind("blk.1.w.weight", &[64, 128]).unwrap().transforms,
            [ImportTransform::ScaleByTensor {
                tensor: "blk.1.w.scale".into(),
                activations: ScaledActivations::Rounded,
            }]
        );
        tensors.finish().unwrap();
        m.finish().unwrap();

        // (c) Malformed metadata declarations fail loudly.
        for bad_meta in [
            // Partial (missing recipes)
            vec![
                meta_entry("arch.operand_recipe.version", Value::Scalar(Scalar::Unsigned(1))),
                meta_entry("arch.operand_recipe.tensors", str_arr(&["a.weight"])),
            ],
            // Unsupported version
            vec![
                meta_entry("arch.operand_recipe.version", Value::Scalar(Scalar::Unsigned(2))),
                meta_entry("arch.operand_recipe.tensors", str_arr(&["a.weight"])),
                meta_entry("arch.operand_recipe.recipes", str_arr(&[ScaledActivations::V1_NVFP4_AMAX6])),
            ],
            // Mismatched lengths
            vec![
                meta_entry("arch.operand_recipe.version", Value::Scalar(Scalar::Unsigned(1))),
                meta_entry("arch.operand_recipe.tensors", str_arr(&["a.weight", "b.weight"])),
                meta_entry("arch.operand_recipe.recipes", str_arr(&[ScaledActivations::V1_NVFP4_AMAX6])),
            ],
            // Unknown recipe ID
            vec![
                meta_entry("arch.operand_recipe.version", Value::Scalar(Scalar::Unsigned(1))),
                meta_entry("arch.operand_recipe.tensors", str_arr(&["a.weight"])),
                meta_entry("arch.operand_recipe.recipes", str_arr(&["unknown_recipe_v1"])),
            ],
            // Duplicate tensor
            vec![
                meta_entry("arch.operand_recipe.version", Value::Scalar(Scalar::Unsigned(1))),
                meta_entry("arch.operand_recipe.tensors", str_arr(&["a.weight", "a.weight"])),
                meta_entry(
                    "arch.operand_recipe.recipes",
                    str_arr(&[ScaledActivations::V1_NVFP4_AMAX6, ScaledActivations::V1_NVFP4_AMAX6]),
                ),
            ],
        ] {
            let mut bad = stored(vec![]);
            bad.metadata = bad_meta;
            assert!(Tensors::new(&Metadata::new(&bad, "arch")).is_err());
        }

        // Conflict between `.input_scale` and `<arch>.operand_recipe.*` fails loudly.
        let mut conflict = legacy.clone();
        conflict.metadata = vec![
            meta_entry("arch.operand_recipe.version", Value::Scalar(Scalar::Unsigned(1))),
            meta_entry("arch.operand_recipe.tensors", str_arr(&["blk.0.w.weight"])),
            meta_entry("arch.operand_recipe.recipes", str_arr(&[ScaledActivations::V1_NVFP4_AMAX6])),
        ];
        let err = Tensors::new(&Metadata::new(&conflict, "arch"))
            .unwrap()
            .bind("blk.0.w.weight", &[64, 128])
            .unwrap_err();
        assert!(matches!(err, HeaderError::OperandRecipe { .. }), "{err}");

        // Incompatible encoding (MXFP8 recipe on NVFP4 weight, NVFP4 recipe on F8_E4M3 weight,
        // recipe on BF16 weight, MXFP8 recipe on F32-scaled FP8 weight).
        let mut bad_enc = stored(vec![
            ("blk.0.w.weight", vec![64, 128], Encoding::Nvfp4),
            ("blk.0.w.scale", vec![1], Encoding::F32),
        ]);
        bad_enc.metadata = vec![
            meta_entry("arch.operand_recipe.version", Value::Scalar(Scalar::Unsigned(1))),
            meta_entry("arch.operand_recipe.tensors", str_arr(&["blk.0.w.weight"])),
            meta_entry("arch.operand_recipe.recipes", str_arr(&[ScaledActivations::V1_MXFP8_UE8M0])),
        ];
        assert!(matches!(
            Tensors::new(&Metadata::new(&bad_enc, "arch"))
                .unwrap()
                .bind("blk.0.w.weight", &[64, 128]),
            Err(HeaderError::OperandRecipe { .. })
        ));

        // Unbound / nonexistent tensor in operand_recipe.tensors fails in finish().
        let mut unbound = stored(vec![
            ("blk.0.w.weight", vec![64, 128], Encoding::Nvfp4),
            ("blk.0.w.scale", vec![1], Encoding::F32),
        ]);
        unbound.metadata = vec![
            meta_entry("arch.operand_recipe.version", Value::Scalar(Scalar::Unsigned(1))),
            meta_entry(
                "arch.operand_recipe.tensors",
                str_arr(&["blk.0.w.weight", "blk.99.missing.weight"]),
            ),
            meta_entry(
                "arch.operand_recipe.recipes",
                str_arr(&[
                    ScaledActivations::V1_NVFP4_FOUROVERSIX_MAE,
                    ScaledActivations::V1_NVFP4_FOUROVERSIX_MAE,
                ]),
            ),
        ];
        let mut tensors = Tensors::new(&Metadata::new(&unbound, "arch")).unwrap();
        tensors.bind("blk.0.w.weight", &[64, 128]).unwrap();
        assert!(matches!(tensors.finish(), Err(HeaderError::OperandRecipe { .. })));

        // A recipe naming a real consumed companion scale tensor (`.scale` or `.input_scale`)
        // is never applied to a weight transform and must fail in finish().
        for companion_name in ["blk.0.w.scale", "blk.0.w.input_scale"] {
            let mut companion_target = stored(vec![
                ("blk.0.w.weight", vec![64, 128], Encoding::Nvfp4),
                ("blk.0.w.scale", vec![1], Encoding::F32),
                ("blk.0.w.input_scale", vec![1], Encoding::F32),
            ]);
            companion_target.metadata = vec![
                meta_entry("arch.operand_recipe.version", Value::Scalar(Scalar::Unsigned(1))),
                meta_entry("arch.operand_recipe.tensors", str_arr(&[companion_name])),
                meta_entry(
                    "arch.operand_recipe.recipes",
                    str_arr(&[ScaledActivations::V1_NVFP4_FOUROVERSIX_MAE]),
                ),
            ];
            let mut tensors = Tensors::new(&Metadata::new(&companion_target, "arch")).unwrap();
            tensors.bind("blk.0.w.weight", &[64, 128]).unwrap();
            assert!(
                matches!(
                    tensors.finish(),
                    Err(HeaderError::OperandRecipe { ref tensor, .. }) if tensor == companion_name
                ),
                "expected OperandRecipe error for companion tensor {companion_name}"
            );
        }
    }

    #[test]
    fn architectural_scale_bound_before_weight_is_not_claimed_as_companion_scale() {
        let dir = stored(vec![
            ("blk.0.ffn_gate_inp.weight", vec![128, 64], Encoding::F32),
            ("blk.0.ffn_gate_inp.scale", vec![64], Encoding::F32),
            ("blk.0.ffn_down_exps.weight", vec![128, 64, 32], Encoding::Q4K),
            ("blk.0.ffn_down_exps.scale", vec![128], Encoding::F32),
        ]);
        let mut tensors = Tensors::new(&Metadata::new(&dir, "arch")).unwrap();
        let router_scale = tensors.bind("blk.0.ffn_gate_inp.scale", &[64]).unwrap();
        let router_weight = tensors.bind("blk.0.ffn_gate_inp.weight", &[128, 64]).unwrap();
        let expert_scale = tensors.bind("blk.0.ffn_down_exps.scale", &[128]).unwrap();
        let expert_down = tensors
            .bind("blk.0.ffn_down_exps.weight", &[128, 64, 32])
            .unwrap();
        assert!(router_scale.transforms.is_empty());
        assert!(router_weight.transforms.is_empty());
        assert!(expert_scale.transforms.is_empty());
        assert!(expert_down.transforms.is_empty());
        tensors.finish().unwrap();
    }

    #[test]
    #[should_panic(expected = "already bound as a companion quantization scale")]
    fn binding_scale_after_weight_already_claimed_it_as_companion_panics() {
        let dir = stored(vec![
            ("blk.0.ffn_down_exps.weight", vec![128, 64, 32], Encoding::Q4K),
            ("blk.0.ffn_down_exps.scale", vec![128], Encoding::F32),
        ]);
        let mut tensors = Tensors::new(&Metadata::new(&dir, "arch")).unwrap();
        let _ = tensors
            .bind("blk.0.ffn_down_exps.weight", &[128, 64, 32])
            .unwrap();
        let _ = tensors.bind("blk.0.ffn_down_exps.scale", &[128]);
    }

    #[test]
    fn companion_row_scale_and_tensor_scale_contract() {
        // Canonical Elastic V2/V3 GGUF contract:
        // - ELASTIC_1..4 weights with optional `{stem}.scale` (F32 [E] or [1])
        //   AND optional `{stem}.row_scale` (F16 [E, M] or [M]), including fused
        //   `ffn_gate_up_exps` split via `slice_rows`.
        let dir = stored(vec![
            ("blk.0.ffn_gate_up_exps.weight", vec![4, 128, 256], Encoding::Elastic2),
            ("blk.0.ffn_gate_up_exps.scale", vec![4], Encoding::F32),
            ("blk.0.ffn_gate_up_exps.row_scale", vec![4, 128], Encoding::F16),
            ("blk.0.ffn_down_exps.weight", vec![4, 256, 256], Encoding::Elastic3),
            ("blk.0.ffn_down_exps.scale", vec![4], Encoding::F32),
            ("blk.0.ffn_down_exps.row_scale", vec![4, 256], Encoding::F16),
            ("blk.1.ffn_down_exps.weight", vec![4, 256, 256], Encoding::Elastic1),
            ("blk.1.ffn_down_exps.row_scale", vec![4, 256], Encoding::F16),
            ("blk.0.dense.weight", vec![64, 256], Encoding::Elastic4),
            ("blk.0.dense.scale", vec![1], Encoding::F32),
            ("blk.0.dense.row_scale", vec![64], Encoding::F16),
        ]);
        let m = Metadata::new(&dir, "arch");
        let mut tensors = Tensors::new(&m).unwrap();
        let gate_up = tensors.bind("blk.0.ffn_gate_up_exps.weight", &[4, 128, 256]).unwrap();
        let down0 = tensors.bind("blk.0.ffn_down_exps.weight", &[4, 256, 256]).unwrap();
        let down1 = tensors.bind("blk.1.ffn_down_exps.weight", &[4, 256, 256]).unwrap();
        let dense = tensors.bind("blk.0.dense.weight", &[64, 256]).unwrap();
        tensors.finish().unwrap();
        m.finish().unwrap();

        assert_eq!(
            gate_up.transforms,
            [
                ImportTransform::ScaleByTensor {
                    tensor: "blk.0.ffn_gate_up_exps.scale".into(),
                    activations: ScaledActivations::Rounded,
                },
                ImportTransform::ScaleByRow {
                    tensor: "blk.0.ffn_gate_up_exps.row_scale".into(),
                },
            ]
        );
        assert_eq!(
            down0.transforms,
            [
                ImportTransform::ScaleByTensor {
                    tensor: "blk.0.ffn_down_exps.scale".into(),
                    activations: ScaledActivations::Rounded,
                },
                ImportTransform::ScaleByRow {
                    tensor: "blk.0.ffn_down_exps.row_scale".into(),
                },
            ]
        );
        assert_eq!(
            down1.transforms,
            [ImportTransform::ScaleByRow {
                tensor: "blk.1.ffn_down_exps.row_scale".into(),
            }]
        );
        assert_eq!(
            dense.transforms,
            [
                ImportTransform::ScaleByTensor {
                    tensor: "blk.0.dense.scale".into(),
                    activations: ScaledActivations::Rounded,
                },
                ImportTransform::ScaleByRow {
                    tensor: "blk.0.dense.row_scale".into(),
                },
            ]
        );

        // Tied embedding (`token_embd.weight` bound twice for `embedding` and `output`)
        // must preserve both `.scale` and `.row_scale` on both descriptors.
        let tied = stored(vec![
            ("token_embd.weight", vec![128, 256], Encoding::Elastic6),
            ("token_embd.scale", vec![1], Encoding::F32),
            ("token_embd.row_scale", vec![128], Encoding::F16),
        ]);
        let tm = Metadata::new(&tied, "arch");
        let mut tt = Tensors::new(&tm).unwrap();
        let emb = tt.bind("token_embd.weight", &[128, 256]).unwrap();
        let out = tt.bind("token_embd.weight", &[128, 256]).unwrap();
        tt.finish().unwrap();
        tm.finish().unwrap();
        assert_eq!(emb.transforms, out.transforms);
        assert_eq!(
            out.transforms,
            [
                ImportTransform::ScaleByTensor {
                    tensor: "token_embd.scale".into(),
                    activations: ScaledActivations::Rounded,
                },
                ImportTransform::ScaleByRow {
                    tensor: "token_embd.row_scale".into(),
                },
            ]
        );

        // Wrong dtype (F32 instead of F16) fails loudly.
        let bad_dtype = stored(vec![
            ("blk.0.w.weight", vec![4, 64, 256], Encoding::Elastic2),
            ("blk.0.w.row_scale", vec![4, 64], Encoding::F32),
        ]);
        assert!(Tensors::new(&Metadata::new(&bad_dtype, "arch"))
            .unwrap()
            .bind("blk.0.w.weight", &[4, 64, 256])
            .is_err());

        // Wrong shape fails loudly.
        let bad_shape = stored(vec![
            ("blk.0.w.weight", vec![4, 64, 256], Encoding::Elastic2),
            ("blk.0.w.row_scale", vec![4, 32], Encoding::F16),
        ]);
        assert!(Tensors::new(&Metadata::new(&bad_shape, "arch"))
            .unwrap()
            .bind("blk.0.w.weight", &[4, 64, 256])
            .is_err());

        // Gridded F8E4M3 with `.row_scale` is rejected.
        let bad_fp8 = stored(vec![
            ("blk.0.w.weight", vec![64, 256], Encoding::F8E4M3),
            ("blk.0.w.scale", vec![64, 8], Encoding::I8),
            ("blk.0.w.row_scale", vec![64], Encoding::F16),
        ]);
        assert!(Tensors::new(&Metadata::new(&bad_fp8, "arch"))
            .unwrap()
            .bind("blk.0.w.weight", &[64, 256])
            .is_err());
    }
}
