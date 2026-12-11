use super::super::*;
use super::*;

impl<'a> QualificationView<'a> {
    pub(super) fn qualify_feature_copy(&self, charges: &seismic::Charges) -> Result<(), CatalogFailure> {
        let failure = |error: String| qualification("feature_copy", "activation", error);
        let element = match self.geometry.activation_dtype {
            magnitude_family_contracts::ActivationDType::F16 => Element::f16(),
            magnitude_family_contracts::ActivationDType::BF16 => Element::bf16(),
        };
        let element = self.plan.head().and_then(|head| head.blocks().first()).map_or(element, |head| head.conditioning);
        let row_bytes = if element == Element::f32() { 64 } else { 32 };
        let bytes = (0..4 * row_bytes).map(|i| i as u8).collect::<Vec<_>>();
        let source = Tensor::from_host(charges, element, &[4, 16], &bytes)
            .map_err(|error| failure(error.to_string()))?;
        let destination =
            Tensor::zeros(charges, element, &[4, 16]).map_err(|error| failure(error.to_string()))?;
        let source = source
            .slice_leading(1, 3)
            .map_err(|error| failure(error.to_string()))?;
        let mut slice = destination
            .slice_leading(2, 4)
            .map_err(|error| failure(error.to_string()))?;
        self.programs
            .state
            .feature_copy
            .call(charges, feature_copy::Args {
                input: &source,
                out: &mut slice,
            })
            .map_err(|error| failure(error.to_string()))?;
        let actual = destination
            .read_to_host()
            .map_err(|error| failure(error.to_string()))?;
        let mut expected = vec![0u8; 2 * row_bytes];
        expected.extend_from_slice(&bytes[row_bytes..3 * row_bytes]);
        if actual != expected {
            return Err(failure("feature copy changed activation storage".into()));
        }
        Ok(())
    }

    pub(super) fn qualify_shape_rows(&self, charges: &seismic::Charges) -> Result<(), CatalogFailure> {
        // Exercise both cuts together, across the vocabulary's first and last
        // tokens. Equal peaks test the stable tie cutoff; unequal peaks test
        // that the maximum's fixed-point mass is exactly one unit.
        let vocabulary = self.load.target_readout_vocabulary(self.geometry);
        for (second, top_p, keep_second) in [(4.0_f32, 0.5_f32, false), (3.0, 0.8, true)] {
            let values = (0..vocabulary)
                .map(|token| {
                    if token == 0 {
                        4.0
                    } else if token + 1 == vocabulary {
                        second
                    } else {
                        f32::NEG_INFINITY
                    }
                })
                .collect::<Vec<_>>();
            let params = [1.0_f32, 2.0, top_p, 0.0, 1.0, 0.0, 0.0, 0.0];
            let history = [-1_i32; 64];
            let mut logits = tensor_f32(charges, &[1, vocabulary], &values, "shape_rows", "fixed")?;
            let params = tensor_f32(charges, &[1, 8], &params, "shape_rows", "fixed")?;
            let history_bytes = history
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>();
            let history = Tensor::from_host(charges, Element::i32(), &[1, 64], &history_bytes)
                .map_err(|error| qualification("shape_rows", "fixed", error))?;
            // The row is unconstrained, so its empty mask is never read.
            let mask = Tensor::zeros(charges, Element::u32(), &[1, vocabulary.div_ceil(32)])
                .map_err(|error| qualification("shape_rows", "fixed", error))?;
            let constrained = Tensor::zeros(charges, Element::i32(), &[1])
                .map_err(|error| qualification("shape_rows", "fixed", error))?;
            self.programs
                .target
                .shape
                .call(charges, shape_rows::Args {
                    logits: &mut logits,
                    mask: &mask,
                    constrained: &constrained,
                    params: &params,
                    history: &history,
                })
                .map_err(|error| qualification("shape_rows", "fixed", error))?;
            let output = logits
                .read_to_host()
                .map_err(|error| qualification("shape_rows", "fixed", error))?;
            let expected = values
                .iter()
                .enumerate()
                .map(|(token, &value)| {
                    if token == 0 || (keep_second && token as u64 + 1 == vocabulary) {
                        value
                    } else {
                        f32::NEG_INFINITY
                    }
                })
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>();
            if output != expected {
                return Err(qualification(
                    "shape_rows",
                    "fixed",
                    "top-k/top-p cutoff mismatch",
                ));
            }
        }
        Ok(())
    }

    pub(super) fn qualify_sample_rows(&self, charges: &seismic::Charges) -> Result<(), CatalogFailure> {
        // Logits ascend with the token. Row 0 is unconstrained (its empty
        // mask is ignored) and selects the last token; row 1 admits only
        // token 0.
        let vocabulary = self.load.target_readout_vocabulary(self.geometry);
        let words = vocabulary.div_ceil(32);
        let values = (0..2 * vocabulary)
            .map(|index| (index % vocabulary) as f32)
            .collect::<Vec<_>>();
        let logits = tensor_f32(charges, &[2, vocabulary], &values, "sample_rows", "fixed")?;
        let mask_words = (0..2 * words)
            .map(|index| u32::from(index == words))
            .flat_map(|word| word.to_le_bytes())
            .collect::<Vec<_>>();
        let mask = Tensor::from_host(charges, Element::u32(), &[2, words], &mask_words)
            .map_err(|error| qualification("sample_rows", "fixed", error))?;
        let flags = [0_i32, 1_i32]
            .iter()
            .flat_map(|flag| flag.to_le_bytes())
            .collect::<Vec<_>>();
        let constrained = Tensor::from_host(charges, Element::i32(), &[2], &flags)
            .map_err(|error| qualification("sample_rows", "fixed", error))?;
        let draws = Tensor::zeros(charges, Element::u32(), &[2, 6])
            .map_err(|error| qualification("sample_rows", "fixed", error))?;
        let mut result = Tensor::zeros(charges, Element::i32(), &[2, 2])
            .map_err(|error| qualification("sample_rows", "fixed", error))?;
        self.programs
            .target
            .sample
            .call(charges, sample_rows::Args {
                logits: &logits,
                mask: &mask,
                constrained: &constrained,
                draws: &draws,
                result: &mut result,
            })
            .map_err(|error| qualification("sample_rows", "fixed", error))?;
        let last = i32::try_from(vocabulary - 1)
            .map_err(|error| qualification("sample_rows", "fixed", error))?;
        let expected = [last, 0, 0, 0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        if result
            .read_to_host()
            .map_err(|error| qualification("sample_rows", "fixed", error))?
            != expected
        {
            return Err(qualification(
                "sample_rows",
                "fixed",
                "greedy smoke mismatch",
            ));
        }
        Ok(())
    }

    pub(super) fn qualify_conditioning_overlay(
        &self,
        charges: &seismic::Charges,
    ) -> Result<(), CatalogFailure> {
        let input = tensor_f32(
            charges,
            &[1, 2],
            &[1.0, -2.0],
            "conditioning_overlay",
            "fixed",
        )?;
        let mut out = Tensor::zeros(charges, Element::f32(), &[1, 2])
            .map_err(|error| qualification("conditioning_overlay", "fixed", error))?;
        self.programs
            .state
            .conditioning
            .as_ref()
            .expect("attested conditioning slot")
            .call(charges, conditioning_overlay::Args {
                input: &input,
                out: &mut out,
            })
            .map_err(|error| qualification("conditioning_overlay", "fixed", error))?;
        if out
            .read_to_host()
            .map_err(|error| qualification("conditioning_overlay", "fixed", error))?
            != [1.0_f32.to_le_bytes(), (-2.0_f32).to_le_bytes()].concat()
        {
            return Err(qualification(
                "conditioning_overlay",
                "fixed",
                "copy smoke mismatch",
            ));
        }
        Ok(())
    }

    /// The selection notice copies (token, status) rows as they are, of a
    /// load that has one (`ProgramPlan::copies_token_rows`).
    pub(super) fn qualify_selection_notice(&self, charges: &seismic::Charges) -> Result<(), CatalogFailure> {
        let Some(notice) = &self.programs.notice else {
            return Ok(());
        };
        let failure = |error: &dyn std::fmt::Display| {
            qualification("selection_notice", "fixed", error.to_string())
        };
        let rows = [[7_i32, 0], [-1, 3]];
        let bytes = rows
            .iter()
            .flatten()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let selection = Tensor::from_host(charges, Element::i32(), &[2, 2], &bytes)
            .map_err(|error| failure(&error))?;
        let mut copied =
            Tensor::zeros(charges, Element::i32(), &[2, 2]).map_err(|error| failure(&error))?;
        notice
            .call(charges, magnitude_kernels::selection_notice::Args {
                selection: &selection,
                notice: &mut copied,
            })
            .map_err(|error| failure(&error))?;
        if copied.read_to_host().map_err(|error| failure(&error))? != bytes {
            return Err(failure(&"the notice differs from the selection"));
        }
        Ok(())
    }

    pub(super) fn qualify_copy_rows(
        &self,
        charges: &seismic::Charges,
        element: Element,
        binding: &'static str,
    ) -> Result<(), CatalogFailure> {
        let width = element.dtype().expect("dense qualified binding").bytes() as usize;
        let source = (0..4 * width).map(|byte| byte as u8).collect::<Vec<_>>();
        let make_store = |initial: &[u8]| -> Result<seismic::SlabTensor, CatalogFailure> {
            let store = crate::experts::pooled_slabs(
                charges,
                seismic::Contract::DeviceOnly,
                1,
                2,
                &[seismic::SlabRegion {
                    element,
                    row_shape: vec![1, 2],
                }],
                2,
            )
            .map_err(|error| qualification("copy_rows", binding, error))?;
            for row in 0..2 {
                store
                    .add_slab(seismic::SlabFill::Zeroed)
                    .map_err(|error| qualification("copy_rows", binding, error))?;
                store
                    .region_rows(0, row, 1)
                    .map_err(|error| qualification("copy_rows", binding, error))?
                    .write_from_host(
                        &initial[row as usize * 2 * width..(row as usize + 1) * 2 * width],
                    )
                    .map_err(|error| qualification("copy_rows", binding, error))?;
            }
            Ok(store)
        };
        let rows_store = make_store(&source)?;
        let mut rows = rows_store
            .logical_region(0)
            .map_err(|error| qualification("copy_rows", binding, error))?;
        let from_bytes: Vec<u8> = [1_i32, -1_i32]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let to_bytes: Vec<u8> = [0_i32, -1_i32]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let from = Tensor::from_host(charges, Element::i32(), &[2], &from_bytes)
            .map_err(|error| qualification("copy_rows", binding, error))?;
        let to = Tensor::from_host(charges, Element::i32(), &[2], &to_bytes)
            .map_err(|error| qualification("copy_rows", binding, error))?;
        let (_, copy) = self
            .programs
            .state
            .copies
            .iter()
            .find(|(available, _)| *available == element)
            .expect("attested copy slot");
        copy.call(charges, copy_rows::Args {
            rows: &mut rows,
            from: &from,
            to: &to,
            slab_rows: 1,
        })
        .map_err(|error| qualification("copy_rows", binding, error))?;
        let output = (0..2)
            .map(|row| {
                rows_store
                    .region_rows(0, row, 1)
                    .map_err(|error| qualification("copy_rows", binding, error))?
                    .read_to_host()
                    .map_err(|error| qualification("copy_rows", binding, error))
            })
            .collect::<Result<Vec<_>, _>>()?
            .concat();
        if output[..2 * width] != source[2 * width..] || output[2 * width..] != source[2 * width..]
        {
            return Err(qualification(
                "copy_rows",
                binding,
                "indexed row smoke mismatch",
            ));
        }
        Ok(())
    }
}
