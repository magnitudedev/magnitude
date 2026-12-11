mod bank;
mod glue;
mod head;
mod helpers;
mod manifest;
mod site;

pub(crate) use site::admit_site;
mod streams;
mod target;
mod vision;

use helpers::*;

use super::*;

/// Runs every attested entry once on fixtures at the model's geometry (the
/// entries are specialized to it) with weights chosen so the result is known.
pub(super) struct QualificationView<'a> {
    programs: &'a AttestedPrograms,
    plan: &'a ProgramPlan,
    geometry: &'a magnitude_family_contracts::Decoder,
    vision: Option<&'a magnitude_family_contracts::VisionDescription>,
    load: &'a crate::ModelLoadPlan,
    /// The load's numerical requirement, which a sited layer's split points
    /// are admitted under.
    profile: &'a ResolvedNumericalProfile,
    /// Where the measurement job keeps a site's admission verdict.
    cache: Option<&'a crate::kernel_cache::KernelCache>,
}

impl<'a> QualificationView<'a> {
    pub(super) fn new(
        programs: &'a AttestedPrograms,
        plan: &'a ProgramPlan,
        geometry: &'a magnitude_family_contracts::Decoder,
        vision: Option<&'a magnitude_family_contracts::VisionDescription>,
        load: &'a crate::ModelLoadPlan,
        profile: &'a ResolvedNumericalProfile,
        cache: Option<&'a crate::kernel_cache::KernelCache>,
    ) -> Self {
        Self {
            programs,
            plan,
            geometry,
            vision,
            load,
            profile,
            cache,
        }
    }

    /// The planned shape of one weight, for fixtures of its geometry.
    fn weight_shape(
        &self,
        scope: magnitude_family_contracts::WeightScope,
        kind: magnitude_family_contracts::WeightKind,
        entry: &'static str,
    ) -> Result<&'a [u64], CatalogFailure> {
        self.load
            .weights()
            .find(|weight| weight.role.scope == scope && weight.role.kind == kind)
            .map(|weight| weight.shape.as_slice())
            .ok_or_else(|| {
                qualification(
                    entry,
                    "fixture",
                    format!("the load plan has no {kind:?} weight in {scope:?}"),
                )
            })
    }

    /// Ordered list of qualification fixture identities and versions active for
    /// this `QualificationView`. Changing any fixture version or active fixture
    /// set deterministically invalidates [`crate::kernel_cache::QualificationReceipt`].
    fn active_fixture_manifest(&self) -> Vec<String> {
        const FIXTURE_SUITE_VERSION: &str = "v2";
        let mut fixtures = vec![
            format!("fixture:{FIXTURE_SUITE_VERSION}:imports"),
            format!("fixture:{FIXTURE_SUITE_VERSION}:glue"),
            format!(
                "fixture:{FIXTURE_SUITE_VERSION}:target:blocks={}",
                self.programs.target.blocks.len()
            ),
            format!("fixture:{FIXTURE_SUITE_VERSION}:streams"),
            format!("fixture:{FIXTURE_SUITE_VERSION}:ngram"),
            format!(
                "fixture:{FIXTURE_SUITE_VERSION}:drafter:{}",
                match &self.programs.drafter {
                    None => "none",
                    Some(AttestedDrafter::Head(_)) => "head",
                    Some(AttestedDrafter::SharedHead(_)) => "shared_head",
                    Some(AttestedDrafter::Draft(_)) => "draft",
                }
            ),
            format!(
                "fixture:{FIXTURE_SUITE_VERSION}:vision:{}",
                self.programs.vision.is_some()
            ),
        ];
        for element in self.plan.state().copies() {
            fixtures.push(format!(
                "fixture:{FIXTURE_SUITE_VERSION}:state_copy:{}",
                element.name()
            ));
        }
        fixtures
    }

    /// Build the deterministic qualification receipt for the current device,
    /// compiler build, complete ordered executable & fixture manifest,
    /// numerical profile, and model geometry.
    fn qualification_receipt(
        &self,
        charges: &seismic::Charges,
    ) -> (
        crate::kernel_cache::QualificationReceipt,
        Vec<crate::kernel_cache::QualificationManifestEntry>,
    ) {
        use sha2::{Digest, Sha256};

        fn sha256_hex(bytes: &[u8]) -> String {
            Sha256::digest(bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect()
        }

        let device_fingerprint = charges.device().tuning_identity();
        let compiler_version = format!(
            "{};{}",
            env!("CARGO_PKG_VERSION"),
            seismic::FOUR_LAYER_COMPILER_BUILD_ID,
        );

        let executables = manifest::collect_executable_manifest(self.programs);
        let fixtures = self.active_fixture_manifest();
        let binary_cache_digest =
            crate::kernel_cache::QualificationReceipt::digest_manifest(&executables, &fixtures);

        let profile_digest = sha256_hex(format!("{:?}", self.profile).as_bytes());
        let geometry_digest = sha256_hex(
            format!("{:?}\0{:?}\0{:?}", self.geometry, self.vision, self.plan).as_bytes(),
        );

        let receipt = crate::kernel_cache::QualificationReceipt::new(
            device_fingerprint,
            compiler_version,
            binary_cache_digest,
            profile_digest,
            geometry_digest,
        );
        (receipt, executables)
    }

    /// Qualify every entry; each sited streamed block's stored site verdict,
    /// by target block index (`BankSite::admitted`).
    pub(super) fn qualify(&self, charges: &seismic::Charges) -> Result<Vec<(usize, crate::assessment::Priced<()>)>, CatalogFailure> {
        let began = std::time::Instant::now();
        let receipt_and_manifest = self.cache.map(|_| self.qualification_receipt(charges));
        if let (Some(cache), Some((receipt, executables))) =
            (self.cache, receipt_and_manifest.as_ref())
        {
            let formed = charges.device().programs_formed();
            let all_manifest_hydrated = !executables.is_empty()
                && executables.iter().all(|entry| !entry.artifact.is_empty())
                && formed.compiles == 0
                && formed.load_misses == 0
                && self.programs.unprepared() == 0;
            if all_manifest_hydrated {
                match cache.has_qualification_receipt(receipt) {
                    Ok(true) => {
                        let admitted = self.collect_bank_site_verdicts(charges)?;
                        tracing::info!(
                            "programs qualified from verified receipt {} ({} executables) in {:.3} ms (skipped synthetic fixtures)",
                            &receipt.digest[..16],
                            executables.len(),
                            began.elapsed().as_secs_f64() * 1000.0,
                        );
                        return Ok(admitted);
                    }
                    Ok(false) => {}
                    Err(error) => {
                        tracing::warn!(
                            "qualification receipt lookup failed ({error}); running full qualification"
                        );
                    }
                }
            }
        }
        let mut lap = began;
        let mut laps = Vec::new();
        let mut timed = |part: &'static str| {
            laps.push(format!("{part} {:.2} s", lap.elapsed().as_secs_f64()));
            lap = std::time::Instant::now();
        };
        let imports = self.programs.imports.borrow();
        for (slot, handle) in imports.iter() {
            let (
                ImportProgramSlot::Dense {
                    source: source_dtype,
                    resident: target_dtype,
                },
                AttestedImport::Dense(handle),
            ) = (slot, handle)
            else {
                continue;
            };
            let bindings = dense_binding_name(*source_dtype, *target_dtype);
            let source_bytes = one_bytes(*source_dtype);
            let source = Tensor::from_host(
                charges,
                Element::dense(*source_dtype),
                &[1, 1, 1],
                &source_bytes,
            )
            .map_err(|error| qualification_dynamic("import_dense", &bindings, error))?;
            let destination = handle
                .call(charges, import_dense::Args { source: &source })
                .map(|results| results.value)
                .map_err(|error| qualification_dynamic("import_dense", &bindings, error))?;
            let output = destination
                .read_to_host()
                .map_err(|error| qualification_dynamic("import_dense", &bindings, error))?;
            if destination.element() != Element::dense(*target_dtype)
                || output != one_bytes(*target_dtype)
            {
                return Err(qualification_dynamic(
                    "import_dense",
                    &bindings,
                    "incorrect identity conversion",
                ));
            }
        }
        let imports = self.programs.imports.borrow();
        for (slot, handle) in imports.iter() {
            let (
                ImportProgramSlot::Repack {
                    source: source_element,
                    resident: target_element,
                },
                AttestedImport::Repack { repack: handle, .. },
            ) = (slot, handle)
            else {
                continue;
            };
            // Two packets per row of 17 rows (a partial 16-row tile), of
            // arbitrary source bytes in the conversion's domain, against the
            // registry's host reference.
            let bindings = element_binding_name(*source_element, *target_element);
            let failure = |error: String| qualification_dynamic("repack_weight", &bindings, error);
            let group = source_element
                .logical_group()
                .ok_or_else(|| failure("the repack source is not packet storage".into()))?;
            let shape = [1, 17, 2 * group];
            let length = source_element
                .canonical_byte_len(&shape)
                .map_err(|error| failure(error.to_string()))?;
            let bytes = target_element
                .repack_source(
                    *source_element,
                    &shape,
                    (0..length)
                        .map(|index| (index as u8).wrapping_mul(37).wrapping_add(11))
                        .collect(),
                )
                .ok_or_else(|| failure("no registered conversion for the binding".into()))?;
            let source = Tensor::from_host(charges, *source_element, &shape, &bytes)
                .map_err(|error| failure(error.to_string()))?;
            let result = handle
                .call(charges, repack_weight::Args { source: &source })
                .map(|results| results.value)
                .map_err(|error| failure(error.to_string()))?;
            let output = result
                .read_to_host()
                .map_err(|error| failure(error.to_string()))?;
            let expected = target_element
                .repack_host(*source_element, &shape, &bytes)
                .ok_or_else(|| failure("no registered conversion for the binding".into()))?;
            if result.element() != *target_element || output != expected {
                return Err(failure(
                    "repack differs from the registered conversion".into(),
                ));
            }
        }
        timed("imports");
        self.qualify_shape_rows(charges)?;
        self.qualify_sample_rows(charges)?;
        self.qualify_conditioning_overlay(charges)?;
        self.qualify_selection_notice(charges)?;
        self.qualify_feature_copy(charges)?;
        timed("glue");
        let admitted = self.qualify_target(charges)?;
        timed("target");
        self.qualify_streams(charges)?;
        timed("streams");
        self.qualify_ngram(charges)?;
        self.qualify_head(charges)?;
        self.qualify_vision(charges)?;
        timed("ngram, head and vision");
        for (element, binding) in [
            (Element::f32(), "A=f32"),
            (Element::f16(), "A=f16"),
            (Element::bf16(), "A=bf16"),
            (Element::u32(), "A=u32"),
        ] {
            if self.plan.state().copies().contains(&element) {
                self.qualify_copy_rows(charges, element, binding)?;
            }
        }
        timed("state copies");
        tracing::info!(
            "programs qualified in {:.2} s: {}",
            began.elapsed().as_secs_f64(),
            laps.join(", ")
        );
        if let (Some(cache), Some((receipt, _))) = (self.cache, receipt_and_manifest.as_ref()) {
            if let Err(error) = cache.store_qualification_receipt(receipt) {
                tracing::warn!("qualification receipt store failed: {error}");
            }
        }
        Ok(admitted)
    }
}
