//! One-shot native weight import. The staged source and resident destination
//! are already allocated from the admitted plan before submit.

use super::{ImportProgram, ReadySubmission};
use crate::{
    mesh::{NoSourceReaders, SourceReaders},
    native::AttestedImport,
    DeviceError, ImportLaunchCore, ImportWorkspaceLease, ResidentWeightSlot, Stored, SubmitError,
    ValidatedImportLaunch, WeightStorageIdentity,
};
use magnitude_kernels::entries::{import_dense, packing_bound, repack_weight};
use seismic::{
    kernel::{DispatchBatch, FixedExactKernel, FormedCompiledKernel},
    Tensor,
};
use seismic_io::Want;

pub struct NativeImportProgram {
    identity: WeightStorageIdentity,
    handle: AttestedImport,
}

impl NativeImportProgram {
    pub(crate) fn new(identity: WeightStorageIdentity, handle: AttestedImport) -> Self {
        Self { identity, handle }
    }

    /// Add a validated import to a device batch, resolving staged source reads
    /// through `readers` (e.g. `CachePolicy::Cached` readers for warm shards)
    /// instead of the artifact's default uncached reader. Zero-copy mapped
    /// sources (`workspace.upload_mut().is_none()`) skip host I/O completely.
    /// The returned launch keeps its mapped or staged source and resident
    /// destination owned until the batch completes.
    pub(crate) fn enqueue_with_readers(
        &self,
        batch: &mut DispatchBatch,
        mut launch: ValidatedImportLaunch,
        readers: &dyn SourceReaders,
    ) -> Result<ValidatedImportLaunch, (SubmitError, ValidatedImportLaunch)> {
        let result = (|| -> Result<(), SubmitError> {
            let (core, workspace, destination) = launch.submission_parts_mut();
            if core.plan().storage_identity() != self.identity {
                return Err(SubmitError::Invariant(crate::InvariantError {
                    context: "native import program",
                    detail: "launch destination differs from the attested weight slot".into(),
                }));
            }
            if let Some(upload) = workspace.upload_mut() {
                fill_staged_source_with_readers(
                    core.source().stored(),
                    core.plan(),
                    upload,
                    readers,
                )?;
            }
            let (resident, bound) = destination.parts_mut();
            enqueue_into(&self.handle, batch, workspace.source(), resident, bound)
        })();
        if let Err(error) = result {
            return Err((error, launch));
        }
        Ok(launch)
    }
}

impl ImportProgram for NativeImportProgram {
    type Submission = ReadySubmission<ImportLaunchCore, ImportWorkspaceLease, ResidentWeightSlot>;

    fn submit(
        &mut self,
        charges: &seismic::Charges,
        launch: ValidatedImportLaunch,
    ) -> Result<Self::Submission, (SubmitError, ValidatedImportLaunch)> {
        let mut batch = charges.device().batch();
        let launch = self.enqueue_with_readers(&mut batch, launch, &NoSourceReaders)?;
        if let Err(error) = batch
            .submit_with_charges(charges)
            .and_then(|done| done.wait())
        {
            return Err((SubmitError::from_dispatch(error), launch));
        }
        let (core, workspace, destination) = launch.into_submission_parts();
        Ok(ReadySubmission::new(core, workspace, destination))
    }
}

/// Stream `stored`'s range of its artifact, each chunk to `sink` with its
/// offset in the range as it lands: one stream on its volume's link, through
/// the source-keyed reader from `readers` when present or around the file
/// cache (`FileSource::stream`) otherwise.
fn stream_stored_with_readers(
    stored: &Stored,
    readers: &dyn SourceReaders,
    sink: &mut dyn FnMut(u64, &[u8]) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let (source, offset, length) = stored.file_range();
    match crate::mesh::resolve_reader_for(readers, source) {
        Some(reader) => reader.stream(offset, length, Want::undated(0.), sink),
        None => source.stream(offset, length, Want::undated(0.), sink),
    }
}

/// Write a staged upload from its stored source, the one way every import
/// does: where the host addresses the upload in place (host memory, unified
/// memory), the stored range read straight into it; otherwise each chunk of
/// the range written into it as it lands ([`stream_stored_with_readers`]); or,
/// where the host prepares the bytes, the range gathered whole and transformed.
pub(crate) fn fill_staged_source(
    stored: &Stored,
    plan: &crate::WeightPlan,
    upload: &mut Tensor,
) -> Result<(), SubmitError> {
    fill_staged_source_with_readers(stored, plan, upload, &NoSourceReaders)
}

/// [`fill_staged_source`], resolving alternate readers per [`FileSource`] from
/// `readers` (e.g. a `CachePolicy::Cached` reader when the shard is already
/// warm in the OS page cache).
pub(crate) fn fill_staged_source_with_readers(
    stored: &Stored,
    plan: &crate::WeightPlan,
    upload: &mut Tensor,
    readers: &dyn SourceReaders,
) -> Result<(), SubmitError> {
    let transfer = |error: String| SubmitError::Device(DeviceError::Transfer(error));
    if !plan.slice.is_full() {
        let bytes = if plan.host_prepared() {
            let raw = stored_source_bytes_with_readers(stored, readers)?;
            let transformed =
                crate::import_transforms::upload_bytes_with_readers(plan, stored, raw, readers)
                    .map_err(transfer)?;
            slice_transformed_upload_bytes(plan, stored, &transformed).map_err(transfer)?
        } else {
            crate::mesh::slice_stored_upload_bytes_with_readers(stored, &plan.slice, readers)
                .map_err(transfer)?
        };
        if upload.byte_len() != bytes.len() as u64 {
            return Err(transfer("sliced source byte length differs from its tensor".into()));
        }
        return upload.write_from_host(&bytes).map_err(|error| transfer(error.to_string()));
    }
    if plan.host_prepared() {
        let bytes = stored_source_bytes_with_readers(stored, readers)?;
        let bytes =
            crate::import_transforms::upload_bytes_with_readers(plan, stored, bytes, readers)
                .map_err(transfer)?;
        if upload.byte_len() != bytes.len() as u64 {
            return Err(transfer("transformed source byte length differs from its tensor".into()));
        }
        return upload.write_from_host(&bytes).map_err(|error| transfer(error.to_string()));
    }
    let (source, offset, length) = stored.file_range();
    if upload.byte_len() != length {
        return Err(transfer("staged source byte length differs from its tensor".into()));
    }
    // The file's pieces land in the upload itself: no chunk passes through
    // a host buffer between, so an import stages nothing on the heap (whose
    // freed chunks the allocator keeps resident) and copies nothing twice.
    if let Some(base) = upload.shared_address() {
        let length = usize::try_from(length).map_err(|_| transfer("staged source exceeds the host address range".into()))?;
        // SAFETY: the upload is this import's alone, bound to no device work
        // until it is filled (`ResourceAllocator::import_workspace`), and its
        // `length` bytes from its first byte are its own (its byte length).
        let bytes = unsafe { std::slice::from_raw_parts_mut(base.as_ptr(), length) };
        return match crate::mesh::resolve_reader_for(readers, source) {
            Some(reader) => reader
                .read_at([(offset, bytes)], Want::undated(0.))
                .map_err(|error| transfer(error.to_string())),
            None => source
                .read_into_for(offset, bytes, Want::undated(0.))
                .map_err(|error| transfer(error.to_string())),
        };
    }
    upload
        .write_chunks(|write| stream_stored_with_readers(stored, readers, write))
        .map_err(|error| transfer(error.to_string()))
}

/// Apply `plan.slice` to already host-transformed upload bytes (e.g. a fused
/// tensor sliced via `ImportTransform::Rows` prior to rank sharding).
fn slice_transformed_upload_bytes(
    plan: &crate::WeightPlan,
    stored: &Stored,
    transformed: &[u8],
) -> Result<Vec<u8>, String> {
    let shape = &plan.descriptor.shape;
    if plan.upload != plan.source {
        return crate::mesh::slice_raw_bytes(
            transformed,
            shape,
            magnitude_artifacts::gguf::Encoding::F32,
            &plan.slice,
        );
    }
    match stored {
        Stored::Dense { tensor, .. } => {
            let encoding = match tensor.dtype {
                seismic::DType::F32 => magnitude_artifacts::gguf::Encoding::F32,
                seismic::DType::F16 => magnitude_artifacts::gguf::Encoding::F16,
                seismic::DType::BF16 => magnitude_artifacts::gguf::Encoding::BF16,
                other => return Err(format!("unsupported dense dtype {other:?} for axis slice")),
            };
            crate::mesh::slice_raw_bytes(transformed, shape, encoding, &plan.slice)
        }
        Stored::GgmlBlocks { encoding, grid, .. } => match grid {
            None => crate::mesh::slice_raw_bytes(transformed, shape, *encoding, &plan.slice),
            Some(stored_grid) => crate::mesh::slice_planar_upload_bytes(
                transformed,
                shape,
                *encoding,
                stored_grid.grid,
                &plan.slice,
            ),
        },
    }
}

/// The artifact bytes of one stored source tensor ([`stream_stored_with_readers`]).
pub(crate) fn stored_source_bytes(stored: &Stored) -> Result<Vec<u8>, SubmitError> {
    stored_source_bytes_with_readers(stored, &NoSourceReaders)
}

fn stored_source_bytes_with_readers(
    stored: &Stored,
    readers: &dyn SourceReaders,
) -> Result<Vec<u8>, SubmitError> {
    let transfer = |error: String| SubmitError::Device(DeviceError::Transfer(error));
    let length = usize::try_from(stored.file_range().2)
        .map_err(|_| transfer("stored tensor exceeds the host address range".into()))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(length)
        .map_err(|error| transfer(format!("stored tensor of {length} bytes: {error}")))?;
    stream_stored_with_readers(stored, readers, &mut |_, chunk| {
        Ok(bytes.extend_from_slice(chunk))
    })
    .map_err(|error| transfer(error.to_string()))?;
    Ok(bytes)
}

/// Run one import from an uploaded source tensor into its resident
/// destination, then make the weight's packing bound (`bound`, where its
/// plan has one) from the resident weight. The import entries see a weight
/// as its `[B, N, K]` view: `K` the packing (last) axis, `N` the row axis,
/// `B` every leading matrix. That view keeps the row geometry of every
/// resident layout (a `rows16` row, an `mma16` row tile) and the source's
/// packets.
pub(crate) fn import_into(
    handle: &AttestedImport,
    charges: &seismic::Charges,
    source: &Tensor,
    destination: &Tensor,
    bound: Option<&mut Tensor>,
) -> Result<(crate::KernelSpecialization, [u8; 32]), SubmitError> {
    let mut batch = charges.device().batch();
    let selected = enqueue_import(handle, &mut batch, source, destination, bound,
        |device, selected, encoded| {
            let regime = seismic::kernel::RowRegime::General;
            Ok(match handle {
                AttestedImport::Dense(_) => crate::KernelSpecialization::observation::<import_dense::Entry>(
                    device, selected, encoded, regime,
                )?,
                AttestedImport::Repack { .. } => crate::KernelSpecialization::observation::<repack_weight::Entry>(
                    device, selected, encoded, regime,
                )?,
            })
        },
    )?;
    batch.submit_with_charges(charges)?.wait()?;
    Ok(selected)
}

/// Queue one weight and its optional packing bound.
fn enqueue_into(
    handle: &AttestedImport,
    batch: &mut DispatchBatch,
    source: &Tensor,
    destination: &Tensor,
    bound: Option<&mut Tensor>,
) -> Result<(), SubmitError> {
    enqueue_import(handle, batch, source, destination, bound, |_, _, _| Ok(()))
}

/// Streamed tables have neither a packing bound nor an allocation allowance.
pub(crate) fn enqueue_tile(
    handle: &AttestedImport,
    batch: &mut DispatchBatch,
    source: &Tensor,
    destination: &Tensor,
) -> Result<(), SubmitError> {
    enqueue_import(handle, batch, source, destination, None, |_, selected, _| {
        crate::native::require_scratch_free(selected)
    })
}

fn enqueue_import<R>(
    handle: &AttestedImport,
    batch: &mut DispatchBatch,
    source: &Tensor,
    destination: &Tensor,
    bound: Option<&mut Tensor>,
    inspect: impl FnOnce(
        &seismic::Device,
        &FormedCompiledKernel,
        &seismic::kernel::DispatchEncoder<'_>,
    ) -> Result<R, SubmitError>,
) -> Result<R, SubmitError> {
    let view = import_view(destination.extents())?;
    let source = shaped(source, &view, "source")?;
    let mut resident = shaped(destination, &view, "resident")?;
    // Select both calls before appending anything to the batch. The bound
    // is over the original two-dimensional weight, not its import view.
    let bound_args = bound.map(|bound| packing_bound::Args { weight: destination, bound });
    let bound_outputs = Default::default();
    let bound_call = bound_args.as_ref().map(|args| {
        Ok::<_, SubmitError>(bound_entry(handle)?.encode(args, Some(&bound_outputs), &[])?)
    }).transpose()?;
    let dense;
    let repacked;
    let dense_outputs = Default::default();
    let repack_outputs = Default::default();
    let (device, selected, encoded) = match handle {
        AttestedImport::Dense(kernel) => {
            dense = import_dense::Args { source: &source, destination: &mut resident };
            kernel.encode(&dense, Some(&dense_outputs), &[])?
        }
        AttestedImport::Repack { repack, .. } => {
            repacked = repack_weight::Args { source: &source, destination: &mut resident };
            repack.encode(&repacked, Some(&repack_outputs), &[])?
        }
    };
    let result = inspect(device, &selected, &encoded)?;
    batch.enqueue_encoded(&selected, &encoded)?;
    if let Some((_, selected_bound, bound_encoded)) = bound_call {
        batch.enqueue_encoded(&selected_bound, &bound_encoded)?;
    }
    Ok(result)
}

/// The import entries take an ordinary matrix view. Resolve the physical
/// record for each matrix and queue all of them in a single submission.
pub(crate) fn import_records(
    handle: &AttestedImport,
    charges: &seismic::Charges,
    source: &Tensor,
    extents: &[u64],
    record_at: &dyn Fn(u64) -> Result<Tensor, String>,
) -> Result<(), SubmitError> {
    let transfer = |detail: String| SubmitError::Device(DeviceError::Transfer(detail));
    let view = import_view(extents)?;
    let source = shaped(source, &view, "source")?;
    let mut batch = charges.device().batch();
    for index in 0..view[0] {
        let matrix = source
            .slice_leading(index, index + 1)
            .map_err(|error| transfer(error.to_string()))?;
        let record = record_at(index).map_err(transfer)?;
        enqueue_into(handle, &mut batch, &matrix, &record, None)?;
    }
    batch
        .submit_with_charges(charges)
        .and_then(|done| done.wait())
        .map_err(SubmitError::from_dispatch)
}

/// Import a whole banked expert stack (`[E, N, K]`) in bounded upload chunks
/// (at most 16 MiB per temporary upload buffer, minimum 1 expert) so an elastic
/// bank that grew whole after `release_upload()` never spikes temporary device
/// memory by a full layer stack.
pub(crate) fn import_whole_bounded(
    handle: &AttestedImport,
    charges: &seismic::Charges,
    weight: &crate::WeightPlan,
    stored: &Stored,
    records: &Tensor,
    record_at: &dyn Fn(u64) -> Result<Tensor, String>,
) -> Result<(), String> {
    let [experts, _, _] = import_view(&weight.shape).map_err(|error| error.to_string())?;
    import_expert_ranges_bounded(handle, charges, weight, stored, records, &[(0, experts)], record_at)
}

/// Import specific contiguous expert index ranges `[start .. end)` of a banked
/// expert stack (`[E, N, K]`) in bounded `<= 16 MiB` upload chunks directly
/// into each expert's home record (`records[start..end]` / `record_at(e)`).
pub(crate) fn import_expert_ranges_bounded(
    handle: &AttestedImport,
    charges: &seismic::Charges,
    weight: &crate::WeightPlan,
    stored: &Stored,
    records: &Tensor,
    ranges: &[(u64, u64)],
    record_at: &dyn Fn(u64) -> Result<Tensor, String>,
) -> Result<(), String> {
    if ranges.is_empty() {
        return Ok(());
    }
    let import_full = || -> Result<(), String> {
        let source = crate::resources::filled_import(weight, stored, charges)
            .map_err(|error| error.to_string())?;
        import_records(handle, charges, &source, records.extents(), record_at)
            .map_err(|error| error.to_string())
    };
    let [experts, n, k] = import_view(&weight.shape).map_err(|error| error.to_string())?;
    if experts == 0 || !weight.slice.is_full() {
        return import_full();
    }
    const CHUNK_TARGET_BYTES: u64 = 16 * 1024 * 1024;
    if weight.host_prepared() || weight.source.is_planar() || !stored.parts().is_empty() {
        let per_expert_transforms = weight.descriptor.transforms.iter().all(|t| {
            matches!(
                t,
                magnitude_family_contracts::ImportTransform::ScaleBlocks { .. }
                    | magnitude_family_contracts::ImportTransform::Rows(_)
                    | magnitude_family_contracts::ImportTransform::AppendRows { .. }
                    | magnitude_family_contracts::ImportTransform::PermuteRows { .. }
                    | magnitude_family_contracts::ImportTransform::Scale { .. }
                    | magnitude_family_contracts::ImportTransform::ScaleByTensor { .. }
            )
        });
        if !per_expert_transforms || stored.slice_experts(0, 1).is_none() {
            return import_full();
        }
        let total_stored_bytes = stored.source_bytes().saturating_add(
            stored
                .parts()
                .iter()
                .map(|p| p.nbytes.saturating_add(p.grid.as_ref().map_or(0, |g| g.nbytes)))
                .sum::<u64>(),
        );
        let expert_bytes = (total_stored_bytes / experts).max(1);
        let chunk_experts = (CHUNK_TARGET_BYTES / expert_bytes).clamp(1, experts);
        if ranges == [(0, experts)] && chunk_experts == experts {
            return import_full();
        }
        for &(range_start, range_end) in ranges {
            let mut start = range_start;
            while start < range_end {
                let count = (range_end - start).min(chunk_experts);
                let chunk_stored = stored
                    .slice_experts(start, count)
                    .ok_or_else(|| format!("expert slice [{start}..{}) exceeds stored tensor", start + count))?;
                let mut chunk_weight = weight.clone();
                chunk_weight.shape[0] = count;
                chunk_weight.descriptor.shape[0] = count;
                let source = crate::resources::filled_import(&chunk_weight, &chunk_stored, charges)
                    .map_err(|error| error.to_string())?;
                import_records(handle, charges, &source, &[count, n, k], &|i| {
                    record_at(start + i)
                })
                .map_err(|error| error.to_string())?;
                start += count;
            }
        }
        return Ok(());
    }
    let (file_source, offset, length) = stored.file_range();
    if length % experts != 0 {
        return import_full();
    }
    let expert_bytes = length / experts;
    let matrix_elems = n
        .checked_mul(k)
        .ok_or_else(|| "expert matrix element count overflows".to_owned())?;
    let chunk_experts = (CHUNK_TARGET_BYTES / expert_bytes.max(1)).clamp(1, experts);
    if ranges == [(0, experts)] && chunk_experts == experts {
        return import_full();
    }
    let fill_chunk = |upload: &mut Tensor, chunk_offset: u64, chunk_len: u64| -> Result<(), String> {
        if upload.byte_len() != chunk_len {
            return Err(format!(
                "chunked expert upload byte length {} differs from stored chunk {}",
                upload.byte_len(),
                chunk_len,
            ));
        }
        if let Some(base) = upload.shared_address() {
            let len = usize::try_from(chunk_len)
                .map_err(|_| "chunked expert upload exceeds host address range".to_owned())?;
            // SAFETY: `upload` is owned exclusively here and not bound to any device work yet.
            let bytes = unsafe { std::slice::from_raw_parts_mut(base.as_ptr(), len) };
            file_source
                .read_into_for(chunk_offset, bytes, Want::undated(0.))
                .map_err(|error| error.to_string())
        } else {
            upload
                .write_chunks(|write| {
                    file_source.stream(chunk_offset, chunk_len, Want::undated(0.), write)
                })
                .map_err(|error| error.to_string())
        }
    };
    let mut full_upload: Option<Tensor> = None;
    for &(range_start, range_end) in ranges {
        let mut start = range_start;
        while start < range_end {
            let count = (range_end - start).min(chunk_experts);
            let chunk_elems = count
                .checked_mul(matrix_elems)
                .ok_or_else(|| "chunked expert element count overflows".to_owned())?;
            let chunk_offset = offset + start * expert_bytes;
            let chunk_len = count * expert_bytes;
            let mut tail_upload;
            let upload = if count == chunk_experts {
                if full_upload.is_none() {
                    // SAFETY: filled immediately below before any kernel binds it.
                    let tensor = unsafe { Tensor::uninitialized(charges, weight.upload, &[chunk_elems]) }
                        .map_err(|error| error.to_string())?;
                    full_upload = Some(tensor);
                }
                full_upload.as_mut().expect("full_upload just initialized")
            } else {
                // Release the full-chunk buffer before allocating a smaller chunk
                // so peak temporary memory never exceeds one chunk.
                full_upload = None;
                // SAFETY: filled immediately below before any kernel binds it.
                tail_upload = unsafe { Tensor::uninitialized(charges, weight.upload, &[chunk_elems]) }
                    .map_err(|error| error.to_string())?;
                &mut tail_upload
            };
            fill_chunk(upload, chunk_offset, chunk_len)?;
            import_records(handle, charges, upload, &[count, n, k], &|i| {
                record_at(start + i)
            })
            .map_err(|error| error.to_string())?;
            start += count;
        }
    }
    Ok(())
}

/// The entry that makes the packing bound of a weight `handle` imports.
fn bound_entry(
    handle: &AttestedImport,
) -> Result<&FixedExactKernel<packing_bound::Entry>, SubmitError> {
    match handle {
        AttestedImport::Repack {
            bound: Some(bound), ..
        } => Ok(bound),
        _ => Err(invariant(
            "a weight with a packing bound is imported without its bound's entry".into(),
        )),
    }
}

fn invariant(detail: String) -> SubmitError {
    SubmitError::Invariant(crate::InvariantError {
        context: "native import program",
        detail,
    })
}

/// The `[B, N, K]` import view of a weight of `extents`.
pub(crate) fn import_view(extents: &[u64]) -> Result<[u64; 3], SubmitError> {
    let (&k, leading) = extents
        .split_last()
        .ok_or_else(|| invariant("a resident weight has rank zero".into()))?;
    let (&n, matrices) = leading.split_last().unwrap_or((&1, &[]));
    let b = crate::planning::elements(matrices)
        .ok_or_else(|| invariant("resident matrix count overflowed".into()))?;
    Ok([b, n, k])
}

fn shaped(tensor: &Tensor, view: &[u64; 3], role: &str) -> Result<Tensor, SubmitError> {
    tensor.reshape(view).map_err(|error| {
        invariant(format!(
            "the {role} tensor has no [B, N, K] import view: {error}"
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic::{BackendName, Element, PrecisionContract};

    // Expose any unwritten padding to the byte-for-byte repack checks.
    fn poisoned_destination(charges: &seismic::Charges, element: Element, shape: &[u64]) -> Tensor {
        let bytes = element.canonical_byte_len(shape).unwrap();
        Tensor::from_host(charges, element, shape, &vec![0xa5; bytes as usize]).unwrap()
    }

    #[test]
    fn staged_source_streams_the_exact_file_range() {
        use magnitude_artifacts::FileSource;
        use std::{fs, sync::Arc};

        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device = crate::test_support::open_backend(&catalog, BackendName::Cpu).unwrap();
        // Every byte below 0x80, so no F32 word of the pattern is a NaN: a
        // read returns each NaN as the registry's one NaN, not its bits.
        let values = (0..(1024 * 1024 + 16))
            .map(|index| (index as u8).wrapping_mul(17) & 0x7f)
            .collect::<Vec<_>>();
        let path = std::env::temp_dir().join(format!(
            "magnitude-staged-import-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut file_bytes = vec![0x5a; 37];
        file_bytes.extend_from_slice(&values);
        fs::write(&path, file_bytes).unwrap();
        let file = Arc::new(FileSource::open(&path).unwrap());
        fs::remove_file(&path).unwrap();
        let stored = Stored::dense(crate::StoredTensor {
            source: file,
            offset: 37,
            nbytes: values.len() as u64,
            dtype: seismic::DType::F32,
            shape: vec![values.len() as u64 / 4],
        });
        let rows = values.len() as u64 / 4;
        let plan = |transforms| crate::WeightPlan {
            role: magnitude_family_contracts::WeightRole {
                scope: magnitude_family_contracts::WeightScope::Target,
                kind: magnitude_family_contracts::WeightKind::OutputNorm,
            },
            component: crate::ArtifactComponent {
                kind: crate::ArtifactComponentKind::Target,
                identity: magnitude_artifacts::ArtifactIdentity([0; 32]),
            },
            source: Element::f32(),
            upload: Element::f32(),
            resident: Element::f32(),
            shape: vec![rows],
            descriptor: magnitude_family_contracts::WeightDescriptor {
                name: "staged".into(),
                shape: vec![rows],
                transforms,
            },
            source_bytes: values.len() as u64,
            resident_bytes: values.len() as u64,
            scale: None,
            bound: 0,
            holding: crate::Holding::Whole,
            slice: crate::mesh::AxisSlice::Full,
        };
        // SAFETY: fill_staged_source writes every physical upload byte.
        let mut upload =
            unsafe { Tensor::uninitialized(&seismic::Charges::tally(&device), Element::f32(), &[rows]) }.unwrap();
        fill_staged_source(&stored, &plan(Vec::new()), &mut upload).unwrap();
        assert_eq!(upload.read_to_host().unwrap(), values);

        // A transformed weight uploads the host's transformed bytes: swapping
        // adjacent elements swaps each pair of words.
        let swap =
            vec![magnitude_family_contracts::ImportTransform::PermuteRows { order: vec![1, 0] }];
        fill_staged_source(&stored, &plan(swap), &mut upload).unwrap();
        let swapped = values
            .chunks(8)
            .flat_map(|pair| pair[4..].iter().chain(&pair[..4]).copied())
            .collect::<Vec<_>>();
        assert_eq!(upload.read_to_host().unwrap(), swapped);
    }

    #[test]
    fn import_views_keep_the_row_axis_and_packing_axis() {
        assert_eq!(import_view(&[2560]).unwrap(), [1, 1, 2560]);
        assert_eq!(import_view(&[9216, 2560]).unwrap(), [1, 9216, 2560]);
        assert_eq!(import_view(&[256, 512, 2048]).unwrap(), [256, 512, 2048]);
        assert_eq!(import_view(&[2, 3, 5, 256]).unwrap(), [6, 5, 256]);
        assert!(import_view(&[]).is_err());
    }

    #[test]
    fn dense_import_places_converted_matrices_in_their_physical_records() {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device = crate::test_support::open_backend(&catalog, BackendName::Cpu).unwrap();
        let charges = seismic::Charges::tally(&device);
        let kernel = device
            .prepare_fixed_exact_kernel::<import_dense::Entry>(&import_dense::Spec {
                e: Element::f32(),
                u: Element::bf16(),
                precision: PrecisionContract::Exact,
            })
            .unwrap();
        let import = AttestedImport::Dense(kernel.into());
        let values = (1..=12).map(|i| i as f32).collect::<Vec<_>>();
        let source = Tensor::from_host(
            &charges,
            Element::f32(),
            &[12],
            &values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let records = [
            Tensor::zeros(&charges, Element::bf16(), &[2, 3]).unwrap(),
            Tensor::zeros(&charges, Element::bf16(), &[2, 3]).unwrap(),
        ];
        import_records(&import, &charges, &source, &[2, 2, 3], &|index| {
            Ok(records[1 - index as usize].clone())
        })
        .unwrap();
        for (record, values) in records.iter().rev().zip(values.chunks_exact(6)) {
            let expected = values
                .iter()
                .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
                .collect::<Vec<_>>();
            assert_eq!(record.read_to_host().unwrap(), expected);
        }
    }

    #[test]
    fn packing_bound_reads_the_repacked_destination_in_the_same_batch() {
        let opt_catalog = seismic::Devices::discover(&[]).unwrap();
        let opt_device = crate::test_support::open_backend(&opt_catalog, BackendName::Cpu).unwrap();
        assert!(!opt_device.is_qualification());

        let qual_catalog =
            seismic::testing::discover_for_numerical_qualification(&[]).unwrap();
        let qual_cpu = qual_catalog
            .topology()
            .executors()
            .iter()
            .find(|e| e.backend() == BackendName::Cpu)
            .expect("CPU executor for qualification")
            .id();
        let qual_device =
            seismic::testing::open_numerical_fixture(&qual_catalog, qual_cpu).unwrap();
        assert!(qual_device.is_qualification());

        for device in [opt_device, qual_device] {
            let charges = seismic::Charges::tally(&device);
            let e = Element::named("gguf_q4_0").unwrap();
            let u = Element::stored("q4g32s", seismic::Layout::Rows32).unwrap();
            let repack = device
                .prepare_fixed_exact_kernel::<repack_weight::Entry>(&repack_weight::Spec {
                    e,
                    u,
                    precision: PrecisionContract::Exact,
                })
                .unwrap();
            let bound_kernel = device
                .prepare_fixed_exact_kernel::<packing_bound::Entry>(&packing_bound::Spec {
                    w: u,
                    precision: PrecisionContract::Exact,
                })
                .unwrap();
            let import = AttestedImport::Repack {
                repack: repack.into(),
                bound: Some(bound_kernel.into()),
            };
            // Q4_0 packets contain a unit f16 scale and 32 nibbles centred
            // at 8. The first run's maximum is on row zero and the second
            // run's maximum is on row one.
            let mut bytes = Vec::new();
            for packet in [0xf0, 0x88, 0x88, 0x00] {
                bytes.extend_from_slice(&0x3c00_u16.to_le_bytes());
                bytes.extend_from_slice(&[packet; 16]);
            }
            let source = Tensor::from_host(&charges, e, &[2, 64], &bytes).unwrap();
            let resident = Tensor::zeros(&charges, u, &[2, 64]).unwrap();
            let mut bound = Tensor::zeros(&charges, Element::f32(), &[2]).unwrap();
            let (probe, _) =
                import_into(&import, &charges, &source, &resident, Some(&mut bound)).unwrap();
            let dims = &probe.bindings().known_dims;
            assert_eq!([dims["B"], dims["N"], dims["K"]], [1, 2, 64]);
            assert_eq!(
                resident.read_to_host().unwrap(),
                u.repack_host(e, &[2, 64], &bytes).unwrap(),
            );
            let expected = [16.0_f32 * (64.0 + 49.0), 32.0 * 64.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>();
            assert_eq!(bound.read_to_host().unwrap(), expected);
            if !device.is_qualification() {
                assert!(device.qualification_receipt().is_none());
            }
        }
    }

    #[test]
    fn packing_bound_fixed_exact_runs_on_optimize_and_qualification_cpu() {
        let opt_catalog = seismic::Devices::discover(&[]).unwrap();
        let opt_device = crate::test_support::open_backend(&opt_catalog, BackendName::Cpu).unwrap();
        assert!(!opt_device.is_qualification());

        let qual_catalog =
            seismic::testing::discover_for_numerical_qualification(&[]).unwrap();
        let qual_cpu = qual_catalog
            .topology()
            .executors()
            .iter()
            .find(|e| e.backend() == BackendName::Cpu)
            .expect("CPU executor for qualification")
            .id();
        let qual_device =
            seismic::testing::open_numerical_fixture(&qual_catalog, qual_cpu).unwrap();
        assert!(qual_device.is_qualification());

        let e = Element::named("gguf_q4_0").unwrap();
        let u = Element::stored("q4g32s", seismic::Layout::Rows32).unwrap();
        let mut bytes = Vec::new();
        for packet in [0xf0, 0x88, 0x88, 0x00] {
            bytes.extend_from_slice(&0x3c00_u16.to_le_bytes());
            bytes.extend_from_slice(&[packet; 16]);
        }
        let repacked = u.repack_host(e, &[2, 64], &bytes).unwrap();
        let expected = [16.0_f32 * (64.0 + 49.0), 32.0 * 64.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();

        // Negative control 1: non-Exact precision contract is structurally rejected.
        assert!(opt_device
            .prepare_fixed_exact_kernel::<packing_bound::Entry>(&packing_bound::Spec {
                w: u,
                precision: PrecisionContract::relative_rms(0.01).unwrap(),
            })
            .is_err());

        // Negative control 2: ranked `prepare_kernel` (`CompiledKernel`) still enforces
        // `SearchObjective::Optimize` + `authorize_selection` on an Optimize device.
        {
            let charges = seismic::Charges::tally(&opt_device);
            let resident = Tensor::from_host(&charges, u, &[2, 64], &repacked).unwrap();
            let mut bound = Tensor::zeros(&charges, Element::f32(), &[2]).unwrap();
            let ranked = opt_device
                .prepare_kernel::<packing_bound::Entry>(&packing_bound::Spec {
                    w: u,
                    precision: PrecisionContract::Exact,
                })
                .unwrap();
            assert!(
                ranked
                    .dispatch_in_place(&packing_bound::Args {
                        weight: &resident,
                        bound: &mut bound,
                    })
                    .is_err(),
                "ranked prepare_kernel::<packing_bound> must remain rejected by Optimize authorize_selection"
            );
        }

        // Positive control: `prepare_fixed_exact_kernel` succeeds on BOTH Optimize
        // and Qualification CPU devices and produces exact packing bounds.
        for device in [opt_device, qual_device] {
            let charges = seismic::Charges::tally(&device);
            let resident = Tensor::from_host(&charges, u, &[2, 64], &repacked).unwrap();
            let mut bound = Tensor::zeros(&charges, Element::f32(), &[2]).unwrap();
            let fixed = device
                .prepare_fixed_exact_kernel::<packing_bound::Entry>(&packing_bound::Spec {
                    w: u,
                    precision: PrecisionContract::Exact,
                })
                .unwrap();
            fixed
                .dispatch_in_place(&packing_bound::Args {
                    weight: &resident,
                    bound: &mut bound,
                })
                .unwrap();
            assert_eq!(bound.read_to_host().unwrap(), expected);
            if !device.is_qualification() {
                assert!(device.qualification_receipt().is_none());
            }
        }
    }

    /// A shaped packed import (flat source upload, model-shaped resident
    /// destination) in the Metal execution layout decodes exactly as the
    /// host reference of the registered conversion, including a row count
    /// off the 16-row tile.
    #[test]
    fn packed_import_writes_a_shaped_resident_tensor() {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        // Only a host with Metal runs it.
        if !crate::test_support::available(&catalog, BackendName::Metal) {
            return;
        }
        let device = crate::test_support::open_backend(&catalog, BackendName::Metal).expect("an available Metal executor opens");
        let charges = seismic::Charges::tally(&device);
        let source_element = Element::named("gguf_q5_k").unwrap();
        for layout in [seismic::Layout::Rows16, seismic::Layout::Mma16] {
            let resident_element = Element::stored("q5k", layout).unwrap();
            let shape = [17_u64, 512];
            let source_bytes = (0..17 * 2 * 176)
                .map(|index: usize| (index as u8).wrapping_mul(29).wrapping_add(7))
                .collect::<Vec<_>>();
            let source =
                Tensor::from_host(&charges, source_element, &[17 * 512], &source_bytes).unwrap();
            let resident = poisoned_destination(&charges, resident_element, &shape);
            let kernel = device
                .prepare_fixed_exact_kernel::<repack_weight::Entry>(&repack_weight::Spec {
                    e: source_element,
                    u: resident_element,
                    precision: PrecisionContract::Exact,
                })
                .unwrap();
            let repack = AttestedImport::Repack {
                repack: kernel.into(),
                bound: None,
            };
            import_into(&repack, &charges, &source, &resident, None).unwrap();
            assert_eq!(resident.extents(), shape);
            assert_eq!(
                resident.read_to_host().unwrap(),
                resident_element
                    .repack_host(source_element, &shape, &source_bytes)
                    .unwrap(),
                "{}",
                resident_element.name()
            );
        }
    }

    /// A GGUF whose `general.alignment` is 1 can place a tensor at an odd
    /// file offset, off its source packets' declared alignment: its import
    /// reads it around the file cache all the same and converts it exactly.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_source_off_its_alignment_in_the_file_imports_exactly() {
        use magnitude_artifacts::gguf::{Encoding, GgufArtifact};
        use std::fs;

        let catalog = seismic::Devices::discover(&[]).unwrap();
        // Only a host with Metal runs it.
        if !crate::test_support::available(&catalog, BackendName::Metal) {
            return;
        }
        let device = crate::test_support::open_backend(&catalog, BackendName::Metal).expect("an available Metal executor opens");
        let charges = seismic::Charges::tally(&device);
        let source_element = Element::named("gguf_q5_k").unwrap();
        let resident_element = Element::stored("q5k", seismic::Layout::Rows16).unwrap();
        let shape = [17_u64, 512];
        let bytes = (0..17 * 2 * 176)
            .map(|index: usize| (index as u8).wrapping_mul(29).wrapping_add(7))
            .collect::<Vec<_>>();
        // The header, its one tensor's data right after it: a key name
        // whose length makes the header's an odd number of bytes.
        let header = |key: &str| {
            let string =
                |text: &str| [&(text.len() as u64).to_le_bytes()[..], text.as_bytes()].concat();
            [
                &b"GGUF"[..],
                &3u32.to_le_bytes(),
                &1u64.to_le_bytes(),
                &1u64.to_le_bytes(),
                &string(key),
                &4u32.to_le_bytes(),
                &1u32.to_le_bytes(),
                &string("weight"),
                &2u32.to_le_bytes(),
                &512u64.to_le_bytes(),
                &17u64.to_le_bytes(),
                &(Encoding::Q5K as u32).to_le_bytes(),
                &0u64.to_le_bytes(),
            ]
            .concat()
        };
        let mut file = header("general.alignment");
        assert!(
            file.len() % 2 == 1,
            "the tensor's data starts at an odd offset"
        );
        file.extend_from_slice(&bytes);
        let path = std::env::temp_dir().join(format!(
            "magnitude-unaligned-import-{}-{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::write(&path, file).unwrap();
        let artifact = GgufArtifact::open(&path).unwrap();
        fs::remove_file(&path).unwrap();
        let descriptor = magnitude_family_contracts::WeightDescriptor {
            name: "weight".into(),
            shape: shape.to_vec(),
            transforms: Vec::new(),
        };
        let stored = Stored::from_gguf(&artifact, &descriptor).unwrap();
        assert_eq!(stored.file_range().1 % 2, 1);
        let weight = crate::WeightPlan {
            role: magnitude_family_contracts::WeightRole {
                scope: magnitude_family_contracts::WeightScope::Target,
                kind: magnitude_family_contracts::WeightKind::OutputNorm,
            },
            component: crate::ArtifactComponent {
                kind: crate::ArtifactComponentKind::Target,
                identity: artifact.identity(),
            },
            source: source_element,
            upload: source_element,
            resident: resident_element,
            shape: shape.to_vec(),
            descriptor,
            source_bytes: bytes.len() as u64,
            resident_bytes: Tensor::canonical_layout(resident_element, &shape)
                .unwrap()
                .0,
            scale: None,
            bound: 0,
            holding: crate::Holding::Whole,
            slice: crate::mesh::AxisSlice::Full,
        };
        let source = crate::resources::filled_import(&weight, &stored, &charges).unwrap();
        let resident = poisoned_destination(&charges, resident_element, &shape);
        let kernel = device
            .prepare_fixed_exact_kernel::<repack_weight::Entry>(&repack_weight::Spec {
                e: source_element,
                u: resident_element,
                precision: PrecisionContract::Exact,
            })
            .unwrap();
        let repack = AttestedImport::Repack {
            repack: kernel.into(),
            bound: None,
        };
        import_into(&repack, &charges, &source, &resident, None).unwrap();
        assert_eq!(
            resident.read_to_host().unwrap(),
            resident_element
                .repack_host(source_element, &shape, &bytes)
                .unwrap()
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn packed_and_dense_imports_share_one_batch() {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        // Only a host with Metal runs it.
        if !crate::test_support::available(&catalog, BackendName::Metal) {
            return;
        }
        let device = crate::test_support::open_backend(&catalog, BackendName::Metal).expect("an available Metal executor opens");
        let charges = seismic::Charges::tally(&device);
        let packed_element = Element::named("gguf_q5_k").unwrap();
        let resident_element = Element::stored("q5k", seismic::Layout::Rows16).unwrap();
        let dense_element = Element::f32();
        let packed_bytes = (0..17 * 2 * 176)
            .map(|index: usize| (index as u8).wrapping_mul(29).wrapping_add(7))
            .collect::<Vec<_>>();
        let dense_bytes = [1.0f32, -2.0, 3.0, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        let packed =
            Tensor::from_host(&charges, packed_element, &[17 * 512], &packed_bytes).unwrap();
        let dense = Tensor::from_host(&charges, dense_element, &[4], &dense_bytes).unwrap();
        let packed_result = poisoned_destination(&charges, resident_element, &[17, 512]);
        let dense_result = poisoned_destination(&charges, dense_element, &[4]);
        let packed_kernel = device
            .prepare_fixed_exact_kernel::<repack_weight::Entry>(&repack_weight::Spec {
                e: packed_element,
                u: resident_element,
                precision: PrecisionContract::Exact,
            })
            .unwrap();
        let dense_kernel = device
            .prepare_fixed_exact_kernel::<import_dense::Entry>(&import_dense::Spec {
                e: dense_element,
                u: dense_element,
                precision: PrecisionContract::Exact,
            })
            .unwrap();
        let mut batch = device.batch();
        enqueue_into(
            &AttestedImport::Repack {
                repack: packed_kernel.into(),
                bound: None,
            },
            &mut batch,
            &packed,
            &packed_result,
            None,
        )
        .unwrap();
        enqueue_into(
            &AttestedImport::Dense(dense_kernel.into()),
            &mut batch,
            &dense,
            &dense_result,
            None,
        )
        .unwrap();
        batch.submit_with_charges(&charges).unwrap().wait().unwrap();
        assert_eq!(
            packed_result.read_to_host().unwrap(),
            resident_element
                .repack_host(packed_element, &[17, 512], &packed_bytes)
                .unwrap()
        );
        assert_eq!(dense_result.read_to_host().unwrap(), dense_bytes);
    }

    /// Regression test for BUG-059: 3D batched `GgufScales::Grid` (`MXFP8` /
    /// `FP8-Grid`) weights uploaded natively (`plan.upload == plan.source`, as
    /// on CUDA RTX 5090 for `Inkling-2-Mini-NVFP4` layers `ip >= mxfp8_start`)
    /// are laid out per-matrix planar (`[m0_codes, m0_grid, m1_codes, m1_grid, ...]`).
    /// Slicing along any axis (`Leading` for `ExpertOwned`, `Rows`/`Cols`/`MultiRows`
    /// for `FeatureSplit`) must preserve per-matrix planar layout so UE8M0 `0x7F`
    /// (`1.0`) scale bytes never bleed into `F8E4M3` codes (where `0x7F == NaN`)
    /// and every decoded weight matches the full tensor slice bit-for-bit.
    #[test]
    fn slice_transformed_3d_mxfp8_preserves_per_matrix_planar_layout_and_never_injects_nan() {
        use crate::mesh::AxisSlice;
        use crate::planning::{ArtifactComponent, ArtifactComponentKind, WeightPlan};
        use crate::residency::{Stored, StoredGrid};
        use magnitude_artifacts::gguf::Encoding;
        use magnitude_artifacts::ArtifactIdentity;
        use magnitude_family_contracts::{
            ImportTransform, ScaleCodes, ScaledActivations, WeightDescriptor, WeightKind,
            WeightRole, WeightScope,
        };
        use seismic::{Element, GgufScales, Grid, GridScale};
        use std::sync::Arc;

        let (e, n, k) = (4u64, 64u64, 128u64);
        let grid = Grid {
            scale: GridScale::E8m0,
            tile: [1, 32],
        };
        let source = Element::gguf_packet_source(Encoding::F8E4M3, GgufScales::Grid(grid))
            .expect("registered MXFP8 source element");
        let shape = vec![e, n, k];
        let full_codes_len = (e * n * k) as usize;
        let full_grid_len = (e * n * (k / 32)) as usize;

        // Distinct finite F8E4M3 codes (mantissa/exp strictly away from 0x7F / 0xFF NaN).
        let mut raw_codes = Vec::with_capacity(full_codes_len);
        for ex in 0..e {
            for r in 0..n {
                for c in 0..k {
                    // Valid finite positive/negative E4M3 codes in [0x20..0x5F] / [0xA0..0xDF].
                    let mag = 0x20u8 + (((ex * 13 + r * 7 + c * 3) % 48) as u8);
                    let sign = if (ex + r + c) & 1 == 0 { 0u8 } else { 0x80u8 };
                    raw_codes.push(sign | mag);
                }
            }
        }
        // UE8M0 scales centered at 0x7F (= 2^0 = 1.0), which is literally NaN in F8E4M3!
        let mut raw_grid = Vec::with_capacity(full_grid_len);
        for ex in 0..e {
            for r in 0..n {
                for g in 0..(k / 32) {
                    let scale = match (ex + r + g) % 3 {
                        0 => 0x7Fu8, // 1.0 in UE8M0 == NaN in E4M3FN!
                        1 => 0x7Eu8, // 0.5 in UE8M0
                        _ => 0x80u8, // 2.0 in UE8M0
                    };
                    raw_grid.push(scale);
                }
            }
        }

        // Write a tiny backing file so `Stored::GgmlBlocks` and `StoredGrid` are real.
        let path = std::env::temp_dir().join(format!(
            "magnitude-bug059-mxfp8-planar-{}.bin",
            std::process::id()
        ));
        let mut file_bytes = Vec::with_capacity(full_codes_len + full_grid_len);
        file_bytes.extend_from_slice(&raw_codes);
        file_bytes.extend_from_slice(&raw_grid);
        std::fs::write(&path, &file_bytes).expect("write temp mxfp8 file");
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _cleanup = Cleanup(path.clone());
        let file_source = Arc::new(
            magnitude_artifacts::FileSource::open(&path).expect("open FileSource"),
        );

        let stored = Stored::GgmlBlocks {
            source: Arc::clone(&file_source),
            offset: 0,
            nbytes: full_codes_len as u64,
            encoding: Encoding::F8E4M3,
            shape: shape.clone(),
            grid: Some(StoredGrid {
                source: Arc::clone(&file_source),
                offset: full_codes_len as u64,
                nbytes: full_grid_len as u64,
                grid,
            }),
            parts: Vec::new(),
        };

        let descriptor = WeightDescriptor {
            name: "blk.4.ffn_down_exps.weight".into(),
            shape: shape.clone(),
            transforms: vec![ImportTransform::ScaleBlocks {
                tensor: "blk.4.ffn_down_exps.weight_scale".into(),
                tile: [1, 32],
                codes: ScaleCodes::Ue8m0,
                activations: ScaledActivations::Rounded,
            }],
        };

        // Produce exact production host-transformed per-matrix planar bytes.
        let transformed = crate::import_transforms::apply(
            &descriptor,
            &shape,
            raw_codes.clone(),
            Some(&raw_grid),
            &[],
        )
        .expect("import_transforms::apply");

        // Ground-truth full F32 decode of `[E, N, K]`.
        let full_f32_bytes = crate::import_transforms::dequantize(source, &shape, &transformed)
            .expect("dequantize full MXFP8");
        let full_f32: Vec<f32> = full_f32_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert!(full_f32.iter().all(|v| v.is_finite()), "full decode must be finite");

        let slices = [
            AxisSlice::Leading { start: 0, len: 2 },
            AxisSlice::Leading { start: 2, len: 2 },
            AxisSlice::Rows { start: 0, len: 32 },
            AxisSlice::Rows { start: 32, len: 32 },
            AxisSlice::Cols { start: 0, len: 64 },
            AxisSlice::Cols { start: 64, len: 64 },
            AxisSlice::MultiRows(vec![(0, 16), (32, 16)]),
        ];

        for slice in &slices {
            let sliced_shape = slice.sliced_shape(&shape).expect("sliced_shape");
            let plan = WeightPlan {
                role: WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::ExpertDown,
                },
                component: ArtifactComponent {
                    kind: ArtifactComponentKind::Target,
                    identity: ArtifactIdentity([9; 32]),
                },
                source,
                upload: source, // Native CUDA MXFP8 path: upload == source!
                resident: source,
                shape: sliced_shape.clone(),
                descriptor: descriptor.clone(),
                source_bytes: 0,
                resident_bytes: 0,
                scale: None,
                bound: 0,
                holding: crate::Holding::Whole,
                slice: slice.clone(),
            };

            let got_transformed = slice_transformed_upload_bytes(&plan, &stored, &transformed)
                .unwrap_or_else(|e| panic!("slice_transformed_upload_bytes({slice:?}) failed: {e}"));
            let got_f32_bytes =
                crate::import_transforms::dequantize(source, &sliced_shape, &got_transformed)
                    .unwrap_or_else(|e| panic!("dequantize({slice:?}) failed: {e}"));
            let got_f32: Vec<f32> = got_f32_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();

            // Every single decoded value must be finite (no 0x7F UE8M0-as-E4M3 NaN!)
            let nan_count = got_f32.iter().filter(|v| !v.is_finite()).count();
            assert_eq!(
                nan_count, 0,
                "slice_transformed_upload_bytes({slice:?}) injected {nan_count} non-finite values"
            );

            // And must match the exact sliced F32 reference bit-for-bit!
            let expected_f32_bytes =
                crate::mesh::slice_raw_bytes(&full_f32_bytes, &shape, Encoding::F32, slice)
                    .expect("slice full F32 reference");
            assert_eq!(
                got_f32_bytes, expected_f32_bytes,
                "slice_transformed_upload_bytes({slice:?}) decoded F32 mismatch vs full reference"
            );

            // Also verify `slice_stored_upload_bytes` produces the exact same per-matrix planar bytes!
            let got_stored = crate::mesh::slice_stored_upload_bytes(&stored, slice)
                .unwrap_or_else(|e| panic!("slice_stored_upload_bytes({slice:?}) failed: {e}"));
            assert_eq!(
                got_stored, got_transformed,
                "slice_stored_upload_bytes({slice:?}) must match slice_transformed_upload_bytes"
            );
        }
    }
}
