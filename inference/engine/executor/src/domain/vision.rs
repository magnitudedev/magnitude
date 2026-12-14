//! vision lifecycle for the executor domain.

use super::*;

impl<F: ProgramFamily> ExecutorDomain<F> {
    /// Vision launches are one prepared image each. The physical feature
    /// remains a proposal until `reconcile` installs it in admitted input.
    /// The flight holds `bindings` until `finish_vision` returns them.
    pub fn submit_vision(
        &mut self,
        bindings: StateBindings,
        operation: &Operation,
        workspace: NativeGraphWorkspaceLease,
        output: NativeGraphOutputLease,
    ) -> Result<VisionFlight<F>, SubmitFailure> {
        let (request, image, batch) = match self.vision_batch(operation) {
            Ok(checked) => checked,
            Err(error) => return Err(SubmitFailure::Refused(error, bindings)),
        };
        let launch = ValidatedVisionLaunch::new(
            VisionLaunchInputs::new(batch, workspace, output),
            self.domain.id(),
        )
        .map_err(|(_, error)| SubmitFailure::Failed(DomainError::Invariant(error)))?;
        let started = Instant::now();
        let epoch = self.launch_epoch();
        // An encoder launch is no round's: the host turn before it ends,
        // and the device runs it in a verify pass's turn.
        self.host_turn = None;
        self.verify_turns.interrupt();
        let submission = match self.family.submit_vision(launch) {
            Ok(submission) => submission,
            Err((crate::SubmitError::Capacity(capacity), _)) => {
                return Err(SubmitFailure::Refused(
                    DomainError::Capacity(
                        capacity.normalize_resource(self.resources.ledgers().has_separate_host()),
                    ),
                    bindings,
                ));
            }
            Err((error, _)) => return Err(SubmitFailure::Failed(error.into())),
        };
        Ok(VisionFlight {
            request,
            image,
            submission,
            started,
            epoch,
            bindings,
        })
    }

    /// The one image `operation` encodes, checked against admitted input.
    fn vision_batch(
        &self,
        operation: &Operation,
    ) -> Result<(RequestId, ImageRef, crate::batching::ValidatedVisionBatch), DomainError> {
        let Operation::Encode { request, image } = operation else {
            return Err("vision submission requires one Encode operation".into());
        };
        let entry = self
            .requests
            .get(request)
            .ok_or("vision request has no admitted input")?;
        let (identity, _) = entry
            .images
            .iter()
            .find(|(_, candidate)| *candidate == image)
            .ok_or("image is not part of admitted input")?;
        let resident = entry
            .resident()
            .ok_or("vision request is not resident")?;
        if resident.image_features.contains_key(identity) {
            return Err("image is already encoded".into());
        }
        let prepared = image.prepared_input().map_err(|error| error.to_string())?;
        let class = self.image_class(prepared.spatial().rows())?;
        let batch = crate::batching::ValidatedVisionBatch::new(prepared, class)
            .map_err(|error| error.to_string())?;
        Ok((*request, image.clone(), batch))
    }

    /// The patch rows of the class an image of `patch_rows` encodes in: the
    /// cell class covering its cells, within the load's image cell limit.
    pub(super) fn image_class(&self, patch_rows: usize) -> Result<usize, String> {
        let cell = self
            .definition
            .vision
            .as_ref()
            .ok_or("vision definition is absent")?
            .cell_rows();
        let cell = usize::try_from(cell).map_err(|_| "vision merge area exceeds host domain")?;
        let limit = self.execution.policy().limits().max_image_cells;
        if cell == 0 || !patch_rows.is_multiple_of(cell) || patch_rows / cell > limit {
            return Err(format!(
                "image encodes {patch_rows} vision patch rows but the load prepares at most {}",
                limit.saturating_mul(cell)
            ));
        }
        let cells = magnitude_batching::image_cell_class(patch_rows / cell)
            .ok_or("image encodes no vision cells")?;
        Ok(cells * cell)
    }

    /// Complete an encode and return the bindings its flight held. An error
    /// consumes them: the domain cannot continue.
    pub fn finish_vision(
        &mut self,
        flight: VisionFlight<F>,
    ) -> Result<(PendingOperationOutcome, StateBindings), DomainError> {
        let VisionFlight {
            request,
            image,
            submission,
            started,
            epoch,
            bindings,
        } = flight;
        let completed = submission.finish().map_err(DomainError::Device)?;
        let duration = started.elapsed();
        let timed = self.timed(epoch);
        let (core, output) = completed.into_parts();
        let patch_rows = core.batch().patch_rows();
        let merge = usize::try_from(
            self.definition
                .vision
                .as_ref()
                .expect("invariant violated: a vision flight on a load without vision")
                .cell_rows(),
        )
        .expect("invariant violated: a vision merge area exceeds the host's");
        assert!(
            merge != 0 && patch_rows.is_multiple_of(merge),
            "invariant violated: a vision flight's patch rows differ from its merge geometry"
        );
        let output_rows = patch_rows / merge;
        let view = output
            .slice_leading(0, output_rows as u64)
            .map_err(|error| DomainError::invariant(error.to_string()))?;
        let features = self
            .domain
            .publish_graph_features(view)
            .map_err(|error| DomainError::invariant(error.to_string()))?;
        let pending = PendingOperationOutcome {
            request,
            outcome: Outcome::Encode { features },
            payload: PendingPayload::Encode { image },
            rows: 0,
            committed_rows: 0,
            kind: WorkKind::Prefill,
            physical_duration: duration,
            timed,
        };
        // The flight's workspace lease has returned to `VisionGraphPool`; turn
        // its idle claim into evictable `CacheKind::GraphSlots` immediately.
        self.idle_vision_slots();
        Ok((pending, bindings))
    }
}
