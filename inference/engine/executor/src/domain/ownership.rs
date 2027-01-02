//! Request residency, resume states, and reclaim.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpenRequirements {
    target_banks: usize,
    head_banks: usize,
}

impl OpenRequirements {
    pub fn target_banks(self) -> usize {
        self.target_banks
    }
    pub fn head_banks(self) -> usize {
        self.head_banks
    }
}

impl<F: ProgramFamily> ExecutorDomain<F> {
    pub fn open_requirements(&self) -> OpenRequirements {
        OpenRequirements {
            target_banks: 1,
            head_banks: usize::from(self.head_store.is_some()),
        }
    }

    pub fn can_open(&self, requirements: OpenRequirements) -> Result<(), CapacityError> {
        let target = self.target_store.available_banks();
        if target < requirements.target_banks {
            return Err(CapacityError::new(
                ResourceKind::RecurrentBanks,
                requirements.target_banks as u64,
                target as u64,
            ));
        }
        if let Some(store) = &self.head_store {
            let head = store.available_banks();
            if head < requirements.head_banks {
                return Err(CapacityError::new(
                    ResourceKind::RecurrentBanks,
                    requirements.head_banks as u64,
                    head as u64,
                ));
            }
        }
        Ok(())
    }

    /// Make a request with installed input resident: fresh state at zero, or
    /// `from`'s state at its position. Features `from` holds for an image
    /// with a span straddling that position are adopted; every image placed
    /// after it that still lacks features is returned as an encode. Any queued
    /// speculative successor concludes first (`conclude_chain`) before
    /// reserving or reclaiming memory so a capacity refusal never leaves a
    /// pipelined step pinning `queue_pinned` / expert steps against subsequent
    /// relief; an open during another request's chain waits for its end
    /// (`unchained`), so as not to cut it short. Admission is new
    /// work's: refused, changing nothing in the ledger or residency, where the
    /// device's ledger cannot reserve the rows it is about to write, its `rows`
    /// (its prompt, or the history it replays), with its drafter's rows past
    /// them and a launch's rows ahead (`RequestRows::opening`,
    /// `Ledger::reserve`), so no prompt row waits on memory. Its later rows
    /// are reserved ahead at its steps' boundaries ([`Self::provision`]). The
    /// idle optional components are kept for it to draft and encode with in
    /// the same change, before its reservation claims
    /// (`Self::keep_components`), so the reservation cannot take them;
    /// refused, they idle again as they were. Opened, the request holds its
    /// reservation, backed.
    pub fn open_state(
        &mut self,
        unchained: Unchained<'_>,
        request: RequestId,
        from: Option<&ResumeState>,
        rows: u64,
    ) -> Result<Vec<Operation>, DomainError> {
        self.open_state_at(unchained, request, from.map(|state| (state, state.position())), rows)
    }

    /// Whether opening/resuming `request` from `from` requires at least one
    /// vision `Operation::Encode`. Cached image spans already behind `position`
    /// (`position >= span.end`) or straddling `position` with cached features
    /// in `from` need no vision encode and therefore must not protect an idle
    /// `CacheKind::Vision` entry from relief.
    pub fn request_needs_vision_encode(
        &self,
        request: RequestId,
        from: Option<(&ResumeState, usize)>,
    ) -> bool {
        let Some(entry) = self.requests.get(&request) else {
            return false;
        };
        let position = from.map_or(0, |(_, pos)| pos);
        entry
            .images
            .keys()
            .any(|identity| matches!(classify_image_resume(entry, identity, position, from), ImageResume::NeedsEncode))
    }

    /// Open `request` resident, optionally forking `from` at `position`
    /// (`position <= from.position()`). Interior positions require a pure
    /// causal KV target state with no drafter head state
    /// ([`ResumeState::forkable_at`]).
    pub fn open_state_at(
        &mut self,
        unchained: Unchained<'_>,
        request: RequestId,
        from: Option<(&ResumeState, usize)>,
        rows: u64,
    ) -> Result<Vec<Operation>, DomainError> {
        let (_position, encodes) =
            self.open_state_with_mongrelkv(unchained, request, from, rows, None)?;
        Ok(encodes)
    }

    /// Open `request` resident and optionally hydrate a verified MongrelKV page
    /// (`MKKV` v1/v2, `MHSP` v1/v2, or `CHSP` v1/v2) atomically into the live target
    /// [`StateStore`] before returning `(resident_position, encodes)`.
    ///
    /// When `mongrel_kv` is `None`, incurs zero MongrelKV overhead and behaves identically
    /// to [`Self::open_state_at`]. When `Some`, performs worker-side TOCTOU re-verification,
    /// architecture/geometry/RoPE validation, isolated pure-GQA prefix slab reuse,
    /// partial-overlap slice-injection with RoPE `delta_pos`, and two-phase slab/bank
    /// hydration before publishing resident state; any error rolls back cleanly without
    /// mutating live slabs.
    pub fn open_state_with_mongrelkv(
        &mut self,
        unchained: Unchained<'_>,
        request: RequestId,
        from: Option<(&ResumeState, usize)>,
        rows: u64,
        mongrel_kv: Option<&magnitude_state::mongrelkv::VerifiedMongrelKvPayload>,
    ) -> Result<(usize, Vec<Operation>), DomainError> {
        self.open_state_with_mongrelkv_retention(unchained, request, from, rows, mongrel_kv, true)
    }

    /// Variant of [`Self::open_state_with_mongrelkv`] with explicit control over
    /// retaining/reusing isolated pure-GQA MongrelKV prefix slabs (disabled for
    /// `PrefixRetention::Transient` requests).
    pub fn open_state_with_mongrelkv_retention(
        &mut self,
        mut unchained: Unchained<'_>,
        request: RequestId,
        from: Option<(&ResumeState, usize)>,
        rows: u64,
        mongrel_kv: Option<&magnitude_state::mongrelkv::VerifiedMongrelKvPayload>,
        retain_isolated_prefix: bool,
    ) -> Result<(usize, Vec<Operation>), DomainError> {
        let entry = self.requests.get(&request).expect("invariant violated: an opened request has no installed input");
        assert!(
            matches!(entry.residency, RequestResidency::Dormant),
            "invariant violated: request {} opens already resident",
            request.0
        );
        let resumes = from.map_or(0, |(_, position)| position) as u64;
        assert!(
            resumes <= rows,
            "invariant violated: request {} resumes at row {resumes}, past the {rows} rows it opens with",
            request.0
        );
        // Validate MongrelKV pos_offset & decoupled continuation-token bounds up front before
        // reserving. Continuation prompt tokens run at `[hydrated_end, hydrated_end + suffix_len)`
        // without requiring `hydrated_end < input.tokens().len()` or dummy placeholder tokens.
        let mut open_rows = rows;
        let mut isolated_prefix_key: Option<super::IsolatedMongrelPrefixKey> = None;
        let mut isolated_hit_pos: Option<usize> = None;
        let supports_pure_gqa = self.head_store.is_none()
            && self.target_store.supports_unbounded_interior_fork();
        if let Some(payload) = mongrel_kv {
            // Single worker-side TOCTOU verification (passed pre-verified into `StateStore`
            // so 50+ MB blobs are never SHA-256 hashed twice).
            payload
                .verify_pinned_integrity()
                .map_err(|e| DomainError::Input(e.to_string()))?;
            let pos_offset = payload.pos_offset as usize;
            let input_len = entry.input.tokens().len();
            if input_len <= pos_offset {
                return Err(DomainError::Input(format!(
                    "MongrelKV pos_offset={pos_offset} leaves no continuation token within prompt length {input_len}"
                )));
            }
            let page_end = u64::from(payload.pos_offset)
                .checked_add(u64::from(payload.n_tokens))
                .ok_or_else(|| DomainError::Input("MongrelKV pos_offset + n_tokens overflow".into()))?;
            let is_pure_gqa_mkkv = supports_pure_gqa
                && payload.format_tag == magnitude_state::mongrelkv::FORMAT_TAG_MKKV;
            if payload.pos_offset > 0 {
                let valid_resume = if is_pure_gqa_mkkv {
                    resumes >= u64::from(payload.pos_offset) && resumes <= page_end
                } else {
                    resumes == u64::from(payload.pos_offset)
                };
                if !valid_resume {
                    return Err(DomainError::Input(format!(
                        "MongrelKV pos_offset={} requires a matching warmed prefix at position {} (got {resumes})",
                        payload.pos_offset, payload.pos_offset
                    )));
                }
            } else if resumes > 0 && (!is_pure_gqa_mkkv || resumes > page_end) {
                return Err(DomainError::Input(format!(
                    "MongrelKV pos_offset=0 cannot resume from position {resumes} (page_end={page_end}, pure_gqa_mkkv={is_pure_gqa_mkkv})"
                )));
            }
            let total_prompt_end = (input_len as u64)
                .checked_add(u64::from(payload.n_tokens))
                .ok_or_else(|| {
                    DomainError::Input("MongrelKV n_tokens + prompt length overflow".into())
                })?;
            let context_limit = self.execution.resources().target_state().context_rows as u64;
            if total_prompt_end > context_limit {
                return Err(DomainError::Input(format!(
                    "MongrelKV hydrated span + continuation prompt ({total_prompt_end}) exceeds context capacity ({context_limit})"
                )));
            }
            open_rows = open_rows.max(total_prompt_end);

            if retain_isolated_prefix
                && is_pure_gqa_mkkv
                && payload.isolation_salt.starts_with("mongrelkv:")
            {
                use sha2::{Digest, Sha256};
                let mut h = Sha256::new();
                for tok in &entry.input.tokens()[..pos_offset] {
                    h.update(tok.0.to_le_bytes());
                }
                let prefix_tokens_sha256: [u8; 32] = h.finalize().into();
                let key = super::IsolatedMongrelPrefixKey {
                    isolation_salt: payload.isolation_salt.clone(),
                    pos_offset: payload.pos_offset,
                    n_tokens: payload.n_tokens,
                    captured_token_origin: payload.captured_token_origin,
                    prefix_tokens_sha256,
                };
                if resumes < page_end {
                    if let Some(pos) = self.mongrel_prefix_slabs.borrow().peek_position(&key) {
                        if pos as u64 == page_end {
                            isolated_hit_pos = Some(pos);
                        }
                    }
                }
                isolated_prefix_key = Some(key);
            }
        }
        let needs_vision = !entry.images.is_empty();
        // Conclude any queued speculative successor before reserving or
        // reclaiming memory: `open_state_at` holds `Unchained<'_>` (no active
        // chain), and leaving a `Queue::Successor` un-orphaned across a
        // `Capacity` refusal keeps `queue_pinned` set and `steps_idle()` false,
        // causing subsequent synchronous `Bank` / `Spare` / `Prefix` reclaim
        // passes to return `ReclaimOutcome::Pending` indefinitely.
        self.conclude_chain()?;
        // If an earlier in-flight relief pass logically took the idle drafter
        // head, park or unload it before opening the new request so later
        // restoration needs zero `head_upload_peak_bytes` staging.
        if self.head_component.idle_taken() {
            self.reclaim_taken_optional(OptionalComponent::Drafter);
        }
        let reserved = crate::memory::ledger::RequestRows::of(&self.execution).opening(open_rows);
        let changes = self.resources.ledgers().changes().clone();
        let mut hydrated_from_isolated_slab = false;
        let encodes = if let (Some(hit_pos), Some(key), Some(payload)) = (
            isolated_hit_pos,
            isolated_prefix_key.as_ref(),
            mongrel_kv,
        ) {
            // Isolated pure-GQA MongrelKV prefix slab hit: fork the retained
            // `StateCheckpoint` zero-copy and credit its resident prefix bytes
            // atomically on the ledger (zero decode, zero H2D DMA).
            let res = changes.change(|keeping| -> Result<Vec<Operation>, DomainError> {
                self.keep_components(&keeping, needs_vision);
                let claiming = keeping.claims();
                let hit_rows = hit_pos as u64;
                let prefix_transfer = {
                    let ledger = self.resources.ledgers().device();
                    (
                        ledger
                            .history_pool_state_bytes(hit_rows)
                            .min(self.state_slabs.history_prefix_held()),
                        ledger
                            .recurrent_pool_state_bytes(hit_rows)
                            .min(self.state_slabs.recurrent_prefix_held()),
                    )
                };
                let mut reservation = match self.resources.ledgers().device().reserve_resuming(
                    &claiming,
                    &self.request_slot,
                    request,
                    reserved,
                    prefix_transfer,
                ) {
                    Ok(reservation) => reservation,
                    Err(short) => {
                        self.idle_kept();
                        return Err(DomainError::request_short(short));
                    }
                };
                let Some(target) = self.mongrel_prefix_slabs.borrow_mut().fork(key) else {
                    drop(reservation);
                    self.idle_kept();
                    return Err(DomainError::invariant(
                        "isolated MongrelKV prefix slab vanished during open",
                    ));
                };
                let position = target.position();
                reservation.grow(position as u64);
                let pos_offset = payload.pos_offset as usize;
                let n_tokens = payload.n_tokens as usize;
                let (token_history, image_features, encodes) = {
                    let entry = self.requests.get(&request).expect("request checked above");
                    let mut token_history = Vec::with_capacity(position);
                    if pos_offset > 0 {
                        token_history.extend_from_slice(&entry.input.tokens()[..pos_offset]);
                    }
                    token_history.resize(position, crate::TokenId(0));
                    let mut image_features = BTreeMap::new();
                    let mut encodes = Vec::new();
                    for (identity, image) in &entry.images {
                        match classify_image_resume(entry, identity, position, from) {
                            ImageResume::AlreadyConsumed => {}
                            ImageResume::ReuseFeatures(features) => {
                                image_features.insert(identity.clone(), features);
                            }
                            ImageResume::NeedsEncode => {
                                encodes.push(Operation::Encode {
                                    request,
                                    image: image.clone(),
                                });
                            }
                        }
                    }
                    (token_history, image_features, encodes)
                };
                let graph_replays_at_open = self.graph_replays();
                let graph_record_seconds_at_open = self.domain.device().graph_record_seconds();
                let idle_class_rebuilds_at_open = self.served.borrow().idle_class_rebuilds;
                self.requests
                    .get_mut(&request)
                    .expect("request checked above")
                    .residency = RequestResidency::Resident(ResidentRequest {
                    claim: reservation,
                    target: Some(target),
                    head: None,
                    tokens: input::TokenHistory::starting(&token_history),
                    boundary: None,
                    graph_replays_at_open,
                    graph_record_seconds_at_open,
                    idle_class_rebuilds_at_open,
                    image_features,
                    verifying: false,
                    publishing: false,
                    hydrated_shift: n_tokens,
                });
                self.settle_state_slabs();
                self.restore_kept_reserves(&claiming);
                Ok(encodes)
            })?;
            hydrated_from_isolated_slab = true;
            res
        } else if let Some((state, resume_pos)) = from {
            // Resuming from a cached prefix: `0..resume_pos` KV slabs are
            // already resident on the ledger as `CacheKind::Prefix` and
            // transfer in place upon `fork_resume_state_at` +
            // `settle_state_slabs`. Perform reservation (crediting the exact
            // transferring prefix bytes), fork, residency installation, and
            // `StateSlabs` settle atomically inside one ledger change before
            // restoring kept optional-component reserves so admission never
            // double-counts resident prefix KV slabs as brand-new free room.
            changes.change(|keeping| -> Result<Vec<Operation>, DomainError> {
                self.keep_components(&keeping, needs_vision);
                let claiming = keeping.claims();
                let prefix_transfer = {
                    let ledger = self.resources.ledgers().device();
                    (
                        ledger
                            .history_pool_state_bytes(resumes)
                            .min(self.state_slabs.history_prefix_held()),
                        ledger
                            .recurrent_pool_state_bytes(resumes)
                            .min(self.state_slabs.recurrent_prefix_held()),
                    )
                };
                let mut reservation = match self.resources.ledgers().device().reserve_resuming(
                    &claiming,
                    &self.request_slot,
                    request,
                    reserved,
                    prefix_transfer,
                ) {
                    Ok(reservation) => reservation,
                    Err(short) => {
                        self.idle_kept();
                        return Err(DomainError::request_short(short));
                    }
                };
                let (target, head) = match self.fork_resume_state_at(state, resume_pos) {
                    Ok(opened) => opened,
                    Err(error) => {
                        drop(reservation);
                        self.idle_kept();
                        return Err(error);
                    }
                };
                let position = target.position();
                reservation.grow(position as u64);
                let boundary = (resume_pos == state.position())
                    .then(|| state.boundary.clone())
                    .flatten();
                let tokens = input::TokenHistory::starting(&state.tokens[..resume_pos]);
                let (image_features, encodes) = {
                    let entry = self.requests.get(&request).expect("request checked above");
                    let mut image_features = BTreeMap::new();
                    let mut encodes = Vec::new();
                    for (identity, image) in &entry.images {
                        match classify_image_resume(entry, identity, position, from) {
                            ImageResume::AlreadyConsumed => {}
                            ImageResume::ReuseFeatures(features) => {
                                image_features.insert(identity.clone(), features);
                            }
                            ImageResume::NeedsEncode => {
                                encodes.push(Operation::Encode {
                                    request,
                                    image: image.clone(),
                                });
                            }
                        }
                    }
                    (image_features, encodes)
                };
                let graph_replays_at_open = self.graph_replays();
                let graph_record_seconds_at_open = self.domain.device().graph_record_seconds();
                let idle_class_rebuilds_at_open = self.served.borrow().idle_class_rebuilds;
                self.requests
                    .get_mut(&request)
                    .expect("request checked above")
                    .residency = RequestResidency::Resident(ResidentRequest {
                    claim: reservation,
                    target: Some(target),
                    head,
                    tokens,
                    boundary,
                    graph_replays_at_open,
                    graph_record_seconds_at_open,
                    idle_class_rebuilds_at_open,
                    image_features,
                    verifying: false,
                    publishing: false,
                    hydrated_shift: 0,
                });
                self.settle_state_slabs();
                self.restore_kept_reserves(&claiming);
                Ok(encodes)
            })?
        } else {
            let mut reservation = changes
                .change(|keeping| {
                    self.keep_components(&keeping, needs_vision);
                    let claiming = keeping.claims();
                    match self.resources.ledgers().device().reserve(&claiming, &self.request_slot, request, reserved) {
                        Ok(reservation) => {
                            self.restore_kept_reserves(&claiming);
                            Ok(reservation)
                        }
                        Err(short) => {
                            self.idle_kept();
                            Err(short)
                        }
                    }
                })
                .map_err(DomainError::request_short)?;
            let (target, head) = match self.fresh_state(&mut unchained) {
                Ok(state) => state,
                Err(error) => {
                    changes.change(|_| {
                        drop(reservation);
                        self.idle_kept();
                    });
                    return Err(error);
                }
            };
            let position = target.position();
            reservation.grow(position as u64);
            let (image_features, encodes) = {
                let entry = self.requests.get(&request).expect("request checked above");
                let mut image_features = BTreeMap::new();
                let mut encodes = Vec::new();
                for (identity, image) in &entry.images {
                    match classify_image_resume(entry, identity, position, None) {
                        ImageResume::AlreadyConsumed => {}
                        ImageResume::ReuseFeatures(features) => {
                            image_features.insert(identity.clone(), features);
                        }
                        ImageResume::NeedsEncode => {
                            encodes.push(Operation::Encode {
                                request,
                                image: image.clone(),
                            });
                        }
                    }
                }
                (image_features, encodes)
            };
            let graph_replays_at_open = self.graph_replays();
            let graph_record_seconds_at_open = self.domain.device().graph_record_seconds();
            let idle_class_rebuilds_at_open = self.served.borrow().idle_class_rebuilds;
            self.change_state(|this, _| {
                this.requests
                    .get_mut(&request)
                    .expect("request checked above")
                    .residency = RequestResidency::Resident(ResidentRequest {
                    claim: reservation,
                    target: Some(target),
                    head,
                    tokens: Default::default(),
                    boundary: None,
                    graph_replays_at_open,
                    graph_record_seconds_at_open,
                    idle_class_rebuilds_at_open,
                    image_features,
                    verifying: false,
                    publishing: false,
                    hydrated_shift: 0,
                });
            });
            encodes
        };
        if let Err(error) = self.back_reservation(unchained.bindings(), request) {
            self.change_state(|this, _| {
                this.requests
                    .get_mut(&request)
                    .expect("request checked above")
                    .residency = RequestResidency::Dormant;
                this.idle_kept();
            });
            return Err(error);
        }
        // Two-phase atomic MongrelKV hydration into the resident target StateStore
        // (skipped when satisfied directly from an isolated pure-GQA prefix slab).
        let resident_position = if hydrated_from_isolated_slab {
            self.requests
                .get(&request)
                .and_then(RequestEntry::resident)
                .and_then(|r| r.target.as_ref())
                .map_or(0, SequenceState::position)
        } else if let Some(payload) = mongrel_kv {
            // Reuse the cached decoder `HydrationTargetContract` instead of re-deriving
            // `ModelStateLayout` on every hydrated open.
            let contract = {
                let mut cache = self.hydration_contract.borrow_mut();
                if cache.is_none() {
                    let derived = magnitude_state::ModelStateLayout::derive(
                        &self.definition.decoder,
                        &[],
                        magnitude_state::KvCodec::Dense,
                        0,
                    )
                    .and_then(|l| {
                        magnitude_state::mongrelkv::HydrationTargetContract::from_decoder(
                            &self.definition.decoder,
                            &l,
                        )
                        .map_err(|e| e.to_string())
                    });
                    *cache = Some(derived);
                }
                cache
                    .as_ref()
                    .expect("initialized above")
                    .clone()
                    .map_err(DomainError::Input)
            };
            let mut retain_checkpoint: Option<(
                super::IsolatedMongrelPrefixKey,
                magnitude_state::StateCheckpoint,
            )> = None;
            let hydrated_res = contract.and_then(|contract| {
                let entry = self
                    .requests
                    .get_mut(&request)
                    .expect("request resident");
                let RequestResidency::Resident(resident) = &mut entry.residency else {
                    unreachable!("request just opened resident");
                };
                let base_state = resident
                    .target
                    .take()
                    .expect("target state present on fresh open");
                // Payload was already verified by `verify_pinned_integrity()` above.
                match self.target_store.hydrate_mongrelkv_preverified(
                    &mut unchained.bindings().target,
                    base_state,
                    payload,
                    &contract,
                ) {
                    Ok(hydrated) => {
                        let new_pos = hydrated.state.position();
                        let pos_offset = payload.pos_offset as usize;
                        let n_tokens = payload.n_tokens as usize;
                        let mut token_history = Vec::with_capacity(new_pos);
                        if pos_offset > 0 {
                            let warmed = entry.input.tokens().get(..pos_offset).ok_or_else(|| {
                                DomainError::Input(format!(
                                    "MongrelKV pos_offset {pos_offset} exceeds prepared input token count {}",
                                    entry.input.tokens().len()
                                ))
                            })?;
                            token_history.extend_from_slice(warmed);
                        }
                        if let Some(ref mhsp_tokens) = hydrated.report.prefix_tokens {
                            if mhsp_tokens.len() == n_tokens {
                                token_history
                                    .extend(mhsp_tokens.iter().copied().map(crate::TokenId));
                            } else {
                                token_history.resize(new_pos, crate::TokenId(0));
                            }
                        } else {
                            token_history.resize(new_pos, crate::TokenId(0));
                        }
                        if hydrated.report.skipped_swa_domains.is_empty() {
                            if let Some(key) = isolated_prefix_key.take() {
                                retain_checkpoint = Some((key, hydrated.state.checkpoint()));
                            }
                        }
                        resident.target = Some(hydrated.state);
                        resident.claim.grow(new_pos as u64);
                        resident.tokens = input::TokenHistory::starting(&token_history);
                        resident.boundary = None;
                        resident.hydrated_shift = n_tokens;
                        Ok(new_pos)
                    }
                    Err(error) => Err(DomainError::Input(error.to_string())),
                }
            });
            match hydrated_res {
                Ok(new_pos) => {
                    if let Some((key, checkpoint)) = retain_checkpoint {
                        self.mongrel_prefix_slabs
                            .borrow_mut()
                            .insert(key, checkpoint);
                    }
                    self.settle_state_slabs();
                    new_pos
                }
                Err(error) => {
                    // Roll back residency cleanly so no leaked slabs or reservation survive.
                    self.change_state(|this, _| {
                        this.requests
                            .get_mut(&request)
                            .expect("request checked above")
                            .residency = RequestResidency::Dormant;
                        this.idle_kept();
                    });
                    return Err(error);
                }
            }
        } else {
            self.requests
                .get(&request)
                .and_then(RequestEntry::resident)
                .and_then(|r| r.target.as_ref())
                .map_or(0, SequenceState::position)
        };
        self.activate_components();
        if encodes.is_empty() {
            self.idle_optional();
        }
        Ok((resident_position, encodes))
    }

    /// A test's open of `request` about to write the load's served context:
    /// its whole context reserved ([`Self::open_state`]); refused as invariant while a
    /// chain is under way, which a test opens beside only to see deferred.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn open_served(
        &mut self,
        bindings: &mut StateBindings,
        request: RequestId,
        from: Option<&ResumeState>,
    ) -> Result<Vec<Operation>, DomainError> {
        let rows = self.execution.resources().target_state().context_rows as u64;
        let unchained = self.unchained(bindings).expect("invariant violated: a test opens a request beside a chain");
        self.open_state(unchained, request, from, rows)
    }

    fn fresh_state(
        &mut self,
        unchained: &mut Unchained<'_>,
    ) -> Result<(SequenceState, Option<SequenceState>), DomainError> {
        self.provision_open(unchained)?;
        let requirements = self.open_requirements();
        self.can_open(requirements).map_err(DomainError::Capacity)?;
        let target = self.target_store.create().map_err(|error| {
            DomainError::invariant(format!(
                "target admission capacity changed after availability check: {error}"
            ))
        })?;
        let head = self
            .head_store
            .as_ref()
            .map(|store| {
                store.create().map_err(|error| {
                    DomainError::invariant(format!(
                        "head admission capacity changed after availability check: {error}"
                    ))
                })
            })
            .transpose()?;
        Ok((target, head))
    }

    fn fork_resume_state_at(
        &self,
        from: &ResumeState,
        position: usize,
    ) -> Result<(SequenceState, Option<SequenceState>), DomainError> {
        if position == from.position() {
            let target = from.target.fork();
            assert!(
                target.belongs_to(&self.target_store) && from.head.is_some() == self.head_store.is_some(),
                "invariant violated: a resume state differs from the domain's state arenas"
            );
            let head = from.head.as_ref().map(StateCheckpoint::fork);
            assert!(
                head.as_ref().is_none_or(|state| self.head_store.as_ref().is_some_and(|store| state.belongs_to(store))),
                "invariant violated: a resume state's head belongs to another state arena"
            );
            return Ok((target, head));
        }
        assert!(
            from.head.is_none() && self.head_store.is_none(),
            "invariant violated: interior prefix fork is only legal for target-only states without a drafter head"
        );
        let target = from
            .target
            .fork_at(position)
            .map_err(DomainError::invariant)?;
        assert!(
            target.belongs_to(&self.target_store),
            "invariant violated: a resume state differs from the domain's state arenas"
        );
        Ok((target, None))
    }

    /// The request's reconciled state as a resume state: both lanes and the
    /// features of spans straddling its position.
    pub fn resume_state(&self, request: RequestId) -> Result<ResumeState, String> {
        let entry = self
            .requests
            .get(&request)
            .ok_or_else(|| format!("request {} has in-flight work or is not open", request.0))?;
        let resident = entry
            .resident()
            .ok_or_else(|| format!("request {} has in-flight work or is not open", request.0))?;
        let target = resident
            .target
            .as_ref()
            .ok_or_else(|| format!("request {} has in-flight work or is not open", request.0))?
            .checkpoint();
        if self.head_store.is_some() && resident.head.is_none() {
            return Err("request has unresolved head work".into());
        }
        let head = resident.head.as_ref().map(SequenceState::checkpoint);
        let position = target.position();
        let features = entry
            .input
            .layout()
            .spans()
            .iter()
            .filter(|span| span.start < position && position < span.end)
            .map(|span| {
                let features = resident
                    .image_features
                    .get(&span.identity)
                    .cloned()
                    .ok_or("resident rows condition on an unencoded image")?;
                Ok((span.identity.clone(), features))
            })
            .collect::<Result<_, String>>()?;
        Ok(ResumeState {
            tokens: resident.tokens.before(position)?.into(),
            target,
            head,
            features,
            boundary: resident.boundary.clone(),
        })
    }

    /// Drop a request's input and any numerical state. A resident request's
    /// state must not be in flight; a chain holder's chain concludes first
    /// ([`Self::conclude_chain`]), its queued chunks, which still read the
    /// chain's rows, waited for, and any queued successor referencing the
    /// request concludes before its state, prefetches, and expert-bank records
    /// drop.
    pub fn close(&mut self, request: RequestId) -> Result<(), String> {
        if self.chain_holder() == Some(request) {
            self.conclude_chain().map_err(|error| error.to_string())?;
        }
        let entry = self.requests.get(&request).ok_or("request is not open")?;
        let close_metrics = if let RequestResidency::Resident(resident) = &entry.residency {
            if resident.target.is_none() || (self.head_store.is_some() && resident.head.is_none()) {
                return Err("request has unresolved work".into());
            }
            Some((
                resident.graph_replays_at_open,
                resident.graph_record_seconds_at_open,
                resident.idle_class_rebuilds_at_open,
            ))
        } else {
            None
        };
        if self.queue.references(request) {
            self.conclude_chain().map_err(|error| error.to_string())?;
        }
        self.release_prefetches(&[request])?;
        if let Some((before, record_s_before, rebuilds_before)) = close_metrics {
            let delta = self.graph_replays().since(before);
            let record_s = (self.domain.device().graph_record_seconds() - record_s_before).max(0.0);
            let rebuilt = self.served.borrow().idle_class_rebuilds > rebuilds_before;
            if rebuilt && self.served.borrow().idle_class_evictions > 0 && record_s > 0.0 {
                // After an `IdleClass` eviction, graph re-recordings across the
                // rebuilt request (both prefill and resize-invalidated decode
                // graphs) plus the bank regrow pause reflect the true wall-clock
                // cost of evicting `IdleClass`.
                let grow_pause = self.last_grow_pause[crate::planning::BankTier::Bank.index()]
                    .map_or(0.0, |p| p.0);
                let round_trip_s = record_s + grow_pause;
                self.served.borrow_mut().record_idle_class_rebuild(round_trip_s);
                self.idle_class.record_rebuild_floor(round_trip_s);
                self.value_idle_class();
            }
            tracing::info!(
                "graph replays (request {}): recorded={} updated={} record_ms={:.1}",
                request.0,
                delta.recorded,
                delta.updated,
                record_s * 1000.0,
            );
        }
        self.change_state(|this, _| {
            this.requests.remove(&request);
        });
        self.idle_vision_slots();
        if self.requests.is_empty() {
            debug_assert!(
                self.queue.is_empty(),
                "invariant violated: queued steps outlived all requests"
            );
            let _ = self.close_group();
            self.maybe_open_drafter_reprobe_at_idle();
        }
        if let Some(bank) = self.family.expert_bank() {
            bank.closed(request);
        }
        Ok(())
    }

    /// Evict these requests: release their numerical state and encoded
    /// features. Their input stays installed for when they are resident
    /// again. A chain one holds concludes first ([`Self::conclude_chain`]),
    /// its state then the holder's, and any queued successor referencing an
    /// evicted request concludes before its state, prefetches, and expert-bank
    /// records drop. Refused, releasing nothing, where one holds no resolved
    /// state (a head priming not yet completed).
    pub fn release_state(&mut self, requests: &[RequestId]) -> Result<(), String> {
        if self.chain_holder().is_some_and(|holder| requests.contains(&holder)) {
            self.conclude_chain().map_err(|error| error.to_string())?;
        }
        for request in requests {
            let entry = self
                .requests
                .get(request)
                .ok_or("evicted request has no installed input")?;
            let resident = entry
                .resident()
                .ok_or("an evicted request has unresolved or absent target state")?;
            if resident.target.is_none() {
                return Err("an evicted request has unresolved or absent target state".into());
            }
            if self.head_store.is_some() && resident.head.is_none() {
                return Err("an evicted request has unresolved or absent head state".into());
            }
        }
        if requests.iter().any(|&request| self.queue.references(request)) {
            self.conclude_chain().map_err(|error| error.to_string())?;
        }
        // Prefetched for the residency that ends; a state opened again
        // prefetches its own.
        self.release_prefetches(requests)?;
        self.change_state(|this, _| {
            for request in requests {
                this.requests
                    .get_mut(request)
                    .expect("request checked above")
                    .residency = RequestResidency::Dormant;
            }
        });
        self.idle_vision_slots();
        if self.resident_requests().next().is_none() {
            debug_assert!(
                self.queue.is_empty(),
                "invariant violated: queued steps outlived all resident requests"
            );
            let _ = self.close_group();
        }
        if let Some(bank) = self.family.expert_bank() {
            for &request in requests {
                bank.closed(request);
            }
        }
        Ok(())
    }
}

/// Classification of an installed image's vision-encode requirement at a
/// resume position (`open_state_at` and `request_needs_vision_encode` share
/// this single owner).
enum ImageResume {
    /// Every placement of this image ends at or before `position`.
    AlreadyConsumed,
    /// A placement straddles `position` and cached features exist in `from`.
    ReuseFeatures(FeatureRef),
    /// An uncached/unencoded placement remains at or past `position`.
    NeedsEncode,
}

fn classify_image_resume(
    entry: &RequestEntry,
    identity: &str,
    position: usize,
    from: Option<(&ResumeState, usize)>,
) -> ImageResume {
    let spans = entry.input.layout().spans();
    // Spans are ordered and disjoint: only an image's next placement can
    // straddle `position`.
    let Some(next) = spans
        .iter()
        .find(|span| span.identity == identity && position < span.end)
    else {
        return ImageResume::AlreadyConsumed;
    };
    if next.start < position {
        if let Some(features) = from.and_then(|(state, _)| state.features.get(identity).cloned()) {
            return ImageResume::ReuseFeatures(features);
        }
    }
    ImageResume::NeedsEncode
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_state_clears_verifying_publishing_and_tokens() {
        let (mut domain, mut bindings) = super::fixtures::fixture(None);
        let request = RequestId(1);
        domain
            .install_input(request, PreparedModelInput::continuation_only())
            .unwrap();
        domain.open_served(&mut bindings, request, None).unwrap();
        let resident = domain.resident_mut(request).unwrap();
        resident.verifying = true;
        resident.publishing = true;
        resident.tokens.feed(0, &[TokenId(7), TokenId(8)]).unwrap();

        domain.release_state(&[request]).unwrap();

        assert!(matches!(domain.requests[&request].residency, RequestResidency::Dormant));
    }

    #[test]
    fn release_state_rejects_missing_input_atomically() {
        let (mut domain, mut bindings) = super::fixtures::fixture(None);
        let first = RequestId(1);
        let second = RequestId(2);
        domain
            .install_input(first, PreparedModelInput::continuation_only())
            .unwrap();
        domain.open_served(&mut bindings, first, None).unwrap();
        let resident = domain.resident_mut(first).unwrap();
        resident.verifying = true;
        resident.publishing = true;

        let err = domain.release_state(&[first, second]).unwrap_err();
        assert!(err.contains("no installed input"), "unexpected error: {err}");

        let resident = domain.resident(first).expect("first remains resident");
        assert!(resident.target.is_some());
        assert!(resident.verifying);
        assert!(resident.publishing);
    }
}
