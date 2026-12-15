//! Backend controls for device-group tests. No caller supplies handles,
//! implementation choices or endpoint tables.

use super::*;

impl CollectiveTarget {
    /// Require an unambiguous implementation for a directed test operation.
    pub fn only_route(
        &self,
        op: CollectiveOp,
        ranks: &[RankId],
        bytes: u64,
        exact: bool,
    ) -> Result<CollectiveRealization, String> {
        self.0.alternatives(op, ranks, bytes, exact)?.only()
    }
}

impl<D: GroupDevice> DeviceGroup<D> {
    /// Exercise independent logical ranks on one GPU using the actual
    /// host-staged endpoint implementation for each open.
    pub fn virtual_ranks(devices: Vec<D>) -> Result<Self, String> {
        let endpoints = devices
            .iter()
            .enumerate()
            .map(|(rank, device)| {
                let mut endpoint = DeviceHostStagedEndpoint::new(rank, device.inner().clone());
                let backend = device.inner().info().backend();
                endpoint.info = HostStagedParticipantInfo::for_backend(
                    backend,
                    format!("{backend:?}:virtual-rank-{rank}"),
                );
                Box::new(endpoint) as Box<dyn HostStagedEndpoint>
            })
            .collect();
        let group = CollectiveGroup::host_staged_cross_backend(HostStagedConfig::new(), endpoints)
            .map_err(|err| err.to_string())?;
        Self::new(devices, group)
    }

    /// Compare two rank-local CUDA outputs against the test's independent
    /// host epilogue. The witness consumes the group so a failed enqueue or
    /// drain cannot release a peer buffer while a rank may still use it.
    pub fn cuda_pair_sum_f32(
        mut self,
        inputs: [&[f32]; 2],
    ) -> Result<[Vec<u8>; 2], CollectiveError> {
        let count = inputs[0].len();
        if self.rank_count() != 2 || inputs[1].len() != count || count == 0 {
            return Err(CollectiveError::InvalidShape(
                "two CUDA ranks with equal nonempty inputs required".into(),
            ));
        }
        let cuda = self
            .collectives
            .as_cuda_mut()
            .ok_or(CollectiveError::GraphMismatch)?;
        let bytes = std::mem::size_of_val(inputs[0]);
        let buffers = [
            cuda.context(0).alloc_device(bytes)?,
            cuda.context(1).alloc_device(bytes)?,
        ];
        let pointers = buffers.each_ref().map(|buffer| buffer.device_ptr());
        for (rank, values) in inputs.iter().enumerate() {
            let data = values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>();
            cuda.context(rank).upload_sync(pointers[rank], &data)?;
        }
        if let Err(error) = cuda
            .all_reduce_sum(CollectiveDType::F32, count, &pointers)
            .and_then(|ticket| cuda.drain(ticket))
        {
            std::mem::forget((self, buffers));
            return Err(error);
        }
        let mut outputs = [vec![0; bytes], vec![0; bytes]];
        for (rank, output) in outputs.iter_mut().enumerate() {
            cuda.context(rank).download_sync(pointers[rank], output)?;
        }
        // Direct peer-context work bypasses the standard submission recorder.
        for rank in self.devices() {
            rank.inner().ran_work();
        }
        Ok(outputs)
    }
}
