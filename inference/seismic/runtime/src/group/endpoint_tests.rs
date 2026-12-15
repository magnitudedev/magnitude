use super::*;

#[test]
fn host_staged_handles_gather_and_scatter_their_rank_storage() {
    let catalog = crate::devices::Devices::discover(&[]).unwrap();
    let id = catalog.executor_of(BackendName::Cpu).unwrap();
    let mut endpoints: Vec<Box<dyn HostStagedEndpoint>> = Vec::new();
    let mut handles = Vec::new();
    let mut tensors = Vec::new();
    for (rank, values) in [[1.5f32, -2.0, 0.25, 10.0], [2.5, 7.0, -0.25, -4.0]]
        .into_iter()
        .enumerate()
    {
        let device = catalog
            .open_own(
                id,
                Default::default(),
                vec![Arc::new(seismic_memory::entry::Tally::unbounded(
                    seismic_topology::StoreIdentity::HostRam,
                ))],
            )
            .unwrap();
        let charges = Charges::tally(&device);
        let tensor = Arc::new(
            TensorInner::zeros(
                &charges,
                seismic_lang::registry::representation("f32").unwrap(),
                &[4],
            )
            .unwrap(),
        );
        let bytes = values
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        tensor.write_from_host(&bytes).unwrap();
        let mut endpoint = DeviceHostStagedEndpoint::new(rank, device);
        handles.push(endpoint.register_tensor(tensor.clone()));
        tensors.push(tensor);
        endpoints.push(Box::new(endpoint));
    }
    let mut group =
        CollectiveGroup::host_staged_cross_backend(HostStagedConfig::new(), endpoints).unwrap();
    let ticket = group
        .all_reduce_sum(CollectiveDType::F32, 4, &handles)
        .unwrap();
    group.drain(ticket).unwrap();
    let expected = [4.0f32, 5.0, 0.0, 6.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    for (rank, tensor) in tensors.iter().enumerate() {
        assert_eq!(tensor.read_to_host().unwrap(), expected, "rank {rank}");
    }
}
