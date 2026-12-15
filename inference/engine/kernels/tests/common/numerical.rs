/// Numerical controls select the backend requested by the rig. Production
/// placement and priced admission retain their own opening paths.
pub(super) fn numerical_device() -> seismic::Device {
    use std::sync::Arc;
    let backend = seismic::testing::requested_backend().expect("mrig test --backend");
    let catalog = seismic::testing::discover_for_numerical_qualification(&[]).unwrap();
    let id = seismic::testing::selected(&catalog.topology(), backend).unwrap().id();
    let stores = catalog.tallies(id).into_iter()
        .map(|tally| Arc::new(tally) as Arc<dyn seismic::memory::Store>)
        .collect();
    let device = catalog.open_in(id, Default::default(), stores).unwrap();
    assert!(device.is_qualification());
    device
}
