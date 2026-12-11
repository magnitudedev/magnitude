//! The held-record index shared by device expert banks. The owner publishes a
//! mapping after a landing completes and removes it before reusing the record.
pub struct ExpertRecordMap {
    layers: Vec<Layer>,
}

struct Layer {
    group: usize,
    records: Vec<Option<usize>>,
    count: usize,
}

impl ExpertRecordMap {
    pub fn new(layout: impl IntoIterator<Item = (usize, usize)>) -> Self {
        let layers = layout
            .into_iter()
            .map(|(group, experts)| Layer {
                group,
                records: vec![None; experts],
                count: 0,
            })
            .collect();
        Self { layers }
    }
    pub(super) fn layers(&self) -> usize {
        self.layers.len()
    }
    pub(super) fn experts(&self, layer: usize) -> usize {
        self.layers[layer].records.len()
    }
    pub(super) fn group(&self, layer: usize) -> usize {
        self.layers[layer].group
    }
    pub(super) fn count(&self, layer: usize) -> usize {
        self.layers[layer].count
    }

    pub fn held(&self, layer: usize, expert: usize) -> Option<usize> {
        self.layers[layer].records[expert]
    }
    pub fn hold(&mut self, layer: usize, expert: usize, record: usize) {
        let entry = &mut self.layers[layer];
        assert!(
            entry.records[expert].is_none(),
            "expert {layer}:{expert} already held"
        );
        entry.records[expert] = Some(record);
        entry.count += 1;
    }
    pub fn unhold(&mut self, layer: usize, expert: usize) -> usize {
        let entry = &mut self.layers[layer];
        let record = entry.records[expert]
            .take()
            .expect("evicted expert is held");
        entry.count -= 1;
        record
    }
}
