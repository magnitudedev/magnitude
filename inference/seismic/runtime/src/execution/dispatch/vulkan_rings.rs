//! Host decisions for Vulkan ring submissions. A prepared call has private
//! header storage, shared by aliases of the same header in that call. Payload
//! planes retain their original, directly mapped allocation.
use super::super::channel::{ChannelHeaderWord, RingInstance, VulkanHeader};
use super::*;

#[derive(Default)]
pub(in crate::execution) struct VulkanRings(Vec<Action>);

struct Action {
    launch: usize,
    header: Arc<VulkanHeader>,
    record: u32,
    epoch: u64,
    operation: Operation,
}

enum Operation {
    Signal(Arc<RingInstance>),
    Wait,
    Peek,
    Retire,
}

impl VulkanRings {
    pub(super) fn bind(
        layout: &DispatchLayout,
        args: &DispatchArgs<'_>,
        values: &HashMap<ValId, i64>,
        extents: &HashMap<(TensorId, usize), i64>,
        bindings: &mut [Option<(Arc<Allocation>, u64)>],
        retained: &mut Vec<Arc<TensorInner>>,
        written: &mut Vec<Arc<Allocation>>,
    ) -> Result<Self, DispatchError> {
        let mut headers = HashMap::new();
        let mut snapshots = HashMap::new();
        for tp in &layout.tensor_params {
            let DispatchTensorSource::Ring {
                port,
                projection: RingProjection::Header | RingProjection::LeaseHeader,
                ..
            } = &tp.source
            else {
                continue;
            };
            let name = &layout.region_bindings.external_ports[*port].external_name;
            let arg = args
                .params
                .iter()
                .find(|(key, _)| *key == name.as_str())
                .map(|(_, arg)| arg);
            let (host, owner) = match arg {
                Some(BoundArg::Ring(ring)) => {
                    (Arc::clone(ring.instance().bound_headers()), Some(ring.instance()))
                }
                Some(BoundArg::Lease(lease)) => {
                    let payload = lease.payload().ok_or_else(|| {
                        DispatchError::SymEval(format!("Vulkan lease {name} lost its header at bind"))
                    })?;
                    (Arc::clone(&payload.header), None)
                }
                _ => return Err(DispatchError::MissingArg { param: name.clone() }),
            };
            let private = match snapshots.entry(Arc::as_ptr(&host)) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    let header = Arc::new(VulkanHeader::new(host).map_err(DispatchError::SymEval)?);
                    retained.push(Arc::clone(header.tensor()));
                    written.push(Arc::clone(header.tensor().allocation()));
                    entry.insert(header)
                }
            };
            let tensor = private.tensor();
            bindings[tp.buffer_ordinal] = Some((Arc::clone(tensor.allocation()), tensor.byte_offset()));
            headers.insert(tp.buffer_ordinal, (Arc::clone(private), owner));
        }
        let mut actions: Vec<Action> = Vec::new();
        for (launch, meta) in layout.launches.iter().enumerate() {
            let first = actions.len();
            for event in &meta.ring_actions {
                let (header, owner) = headers.get(&event.buffer_ordinal).ok_or_else(|| {
                    DispatchError::SymEval(format!(
                        "Vulkan ring action on non-header ordinal {}",
                        event.buffer_ordinal
                    ))
                })?;
                let record = u32::try_from(eval_sym_expr(&event.record, values, extents)?)
                    .map_err(|_| DispatchError::SymEval("invalid Vulkan ring record".into()))?;
                header.check_record(record).map_err(DispatchError::SymEval)?;
                let epoch = eval_sym_expr(&event.epoch, values, extents)? as u64;
                // Peek has no payload rights. The compiled comparison, including for
                // invalid epochs, is authoritative for its Pending response.
                if event.kind != RingActionKind::Peek && !(1..=ChannelHeaderWord::MAX_EPOCH).contains(&epoch)
                {
                    return Err(DispatchError::SymEval(format!(
                        "invalid Vulkan ring epoch {epoch}"
                    )));
                }
                let operation =
                    match event.kind {
                        RingActionKind::Signal => Operation::Signal(Arc::clone(owner.ok_or_else(|| {
                            DispatchError::SymEval("cannot signal through a lease".into())
                        })?)),
                        RingActionKind::Wait => Operation::Wait,
                        RingActionKind::Peek => Operation::Peek,
                        RingActionKind::Retire => Operation::Retire,
                    };
                // A different ordinal may be a lease into this very ring.
                // A host response requires a submission boundary after signal.
                if actions[first..].iter().any(|prev| {
                    prev.record == record
                        && Arc::ptr_eq(&prev.header, header)
                        && match (&prev.operation, &operation) {
                            (Operation::Signal(_), Operation::Wait | Operation::Retire)
                            | (Operation::Wait | Operation::Retire, Operation::Signal(_)) => true,
                            (Operation::Signal(_), Operation::Signal(_)) => prev.epoch != epoch,
                            _ => false,
                        }
                }) {
                    return Err(DispatchError::SymEval(format!(
                        "Vulkan launch {launch} aliases incompatible actions on ring record {record}"
                    )));
                }
                actions.push(Action {
                    launch,
                    header: Arc::clone(header),
                    record,
                    epoch,
                    operation,
                });
            }
        }
        Ok(Self(actions))
    }

    pub(in crate::execution) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn at(&self, launch: usize) -> impl Iterator<Item = &Action> {
        let start = self.0.partition_point(|a| a.launch < launch);
        self.0[start..].iter().take_while(move |a| a.launch == launch)
    }

    pub(super) fn needs_before(&self, launch: usize) -> bool {
        self.at(launch)
            .any(|a| !matches!(a.operation, Operation::Signal(_)))
    }

    pub(super) fn needs_after(&self, launch: usize) -> bool {
        self.at(launch)
            .any(|a| matches!(a.operation, Operation::Signal(_) | Operation::Retire))
    }

    pub(super) fn before(
        &self,
        launch: usize,
        cancelled: Option<&dyn Fn() -> bool>,
    ) -> Result<std::task::Poll<()>, DispatchError> {
        for action in self.at(launch) {
            if matches!(action.operation, Operation::Signal(_)) {
                continue;
            }
            if cancelled.is_some_and(|is_cancelled| is_cancelled()) {
                return Err(DispatchError::Cancelled);
            }
            let wait = matches!(action.operation, Operation::Wait);
            if action.header.refresh(action.record, action.epoch, wait)
                .map_err(ExecutionError::SubmissionFailed)?.is_pending()
            {
                return Ok(std::task::Poll::Pending);
            }
        }
        Ok(std::task::Poll::Ready(()))
    }

    pub(super) fn after(&self, launch: usize) -> Result<(), DispatchError> {
        for action in self.at(launch) {
            match &action.operation {
                Operation::Signal(ring) => action.header.signal(ring, action.record, action.epoch),
                Operation::Retire => action.header.retire(action.record, action.epoch),
                Operation::Peek | Operation::Wait => continue,
            }
            .map_err(ExecutionError::SubmissionFailed)?;
        }
        Ok(())
    }
}
