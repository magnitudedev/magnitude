//! Execute the CPU scheduler's contiguous assignment with Y varying fastest.

/// # Safety
/// Bound buffers and words stay live through all calls. Distinct CTAs
/// operate on disjoint output tiles. The validated grid fits the CPU ABI.
pub(crate) unsafe fn run_compiled_cpu_cta_item(
    kernel: &seismic_codegen::cpu::CompiledCpuKernel,
    bufs: &[u64],
    words: &[u64],
    [x, y, _]: [u64; 3],
    block_x: u32,
    range: std::ops::Range<u64>,
) {
    for item in range {
        let column = item / y;
        let coord = [(column % x) as u32, (item % y) as u32, (column / x) as u32];
        // SAFETY: the scheduler partitions precisely the checked grid volume.
        unsafe { kernel.call(bufs, words, coord, block_x) };
    }
}

#[cfg(test)]
#[test]
fn compiled_cpu_dispatch_follows_a_pending_input_fence_before_publication() {
    use crate::api::tensor::TensorInner;
    use crate::completion::DeviceCompletion;
    use crate::devices::Devices;
    use crate::execution::compile::form_for_device;
    use crate::execution::dispatch::{BoundArg, DispatchArgs, enqueue_formed_with_commit};
    use crate::memory::Charges;
    use crate::native::timeline::{Gate, TimelineHost};
    use crate::native::{NativeQueue, QueueIssue};
    use seismic_lang::precision::PrecisionContract;
    use seismic_lang::program::types::StagedBindings;
    use seismic_lang::registry::{BackendName, representation};
    use seismic_native_target::errors::ExecutionError;
    use std::sync::{Arc, atomic::{AtomicBool, Ordering}, mpsc};
    use std::time::Duration;

    const LIMIT: Duration = Duration::from_secs(5);
    struct PriorWrite {
        gate: Arc<TimelineHost<Gate>>,
        waiting: mpsc::Sender<()>,
    }

    impl DeviceCompletion for PriorWrite {
        fn completed(&self) -> Result<bool, ExecutionError> {
            self.gate.signalled(1)
        }

        fn ended(&self) -> Result<(), ExecutionError> {
            self.waiting.send(()).expect("observer alive during dependency wait");
            assert!(self.gate.wait_signalled(1, LIMIT)?, "predecessor never released");
            Ok(())
        }
    }

    let device = Devices::discover(&[]).unwrap().open_backend(BackendName::Cpu).unwrap();
    let charges = Charges::tally(&device);
    let formed = form_for_device(
        &device,
        r#"
fn scale_add<dim N>(inp: &[N] f32, out: &mut [N] f32) {
    par for i in 0..N {
        out[i] = inp[i] * 2.0f32 + 1.0f32;
    }
}
"#,
        "scale_add",
        &StagedBindings::default(),
        PrecisionContract::Exact,
    ).unwrap();
    let dtype = representation("f32").unwrap();
    let bytes: Vec<_> = (0..64).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let inp = Arc::new(TensorInner::from_host(&charges, dtype, &[64], &bytes).unwrap());
    let out = Arc::new(TensorInner::zeros(&charges, dtype, &[64]).unwrap());

    // CPU has no independent hardware fill stream. Inject only the external
    // producer fence. Queue publication, dependency lookup, binding, execution
    // and output retirement all use the real dispatch path.
    let gate = Arc::new(TimelineHost::<Gate>::new(&device).unwrap());
    let (waiting, entered) = mpsc::channel();
    let predecessor: Arc<dyn DeviceCompletion> = Arc::new(PriorWrite {
        gate: gate.clone(),
        waiting,
    });
    QueueIssue::acquire(&device, NativeQueue::Fill, &[(inp.allocation().clone(), true)])
        .unwrap().publish(&predecessor);

    let committed = AtomicBool::new(false);
    let (finished, completion) = mpsc::channel();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let mut args = DispatchArgs::with_capacity(2, 0);
            args.params.push(("inp", BoundArg::Tensor { tensor: &inp, cert: None, mutable: false }));
            args.params.push(("out", BoundArg::Tensor { tensor: &out, cert: None, mutable: true }));
            enqueue_formed_with_commit(&device, &formed, &args, &charges, || {
                committed.store(true, Ordering::Release);
            }).unwrap().wait().unwrap();
            finished.send(()).unwrap();
        });
        entered.recv_timeout(LIMIT).expect("dispatch waited on predecessor");
        assert!(!committed.load(Ordering::Acquire));
        assert_eq!(completion.try_recv(), Err(mpsc::TryRecvError::Empty));
        gate.signal(1).unwrap();
        completion.recv_timeout(LIMIT).expect("compiled CPU completion");
    });
    assert!(committed.load(Ordering::Acquire));
    let expected: Vec<_> = (0..64).flat_map(|i| ((2 * i + 1) as f32).to_le_bytes()).collect();
    assert_eq!(out.read_to_host().unwrap(), expected);
}
