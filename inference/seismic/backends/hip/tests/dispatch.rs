#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use seismic_hip::{compile, compile_module, discover, Queue};
use seismic_native_target::{ArtifactKey, ArtifactStore, MemoryStore};
use std::sync::Mutex;

#[derive(Default)]
struct TestCache {
    records: MemoryStore,
    writes: Mutex<Vec<ArtifactKey>>,
}
impl ArtifactStore for TestCache {
    fn get(&self, ns: &str, key: &ArtifactKey) -> Option<Vec<u8>> {
        self.records.get(ns, key)
    }
    fn put(&self, ns: &str, key: &ArtifactKey, bytes: &[u8]) {
        self.records.put(ns, key, bytes);
        self.writes.lock().unwrap().push(key.clone());
    }
}

#[test]
#[ignore = "requires a visible ROCm device; run with mrig --backend hip"]
fn compiles_and_dispatches_on_selected_device() {
    let devices = discover().unwrap();
    let device = devices.first().expect("a visible HIP device");
    eprintln!(
        "{} {} {} wave{}",
        device.pci, device.name, device.architecture, device.wave_size
    );
    let q = Queue::open(device.uuid).unwrap();
    let bad = compile(
        "invalid.hip",
        "#error expected_compile_diagnostic",
        &device.architecture,
    )
    .unwrap_err();
    assert!(bad.contains("expected_compile_diagnostic"), "{bad}");
    let source = r#"
        extern "C" __global__ void increment(unsigned *x, unsigned n) {
            unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) x[i] += i;
        }
    "#;
    let cache = TestCache::default();
    let load = || compile_module(&q, "increment.hip", source, Some(&cache)).unwrap();
    drop(load());
    drop(load());
    let writes = cache.writes.lock().unwrap().clone();
    assert_eq!(writes.len(), 1, "second open reused the program");
    cache.records.put("hiprtc", &writes[0], b"truncated");
    let module = load();
    assert_eq!(
        cache.writes.lock().unwrap().len(),
        2,
        "damaged record replaced"
    );
    let kernel = module.kernel(c"increment").unwrap();
    let n = 137u32;
    let bytes: Vec<u8> = (0..n).flat_map(|i| (3 * i).to_ne_bytes()).collect();
    let buffer = q.allocate(bytes.len()).unwrap();
    buffer.write(0, &bytes).unwrap();
    let address = buffer.address();
    let mut args = [
        (&raw const address).cast_mut().cast(),
        (&raw const n).cast_mut().cast(),
    ];
    for _ in 0..2 {
        unsafe { kernel.launch([n.div_ceil(64), 1, 1], [64, 1, 1], 0, &mut args) }.unwrap();
    }
    let mut result = vec![0; bytes.len()];
    buffer.read(0, &mut result).unwrap();
    assert_eq!(
        result,
        (0..n)
            .flat_map(|i| (5 * i).to_ne_bytes())
            .collect::<Vec<_>>()
    );
    assert!(buffer.read(bytes.len(), &mut [0]).is_err());
}
