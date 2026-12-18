//! Model residency on real engine workers (gate G-D): load plan, host-only properties without a
//! load, ensure (readiness verified against the host), the hardware snapshot merged with the
//! resident worker's readings, a completion through the mounted protocol router, join, replacement, stop,
//! stop during load, worker crash, memory-pressure kill with the five-second admission gate, and
//! idle release.
//!
//! A test without the libtest harness: it runs on a device host with two models in its store,
//! and without `--bundle` (a plain `cargo test`) it has nothing to run on and says so. On such a
//! host, `{catalog}` being the catalog's header export:
//!
//! ```text
//! cargo test -p magnitude-service-server --test residency_lifecycle -- \
//!     --bundle {catalog}/model-planner-inputs.bundle --cache-root {checkout} --model-store {models} \
//!     --hf-cache DIR --first REPO_SUBSTRING --second REPO_SUBSTRING
//! ```
//!
//! The executable is also its own `inference-worker`, exactly as the service binary is.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt as _;
use magnitude_engine::assessment::{AssessmentSetup, Measurements};
use magnitude_executor::assessment::{CostWalk, PendingPrices, PointRequest};
use magnitude_executor::platform::ReleaseRate;
use magnitude_service_api::{AppState, app};
use magnitude_service_contracts::HardwareProvider;
use magnitude_service_contracts::models::{
    LocalModelState, LocalModels as _, ModelInstance, ModelInstanceFailure, ModelInstanceId,
    ModelInstanceLifecycle, ModelLoadDevice, ModelReleaseReason,
};
use magnitude_service_models::{
    InventoryConfig, ManagedModelDownloads, ManagedModelServices, ManagedModelStore,
    ModelDomainResolver, load_release_catalog, managed_model_services,
};
use magnitude_service_server::assessment::environment::{ServingDevice, assessment_structure};
use magnitude_service_server::assessment::measurement::MeasurementStatus;
use magnitude_service_server::configurations::ResolvedConfigurations;
use magnitude_service_server::device_lock::DeviceLock;
use magnitude_service_server::hardware::HardwareInventory;
use magnitude_service_server::model_store::{ServedStore, ServedVolumes, open_served_store};
use magnitude_service_server::residency::controller::{ModelInstances, ResidencyEnvironment};
use magnitude_service_server::residency::worker::run_inference_worker;
use magnitude_service_server::serving::ServiceModels;
use magnitude_service_server::worker_process::{WorkerLauncher, install_parent_watchdog};
use tower::ServiceExt as _;

const POLL: Duration = Duration::from_millis(20);

fn flag(arguments: &[String], name: &str) -> String {
    arguments
        .iter()
        .position(|argument| argument == name)
        .and_then(|index| arguments.get(index + 1))
        .cloned()
        .unwrap_or_else(|| panic!("{name} is required"))
}

fn main() -> anyhow::Result<()> {
    magnitude_executor::main("magnitude-main", start)
}

fn start() -> anyhow::Result<()> {
    let arguments = std::env::args().skip(1).collect::<Vec<_>>();
    if arguments.first().map(String::as_str) == Some("inference-worker") {
        install_parent_watchdog()?;
        run_inference_worker(flag(&arguments, "--threads").parse()?)
    }
    if !arguments.iter().any(|argument| argument == "--bundle") {
        println!("residency_lifecycle: not run (it needs a device host's models: --bundle and the rest)");
        return Ok(());
    }
    seismic_threads_tokio::runtime()?.block_on(lifecycle(arguments))
}

struct Harness {
    instances: ModelInstances,
    router: axum::Router,
}

/// The service's model store opened on the machine: what every harness is started over.
struct Served {
    inventory: Arc<ManagedModelStore>,
    resolver: Arc<ModelDomainResolver>,
    downloads: Arc<ManagedModelDownloads>,
    configurations: Arc<ResolvedConfigurations>,
    catalog: Arc<seismic::Devices>,
    serving: ServingDevice,
    measurement: tokio::sync::watch::Receiver<MeasurementStatus>,
}

impl Served {
    /// Model instances over the store, releasing an idle model after `idle_timeout`, and the
    /// protocol router mounted on them.
    fn harness(&self, idle_timeout: Duration, namespace: &str, strict_model_names: bool) -> Harness {
        let instances = ModelInstances::start(ResidencyEnvironment {
            models: self.inventory.clone(),
            model_variants: self.resolver.clone(),
            configurations: self.configurations.clone(),
            assessor: None,
            catalog: self.catalog.clone(),
            idle_timeout: Arc::new(std::sync::RwLock::new(Some(idle_timeout))),
            launcher: WorkerLauncher::current().expect("harness executable"),
            device: DeviceLock::default(),
            measurement: self.measurement.clone(),
            instance_id_namespace: namespace.to_owned(),
            strict_model_names,
        });
        let router = app(
            AppState::new().with_model_controller(Arc::new(instances.clone())),
            magnitude_serving::Serving::new(Arc::new(ServiceModels::new(instances.clone()))),
        );
        Harness { instances, router }
    }
}

/// The first model made resident: its instance, the device its worker opened, and that worker.
struct Resident {
    instance: ModelInstance,
    device: ModelLoadDevice,
    worker: u32,
}

async fn lifecycle(arguments: Vec<String>) -> anyhow::Result<()> {
    let (served, volumes) = served(&arguments).await?;
    let main = served.harness(Duration::from_secs(3600), "main", false);
    let services = managed_model_services(
        served.resolver.clone(),
        served.downloads.clone(),
        Arc::new(main.instances.clone()),
        Arc::new(main.instances.clone()),
    )?;
    let (first, second) = ready_pair(&services, &arguments).await?;
    strict_model_routing(&served, &first).await;
    let resident = ensured(&main, &first, served.serving.clone()).await?;
    assert_eq!(
        main.instances
            .resolve_inference_model(Some("cloud-model"))
            .await
            .unwrap()
            .as_str(),
        first,
        "an unknown name still selects the active model by default",
    );
    hardware(&main, &served, volumes, &resident.device).await?;
    completions(&main, &first).await?;
    let replacement = join_and_replace(&main, &first, &second, &resident).await?;
    stop_in_flight(&main, &second, replacement).await?;
    stop_during_load(&main, &first).await?;
    preempt_during_load(&main, &first, &second).await?;
    crash(&main, &first).await?;
    idle(&served, &first).await?;
    println!("G-D residency lifecycle: all scenarios passed");
    Ok(())
}

/// The store the arguments name, opened as the service opens it, and the volumes it serves.
async fn served(arguments: &[String]) -> anyhow::Result<(Served, ServedVolumes)> {
    let release = Arc::new(load_release_catalog(&PathBuf::from(flag(
        arguments, "--bundle",
    )))?);
    let mut config = InventoryConfig::with_roots(
        PathBuf::from(flag(arguments, "--model-store")),
        PathBuf::from(flag(arguments, "--cache-root")),
    )?;
    config.add_hugging_face_caches([PathBuf::from(flag(arguments, "--hf-cache"))]);
    config.catalog_models = release.catalog().models.clone();
    config.architectures = magnitude_service_server::assessment::candidates::engine_architectures();
    let rate = ReleaseRate::of_machine(None);
    let ServedStore {
        store: inventory,
        devices: catalog,
        volumes,
    } = open_served_store(config).await?;
    let resolver = ModelDomainResolver::new(inventory.clone(), release.catalog().clone());
    let downloads = Arc::new(ManagedModelDownloads::open(inventory.clone()).await?);
    let serving = ServingDevice::select(&catalog)?;
    let configurations = Arc::new(ResolvedConfigurations::new(
        inventory.clone(),
        inventory.derived_cache().kernel_directory(),
        rate,
        serving.clone(),
        Default::default(),
    ));
    let structure = assessment_structure(
        &catalog,
        &serving,
        Some(&inventory.derived_cache().kernel_directory()),
    )?;
    let (_measurement_tx, measurement) = tokio::sync::watch::channel(MeasurementStatus::stored(
        AssessmentSetup {
            structure: Arc::new(structure),
            measurements: Measurements::Pending(PendingPrices::standing(PointRequest::Costs(
                CostWalk::Required,
            ))),
        },
    ));
    let served = Served {
        inventory,
        resolver,
        downloads,
        configurations,
        catalog,
        serving,
        measurement,
    };
    Ok((served, volumes))
}

/// The two ready local models the arguments pick, once the local packages have settled.
async fn ready_pair(
    services: &ManagedModelServices,
    arguments: &[String],
) -> anyhow::Result<(String, String)> {
    // Local packages are catalog models when the catalog names them, custom models otherwise;
    // either becomes ready once its validation completes.
    let started = Instant::now();
    services.local.refresh_local().await?;
    let ready_models = loop {
        let discovered = services.local.list_local().await?;
        let ready = discovered
            .models
            .iter()
            .filter(|model| matches!(model.state, LocalModelState::Ready { .. }))
            .map(|model| model.model_id.to_string())
            .collect::<Vec<_>>();
        if discovered.reconciliation_complete && ready.len() >= 2 {
            break ready;
        }
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "local models did not settle: ready {ready:?}; discovered {:?}",
            discovered
                .models
                .iter()
                .map(|model| (model.model_id.to_string(), format!("{:?}", model.state)))
                .collect::<Vec<_>>()
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    };
    println!(
        "local models {:>7.3} s  {ready_models:?}",
        started.elapsed().as_secs_f64()
    );
    let pick = |needle: &str| {
        ready_models
            .iter()
            .find(|id| id.contains(needle))
            .cloned()
            .unwrap_or_else(|| panic!("no ready local model matches {needle}"))
    };
    let first = pick(&flag(arguments, "--first"));
    let second = pick(&flag(arguments, "--second"));
    println!("first model  {first}");
    println!("second model {second}");
    Ok((first, second))
}

/// The load plan previewed, the host-only properties answered without a load, then `first`
/// made resident on exactly the previewed device.
async fn ensured(main: &Harness, first: &str, serving: ServingDevice) -> anyhow::Result<Resident> {
    // Load plan: the engine preview on the service catalog.
    let started = Instant::now();
    let plan = main.instances.preview_load(first.to_owned()).await?;
    println!(
        "preview      {:>7.3} s  context {} required {} device {} ({:?})",
        started.elapsed().as_secs_f64(),
        plan.context_window_tokens,
        plan.required_memory_bytes,
        plan.device.id.as_str(),
        plan.device.backend
    );
    assert_eq!(plan.device.id.as_str(), serving.selector().to_string());

    // Host-only properties: answered from the resolved configuration, never loading.
    let started = Instant::now();
    let (status, body) = post(
        &main.router,
        &format!(
            "/api/v1/models/{}/properties",
            first.replace('%', "%25").replace('/', "%2F")
        ),
        serde_json::json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(
        main.instances.instances().await?.instances.is_empty(),
        "properties loaded a model"
    );
    println!(
        "properties   {:>7.3} s  no instance created",
        started.elapsed().as_secs_f64()
    );

    // Ensure: a worker loads exactly the previewed device.
    let started = Instant::now();
    let ready = main.instances.ensure_resident(first.to_owned()).await?;
    let ModelInstanceLifecycle::Ready { allocation, device, .. } = &ready.lifecycle else {
        panic!("ensure returned {:?}", ready.lifecycle)
    };
    assert_eq!(device, &plan.device, "the worker opened the planned device");
    println!(
        "ensure       {:>7.3} s  {} context {} domains {:?}",
        started.elapsed().as_secs_f64(),
        ready.id.0,
        allocation.context_window_tokens,
        allocation
            .memory_domains
            .iter()
            .map(|domain| (
                domain.memory_domain_id.as_str().to_owned(),
                domain.model_bytes,
                domain.context_bytes,
                domain.compute_bytes,
                domain.auxiliary_bytes
            ))
            .collect::<Vec<_>>()
    );
    let device = device.clone();
    let worker = worker_pid().expect("a ready instance has a worker");
    Ok(Resident {
        instance: ready,
        device,
        worker,
    })
}

/// Hardware while resident: the service topology merged with the worker's fresh readings.
async fn hardware(
    main: &Harness,
    served: &Served,
    volumes: ServedVolumes,
    device: &ModelLoadDevice,
) -> anyhow::Result<()> {
    let started = Instant::now();
    let resident = main
        .instances
        .resident_memory()
        .await?
        .expect("a resident worker answers an observation");
    let hardware = HardwareInventory::new(
        served.catalog.inventory().clone(),
        volumes,
        served.serving.clone(),
        Arc::new(main.instances.clone()),
    )
    .map_err(anyhow::Error::msg)?;
    let snapshot = HardwareProvider::snapshot(&hardware).await?;
    assert_eq!(
        snapshot.selected_executor, device.id,
        "the report names the serving device"
    );
    println!(
        "hardware     {:>7.3} s  worker stores {:?}; snapshot device memory {:?}",
        started.elapsed().as_secs_f64(),
        resident
            .stores
            .iter()
            .map(|reading| (reading.store.to_string(), reading.headroom_bytes))
            .collect::<Vec<_>>(),
        snapshot
            .device_memory
            .iter()
            .map(|memory| (
                memory.store.id.as_str().to_owned(),
                memory.current_free_bytes
            ))
            .collect::<Vec<_>>()
    );
    Ok(())
}

/// Strict mode rejects an unknown name through the protocol router without loading a model.
async fn strict_model_routing(served: &Served, installed: &str) {
    let strict = served.harness(Duration::from_secs(3600), "strict-routing", true);
    assert_eq!(
        strict.instances
            .resolve_inference_model(Some(installed))
            .await
            .unwrap()
            .as_str(),
        installed,
    );
    let (status, body) = post(
        &strict.router,
        "/v1/chat/completions",
        serde_json::json!({
            "model": "cloud-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 1,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert_eq!(body["error"]["code"], "model_not_found", "{body}");
    strict.instances.shutdown();
}

/// A completion through the mounted protocol router, on the lease, then concurrent ones.
async fn completions(main: &Harness, first: &str) -> anyhow::Result<()> {
    let started = Instant::now();
    let (status, body) = post(
        &main.router,
        "/v1/chat/completions",
        serde_json::json!({
            "model": first,
            "messages": [{"role": "user", "content": "Reply with one word: hello."}],
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": false},
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    println!(
        "completion   {:>7.3} s  {:?}",
        started.elapsed().as_secs_f64(),
        body["choices"][0]["message"]["content"]
    );

    // Concurrent completions exercise the mounted protocol, instance lease,
    // worker transport, scheduler and elastic state store together.
    for count in [4, 16] {
        let started = Instant::now();
        let mut requests = Vec::with_capacity(count);
        for index in 0..count {
            let router = main.router.clone();
            let model = first.to_owned();
            requests.push(tokio::spawn(async move {
                post(
                    &router,
                    "/v1/chat/completions",
                    serde_json::json!({
                        "model": model,
                        "messages": [{"role": "user", "content": format!("Reply with one word for item {index}: hello.")}],
                        "max_tokens": 8,
                        "chat_template_kwargs": {"enable_thinking": false},
                    }),
                )
                .await
            }));
        }
        for request in requests {
            let (status, body) = request.await?;
            assert_eq!(status, StatusCode::OK, "{body}");
            assert!(
                body["choices"][0]["message"]["content"].is_string(),
                "{body}"
            );
        }
        println!(
            "completions {:>7.3} s  {count} concurrent requests completed",
            started.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

/// Join: the same configuration is the same instance. Replacement: another model releases the
/// first, whose worker is retired. The replacing instance.
async fn join_and_replace(
    main: &Harness,
    first: &str,
    second: &str,
    resident: &Resident,
) -> anyhow::Result<ModelInstance> {
    let started = Instant::now();
    let joined = main.instances.ensure_resident(first.to_owned()).await?;
    assert_eq!(joined.id, resident.instance.id);
    println!(
        "join         {:>7.3} s  same instance",
        started.elapsed().as_secs_f64()
    );

    let started = Instant::now();
    let replacement = main.instances.ensure_resident(second.to_owned()).await?;
    assert_eq!(
        state_of(&main.instances, &resident.instance.id).await,
        ModelInstanceLifecycle::Stopped {
            reason: ModelReleaseReason::Replacement
        }
    );
    assert!(!alive(resident.worker), "the replaced worker still runs");
    println!(
        "replace      {:>7.3} s  {} replaced by {}",
        started.elapsed().as_secs_f64(),
        resident.instance.id.0,
        replacement.id.0
    );
    Ok(replacement)
}

/// Stop with a request in flight: the request ends as `model_instance_stopped` and the worker
/// is retired before the stop returns.
async fn stop_in_flight(
    main: &Harness,
    second: &str,
    replacement: ModelInstance,
) -> anyhow::Result<()> {
    let worker = worker_pid().expect("a ready instance has a worker");
    let active = tokio::spawn({
        let router = main.router.clone();
        let second = second.to_owned();
        async move {
            post(
                &router,
                "/v1/chat/completions",
                serde_json::json!({
                    "model": second,
                    "messages": [{"role": "user", "content": "Count from one to five hundred."}],
                    "max_tokens": 4000,
                    "chat_template_kwargs": {"enable_thinking": false},
                }),
            )
            .await
        }
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        !active.is_finished(),
        "the completion finished before stop could interrupt it"
    );
    let started = Instant::now();
    main.instances.stop_instance(replacement.id.clone()).await?;
    let stopped_at = started.elapsed();
    let (status, body) = active.await?;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert_eq!(body["error"]["code"], "model_instance_stopped", "{body}");
    assert!(!alive(worker), "the stopped worker still runs");
    assert_eq!(
        state_of(&main.instances, &replacement.id).await,
        ModelInstanceLifecycle::Stopped {
            reason: ModelReleaseReason::UserStop
        }
    );
    println!(
        "stop         {:>7.3} s  active request ended model_instance_stopped, worker {worker} retired",
        stopped_at.as_secs_f64()
    );
    Ok(())
}

/// Stop during load: the loading worker is killed and the waiter is told.
async fn stop_during_load(main: &Harness, first: &str) -> anyhow::Result<()> {
    let loading = tokio::spawn({
        let instances = main.instances.clone();
        let first = first.to_owned();
        async move { instances.ensure_resident(first).await }
    });
    let loading_id = wait_for(&main.instances, |instance| {
        matches!(instance.lifecycle, ModelInstanceLifecycle::Loading { .. })
    })
    .await;
    while worker_pid().is_none() {
        tokio::time::sleep(POLL).await;
    }
    let worker = worker_pid().expect("loading worker");
    let started = Instant::now();
    main.instances.stop_instance(loading_id.clone()).await?;
    let waiter = loading.await?;
    assert!(
        matches!(&waiter, Err(magnitude_service_contracts::InventoryError::ModelOperation { code, .. }) if code == "model_instance_stopped"),
        "{waiter:?}"
    );
    assert!(!alive(worker), "the loading worker still runs");
    println!(
        "stop-loading {:>7.3} s  worker {worker} retired, waiter stopped",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Preempt during load: switching to a second model while the first is still loading cancels the
/// first worker immediately, ends its instance as `Replacement`, and loads the second to Ready.
async fn preempt_during_load(main: &Harness, first: &str, second: &str) -> anyhow::Result<()> {
    let loading = tokio::spawn({
        let instances = main.instances.clone();
        let first = first.to_owned();
        async move { instances.ensure_resident(first).await }
    });
    let loading_id = wait_for(&main.instances, |instance| {
        matches!(instance.lifecycle, ModelInstanceLifecycle::Loading { .. })
    })
    .await;
    while worker_pid().is_none() {
        tokio::time::sleep(POLL).await;
    }
    let worker = worker_pid().expect("loading worker");
    let started = Instant::now();
    let replacement = main.instances.ensure_resident(second.to_owned()).await?;
    let waiter = loading.await?;
    assert!(
        matches!(&waiter, Err(magnitude_service_contracts::InventoryError::ModelOperation { code, .. }) if code == "model_instance_stopped"),
        "{waiter:?}"
    );
    assert!(!alive(worker), "the preempted loading worker still runs");
    assert_eq!(
        state_of(&main.instances, &loading_id).await,
        ModelInstanceLifecycle::Stopped {
            reason: ModelReleaseReason::Replacement
        }
    );
    assert!(matches!(
        state_of(&main.instances, &replacement.id).await,
        ModelInstanceLifecycle::Ready { .. }
    ));
    let elapsed = started.elapsed();
    main.instances.stop_instance(replacement.id.clone()).await?;
    println!(
        "preempt-load {:>7.3} s  worker {worker} preempted, {} ready and stopped",
        elapsed.as_secs_f64(),
        replacement.id.0
    );
    Ok(())
}

/// Crash: a killed worker fails its instance.
async fn crash(main: &Harness, first: &str) -> anyhow::Result<()> {
    let crashed = main.instances.ensure_resident(first.to_owned()).await?;
    let worker = worker_pid().expect("ready worker");
    let started = Instant::now();
    unsafe { libc::kill(worker as libc::pid_t, libc::SIGKILL) };
    wait_for(&main.instances, |instance| {
        instance.id == crashed.id
            && matches!(instance.lifecycle, ModelInstanceLifecycle::Failed { .. })
    })
    .await;
    let ModelInstanceLifecycle::Failed {
        failure: ModelInstanceFailure::Operation { code, .. },
    } = state_of(&main.instances, &crashed.id).await
    else {
        panic!("crash did not fail the instance with an operation failure")
    };
    println!(
        "crash        {:>7.3} s  instance failed: {code}",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Idle: an unleased ready instance is released after its idle timeout.
async fn idle(served: &Served, first: &str) -> anyhow::Result<()> {
    let idle = served.harness(Duration::from_secs(2), "idle", false);
    let resident = idle.instances.ensure_resident(first.to_owned()).await?;
    let worker = worker_pid().expect("ready worker");
    let started = Instant::now();
    wait_for(&idle.instances, |instance| {
        instance.id == resident.id
            && instance.lifecycle
                == ModelInstanceLifecycle::Stopped {
                    reason: ModelReleaseReason::IdleTimeout,
                }
    })
    .await;
    assert!(!alive(worker), "the idle worker still runs");
    println!(
        "idle         {:>7.3} s  released after the 2 s idle timeout",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

async fn post(
    router: &axum::Router,
    path: &str,
    body: serde_json::Value,
) -> (StatusCode, serde_json::Value) {
    let response = router
        .clone()
        .oneshot(
            Request::post(path)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("request"),
        )
        .await
        .expect("router is infallible");
    let status = response.status();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("response body")
        .to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null),
    )
}

async fn state_of(instances: &ModelInstances, id: &ModelInstanceId) -> ModelInstanceLifecycle {
    instances
        .instances()
        .await
        .expect("snapshot")
        .instances
        .into_iter()
        .find(|instance| &instance.id == id)
        .unwrap_or_else(|| panic!("instance {} is not in the snapshot", id.0))
        .lifecycle
}

/// Wait until an instance satisfies `condition`, for at most one minute.
async fn wait_for(
    instances: &ModelInstances,
    condition: impl Fn(&ModelInstance) -> bool,
) -> ModelInstanceId {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        if let Some(instance) = instances
            .instances()
            .await
            .expect("snapshot")
            .instances
            .into_iter()
            .find(|instance| condition(instance))
        {
            return instance.id;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for an instance state"
        );
        tokio::time::sleep(POLL).await;
    }
}

/// The harness's live `inference-worker` child, if one runs.
fn worker_pid() -> Option<u32> {
    let output = std::process::Command::new("/usr/bin/pgrep")
        .args([
            "-P",
            &std::process::id().to_string(),
            "-f",
            "inference-worker",
        ])
        .output()
        .expect("pgrep");
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .next()
        .map(|pid| pid.trim().parse().expect("pid"))
}

fn alive(pid: u32) -> bool {
    unsafe { libc::kill(pid as libc::pid_t, 0) == 0 }
}
