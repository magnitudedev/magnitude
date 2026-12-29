//! The service's models for the protocol handlers (integration spec §8.2, §8.5). A generation
//! resolves the canonical model, ensures its instance and holds the instance lease until the
//! generation ends; host-only operations read the shared resolved configuration and never lease
//! or load.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use magnitude_engine::chat::SessionLimits;
use magnitude_engine::invocation::{Invocation, ReleaseGuard};
use magnitude_service_contracts::InventoryError;
use magnitude_service_contracts::models::ModelLoadStage;
use magnitude_serving::engine::{EngineHost, EngineInvocation};
use magnitude_serving::{
    BoundInvocation, HostChat, LoadProgress, ModelInvocation, ModelLoadProgress,
    ModelLoadStage as ProtocolLoadStage, ModelLookup, ModelUnavailable, ServedModels, ServingError,
};

use crate::residency::LoadingObserver;
use crate::residency::controller::{InferenceResolutionError, ModelInstances};

/// Output batches buffered per request on each side of the worker, and the parsed output bound.
const SESSION_LIMITS: SessionLimits = SessionLimits {
    output_capacity: 256,
    max_output_bytes: 8 << 20,
};

/// The service's model instances as protocol handlers see them.
pub struct ServiceModels {
    instances: ModelInstances,
}

impl ServiceModels {
    pub fn new(instances: ModelInstances) -> Self {
        Self { instances }
    }
}

impl ServedModels for ServiceModels {
    fn invoke(
        &self,
        model: Option<&str>,
        progress: Option<LoadProgress>,
    ) -> BoxFuture<'_, Result<BoundInvocation, ServingError>> {
        let model = model.map(str::to_owned);
        let observer = progress.map(|progress| -> LoadingObserver {
            Arc::new(move |stage, fraction, details| {
                progress(ModelLoadProgress {
                    stage: protocol_stage(stage),
                    fraction,
                    details,
                })
            })
        });
        Box::pin(async move {
            let (resolved_model, lease) = self
                .instances
                .acquire_for_inference(model.as_deref(), observer)
                .await
                .map_err(unavailable_resolution)?;
            let (resident, release) = lease.into_parts();
            let invocation = Invocation {
                host: resident.host,
                engine: resident.client,
                release: ReleaseGuard::new(release),
            };
            let sampling_defaults = self.instances.sampling_defaults(&resolved_model);
            Ok(BoundInvocation {
                model: resolved_model.to_string(),
                invocation: Box::new(EngineInvocation::new(invocation, SESSION_LIMITS))
                    as Box<dyn ModelInvocation>,
                sampling_defaults,
            })
        })
    }

    fn host(
        &self,
        lookup: ModelLookup<'_>,
    ) -> BoxFuture<'_, Result<Arc<dyn HostChat>, ServingError>> {
        enum OwnedLookup {
            Inference(Option<String>),
            Exact(String),
        }
        let lookup = match lookup {
            ModelLookup::Inference(model) => OwnedLookup::Inference(model.map(str::to_owned)),
            ModelLookup::Exact(model) => OwnedLookup::Exact(model.to_owned()),
        };
        Box::pin(async move {
            let host = match lookup {
                OwnedLookup::Inference(model) => self
                    .instances
                    .host_for_inference(model.as_deref())
                    .await
                    .map_err(unavailable_resolution)?,
                OwnedLookup::Exact(model) => {
                    self.instances.host(&model).await.map_err(unavailable)?
                }
            };
            Ok(Arc::new(EngineHost::new(host)) as Arc<dyn HostChat>)
        })
    }
}

/// An instance's load stage as the protocols report it: the same stage under the same name.
fn protocol_stage(stage: ModelLoadStage) -> ProtocolLoadStage {
    match stage {
        ModelLoadStage::Queued => ProtocolLoadStage::Queued,
        ModelLoadStage::Preparing => ProtocolLoadStage::Preparing,
        ModelLoadStage::Compiling => ProtocolLoadStage::Compiling,
        ModelLoadStage::Optimizing => ProtocolLoadStage::Optimizing,
        ModelLoadStage::Initializing => ProtocolLoadStage::Initializing,
        ModelLoadStage::LoadingWeights => ProtocolLoadStage::LoadingWeights,
        ModelLoadStage::Finalizing => ProtocolLoadStage::Finalizing,
    }
}

fn unavailable_resolution(error: InferenceResolutionError) -> ServingError {
    match error {
        InferenceResolutionError::NotFound(message) => {
            ServingError::Model(ModelUnavailable::NotFound(message))
        }
        InferenceResolutionError::Inventory(error) => unavailable(error),
    }
}

/// Why the service could not bind a model, in the protocol layer's terms.
fn unavailable(error: InventoryError) -> ServingError {
    let formatted = error.to_string();
    ServingError::Model(match error {
        InventoryError::InvalidId(_) | InventoryError::InvalidRequest(_) => {
            ModelUnavailable::InvalidModel(formatted)
        }
        InventoryError::NotFound(_) => ModelUnavailable::NotFound(formatted),
        InventoryError::NotReady(_) => ModelUnavailable::NotReady(formatted),
        InventoryError::Busy(_) | InventoryError::Loaded(_) => ModelUnavailable::Busy(formatted),
        InventoryError::Unsupported(_) => ModelUnavailable::Unsupported(formatted),
        InventoryError::Integrity(_) => ModelUnavailable::Integrity(formatted),
        InventoryError::DoesNotFit(message) => ModelUnavailable::DoesNotFit(message),
        InventoryError::ModelUnsupported { message, .. } => ModelUnavailable::Operation {
            code: "model_unsupported".to_owned(),
            message,
            retryable: false,
        },
        InventoryError::ModelOperation { code, .. } if code == "model_instance_stopped" => {
            ModelUnavailable::InstanceStopped
        }
        InventoryError::ModelOperation {
            code,
            message,
            retryable,
        } => ModelUnavailable::Operation {
            code,
            message,
            retryable,
        },
        InventoryError::DeletionUnsafe(_)
        | InventoryError::Io(_)
        | InventoryError::Upstream(_)
        | InventoryError::ConcurrentMutation(_)
        | InventoryError::Internal(_) => ModelUnavailable::Internal(formatted),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stopped_instances_and_typed_operations_keep_their_meaning() {
        assert_eq!(
            unavailable(InventoryError::ModelOperation {
                code: "model_instance_stopped".to_owned(),
                message: "stopped".to_owned(),
                retryable: false,
            }),
            ServingError::Model(ModelUnavailable::InstanceStopped)
        );
        assert_eq!(
            unavailable(InventoryError::ModelOperation {
                code: "memory_shortage".to_owned(),
                message: "short".to_owned(),
                retryable: true,
            }),
            ServingError::Model(ModelUnavailable::Operation {
                code: "memory_shortage".to_owned(),
                message: "short".to_owned(),
                retryable: true,
            })
        );
        assert_eq!(
            unavailable(InventoryError::NotFound("absent".to_owned())),
            ServingError::Model(ModelUnavailable::NotFound("model not found: absent".to_owned()))
        );
    }

    #[test]
    fn protocol_progress_names_each_load_stage_as_instance_status_does() {
        for stage in [
            ModelLoadStage::Queued,
            ModelLoadStage::Preparing,
            ModelLoadStage::Compiling,
            ModelLoadStage::Optimizing,
            ModelLoadStage::Initializing,
            ModelLoadStage::LoadingWeights,
            ModelLoadStage::Finalizing,
        ] {
            assert_eq!(
                serde_json::to_value(stage).unwrap(),
                serde_json::to_value(protocol_stage(stage)).unwrap()
            );
        }
    }
}
