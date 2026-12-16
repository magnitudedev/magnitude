// Barrel export for @magnitudedev/client-common

// State
export * from './connection/connection'
export {
  ServiceLifecycleStateSchema,
  type ServiceLifecycleState,
  type ServiceLifecycle,
  type ServiceStartingPhase,
} from './connection/lifecycle'
export * from './state/agent-client'
export * from './state/agent-client-context'

// Utils
export * from './utils/format-bytes'
export * from './utils/palette'
export * from './utils/model-presentation'
export * from './utils/model-load'
export * from './utils/local-model-radar'
export * from './utils/hardware-memory'
export * from './utils/model-streaming'
export * from './utils/quant-presentation'
export * from './utils/search-checks'

// Local models and connections
export * from './local-models/projection'
export * from './local-models/options'
export * from './local-models/failure-messages'
export * from './hugging-face/account'
export * from './local-models/model-locations'
export * from './local-models/drafter-presentation'
export * from './local-models/catalog-components'
export * from './local-models/removal'
export * from './local-models/ordering'
export * from './local-models/candidate-versions'
export * from './local-models/service'

// Hooks
export * from './hooks/use-local-inference-state'

// Application
export * from "./application/session"
export { readyToChat } from "./application/landing"
export * from "./application/host"
export * from "./application/service-client"
export * from "./application/router"
export { hostlessApplication } from "./state/client-services"

export * from "./chat/draft"
export * from "./chat/models"
export * from "./chat/model-defaults"
