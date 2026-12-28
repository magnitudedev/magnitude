export { MagnitudeClient, ConnectionStateSchema, ServiceInfoSchema, type MagnitudeClientError, type MagnitudeConnection, type ConnectionState, type ServiceInfo } from "./client"
export { MagnitudeServiceStarter } from "./service-starter"
export * from "./connection-errors"
export { readRemoteAccess, signInRemotely, signOutRemotely } from "./remote-access"
export * from "./inference-progress"
export {
  makeInferenceClient,
  InferenceModelSchema,
  InferenceModelsResponseSchema,
  ResponseObjectSchema,
  type InferenceClient,
  type InferenceModel,
  type InferenceModelsResponse,
  type ResponseObject,
} from "./inference-client"

export type { ModelInstancesSnapshot as InferenceInstancesSnapshot } from "@magnitudedev/icn-protocol/schemas"


/**
 * The RPC declaration tree, wire schemas, and operation errors.
 */
export * from "@magnitudedev/acn-protocol"

export { isEnvFlagOn } from "@magnitudedev/utils"
export { normalizeReferencedPath } from "./path-utils"
export { isRpcOutcomeUnknown } from "./mutation-outcome"
