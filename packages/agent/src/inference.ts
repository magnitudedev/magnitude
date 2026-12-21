import { Context, Data, Effect, Layer, Option, Stream } from "effect"
import { IcnClient, type IcnClientService } from "@magnitudedev/icn"
import * as Native from "@magnitudedev/icn-protocol/schemas"
import { ServableModelsUnavailable } from "@magnitudedev/acn-protocol"
import type { ModelFailure, ModelFailureType } from "@magnitudedev/acn-protocol/schemas/model-call"

/** A request to the inference service failed with a normalized `ModelFailure`. */
export class InferenceFailed extends Data.TaggedError("InferenceFailed")<{
  readonly error: ModelFailure
}> {}

export interface AgentInference {
  readonly models: Effect.Effect<Native.OpenAiModelsResponse, ServableModelsUnavailable>
  readonly generate: (request: Native.ChatCompletionRequest) => Stream.Stream<Native.ChatCompletionChunk, InferenceFailed>
}
export const AgentInference = Context.GenericTag<AgentInference>("@magnitudedev/agent/AgentInference")

const LOAD_CODES = /^(worker_|device_|model_load|invalid_model|unsupported_model|model_not_found)/

/** The request, as built from the response's settings, is not one the inference API accepts. */
export const requestRejected = new InferenceFailed({
  error: {
    type: "invalid_request",
    message: "These settings could not be used for this model.",
    retryable: false,
  },
})

type ChatCompletion = ReturnType<IcnClientService["chat"]["createChatCompletion"]>
type ClientError =
  | Effect.Effect.Error<ReturnType<IcnClientService["inference"]["listServableModels"]>>
  | Effect.Effect.Error<ChatCompletion>
  | Stream.Stream.Error<Effect.Effect.Success<ChatCompletion>["events"]>

const classifyRemoteError = (code: string, type: string, message: string): { readonly failureType: ModelFailureType; readonly retryable: boolean } => {
  if (code === "context_length_exceeded") {
    return { failureType: "context_exceeded", retryable: false }
  }
  if (LOAD_CODES.test(code) || message.includes("during load")) {
    return { failureType: "model_unavailable", retryable: type === "server_error" }
  }
  if (code === "rate_limit_exceeded" || type === "rate_limit_error") {
    return { failureType: "rate_limit", retryable: true }
  }
  if (type === "authentication_error" || code === "invalid_api_key" || code === "unauthorized") {
    return { failureType: "auth", retryable: false }
  }
  if (type === "invalid_request_error") {
    return { failureType: "invalid_request", retryable: false }
  }
  if (type === "server_error") {
    return { failureType: "server", retryable: true }
  }
  return { failureType: "unknown", retryable: false }
}

/**
 * Normalizes every engine/provider/transport/protocol error once at the inference boundary
 * into `ModelFailure { type, message, retryable }`.
 */
export const inferenceFailed = (error: ClientError): InferenceFailed => {
  switch (error._tag) {
    case "GeneratedClientRemoteError": {
      const { code, message, type } = error.body.error
      const { failureType, retryable } = classifyRemoteError(code, type, message)
      return new InferenceFailed({
        error: { type: failureType, message, retryable },
      })
    }
    case "GeneratedClientTransportError":
      return new InferenceFailed({
        error: {
          type: "transport",
          message:
            error.cause instanceof Error && error.cause.message.length > 0
              ? `The inference service could not be reached: ${error.cause.message}`
              : "The inference service could not be reached.",
          retryable: true,
        },
      })
    case "GeneratedClientInvalidResponseError":
      return new InferenceFailed({
        error: {
          type: "invalid_response",
          message: `The inference service sent a malformed response: ${error.message}`,
          retryable: true,
        },
      })
    case "GeneratedClientIncompleteStreamError":
      return new InferenceFailed({
        error: {
          type: "invalid_response",
          message: "The inference stream ended before it was complete.",
          retryable: true,
        },
      })
    case "GeneratedClientInputError":
      return requestRejected
  }
}

export const AgentInferenceLive = Layer.effect(
  AgentInference,
  Effect.gen(function* () {
    const client = yield* IcnClient
    return AgentInference.of({
      models: client.inference.listServableModels({}).pipe(
        Effect.mapError((error) => new ServableModelsUnavailable({ message: inferenceFailed(error).error.message }))
      ),
      generate: (request) =>
        Stream.unwrap(
          client.chat
            .createChatCompletion({
              payload: request,
              headers: { "Magnitude-Include-Progress": Option.some(true) },
            })
            .pipe(Effect.map((response) => response.events))
        ).pipe(Stream.mapError(inferenceFailed)),
    })
  })
)
