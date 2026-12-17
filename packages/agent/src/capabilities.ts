import { Effect, Option } from "effect"
import type * as Native from "@magnitudedev/icn-protocol/schemas"
import type { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import { AgentInference } from "./inference"

/** Live model capabilities observed from inference (never persisted in events). */
export interface AgentModelCapabilities {
  readonly vision: boolean
  readonly tools: boolean
  readonly reasoning: boolean
  readonly contextLength: Option.Option<number>
}

/** What a served model can do for the agent, as inference reports it for the model it would load or has loaded. */
export const capabilitiesOf = (model: Native.OpenAiModel): AgentModelCapabilities => ({
  vision: model.architecture.input_modalities.includes("image"),
  tools: model.supported_parameters.includes("tools"),
  reasoning: Option.isSome(Option.flatMap(model.reasoning, Option.fromNullable)),
  contextLength: model.context_length > 0 ? Option.some(model.context_length) : Option.none(),
})

export const sameCapabilities = (left: AgentModelCapabilities, right: AgentModelCapabilities) =>
  left.vision === right.vision && left.tools === right.tools && left.reasoning === right.reasoning
  && Option.getEquivalence((a: number, b: number) => a === b)(left.contextLength, right.contextLength)

/** The model's capabilities as inference serves them now, or none when it cannot be asked or no longer serves it. */
export const observedCapabilities = (model: ServingModelId) => Effect.flatMap(AgentInference, (inference) => inference.models).pipe(
  Effect.map((served) => Option.map(Option.fromNullable(served.data.find((candidate) => candidate.id === model)), capabilitiesOf)),
  Effect.orElseSucceed(() => Option.none<AgentModelCapabilities>()),
)
