import { Option, Schema } from "effect"
import { describe, expect, it } from "vitest"
import { InferenceModelSchema, ServingModelId, type InferenceModel, type SavedModelDefaults } from "@magnitudedev/sdk"
import { chatSendSettings, chatStartingSettings } from "./model-defaults"

const model: InferenceModel = Schema.decodeUnknownSync(InferenceModelSchema)({
  id: "hf:owner/repo/model-Q4_K_M.gguf",
  object: "model",
  owned_by: "local",
  name: "Model",
  description: "",
  created: 0,
  context_length: 32_768,
  architecture: {
    modality: "text->text",
    input_modalities: ["text"],
    output_modalities: ["text"],
  },
  top_provider: {
    context_length: 32_768,
    max_completion_tokens: 8_192,
    is_moderated: false,
  },
  supported_parameters: [],
})

describe("chatSendSettings", () => {
  it("omits shared sampling defaults on the wire while keeping chat-only overrides", () => {
    const id = ServingModelId.make(model.id)
    const saved: SavedModelDefaults = {
      [id]: {
        reasoningEffort: Option.none(),
        settings: {
          temperature: Option.some(0.6),
          topP: Option.some(0.85),
          topK: Option.some(40),
          minP: Option.some(0.05),
          repetitionPenalty: Option.some(1.15),
          presencePenalty: Option.some(0.3),
          frequencyPenalty: Option.some(-0.2),
          maxOutputTokens: Option.some(4096),
          seed: Option.some(42),
          stop: ["END"],
        },
      },
    }

    // Starting settings (for Settings UI display) still surface the shared sampling values.
    const starting = chatStartingSettings(model, saved)
    expect(starting.temperature).toEqual(Option.some(0.6))
    expect(starting.repetitionPenalty).toEqual(Option.some(1.15))

    // Wire settings for Chat omit all 7 shared sampling fields so ICN applies models.sampling directly.
    const wire = chatSendSettings(model, saved)
    expect(Option.isNone(wire.temperature)).toBe(true)
    expect(Option.isNone(wire.topP)).toBe(true)
    expect(Option.isNone(wire.topK)).toBe(true)
    expect(Option.isNone(wire.minP)).toBe(true)
    expect(Option.isNone(wire.repetitionPenalty)).toBe(true)
    expect(Option.isNone(wire.presencePenalty)).toBe(true)
    expect(Option.isNone(wire.frequencyPenalty)).toBe(true)
    expect(wire.maxOutputTokens).toEqual(Option.some(4096))
    expect(wire.seed).toEqual(Option.some(42))
    expect(wire.stop).toEqual(["END"])
  })
})
