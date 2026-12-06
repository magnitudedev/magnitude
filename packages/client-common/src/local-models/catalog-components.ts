import { Option } from "effect"
import { curatedDrafterName, type LocalModel, type LocalModelPart } from "@magnitudedev/sdk"
import { formatStorageSize } from "../utils/format-bytes"

export interface MissingModelPart {
  readonly part: LocalModelPart
  readonly downloadBytes: number
}

/** What a model part adds, as Details and the CLI name it. */
export const modelPartName = (part: LocalModelPart): string =>
  part === "Projector" ? "Image input" : part === "Drafter" ? "Drafter" : "Update"

/** Missing optional parts (currently projector for external VLMs) that can be downloaded on demand. */
export const missingModelPartOffers = (model: LocalModel): readonly MissingModelPart[] => {
  if (model.acquisitionState._tag !== "External" && model.acquisitionState._tag !== "Installed") return []
  return Option.match(model.missingProjectorBytes, {
    onNone: () => [],
    onSome: (downloadBytes) => [{ part: "Projector", downloadBytes }],
  })
}

/** "Download (1.0 GB)", or "Download" when its bytes are already on this computer. */
export const modelPartDownloadLabel = ({ downloadBytes }: MissingModelPart): string =>
  downloadBytes > 0 ? `Download (${formatStorageSize(downloadBytes)})` : "Download"

/**
 * Why a model runs without its automatic drafter, installed or not.
 */
export const drafterWithheldNote = (model: LocalModel): Option.Option<string> => {
  if (!model.drafterWithheld) return Option.none()
  if (model.drafterWithheldReason === "NotFasterOnThisMachine") {
    return Option.some("Off - not faster on this computer")
  }
  const serving = model.servingState
  if (serving._tag !== "Assessed") return Option.some("Off - this model doesn't fit this computer with it")
  return Option.some(serving.assessment._tag === "Fits"
    ? "Off - this model fits this computer only without it"
    : "Off - this model doesn't fit this computer")
}

export type ExploreDrafterState =
  | { readonly _tag: "Withheld"; readonly note: string }
  | { readonly _tag: "Attached"; readonly name: string }
  | { readonly _tag: "None" }
  | { readonly _tag: "Unknown" }

export const exploreDrafterState = (model: LocalModel): ExploreDrafterState => {
  const withheld = drafterWithheldNote(model)
  if (Option.isSome(withheld)) return { _tag: "Withheld", note: withheld.value }
  if (Option.isSome(model.drafter)) return { _tag: "Attached", name: model.drafter.value.name }
  const serving = model.servingState
  if (serving._tag !== "Assessed") return { _tag: "Unknown" }
  return Option.match(serving.speculativeMethod, {
    onNone: () => ({ _tag: "None" }),
    onSome: (method) => ({ _tag: "Attached", name: curatedDrafterName(model.presentation.displayName, Option.some(method)) }),
  })
}
