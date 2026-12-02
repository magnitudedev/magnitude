import { Option } from "effect"
import { bundlePackages, packageHoldsFile } from "@magnitudedev/icn"
import {
  parseModelId,
  projectInferenceLoadDevice,
  sameModelId,
  type ModelAcquisitionFailure,
  type ModelId,
  type ModelOptimizationProgress,
  type ModelTransferProgress,
} from "@magnitudedev/acn-protocol"
import type { ModelDownload, ModelPackage } from "@magnitudedev/icn-protocol/schemas"

/** A download belongs to a model as its target bundle, its projector alone, or its drafter alone. */
export interface RelatedDownload {
  readonly kind: "Target" | "Projector" | "Drafter"
  readonly download: ModelDownload
}

/** The package of a download that holds a Hugging Face model's first shard, at whatever commit. */
export const addedTargetPackage = (modelId: ModelId, download: ModelDownload): Option.Option<ModelPackage> => {
  const identity = parseModelId(modelId)
  if (identity._tag !== "HuggingFace") return Option.none()
  return Option.fromNullable(bundlePackages(download.bundle).find((pkg) => pkg.source._tag === "HuggingFace"
    && packageHoldsFile(pkg, identity.repositoryId, pkg.source.revision, identity.artifactSelector)))
}

/**
 * Downloads in ICN's order for this model. One that carries the model's first shard acquires that
 * target (at its pinned commit or an update commit); one carrying a projector file acquires its
 * projector; any other fetches its drafter alone.
 */
export const modelDownloadsFor = (
  modelId: ModelId,
  downloads: readonly ModelDownload[],
): readonly RelatedDownload[] =>
  downloads.flatMap((download): readonly RelatedDownload[] => {
    if (!sameModelId(download.forModel, modelId)) return []
    if (Option.isSome(addedTargetPackage(modelId, download))) return [{ kind: "Target", download }]
    if (bundlePackages(download.bundle).some((pkg) => pkg.files.some((file) => file.role === "projector"))) {
      return [{ kind: "Projector", download }]
    }
    return [{ kind: "Drafter", download }]
  })

export const downloadIsActive = (download: ModelDownload): boolean =>
  download.state._tag === "Pending"
  || download.state._tag === "Downloading"
  || download.state._tag === "Optimizing"

export const downloadHasUnacknowledgedFailure = (download: ModelDownload): boolean =>
  download.state._tag === "Failed" && !download.state.acknowledged

export const transferProgress = (download: ModelDownload): Option.Option<ModelTransferProgress> => {
  const { state } = download
  switch (state._tag) {
    case "Pending": return Option.some({
      stage: "queued",
      completedBytes: Math.min(state.completedBytes, state.totalBytes),
      totalBytes: state.totalBytes,
      bytesPerSecond: Option.none(),
    })
    case "Downloading": return Option.some({
      stage: state.stage,
      completedBytes: Math.min(state.completedBytes, state.totalBytes),
      totalBytes: state.totalBytes,
      bytesPerSecond: Option.flatMap(state.bytesPerSecond, Option.fromNullable),
    })
    default: return Option.none()
  }
}

export type OptimizationStatus =
  | { readonly _tag: "Waiting" }
  | { readonly _tag: "Running"; readonly progress: ModelOptimizationProgress }

export const optimizationStatus = (download: ModelDownload): Option.Option<OptimizationStatus> => {
  if (download.state._tag !== "Optimizing") return Option.none()
  const { stage, completed, total, device } = download.state.progress
  return stage === "waiting"
    ? Option.some({ _tag: "Waiting" })
    : Option.some({
        _tag: "Running",
        progress: { stage, completed, total, device: Option.map(device, projectInferenceLoadDevice) },
      })
}

export const acquisitionFailure = (download: ModelDownload): Option.Option<ModelAcquisitionFailure> =>
  download.state._tag === "Failed" && !download.state.acknowledged
    ? Option.some(download.state.failure as ModelAcquisitionFailure)
    : Option.none()

/**
 * The newest related download of a kind, when its state still matters: running/optimizing, or
 * failed and unacknowledged. A newer attempt supersedes an older failure.
 */
export const currentDownload = (
  related: readonly RelatedDownload[],
  kind: RelatedDownload["kind"],
): Option.Option<ModelDownload> => Option.fromNullable(related.findLast((entry) => entry.kind === kind)?.download).pipe(
  Option.filter((download) => downloadIsActive(download) || downloadHasUnacknowledgedFailure(download)),
)
