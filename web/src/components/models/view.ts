import type { FitPlacementPhrase } from "@magnitudedev/client-common"
import type { DrafterTarget } from "@magnitudedev/sdk"
import type { HardwarePhoto } from "../hardware-photos"

/** Where part of a model sits while it runs: fast memory, host RAM beside a discrete GPU, or the disk it streams from. */
export type PlacementTierKind = "Device" | "Unified" | "Host" | "Disk" | "Lookup"

export interface PlacementTier {
  readonly kind: PlacementTierKind
  readonly bytes: number
}

export type PlacementPhrase = FitPlacementPhrase

/** Per-GPU weight/memory allocation share for a multi-GPU placement. */
export interface GpuSplitSlice {
  readonly label: string
  readonly name: string
  readonly bytes: number
  readonly percent: number
}

/** Whether this machine's assessment ran and what it found for a quant. */
export type QuantAssessmentStatus = "Fits" | "DoesNotFit" | "Unsupported" | "Unassessed"

/** One quant of a model as this machine would run it. */
export interface QuantView {
  readonly key: string
  readonly bits: number
  readonly publisher: string | null
  readonly name: string
  readonly repository: string | null
  readonly sizeBytes: number
  readonly downloadBytes: number
  readonly drafterBytes: number
  /** Vision projector size in bytes when this quant pairs with a vision projector (> 0). */
  readonly projectorBytes?: number
  readonly drafterWithheld?: boolean
  readonly drafterWithheldNote?: string | null
  readonly drafterTarget: DrafterTarget | null
  readonly assessmentStatus: QuantAssessmentStatus
  readonly fits: boolean
  readonly measuring: boolean
  readonly speed: number | null
  readonly phrase: PlacementPhrase | null
  readonly placement: readonly PlacementTier[]
  readonly servedContext: number | null
  /** User-configured context override: null/undefined means Auto. */
  readonly customContext?: number | null
  /** Highest context below 32K where a DoesNotFit-at-32K quant still fits. */
  readonly tightFitContext?: { readonly tokens: number; readonly speed: number | null } | null
  /** True when a DoesNotFit VLM quant fits on this computer with vision disabled. */
  readonly fitsWithoutVision?: boolean
  readonly quality: string | null
  readonly missingDiskBytes: number
  /** Active GPU count when the model spans multiple GPUs (`>= 2`). */
  readonly gpuCount?: number
  /** Per-GPU split breakdown shown in the PlacementBar tooltip when sharded. */
  readonly gpuSplits?: readonly GpuSplitSlice[]
  /** Plain-English reason when the solver keeps a model on 1 GPU on a multi-GPU machine. */
  readonly singleGpuReason?: string | null
  /** Local model ID when an inspected quant's exact bytes are already on this computer (even under a catalog or local ID). */
  readonly onThisComputer?: string | null
}

export type GpuInterconnect = "nvlink" | "pcie_p2p" | "pcie"

export interface MachineGpu {
  readonly id?: string
  readonly name: string
  readonly memoryBytes: number
  /** Whether this GPU is currently enabled/participating (defaults to true for multi-GPU auto). */
  readonly active?: boolean
  readonly backend?: string
  /** Optional reason if this GPU cannot join multi-GPU execution (e.g. Vulkan-only iGPU). */
  readonly unavailableReason?: string | null
}

export interface MachineView {
  readonly name: string
  readonly chip: string | null
  readonly photo: HardwarePhoto | null
  readonly unifiedMemoryBytes: number | null
  readonly gpus: readonly MachineGpu[]
  readonly servingGpu: number
  /** Whether Magnitude automatically chooses GPUs or uses a custom subset. */
  readonly gpuMode?: "automatic" | "custom"
  /** Pairwise interconnect between active GPUs, when 2+ GPUs are present. */
  readonly interconnect?: GpuInterconnect | null
  readonly ramBytes: number
  readonly freeDiskBytes: number | null
}
