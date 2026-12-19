import { Data } from "effect"
import type { NetworkErrorCategory } from "./network-error"

export class ReleaseAcquisitionError extends Data.TaggedError("ReleaseAcquisitionError")<{
  readonly stage: "download" | "validate" | "archive" | "install" | "verify"
  readonly message: string
  readonly transient: boolean
  readonly category?: NetworkErrorCategory
}> {}
