import { Option } from "effect"
import type { LocalModel } from "@magnitudedev/sdk"

/** What Remove does follows who owns the files: delete Magnitude's own, or hide an external found model. */
export type RemovalKind = "delete" | "hide"

export const removalKind = (model: LocalModel): RemovalKind =>
  Option.exists(model.origin, (origin) => origin._tag === "Added") ? "delete" : "hide"
