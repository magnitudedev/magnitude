import { Option, Schema } from "effect"
import {
  curatedDrafterName,
  DrafterCandidateSchema,
  DrafterReferenceSchema,
  type DrafterCandidate,
  type DrafterReference,
  type SpeculativeMethod,
} from "@magnitudedev/acn-protocol"
import type * as Native from "@magnitudedev/icn-protocol/schemas"
import type { ExploreModelSource } from "./local-model-sources"
import { productUnsupportedReasons } from "./unsupported-reasons"

/** An encoded optional field: present with its value, or absent; never present and undefined. */
export const presentField = <K extends string, A>(key: K, value: Option.Option<A>): { readonly [P in K]?: A } =>
  Option.match(value, { onNone: () => ({}), onSome: (present) => ({ [key]: present }) as { readonly [P in K]?: A } })

/** A stable identity for one drafter, used to match candidates. */
export const drafterReferenceKey = (reference: DrafterReference): string => {
  switch (reference._tag) {
    case "Embedded": return "embedded"
    case "HuggingFace": return `hf:${reference.repository}@${reference.commit}/${reference.path}`
    case "Local": return `local:${reference.path}`
  }
}

export const nativeDrafterReference = (reference: DrafterReference): Native.DrafterReference =>
  reference as unknown as Native.DrafterReference

export const productDrafterReference = (reference: Native.DrafterReference): Option.Option<DrafterReference> =>
  Schema.decodeUnknownOption(DrafterReferenceSchema)(reference)

export interface DrafterNaming {
  readonly name: string
  readonly label: string
}

const fileName = (path: string): string => path.split(/[\\/]/).at(-1) ?? path

/**
 * Matches a direct drafter reference against Explore's curated drafters to give it its curated
 * presentation name (e.g. "Magnitude DFlash for Qwen3.6 35B-A3B").
 */
export const curatedDrafterNaming = (
  explore: readonly ExploreModelSource[],
  reference: DrafterReference,
  method: Option.Option<SpeculativeMethod>,
): Option.Option<DrafterNaming> => {
  const key = drafterReferenceKey(reference)
  const matched = explore.find(({ source }) => Option.exists(source.drafter, (drafter) =>
    Option.exists(productDrafterReference(drafter.reference), (candidate) => drafterReferenceKey(candidate) === key)))
  return matched === undefined
    ? Option.none()
    : Option.some({
        name: curatedDrafterName(matched.source.displayName, Option.orElse(method, () =>
          Option.map(matched.source.drafter, (d) => d.method as SpeculativeMethod))),
        label: `Trained for ${matched.source.displayName}`,
      })
}

/**
 * How an attached drafter reads when no candidate describes it: curated drafters take their Explore
 * display name, built-in heads read as MTP heads, and any other separate drafter was chosen by the user.
 */
export const drafterReferenceNaming = (
  reference: DrafterReference,
  explore: readonly ExploreModelSource[],
  method: Option.Option<SpeculativeMethod>,
): DrafterNaming => {
  const curated = curatedDrafterNaming(explore, reference, method)
  if (Option.isSome(curated)) return curated.value
  switch (reference._tag) {
    case "Embedded": return { name: "MTP heads", label: "Built into this model" }
    case "HuggingFace": return { name: `${reference.repository}/${fileName(reference.path)}`, label: "Chosen by you" }
    case "Local": return { name: fileName(reference.path), label: "Chosen by you" }
  }
}

/**
 * ICN's candidate in product form; a candidate the protocol cannot represent is dropped.
 */
export const productDrafterCandidate = (
  candidate: Native.DrafterCandidate,
  explore: readonly ExploreModelSource[],
): Option.Option<DrafterCandidate> => Option.flatMap(productDrafterReference(candidate.reference), (reference) =>
  Schema.decodeUnknownOption(DrafterCandidateSchema)({
    category: candidate.category,
    reference: candidate.reference,
    ...Option.getOrElse(
      candidate.category === "CuratedDrafter"
        ? curatedDrafterNaming(explore, reference, candidate.method as Option.Option<SpeculativeMethod>)
        : Option.none<DrafterNaming>(),
      (): DrafterNaming => ({ name: candidate.name, label: candidate.label }),
    ),
    sizeBytes: candidate.sizeBytes,
    lineage: candidate.lineage,
    automatic: candidate.automatic,
    onThisComputer: candidate.onThisComputer,
    ...presentField("method", candidate.method),
    ...presentField("withheldReason", candidate.withheldReason ?? Option.none()),
    verdict: candidate.verdict._tag === "Rejected"
      ? { ...candidate.verdict, reasons: productUnsupportedReasons(candidate.verdict.reasons, candidate.verdict.detail) }
      : candidate.verdict,
  }))
