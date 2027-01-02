import { useUiText, UiText } from "../../i18n/draft"
import { useContext, useEffect, useMemo, useRef, useState } from "react"
import { Equal, Option } from "effect"
import { Atom, RegistryContext, Result, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { CheckIcon, CircleNotchIcon, DownloadSimpleIcon, EyeIcon, LightningIcon } from "@phosphor-icons/react"
import { HUGGING_FACE_SEARCH_QUERY_MAXIMUM_BYTES, repositoryDisplayName, type ContextChoice, type ContextTarget, type DrafterChoice, type DrafterTarget, type HuggingFaceFormModelId, type HuggingFaceRepositoryCheck, type HuggingFaceRepositoryId, type HuggingFaceSearchResponse, type HuggingFaceSearchResult, type LocalModel, type LocalModelsState, type VisionChoice } from "@magnitudedev/sdk"
import { SEARCH_BATCH_SIZE, activeLocalModel, deriveHardwareRoles, drafterCandidateDownloadBytes, formatContext, formatStorageSize, readSearchChecks, searchResultUnsupportedMessage, useAgentClient, useLocalInferenceHardware, useLocalModelDownloadStatus, useLocalModelMutations, useLocalModels, type AgentClient, type QuickSearchCheck, type SearchChecksProgress, type ServingMemory } from "@magnitudedev/client-common"
import { Button } from "../ui/button"
import { CandidateErrorNotice, useHuggingFaceSignIn, visibleDeviceCode } from "../hugging-face"
import { candidateErrorNotice } from "../candidate-errors"
import { modelCommandNotice } from "../model-error"
import { labForDeveloper } from "../model-logo"
import { transferLabel, methodName, onThisComputer, quantView, transferOf } from "./data"
import { AUTO_CONTEXT, LiveContextSection, useContextRungs } from "./context-picker"
import { AUTO_DRAFTER, DrafterSection, drafterChoice, useDrafters, type DrafterSelection } from "./drafter-picker"
import { AUTO_VISION, VisionSection } from "./vision-picker"
import type { QuantView } from "./view"
import { PlacementBar, WithheldCatalogDrafter } from "./parts"
import type { OfferedModel } from "./expanding-model"
import { ExploreView, type ExploreHuggingFaceAccess, type ExploreMore, type ExploreResults, type ExploreRow, type PopularHuggingFaceState, type PopularHuggingFaceTab, type UnsupportedSearchResult } from "./explore-view"
import {
  recommendationsSettled,
  recommendedForYourMachine,
  type OfferedRecommendation,
  type Recommendation,
  type RecommendationsView,
} from "./recommendations"

/** Consecutive pages with zero runnable models before auto-pagination pauses for an explicit click. */
const MAX_AUTO_EMPTY_PAGES = 2

/**
 * How long already-settled models wait behind an earlier still-checking repository to preserve strict download order.
 * Once a single head check takes longer than this, ready models behind it are released and locked in place so the user
 * never stares at blank skeletons for 10–30 seconds; if the slow check later succeeds, it appends below without jumping.
 */
export const FRONTIER_GRACE_MS = 1500

function useDebounced<A>(value: A, delay: number): A {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const timer = setTimeout(() => setSettled(value), delay)
    return () => clearTimeout(timer)
  }, [value, delay])
  return settled
}

/** What a search check reads: the repository the search listed, as it listed it. */
const checkInput = (result: HuggingFaceSearchResult, background?: boolean) => ({
  repository: result.repository,
  commit: result.commit,
  architecture: result.architecture,
  restricted: result.gated || result.private,
  ...(background ? { background: true } : {}),
})

/** Candidate inspection reference pinned to the searched commit so inspection reuses the cached commit snapshot. */
export const inspectReference = (repository: string, commit?: string | null) =>
  commit ? `${repository}@${commit}` : repository

/** Whether a check found the repository's best quant here, found it doesn't run or holds no model, or found neither. */
const complete = (check: HuggingFaceRepositoryCheck) =>
  check._tag === "NotAModel" || Option.isSome(check.unsupported) || Option.isSome(check.recommended)

/**
 * A quick check's state as the search schedule reads it:
 * - `"Checking"` before its first completion
 * - `"Retrying"` while a previously shown unchecked row is being retried
 * - `"Hidden"` when it doesn't run here, holds no model, or failed on a non-actionable search row
 * - `"Runnable"` when it offers a recommended quant that fits on this machine
 * - `"TooLarge"` when its smallest checked quant does not fit on this machine (`DoesNotFit`)
 * - `"Unchecked"` when the check didn't complete and `showUnchecked` is true (gated repo or direct single-repo lookup)
 */
export const quickState = (
  check: Result.Result<HuggingFaceRepositoryCheck, unknown>,
  showUnchecked = true,
): QuickSearchCheck => {
  if (Result.isInitial(check)) return "Checking"
  if (check.waiting) return showUnchecked ? "Retrying" : "Checking"
  if (!Result.isSuccess(check) || !complete(check.value)) return showUnchecked ? "Unchecked" : "Hidden"
  if (check.value._tag === "NotAModel" || Option.isSome(check.value.unsupported)) return "Hidden"
  if (Option.isNone(check.value.recommended)) return "Hidden"
  return check.value.recommended.value.assessment?._tag === "DoesNotFit" ? "TooLarge" : "Runnable"
}

/**
 * Appends newly settled visible repositories to `previous` (and `previousTooLarge` when `partitionTooLarge` is enabled)
 * without ever reordering or removing already-revealed rows. Normally only the contiguous settled prefix
 * `0 .. frontier - 1` is released (exact download order); if `releaseBehindFrontier` is true because the frontier
 * repository stalled past `FRONTIER_GRACE_MS`, ready repositories behind it are also appended in their download order.
 */
export const advanceRevealed = (input: {
  readonly previous: readonly string[]
  readonly previousTooLarge?: readonly string[]
  readonly listed: readonly HuggingFaceSearchResult[]
  readonly checks: ReadonlyMap<string, Result.Result<HuggingFaceRepositoryCheck, unknown>>
  readonly frontier: number
  readonly releaseBehindFrontier: boolean
  readonly showUnchecked: (result: HuggingFaceSearchResult) => boolean
  readonly partitionTooLarge?: boolean
}): { readonly revealed: readonly string[]; readonly revealedTooLarge: readonly string[] } => {
  const prevTooLarge = input.previousTooLarge ?? []
  const existing = new Set([...input.previous, ...prevTooLarge])
  const limit = input.releaseBehindFrontier ? input.listed.length : input.frontier
  let next: string[] | null = null
  let nextTooLarge: string[] | null = null
  for (let index = 0; index < limit; index += 1) {
    const result = input.listed[index]!
    if (existing.has(result.repository)) continue
    const check = input.checks.get(result.repository)
    if (!check) continue
    const state = quickState(check, input.showUnchecked(result))
    if (state === "TooLarge" && input.partitionTooLarge) {
      if (nextTooLarge === null) nextTooLarge = [...prevTooLarge]
      nextTooLarge.push(result.repository)
      existing.add(result.repository)
    } else if (state === "Runnable" || state === "TooLarge" || state === "Unchecked" || state === "Retrying") {
      if (next === null) next = [...input.previous]
      next.push(result.repository)
      existing.add(result.repository)
    }
  }
  return {
    revealed: next ?? input.previous,
    revealedTooLarge: nextTooLarge ?? prevTooLarge,
  }
}

/** What a search's schedule has read: each listed repository's quick check, those fully checked, the locked reveal orders, and frontier progress. */
export interface SearchSchedule {
  readonly checks: ReadonlyMap<string, Result.Result<HuggingFaceRepositoryCheck, unknown>>
  readonly full: ReadonlySet<string>
  readonly revealed: readonly string[]
  readonly revealedTooLarge: readonly string[]
  readonly progress: SearchChecksProgress
}

/**
 * Whether two passes of a search's schedule read the same checks to the same results, fully checked the same
 * repositories, revealed the same rows, and reached the same progress. A pass runs whenever any check it reads changes
 * at all (its staleness, a full check's progress); only a pass that found something new is a new schedule, so the list
 * is drawn again only then.
 */
export const sameSchedule = (previous: SearchSchedule, next: SearchSchedule): boolean =>
  previous.progress.frontier === next.progress.frontier
  && previous.progress.shown === next.progress.shown
  && previous.progress.checking === next.progress.checking
  && previous.progress.exhausted === next.progress.exhausted
  && previous.revealed.length === next.revealed.length
  && next.revealed.every((key, index) => previous.revealed[index] === key)
  && previous.revealedTooLarge.length === next.revealedTooLarge.length
  && next.revealedTooLarge.every((key, index) => previous.revealedTooLarge[index] === key)
  && previous.checks.size === next.checks.size
  && [...next.checks].every(([key, check]) => previous.checks.has(key) && Equal.equals(previous.checks.get(key), check))
  && previous.full.size === next.full.size
  && [...next.full].every(key => previous.full.has(key))

/**
 * A search's schedule over its `listed` repositories up to `target` visible rows: each pass reads the checks
 * `readSearchChecks` runs strictly in list order, appends ready rows into a locked append-only order, and stays the
 * same schedule unless it found something new.
 */
export const searchSchedule = (
  client: Pick<AgentClient, "Models">,
  listed: Atom.Atom<readonly HuggingFaceSearchResult[]>,
  target: Atom.Atom<number>,
  options?: {
    readonly releasedFrontier?: Atom.Atom<string | null>
    readonly pinnedRepository?: string | null
    readonly opened?: Atom.Atom<string | null>
    readonly hovered?: Atom.Atom<string | null>
    readonly hideUnchecked?: boolean
    readonly skipFullPrefetch?: boolean
    readonly maxQuickChecks?: number
    readonly partitionTooLarge?: boolean
    readonly background?: boolean
  },
) =>
  Atom.make((get): SearchSchedule => {
    const items = get(listed)
    const byKey = new Map<string, HuggingFaceSearchResult>(items.map(result => [result.repository, result]))
    const checks = new Map<string, Result.Result<HuggingFaceRepositoryCheck, unknown>>()
    const full = new Set<string>()
    const previous = get.self<SearchSchedule>()
    const previousRevealed = Option.match(previous, { onNone: () => [] as readonly string[], onSome: value => value.revealed })
    const previousRevealedTooLarge = Option.match(previous, { onNone: () => [] as readonly string[], onSome: value => value.revealedTooLarge })
    const urgent = options?.opened ? get(options.opened) : null
    const hovered = options?.hovered ? get(options.hovered) : null
    const partitionTooLarge = options?.partitionTooLarge ?? false
    // Only show an unchecked/retry card when the user can act on it (gated repo) or explicitly looked up that one repo;
    // ambient browse feeds (Popular on HF) skip unchecked/gated rows so runnable models lead cleanly.
    const showUnchecked = (result: HuggingFaceSearchResult) =>
      !options?.hideUnchecked && (result.gated || result.repository === options?.pinnedRepository || items.length === 1)
    const progress = readSearchChecks({
      listed: items.map(result => result.repository),
      target: get(target),
      revealed: new Set([...previousRevealed, ...previousRevealedTooLarge]),
      prefetched: Option.match(previous, { onNone: () => undefined, onSome: value => value.full }),
      urgent,
      priority: hovered ? [hovered] : undefined,
      maxQuickChecks: options?.maxQuickChecks,
      countTooLarge: !partitionTooLarge,
      quick: (key) => {
        const result = byKey.get(key)!
        const check = get(client.Models.CheckHuggingFaceRepository(checkInput(result, options?.background))).result
        checks.set(key, check)
        return quickState(check, showUnchecked(result))
      },
      full: options?.skipFullPrefetch
        ? () => true
        : (key) => {
            full.add(key)
            const result = byKey.get(key)
            const inspected = get(client.Models.InspectModelCandidate({ reference: inspectReference(key, result?.commit) })).result
            return !Result.isInitial(inspected) && !inspected.waiting
          },
    })
    const releasedKey = options?.releasedFrontier ? get(options.releasedFrontier) : null
    const frontierKey = progress.frontier < items.length ? items[progress.frontier]!.repository : null
    const { revealed, revealedTooLarge } = advanceRevealed({
      previous: previousRevealed,
      previousTooLarge: previousRevealedTooLarge,
      listed: items,
      checks,
      frontier: progress.frontier,
      releaseBehindFrontier: frontierKey !== null && releasedKey === frontierKey,
      showUnchecked,
      partitionTooLarge,
    })
    const next: SearchSchedule = { checks, full, revealed, revealedTooLarge, progress }
    return Option.match(previous, { onNone: () => next, onSome: value => sameSchedule(value, next) ? value : next })
  })

/**
 * A settled search result as its row shows it: nothing when it doesn't run here or holds no model (search shows what
 * runs); unchecked, to try again, when gated or directly looked up; else the repository offering the quant it
 * recommends for this machine until it is opened, fully checked in the background when `prefetched`.
 */
const searchRow = (result: HuggingFaceSearchResult, check: Result.Result<HuggingFaceRepositoryCheck, unknown>, prefetched: boolean, showUnchecked: boolean, retry: () => void, memory: ServingMemory): ExploreRow | null => {
  const state = quickState(check, showUnchecked)
  if (state === "Checking" || state === "Hidden") return null
  const developer = Option.getOrNull(result.developer)
  const named = { key: result.repository, name: result.displayName, lab: developer ? labForDeveloper(developer.lab) : undefined }
  if (state === "Unchecked" || state === "Retrying") return { _tag: "Unchecked", ...named, gated: result.gated, retrying: state === "Retrying", retry }
  if (!Result.isSuccess(check) || check.value._tag !== "Model") return null
  const checked = check.value
  return Option.match(checked.recommended, {
    onNone: () => null,
    onSome: (version): ExploreRow => {
      const base = Option.getOrNull(Option.orElse(result.base, () => checked.base))
      const lab = Option.getOrNull(Option.orElse(checked.developer, () => result.developer))
      const quant = quantView({ key: version.modelId, name: version.label, repository: result.repository, sizeBytes: version.sizeBytes, downloadBytes: version.downloadBytes }, version.assessment, memory)
      return {
        _tag: "Offered",
        model: {
          key: result.repository,
          commit: result.commit,
          catalog: false,
          name: result.displayName,
          lab: lab ? labForDeveloper(lab.lab) : undefined,
          country: lab?.country ?? null,
          fineTuneOf: base && base.relation === "Finetune" ? repositoryDisplayName(base.repository) : null,
          drafter: null,
          contextLimit: version.assessment._tag === "Fits" ? version.assessment.profile.contextLength : null,
          quants: [quant],
          recommended: quant.key,
          checking: false,
          downloads: result.downloads,
          uploader: result.uploader,
          quantCount: Option.getOrNull(result.versionCount),
        },
        prefetched,
      }
    },
  })
}

/**
 * An opened search result (or a catalog Pick with `inspectCatalogRepo` enabled) with every quant its repository has,
 * smallest first, each as this machine runs it, from the service's inspection of the repository; until that is done,
 * the quant already offered, marked as still checking.
 */
const useRepositoryQuants = (memory: ServingMemory) => function useOpened(
  model: OfferedModel,
  open: boolean,
  inspectCatalogRepo = false,
): OfferedModel {
  const client = useAgentClient()
  const catalogRepo = inspectCatalogRepo
    ? (model.quants.find(quant => quant.key === model.recommended)?.repository
      ?? model.quants.find(quant => quant.repository !== null)?.repository
      ?? null)
    : null
  const reference = !open
    ? null
    : !model.catalog
      ? inspectReference(model.key, model.commit)
      : catalogRepo
  const inspected = useAtomValue(useMemo(() => Atom.make((get) => reference === null
    ? Result.initial()
    : get(client.Models.InspectModelCandidate({ reference })).result),
  [client, reference]))
  if (reference === null) return model
  if (!Result.isSuccess(inspected)) {
    return inspectCatalogRepo
      ? { ...model, catalog: false, checking: !Result.isFailure(inspected) }
      : { ...model, checking: !Result.isFailure(inspected) }
  }
  const repository = inspectCatalogRepo ? catalogRepo! : model.key
  const source = inspected.value.source
  const projector = Option.getOrUndefined(inspected.value.projector)
  const quants = inspected.value.versions.map(version => {
    const versionDrafter = Option.getOrUndefined(Option.flatMap(version.drafter, (candidate) =>
      candidate.verdict._tag === "Bound" && candidate.automatic
        ? Option.some({ reference: candidate.reference, method: candidate.verdict.method })
        : Option.none()))
    return quantView(
      {
        key: version.modelId,
        name: version.label,
        repository,
        sizeBytes: version.sizeBytes,
        downloadBytes: version.downloadBytes,
        onThisComputer: Option.getOrNull(version.onThisComputer),
        drafterTarget: {
          _tag: "Candidate",
          source,
          files: version.files,
          ...(projector ? { projector } : {}),
          ...(versionDrafter ? { drafter: versionDrafter } : {}),
        },
      },
      Option.getOrNull(version.assessment),
      memory,
    )
  }).sort((left, right) => left.sizeBytes - right.sizeBytes)
  if (quants.length === 0) return model
  const best = inspected.value.versions.find(version => version.recommended)
  const drafter = Option.getOrNull(Option.flatMap(Option.fromNullable(best), version => version.drafter))
  return {
    ...model,
    catalog: false,
    quants,
    quantCount: quants.length,
    recommended: best?.modelId ?? model.recommended,
    drafter: drafter ? { method: Option.match(drafter.method, { onNone: () => drafter.name, onSome: method => methodName[method._tag] }), sizeBytes: drafterCandidateDownloadBytes(drafter) } : null,
    checking: false,
  }
}

/** What leads Explore's results: a recommended model, offered from its ladder, or a repository looked up by name. */
export type ExploreFirst = { readonly _tag: "Offered"; readonly model: OfferedModel } | { readonly _tag: "Repository"; readonly repository: string }

/**
 * What a search for a model's other quants leads with: the recommended model published in `repository`, offered from its
 * ladder as it is recommended, since Hugging Face search leaves recommended models' repositories out; else the
 * repository, looked up by name.
 */
export const exploreFirst = (repository: string, offered: readonly { readonly model: OfferedModel }[]): ExploreFirst => {
  const model = offered.find(entry => entry.model.quants.some(quant => quant.repository === repository))?.model
  return model ? { _tag: "Offered", model } : { _tag: "Repository", repository }
}

/** Maximum curated Magnitude Picks pinned above Hugging Face search results. */
const MAX_MATCHING_PICKS = 3

/**
 * Splits text into lowercase search tokens, separating punctuation and letter↔digit boundaries
 * (`qwen3.8` → `["qwen", "3.8"]`) while keeping parameter-size `b` suffixes attached (`4b`, `35b`)
 * so queries like `qwen4` do not falsely match `Qwen3.5 4B`.
 */
const searchTokens = (text: string): readonly string[] =>
  text
    .toLowerCase()
    .replace(/([a-z])(\d)/g, "$1 $2")
    .replace(/(\d)(?!b(?:[^a-z0-9]|$))([a-z])/g, "$1 $2")
    .split(/[^a-z0-9.]+/)
    .map(token => token.replace(/^\.+|\.+$/g, ""))
    .filter(Boolean)

const tokenMatches = (queryToken: string, haystackToken: string): boolean => {
  if (/^\d+$/.test(queryToken)) return haystackToken === queryToken || haystackToken.startsWith(`${queryToken}.`)
  if (/^\d+\.\d+$/.test(queryToken)) return haystackToken === queryToken
  if (queryToken.length === 1) return haystackToken === queryToken
  return haystackToken.startsWith(queryToken)
}

/** Extracts a normalized `owner/repo` pair if the query looks like a Hugging Face repository reference or URL. */
const queryRepository = (query: string): string | null => {
  const cleaned = query
    .trim()
    .replace(/^hf:/i, "")
    .replace(/^https?:\/\/(?:www\.)?(?:huggingface\.co|hf\.co)\//i, "")
    .replace(/^(?:www\.)?(?:huggingface\.co|hf\.co)\//i, "")
    .replace(/[?#].*$/, "")
    .replace(/\/+$/, "")
  const [withoutQuant] = cleaned.split(":")
  if (!withoutQuant) return null
  const parts = withoutQuant.split("/")
  if (parts.length < 2 || !parts[0] || !parts[1] || /\s/.test(parts[0]) || /\s/.test(parts[1])) return null
  const [repoName] = parts[1].split("@")
  if (!repoName) return null
  return `${parts[0]}/${repoName}`.toLowerCase()
}

const ownedNoteFor = (model: OfferedModel, owned: ReadonlySet<string>): string | undefined => {
  const have = model.quants.find(quant => owned.has(quant.key))
  return have ? (have.bits > 0 ? `You have the ${have.bits}-bit quant` : `You have ${have.name}`) : undefined
}

const diskShortfallNoteFor = (entry: OfferedRecommendation): string | undefined => {
  if (Option.isSome(entry.recommendation.chosen)) return undefined
  const smallestFitting = entry.model.quants.find(quant =>
    Boolean(quant.fits || quant.tightFitContext != null) && quant.missingDiskBytes > 0,
  )
  return smallestFitting ? `Needs ${formatStorageSize(smallestFitting.missingDiskBytes)} more free disk` : undefined
}

const runnableInSearch = (entry: OfferedRecommendation): boolean =>
  Option.isSome(entry.recommendation.chosen)
  || entry.model.quants.some(quant => Boolean(quant.fits || quant.tightFitContext != null))

/**
 * Curated recommendations that run on this machine and match `query`, ranked in recommendation order to pin above
 * Hugging Face search results (including models that fit in memory but need more free disk space, since Hugging Face
 * search omits curated repositories on text queries). Also keeps an explicit `first` offered model leading without
 * duplicates.
 */
export const matchingRecommendations = (
  query: string,
  offered: readonly OfferedRecommendation[],
  owned: ReadonlySet<string>,
  first: ExploreFirst | null = null,
): readonly Recommendation[] => {
  const picks: Recommendation[] = []
  const seen = new Set<string>()
  if (first?._tag === "Offered") {
    picks.push({ model: first.model, note: ownedNoteFor(first.model, owned) })
    seen.add(first.model.key)
  }
  const trimmed = query.trim()
  if (trimmed.length < 2) return picks
  const repo = queryRepository(trimmed)
  const queryTerms = repo === null ? searchTokens(trimmed) : []
  if (repo === null && queryTerms.length === 0) return picks
  for (const entry of offered) {
    if (picks.length >= MAX_MATCHING_PICKS) break
    if (seen.has(entry.model.key) || !runnableInSearch(entry)) continue
    const matches = repo !== null
      ? entry.model.quants.some(quant => quant.repository?.toLowerCase() === repo)
      : (() => {
          const haystack = searchTokens(`${entry.recommendation.name} ${entry.recommendation.base} ${entry.recommendation.developer.name}`)
          return queryTerms.every(term => haystack.some(candidate => tokenMatches(term, candidate)))
        })()
    if (!matches) continue
    picks.push({ model: entry.model, note: ownedNoteFor(entry.model, owned) ?? diskShortfallNoteFor(entry) })
    seen.add(entry.model.key)
  }
  return picks
}

interface ExploreProps {
  readonly query: string
  readonly first: ExploreFirst | null
  readonly setQuery: (value: string) => void
  readonly memory: ServingMemory
  readonly recommendations: RecommendationsView
  readonly owned: ReadonlySet<string>
  /** Suppresses live network queries while Explore is occluded (e.g. behind first-run Onboarding). */
  readonly paused?: boolean
}

/** Strips projector from a Candidate target or attaches `vision: Disabled` to a Model target when vision is off. */
const applyVisionToTarget = <T extends DrafterTarget>(target: T, visionDisabled: boolean): T => {
  if (!visionDisabled) return target
  if (target._tag === "Candidate") {
    const { projector: _projector, ...rest } = target
    return rest as T
  }
  return { ...target, vision: { _tag: "Disabled" as const } } as T
}

const contextTargetFor = (
  model: OfferedModel,
  quant: QuantView,
  drafterSelections: Readonly<Record<string, DrafterSelection>>,
  visionDisabled: boolean,
): ContextTarget | null => {
  const baseTarget: ContextTarget | null = model.catalog
    ? ({ _tag: "Model", modelId: quant.key as HuggingFaceFormModelId } as const)
    : quant.drafterTarget
  if (!baseTarget) return null
  let target: ContextTarget = applyVisionToTarget(baseTarget, visionDisabled)
  if (target._tag === "Candidate") {
    const drafterSelection = drafterSelections[quant.key] ?? AUTO_DRAFTER
    if (drafterSelection._tag === "None") {
      const { drafter: _, ...withoutDrafter } = target
      target = withoutDrafter
    } else if (drafterSelection._tag === "Candidate" && drafterSelection.candidate.verdict._tag === "Bound") {
      target = {
        ...target,
        drafter: {
          reference: drafterSelection.candidate.reference,
          method: drafterSelection.candidate.verdict.method,
        },
      }
    }
  }
  return target
}

/** Live PlacementBar recomputed without vision when the user toggles Vision off in an opened Explore card. */
function VisionOffPlacementBar({ quant, target, contextChoice, memory }: {
  quant: QuantView
  target: ContextTarget
  contextChoice: ContextChoice
  memory: ServingMemory
}) {
  const { view } = useContextRungs(target, memory)
  if (!view) return quant.fits ? <div className="mt-4"><PlacementBar quant={quant} /></div> : null
  const activeRung = contextChoice._tag === "Fixed"
    ? view.rungs.find(rung => rung.tokens === contextChoice.tokens && rung.fits)
    : view.autoRung != null
      ? view.rungs.find(rung => rung.tokens === view.autoRung && rung.fits)
      : undefined
  if (!activeRung) return null
  const adjusted: QuantView = {
    ...quant,
    fits: true,
    placement: activeRung.placement,
    speed: activeRung.speed,
    servedContext: activeRung.tokens,
  }
  return <div className="mt-4"><PlacementBar quant={adjusted} /></div>
}

/** Live download button for a quant whose vision-on assessment was DoesNotFit, unlocking if it fits with vision off. */
function VisionOffCatalogDownload({ quant, target, contextChoice, memory, size, disabledBase, start }: {
  quant: QuantView
  target: ContextTarget
  contextChoice: ContextChoice
  memory: ServingMemory
  size: number
  disabledBase: boolean
  start: () => void
}) {
  const { view, loading } = useContextRungs(target, memory)
  const fitsWithoutVision = view != null && (contextChoice._tag === "Fixed"
    ? view.rungs.some(rung => rung.tokens === contextChoice.tokens && rung.fits)
    : view.autoRung != null)
  const adjustedQuant: QuantView = { ...quant, projectorBytes: 0, downloadBytes: size }
  return <DownloadButton quant={adjustedQuant} size={size} disabled={disabledBase || loading || !fitsWithoutVision} start={start} />
}

/** Live HF download button when vision is off and vision-on assessment was DoesNotFit. */
function VisionOffHuggingFaceDownload({ quant, target, selection, contextChoice, memory, size, start }: {
  quant: QuantView
  target: NonNullable<QuantView["drafterTarget"]>
  selection: DrafterSelection
  contextChoice: ContextChoice
  memory: ServingMemory
  size: number
  start: (drafter: DrafterChoice) => void
}) {
  const { view, loading } = useContextRungs(target, memory)
  const fitsWithoutVision = view != null && (contextChoice._tag === "Fixed"
    ? view.rungs.some(rung => rung.tokens === contextChoice.tokens && rung.fits)
    : view.autoRung != null)
  const adjustedQuant: QuantView = { ...quant, projectorBytes: 0, downloadBytes: size }
  return <HuggingFaceDownloadWithDrafter quant={adjustedQuant} target={target} selection={selection} downloadable={!loading && fitsWithoutVision} start={start} />
}

function DownloadButton({ quant, size, disabled, start }: { quant: QuantView; size: number; disabled: boolean; start: () => void }) {
  const trUi = useUiText()
  const status = useLocalModelDownloadStatus(quant.key, quant.repository, quant.name)
  if (status._tag === "Starting") return <Button disabled><CircleNotchIcon className="motion-safe:animate-spin" />{trUi("Starting…")}</Button>
  const notice = status._tag === "InstallFailed" ? { ...modelCommandNotice(status.failure, trUi), retryable: true }
    : status._tag === "AddFailed" ? candidateErrorNotice(status.error, trUi) : undefined
  return <div className="space-y-2">
    {notice && <CandidateErrorNotice notice={notice} />}
    <span className="flex flex-wrap items-center justify-end gap-3">
      <Button disabled={disabled} onClick={start}><DownloadSimpleIcon />{trUi("Download")}{" "}{formatStorageSize(size)}</Button>
    </span>
  </div>
}

/** Effective context selection for an Explore quant: tight-fit quants auto-preselect their largest fitting rung below 32K. */
export const effectiveContextChoice = (
  quant: QuantView,
  selections: Readonly<Record<string, ContextChoice>>,
): ContextChoice => {
  const chosen = selections[quant.key]
  if (chosen !== undefined) return chosen
  if (!quant.fits && quant.tightFitContext != null) {
    return { _tag: "Fixed", tokens: quant.tightFitContext.tokens }
  }
  return AUTO_CONTEXT
}

/** A Hugging Face quant's Download once its candidate target is known, adding the chosen drafter's download size. */
function HuggingFaceDownloadWithDrafter({ quant, target, selection, downloadable, start }: {
  quant: QuantView; target: NonNullable<QuantView["drafterTarget"]>; selection: DrafterSelection; downloadable: boolean; start: (drafter: DrafterChoice) => void
}) {
  const { chosen } = useDrafters(target, selection)
  const drafterBytes = Option.match(chosen, { onNone: () => 0, onSome: drafterCandidateDownloadBytes })
  return <DownloadButton quant={quant} size={quant.downloadBytes + drafterBytes} disabled={!downloadable}
    start={() => start(drafterChoice(selection, chosen))} />
}

/** A Hugging Face quant's Download: its files and projector, plus the drafter chosen for it once inspected. */
function HuggingFaceDownload({ quant, selection, context, downloadable, start }: {
  quant: QuantView; selection: DrafterSelection; context: ContextChoice; downloadable: boolean; start: (drafter: DrafterChoice) => void
}) {
  if (quant.drafterTarget !== null) {
    const target = quant.drafterTarget._tag === "Candidate" && context._tag === "Fixed"
      ? { ...quant.drafterTarget, context }
      : quant.drafterTarget
    return <HuggingFaceDownloadWithDrafter quant={quant} target={target} selection={selection} downloadable={downloadable} start={start} />
  }
  return <DownloadButton quant={quant} size={quant.downloadBytes} disabled={!downloadable}
    start={() => start({ _tag: "Auto" })} />
}

/** The footer of an opened model: its quant's Download, or how far that download is, or that it's here. */
export function useDownload(
  selections: Readonly<Record<string, DrafterSelection>>,
  contextSelections: Readonly<Record<string, ContextChoice>> = {},
  visionSelections: Readonly<Record<string, VisionChoice>> = {},
  memory: ServingMemory = "Device",
) {
  const trUi = useUiText()
  const client = useAgentClient()
  const install = useAtomSet(client.Models.SyncLocalModel)
  const add = useAtomSet(client.Models.AddHuggingFaceModel)
  const { unhide } = useLocalModelMutations()
  const local = useLocalModels()
  const byId = new Map<string, LocalModel>(Result.isSuccess(local) ? local.value.models.map(model => [model.modelId, model]) : [])
  const hiddenById = new Map<string, LocalModel>(Result.isSuccess(local) ? local.value.hidden.map(model => [model.modelId, model]) : [])
  return (model: OfferedModel, quant: QuantView) => {
    const existing = byId.get(quant.key) ?? (quant.onThisComputer ? byId.get(quant.onThisComputer) : undefined)
    const transfer = existing ? transferOf(existing) : undefined
    if (transfer) return <Button disabled><CircleNotchIcon className="motion-safe:animate-spin" />{transferLabel(transfer, trUi).text}</Button>
    if (existing && onThisComputer(existing)) return <Button disabled variant="outline"><CheckIcon />{trUi("Downloaded")}</Button>
    const hidden = hiddenById.get(quant.key) ?? (quant.onThisComputer ? hiddenById.get(quant.onThisComputer) : undefined)
    if (hidden && onThisComputer(hidden)) return <Button variant="outline" onClick={() => unhide(hidden.modelId)}><EyeIcon />{trUi("Show in Your models")}</Button>
    if (quant.onThisComputer) return <Button disabled variant="outline"><CheckIcon />{trUi("Downloaded")}</Button>
    const choice = effectiveContextChoice(quant, contextSelections)
    const visionChoice = visionSelections[quant.key] ?? AUTO_VISION
    const visionDisabled = visionChoice._tag === "Disabled"
    const projectorBytes = quant.projectorBytes ?? 0
    const effectiveDownloadBytes = visionDisabled ? Math.max(0, quant.downloadBytes - projectorBytes) : quant.downloadBytes
    const adjustedQuant: QuantView = visionDisabled ? { ...quant, projectorBytes: 0, downloadBytes: effectiveDownloadBytes } : quant
    const downloadable = quant.fits || (choice._tag === "Fixed" && quant.tightFitContext != null)
    const context = choice._tag === "Fixed" ? Option.some(choice) : Option.none<ContextChoice>()
    const vision = visionDisabled ? Option.some(visionChoice) : Option.none<VisionChoice>()
    if (model.catalog) {
      const start = () => install({ modelId: quant.key as HuggingFaceFormModelId, context, vision })
      if (visionDisabled && !downloadable) {
        const target = contextTargetFor(model, quant, selections, true)
        if (target) {
          return <VisionOffCatalogDownload key={`${quant.key}:novision`} quant={quant} target={target} contextChoice={choice} memory={memory}
            size={effectiveDownloadBytes} disabledBase={quant.missingDiskBytes > 0} start={start} />
        }
      }
      return <DownloadButton key={quant.key} quant={adjustedQuant} size={effectiveDownloadBytes} disabled={!downloadable || quant.missingDiskBytes > 0}
        start={start} />
    }
    if (quant.repository === null) return null
    const repository = quant.repository as HuggingFaceRepositoryId
    const startHf = (drafter: DrafterChoice) => add({
      repository,
      revision: Option.none(),
      version: Option.some(quant.name),
      drafter,
      context,
      vision,
      force: false,
    })
    const hfTarget = quant.drafterTarget !== null ? applyVisionToTarget(quant.drafterTarget, visionDisabled) : null
    if (visionDisabled && !downloadable && hfTarget !== null) {
      const targetWithCtx = hfTarget._tag === "Candidate" && choice._tag === "Fixed"
        ? { ...hfTarget, context: choice }
        : hfTarget
      return <VisionOffHuggingFaceDownload key={`${quant.key}:novision`} quant={quant} target={targetWithCtx}
        selection={selections[quant.key] ?? AUTO_DRAFTER} contextChoice={choice} memory={memory}
        size={effectiveDownloadBytes} start={startHf} />
    }
    const hfQuant: QuantView = hfTarget !== null ? { ...adjustedQuant, drafterTarget: hfTarget } : adjustedQuant
    return <HuggingFaceDownload key={quant.key} quant={hfQuant} selection={selections[quant.key] ?? AUTO_DRAFTER} context={choice} downloadable={downloadable}
      start={startHf} />
  }
}

/** A catalog model's drafter, which comes with it: named beside its download, with the bytes it adds. */
function CatalogDrafter({ drafter }: { drafter: NonNullable<OfferedModel["drafter"]> }) {
  const trUi = useUiText()
  return <span className="inline-flex items-center gap-1.5 text-xs text-slate-600 dark:text-slate-400" title={trUi("A drafter is a small model that drafts tokens ahead to speed up replies.")}>
    <LightningIcon weight="fill" className="size-3.5 text-orange-500" />
    <span>{trUi("Using ")}<span className="font-medium text-slate-800 dark:text-slate-200">{trUi("{method} drafter", { method: drafter.method })}</span></span>
    {drafter.sizeBytes > 0 && <span className="text-slate-500">· {formatStorageSize(drafter.sizeBytes)}</span>}
  </span>
}

const drafterFor = (
  selections: Readonly<Record<string, DrafterSelection>>,
  contextSelections: Readonly<Record<string, ContextChoice>>,
  visionSelections: Readonly<Record<string, VisionChoice>>,
  select: (key: string, selection: DrafterSelection) => void,
) =>
  (model: OfferedModel, quant: QuantView) => {
    if (model.catalog) {
      if (model.drafter && quant.drafterBytes > 0) return <CatalogDrafter drafter={model.drafter} />
      if (model.drafter && quant.drafterWithheld) return <WithheldCatalogDrafter method={model.drafter.method} fits={quant.fits} note={quant.drafterWithheldNote} />
      return null
    }
    if (quant.drafterTarget) {
      const choice = effectiveContextChoice(quant, contextSelections)
      const visionDisabled = (visionSelections[quant.key] ?? AUTO_VISION)._tag === "Disabled"
      const baseTarget = applyVisionToTarget(quant.drafterTarget, visionDisabled)
      const target = baseTarget._tag === "Candidate" && choice._tag === "Fixed"
        ? { ...baseTarget, context: choice }
        : baseTarget
      return <DrafterSection key={`${quant.key}:${visionDisabled ? "nv" : "v"}`} target={target} selection={selections[quant.key] ?? AUTO_DRAFTER} onSelect={selection => select(quant.key, selection)} />
    }
    return model.checking
      ? <span role="status" className="flex items-center gap-1.5 text-xs text-slate-500"><CircleNotchIcon aria-hidden="true" className="size-3.5 motion-safe:animate-spin" /><UiText source="Finding a drafter…" /></span>
      : null
  }

/** Context selector beside Drafter in an opened Explore card. */
const contextFor = (
  memory: ServingMemory,
  selections: Readonly<Record<string, ContextChoice>>,
  drafterSelections: Readonly<Record<string, DrafterSelection>>,
  visionSelections: Readonly<Record<string, VisionChoice>>,
  select: (key: string, choice: ContextChoice) => void,
) => (model: OfferedModel, quant: QuantView) => {
  const visionDisabled = (visionSelections[quant.key] ?? AUTO_VISION)._tag === "Disabled"
  if (!quant.fits && quant.tightFitContext == null && !visionDisabled) return null
  const choice = effectiveContextChoice(quant, selections)
  const target = contextTargetFor(model, quant, drafterSelections, visionDisabled)
  if (!target) return null
  return (
    <LiveContextSection
      key={`${quant.key}:${visionDisabled ? "nv" : "v"}`}
      target={target}
      memory={memory}
      selection={choice}
      fallbackAutoContext={quant.servedContext}
      onSelect={(next) => select(quant.key, next)}
    />
  )
}

/** Vision On/Off dropdown in an opened Explore card for VLM quants with a paired vision projector. */
const visionFor = (
  selections: Readonly<Record<string, VisionChoice>>,
  select: (key: string, choice: VisionChoice) => void,
) => (_model: OfferedModel, quant: QuantView) => {
  const projectorBytes = quant.projectorBytes ?? 0
  if (projectorBytes <= 0) return null
  return (
    <VisionSection
      key={quant.key}
      projectorBytes={projectorBytes}
      selection={selections[quant.key] ?? AUTO_VISION}
      onSelect={(next) => select(quant.key, next)}
    />
  )
}

/** Live PlacementBar override when Vision is toggled off in an opened Explore card. */
const placementFor = (
  memory: ServingMemory,
  contextSelections: Readonly<Record<string, ContextChoice>>,
  drafterSelections: Readonly<Record<string, DrafterSelection>>,
  visionSelections: Readonly<Record<string, VisionChoice>>,
) => (model: OfferedModel, quant: QuantView) => {
  const visionDisabled = (visionSelections[quant.key] ?? AUTO_VISION)._tag === "Disabled"
  if (!visionDisabled) {
    return quant.fits ? <div className="mt-4"><PlacementBar quant={quant} /></div> : null
  }
  const target = contextTargetFor(model, quant, drafterSelections, true)
  if (!target) {
    return quant.fits ? <div className="mt-4"><PlacementBar quant={quant} /></div> : null
  }
  return (
    <VisionOffPlacementBar
      key={`${quant.key}:nv`}
      quant={quant}
      target={target}
      contextChoice={effectiveContextChoice(quant, contextSelections)}
      memory={memory}
    />
  )
}

/** Quiet one-line note when a tight-fit quant auto-preselects a context below 32K, or when vision blocks fit. */
const noticeFor = (
  selections: Readonly<Record<string, ContextChoice>>,
  visionSelections: Readonly<Record<string, VisionChoice>>,
) =>
  (_model: OfferedModel, quant: QuantView) => {
    const visionDisabled = (visionSelections[quant.key] ?? AUTO_VISION)._tag === "Disabled"
    if (!quant.fits && quant.tightFitContext == null && quant.fitsWithoutVision && !visionDisabled) {
      return (
        <p className="text-xs leading-5 text-slate-500 dark:text-slate-400">
          <UiText source="Doesn’t fit with vision. Turn off vision below to run {quant} text-only." params={{ quant: quant.name }} />
        </p>
      )
    }
    if (quant.fits || quant.tightFitContext == null) return null
    const choice = effectiveContextChoice(quant, selections)
    if (choice._tag !== "Fixed") return null
    return (
      <p className="text-xs leading-5 text-slate-500 dark:text-slate-400">
        <UiText source="{context} context selected so {quant} fits on this computer." params={{ context: formatContext(choice.tokens), quant: quant.name }} />
      </p>
    )
  }

/** Removes duplicate repositories across live-paginated results, keeping the first (highest-ranked) occurrence. */
export const dedupeResults = (results: readonly HuggingFaceSearchResult[]): readonly HuggingFaceSearchResult[] => {
  const seen = new Set<string>()
  const unique: HuggingFaceSearchResult[] = []
  for (const result of results) {
    if (seen.has(result.repository)) continue
    seen.add(result.repository)
    unique.push(result)
  }
  return unique
}

/**
 * Search results under `first`, a repository looked up on its own, so it leads whether or not the search found it;
 * the rest follow in their order, without it again.
 */
export const listedFirst = (results: readonly HuggingFaceSearchResult[], first: HuggingFaceSearchResult | undefined): readonly HuggingFaceSearchResult[] =>
  first === undefined ? results : [first, ...results.filter(result => result.repository !== first.repository)]

/** No results yet: one list, so what is derived from a search's results doesn't change before they do. */
const NO_RESULTS: readonly HuggingFaceSearchResult[] = []

interface SearchPaging {
  readonly query: string
  readonly cursor: Option.Option<string>
  readonly shown: readonly HuggingFaceSearchResult[]
  readonly target: number
  readonly emptyPages: number
  readonly shownBeforePage: number
}

const initialPaging = (query: string): SearchPaging => ({
  query,
  cursor: Option.none(),
  shown: NO_RESULTS,
  target: SEARCH_BATCH_SIZE,
  emptyPages: 0,
  shownBeforePage: 0,
})

/**
 * The settled query's Hugging Face results, evaluated in download order and revealed in a locked append-only order so
 * rows never reorder, jump, or disappear mid-list. A short head-of-line grace window prevents one slow repository from
 * blocking ready results behind blank skeletons. Reaching the end of a batch checks the next batch and fetches the
 * next Hugging Face page only when the current page runs out.
 */
function useSearchResults(
  settled: string,
  query: string,
  first: ExploreFirst | null,
  memory: ServingMemory,
  opened: Atom.Writable<string | null>,
  hovered: Atom.Writable<string | null>,
  signedIn: boolean,
  options: {
    readonly enabled?: boolean
    readonly initialBatchSize?: number
    readonly maxRepos?: number
    readonly hideUnchecked?: boolean
    readonly skipFullPrefetch?: boolean
    readonly maxQuickChecks?: number
    readonly maxAutoEmptyPages?: number
    readonly partitionTooLarge?: boolean
    readonly background?: boolean
  } = {},
): ExploreResults {
  const enabled = options.enabled ?? settled !== ""
  const batchSize = options.initialBatchSize ?? SEARCH_BATCH_SIZE
  const maxRepos = options.maxRepos
  const hideUnchecked = options.hideUnchecked ?? false
  const skipFullPrefetch = options.skipFullPrefetch ?? false
  const maxQuickChecks = options.maxQuickChecks
  const maxAutoEmptyPages = options.maxAutoEmptyPages ?? MAX_AUTO_EMPTY_PAGES
  const partitionTooLarge = options.partitionTooLarge ?? false
  const background = options.background ?? false
  const client = useAgentClient()
  const registry = useContext(RegistryContext)
  const pinnedRepository = first?._tag === "Repository" ? first.repository : null
  const paging = useMemo(() => Atom.make<SearchPaging>({ ...initialPaging(""), target: batchSize }), [batchSize])
  const setPaging = useAtomSet(paging)
  const releasedFrontier = useMemo(() => Atom.make<string | null>(null), [])
  const setReleasedFrontier = useAtomSet(releasedFrontier)
  const setOpened = useAtomSet(opened)
  const setHovered = useAtomSet(hovered)
  const wasSignedIn = useRef(signedIn)

  useEffect(() => {
    setPaging({ ...initialPaging(settled), target: batchSize })
    setReleasedFrontier(null)
    setOpened(null)
    setHovered(null)
  }, [settled, batchSize, setPaging, setReleasedFrontier, setOpened, setHovered])

  const search = useMemo(() => {
    const currentAtom = Atom.make((get) => {
      const state = get(paging)
      return state.query === settled ? state : { ...initialPaging(settled), target: batchSize }
    })
    const pageAtom = Atom.make((get) => {
      const current = get(currentAtom)
      return !enabled
        ? Result.initial<HuggingFaceSearchResponse>()
        : get(client.Models.SearchHuggingFaceModels({ query: settled, limit: Option.none(), cursor: current.cursor })).result
    })
    const pinnedAtom = Atom.make((get) => !enabled || pinnedRepository === null || settled === ""
      ? Result.initial<HuggingFaceSearchResponse>()
      : get(client.Models.SearchHuggingFaceModels({ query: pinnedRepository, limit: Option.some(5), cursor: Option.none() })).result)
    const listedAtom = Atom.make((get) => {
      if (!enabled) return NO_RESULTS
      const current = get(currentAtom)
      const page = get(pageAtom)
      const pinnedPage = get(pinnedAtom)
      const pinnedWaiting = pinnedRepository !== null && (Result.isInitial(pinnedPage) || pinnedPage.waiting)
      if (pinnedWaiting && current.shown.length === 0) return NO_RESULTS
      const pageValue = Result.isSuccess(page) && !page.waiting ? page.value : null
      const pinned = Result.isSuccess(pinnedPage) ? pinnedPage.value.results.find(result => result.repository === pinnedRepository) : undefined
      const deduped = dedupeResults(listedFirst([...current.shown, ...(pageValue?.results ?? [])], pinned))
      return maxRepos !== undefined ? deduped.slice(0, maxRepos) : deduped
    })
    const targetAtom = Atom.make((get) => get(currentAtom).target)
    const scheduleAtom = searchSchedule(client, listedAtom, targetAtom, {
      releasedFrontier,
      pinnedRepository,
      opened,
      hovered,
      hideUnchecked,
      skipFullPrefetch,
      maxQuickChecks,
      partitionTooLarge,
      background,
    })
    return Atom.make((get) => ({
      current: get(currentAtom),
      page: get(pageAtom),
      pinnedPage: get(pinnedAtom),
      listed: get(listedAtom),
      schedule: get(scheduleAtom),
    }))
  }, [client, enabled, settled, batchSize, maxRepos, hideUnchecked, skipFullPrefetch, maxQuickChecks, partitionTooLarge, background, pinnedRepository, paging, releasedFrontier, opened, hovered])

  const { current, page, pinnedPage, listed, schedule } = useAtomValue(search)
  const pageLoading = Result.isInitial(page) || page.waiting
  const pinnedLoading = pinnedRepository !== null && (Result.isInitial(pinnedPage) || pinnedPage.waiting)
  const loading = pageLoading || (pinnedLoading && current.shown.length === 0)
  const pageValue = Result.isSuccess(page) && !page.waiting ? page.value : null
  const nextCursor = pageValue ? pageValue.nextCursor : Option.none<string>()
  const { frontier, checking, exhausted } = schedule.progress
  const revealedCount = schedule.revealed.length
  const frontierKey = frontier < listed.length ? listed[frontier]!.repository : null
  const frontierStarted = frontierKey !== null && schedule.checks.has(frontierKey)

  useEffect(() => {
    setReleasedFrontier(null)
    if (!enabled || frontierKey === null || !checking || !frontierStarted) return
    const timer = setTimeout(() => setReleasedFrontier(frontierKey), FRONTIER_GRACE_MS)
    return () => clearTimeout(timer)
  }, [enabled, frontierKey, checking, frontierStarted, setReleasedFrontier])

  const consecutiveEmpty = revealedCount > current.shownBeforePage ? 0 : current.emptyPages + 1
  const canAutoAdvance = enabled && !loading && exhausted && Option.isSome(nextCursor) && consecutiveEmpty < maxAutoEmptyPages

  useEffect(() => {
    if (!canAutoAdvance || !pageValue || Option.isNone(nextCursor)) return
    setPaging((state) => {
      const base = state.query === settled ? state : { ...initialPaging(settled), target: batchSize }
      if (Option.isSome(base.cursor) && base.cursor.value === nextCursor.value) return state
      return {
        ...base,
        cursor: nextCursor,
        shown: dedupeResults([...base.shown, ...pageValue.results]),
        emptyPages: revealedCount > base.shownBeforePage ? 0 : base.emptyPages + 1,
        shownBeforePage: revealedCount,
      }
    })
  }, [canAutoAdvance, pageValue, nextCursor, settled, batchSize, revealedCount, setPaging])

  useEffect(() => {
    if (enabled && signedIn && !wasSignedIn.current) {
      const resultsByKey = new Map<string, HuggingFaceSearchResult>(listed.map(result => [result.repository, result]))
      for (const key of schedule.revealed) {
        const result = resultsByKey.get(key)
        const check = schedule.checks.get(key)
        if (!result || !result.gated || !check) continue
        if (quickState(check, true) === "Unchecked") {
          registry.refresh(client.Models.CheckHuggingFaceRepository(checkInput(result)))
        }
      }
    }
    wasSignedIn.current = signedIn
  }, [enabled, signedIn, listed, schedule, registry, client])

  const loadMore = () => {
    setPaging((state) => {
      const base = state.query === settled ? state : { ...initialPaging(settled), target: batchSize }
      const nextTarget = revealedCount + SEARCH_BATCH_SIZE
      if (frontier < listed.length || !pageValue || Option.isNone(nextCursor)) {
        return { ...base, target: nextTarget, emptyPages: 0 }
      }
      return {
        ...base,
        cursor: nextCursor,
        shown: dedupeResults([...base.shown, ...pageValue.results]),
        target: nextTarget,
        emptyPages: 0,
        shownBeforePage: revealedCount,
      }
    })
  }

  if (!enabled) return { _tag: "Idle" }
  if (query !== settled || (loading && current.shown.length === 0)) return { _tag: "Searching" }
  if (Result.isFailure(page) && current.shown.length === 0) {
    return { _tag: "Failed", message: "Hugging Face search failed. Check your connection and try again." }
  }

  const byKey = new Map<string, HuggingFaceSearchResult>(listed.map(result => [result.repository, result]))
  const showUnchecked = (result: HuggingFaceSearchResult) =>
    !hideUnchecked && (result.gated || result.repository === pinnedRepository || listed.length === 1)
  const buildRows = (keys: readonly string[]): ExploreRow[] => keys.flatMap((key) => {
    const result = byKey.get(key)
    const check = schedule.checks.get(key)
    if (!result || !check) return []
    const retry = () => registry.refresh(client.Models.CheckHuggingFaceRepository(checkInput(result)))
    const row = searchRow(result, check, schedule.full.has(key), showUnchecked(result), retry, memory)
    return row ? [row] : []
  })
  const rows = buildRows(schedule.revealed)
  const tooLargeRows = buildRows(schedule.revealedTooLarge)
  const unsupported: UnsupportedSearchResult[] = []
  for (const result of listed) {
    const check = schedule.checks.get(result.repository)
    if (!check || !Result.isSuccess(check) || check.value._tag !== "Model") continue
    if (Option.isNone(check.value.unsupported)) continue
    unsupported.push({
      repository: result.repository,
      name: result.displayName,
      reason: searchResultUnsupportedMessage(check.value.unsupported.value),
    })
  }

  const hasMoreLocal = frontier < listed.length
  const hasMoreRemote = Option.isSome(nextCursor)
  const more: ExploreMore =
    loading || canAutoAdvance ? { _tag: "Loading" }
      : checking ? { _tag: "Checking" }
      : hasMoreLocal ? { _tag: "Auto", onMore: loadMore }
      : hasMoreRemote ? (exhausted ? { _tag: "Manual", onMore: loadMore } : { _tag: "Auto", onMore: loadMore })
      : null

  return { _tag: "Results", rows, tooLargeRows, unsupported, more }
}

const POPULAR_TAB_QUERY: Record<PopularHuggingFaceTab, string> = {
  popular: "",
  uncensored: "uncensored",
  finetunes: "distill",
}

const POPULAR_INITIAL_BATCH = 8

/** Top Popular Hugging Face repositories warmed gently in the background during quiet idle. */
export const POPULAR_DRIP_BATCH = 5

/** Concurrency-1 gentle drip used by hidden background Explore preloading so idle warming never contends with user work. */
export const POPULAR_PRELOAD_QUICK_CHECKS = 1

/** Quiet idle wait before warming Popular HF repos for returning users who already have local/external models. */
export const IDLE_DRIP_DELAY_MS = 20_000

/**
 * Delay before hidden background preloading of the default Popular tab may start, or `null` when ineligible:
 * - Requires discovery, hardware measurement (`Measured`), and catalog assessment to be complete.
 * - Pauses whenever any local model is actively requested/loading/loaded/stopping or any download is `Installing`.
 * - Starts immediately (`0`) for first-time users with no models on this computer yet.
 * - Waits `IDLE_DRIP_DELAY_MS` (20s) for returning users who already have local/external/hidden models.
 */
export const popularPreloadDelayMs = (
  hardware: Result.Result<unknown, unknown>,
  models: Result.Result<LocalModelsState, unknown>,
): number | null => {
  if (
    !Result.isSuccess(hardware)
    || !Result.isSuccess(models)
    || !models.value.preparation.discovery.complete
    || models.value.preparation.measurement._tag !== "Measured"
    || !models.value.preparation.assessment.complete
    || models.value.models.some((model) =>
      model.servingState._tag === "Assessed"
      && model.servingState.assessment._tag === "Fits"
      && model.servingState.assessment.residency.performance._tag === "Pending",
    )
    || models.value.models.some((model) => model.acquisitionState._tag === "Installing")
    || Option.isSome(activeLocalModel(models.value))
  ) {
    return null
  }
  const hasLocalModels =
    models.value.models.some(onThisComputer)
    || models.value.hidden.some(onThisComputer)
  return hasLocalModels ? IDLE_DRIP_DELAY_MS : 0
}

/** Whether hidden background preloading of the default Popular tab is eligible (immediately or after idle delay). */
export const shouldPreloadPopularModels = (
  hardware: Result.Result<unknown, unknown>,
  models: Result.Result<LocalModelsState, unknown>,
): boolean => popularPreloadDelayMs(hardware, models) !== null

const popularStateOf = (searched: ExploreResults): PopularHuggingFaceState => {
  if (searched._tag === "Searching" || searched._tag === "Idle") return { _tag: "Loading" }
  if (searched._tag === "Failed") return { _tag: "Failed", message: searched.message }
  return {
    _tag: "Ready",
    rows: searched.rows,
    tooLargeRows: searched.tooLargeRows,
    checking: searched.more?._tag === "Loading" || searched.more?._tag === "Checking",
    more: searched.more,
  }
}

/**
 * Whether an Explore Hugging Face browse feed (`popular`, `uncensored`, `finetunes`) should run live
 * network and assessment queries now:
 * - Suppressed while Explore is occluded (`paused`) or while an explicit Search query is active.
 * - Any tab the user explicitly selected (`explicitTabs`) runs immediately at interactive priority
 *   and stays mounted so switching back never resets state or re-fetches.
 * - The ambient default `popular` tab defers while Magnitude Picks are still settling
 *   (`!recommendationsSettled`) so foreground Popular checks and full-quant prefetches never starve
 *   `CatalogFrontier` (`AssessmentPriority::CatalogFrontier`, tier 1) in `AssessmentScheduler`,
 *   unless hardware measurement has failed and is waiting to retry (`benchmark.failed`).
 */
export const popularFeedEnabled = (input: {
  readonly tab: PopularHuggingFaceTab
  readonly paused: boolean
  readonly searching: boolean
  readonly recommendations: RecommendationsView
  readonly explicitTabs: ReadonlySet<PopularHuggingFaceTab>
}): boolean => {
  if (input.paused || input.searching) return false
  if (input.explicitTabs.has(input.tab)) return true
  if (input.tab !== "popular") return false
  return recommendationsSettled(input.recommendations) || input.recommendations.benchmark?.failed === true
}

/**
 * Quietly warms the top 5 Popular Hugging Face repositories (`POPULAR_DRIP_BATCH`, concurrency 1,
 * `background: true`, no multi-page crawling, no full quant prefetch) into the shared query cache
 * once discovery, hardware measurement, and catalog assessment have settled and nothing is active
 * or downloading. For returning users who already have models on this computer, waits a 20-second
 * quiet idle window after startup or last model unload, cancelling immediately if a model loads,
 * downloads, or the user opens Explore.
 */
export function PopularModelsPreloader() {
  const models = useLocalModels()
  const hardware = useLocalInferenceHardware()
  const delayMs = popularPreloadDelayMs(hardware, models)
  const [idleReady, setIdleReady] = useState(delayMs === 0)
  useEffect(() => {
    if (delayMs === null) {
      setIdleReady(false)
      return
    }
    if (delayMs === 0) {
      setIdleReady(true)
      return
    }
    setIdleReady(false)
    const timer = setTimeout(() => setIdleReady(true), delayMs)
    return () => clearTimeout(timer)
  }, [delayMs])
  const enabled = delayMs !== null && (delayMs === 0 || idleReady)
  const memory: ServingMemory = Result.isSuccess(hardware)
    ? deriveHardwareRoles(hardware.value).servingMemory
    : "Device"
  const noopOpened = useMemo(() => Atom.make<string | null>(null), [])
  const noopHovered = useMemo(() => Atom.make<string | null>(null), [])
  useSearchResults(
    POPULAR_TAB_QUERY.popular,
    POPULAR_TAB_QUERY.popular,
    null,
    memory,
    noopOpened,
    noopHovered,
    false,
    {
      enabled,
      initialBatchSize: POPULAR_DRIP_BATCH,
      maxRepos: POPULAR_DRIP_BATCH,
      hideUnchecked: true,
      skipFullPrefetch: true,
      maxQuickChecks: POPULAR_PRELOAD_QUICK_CHECKS,
      maxAutoEmptyPages: 0,
      background: true,
    },
  )
  return null
}

/** Explore models on the service's data: curated Magnitude Picks + Popular on Hugging Face in idle, and live Hugging Face search. */
export function Explore(props: ExploreProps) {
  const trUi = useUiText()
  const client = useAgentClient()
  const account = useAtomValue(client.HuggingFace.GetHuggingFaceAccount({})).result
  const { signIn, starting, failure, deviceCode, copyCode, openVerification } = useHuggingFaceSignIn()
  const accountValue = Result.isSuccess(account) ? account.value : null
  const hfState: ExploreHuggingFaceAccess["state"] = accountValue?._tag === "SignedIn"
    ? "SignedIn"
    : accountValue?._tag === "SigningIn"
      ? "SigningIn"
      : "SignedOut"
  const activeDeviceCode = accountValue
    ? Option.getOrUndefined(visibleDeviceCode(accountValue, deviceCode, Date.now()))
    : undefined
  const huggingFace: ExploreHuggingFaceAccess = {
    state: hfState,
    starting,
    failure,
    deviceCode: activeDeviceCode,
    onSignIn: signIn,
    onCopyCode: copyCode,
    onOpenVerification: openVerification,
  }
  const [popularTab, setPopularTab] = useState<PopularHuggingFaceTab>("popular")
  const [explicitPopularTabs, setExplicitPopularTabs] = useState<ReadonlySet<PopularHuggingFaceTab>>(() => new Set())
  const handlePopularTabChange = (tab: PopularHuggingFaceTab) => {
    if (tab === popularTab) return
    setPopularTab(tab)
    setExplicitPopularTabs(current => current.has(tab) ? current : new Set([...current, tab]))
  }
  const trimmed = props.query.trim()
  const settled = useDebounced(trimmed, 350)
  const tooLong = new TextEncoder().encode(settled).length > HUGGING_FACE_SEARCH_QUERY_MAXIMUM_BYTES
  const opened = useMemo(() => Atom.make<string | null>(null), [])
  const hovered = useMemo(() => Atom.make<string | null>(null), [])
  const setOpened = useAtomSet(opened)
  const setHovered = useAtomSet(hovered)
  const paused = props.paused ?? false
  const searching = trimmed !== ""
  const searched = useSearchResults(
    tooLong ? "" : settled,
    trimmed,
    props.first,
    props.memory,
    opened,
    hovered,
    hfState === "SignedIn",
    { enabled: !paused && searching && !tooLong && settled !== "" },
  )
  // Defer ambient Popular until Magnitude Picks settle so foreground Popular checks and full-quant
  // prefetches never starve CatalogFrontier on cold caches; load explicitly selected tabs immediately
  // and keep visited tabs mounted so switching back never resets state or re-fetches.
  const popularFeed = useSearchResults(
    POPULAR_TAB_QUERY.popular,
    POPULAR_TAB_QUERY.popular,
    null,
    props.memory,
    opened,
    hovered,
    hfState === "SignedIn",
    {
      enabled: popularFeedEnabled({
        tab: "popular",
        paused,
        searching,
        recommendations: props.recommendations,
        explicitTabs: explicitPopularTabs,
      }),
      initialBatchSize: POPULAR_INITIAL_BATCH,
      hideUnchecked: true,
      partitionTooLarge: true,
    },
  )
  const uncensoredFeed = useSearchResults(
    POPULAR_TAB_QUERY.uncensored,
    POPULAR_TAB_QUERY.uncensored,
    null,
    props.memory,
    opened,
    hovered,
    hfState === "SignedIn",
    {
      enabled: popularFeedEnabled({
        tab: "uncensored",
        paused,
        searching,
        recommendations: props.recommendations,
        explicitTabs: explicitPopularTabs,
      }),
      initialBatchSize: POPULAR_INITIAL_BATCH,
      hideUnchecked: true,
      partitionTooLarge: true,
    },
  )
  const finetunesFeed = useSearchResults(
    POPULAR_TAB_QUERY.finetunes,
    POPULAR_TAB_QUERY.finetunes,
    null,
    props.memory,
    opened,
    hovered,
    hfState === "SignedIn",
    {
      enabled: popularFeedEnabled({
        tab: "finetunes",
        paused,
        searching,
        recommendations: props.recommendations,
        explicitTabs: explicitPopularTabs,
      }),
      initialBatchSize: POPULAR_INITIAL_BATCH,
      hideUnchecked: true,
      partitionTooLarge: true,
    },
  )
  const popularSearched = popularTab === "popular"
    ? popularFeed
    : popularTab === "uncensored"
      ? uncensoredFeed
      : finetunesFeed
  const [selections, setSelections] = useState<Readonly<Record<string, DrafterSelection>>>({})
  const [contextSelections, setContextSelections] = useState<Readonly<Record<string, ContextChoice>>>({})
  const [visionSelections, setVisionSelections] = useState<Readonly<Record<string, VisionChoice>>>({})
  const download = useDownload(selections, contextSelections, visionSelections, props.memory)
  const drafters = drafterFor(selections, contextSelections, visionSelections, (key, selection) => setSelections(current => ({ ...current, [key]: selection })))
  const contexts = contextFor(props.memory, contextSelections, selections, visionSelections, (key, choice) => setContextSelections(current => ({ ...current, [key]: choice })))
  const visions = visionFor(visionSelections, (key, choice) => setVisionSelections(current => ({ ...current, [key]: choice })))
  const placements = placementFor(props.memory, contextSelections, selections, visionSelections)
  const notices = noticeFor(contextSelections, visionSelections)
  const idlePicks = useMemo(
    () => recommendedForYourMachine(props.recommendations.offered, props.owned, trUi),
    [props.recommendations.offered, props.owned, trUi],
  )
  const matchedPicks = useMemo(
    () => trimmed === "" ? [] : matchingRecommendations(trimmed, props.recommendations.offered, props.owned, props.first),
    [trimmed, props.recommendations.offered, props.owned, props.first],
  )
  const picksSettled = recommendationsSettled(props.recommendations)
  const roomNote = props.recommendations.roomShortfall && picksSettled
    ? `${props.recommendations.roomShortfall.name} would be the top pick here with ${formatStorageSize(props.recommendations.roomShortfall.missingBytes)} more free disk space.`
    : null
  const results: ExploreResults = trimmed === ""
    ? {
        _tag: "Idle",
        picks: idlePicks,
        loadingPicks: !picksSettled,
        benchmark: props.recommendations.benchmark,
        roomNote,
        popular: popularStateOf(popularSearched),
      }
    : tooLong ? { _tag: "Failed", picks: matchedPicks, message: "This search is longer than Hugging Face accepts. Shorten it." }
    : trimmed !== settled ? { _tag: "Searching", picks: matchedPicks }
    : { ...searched, picks: matchedPicks }
  const useOpened = useMemo(() => useRepositoryQuants(props.memory), [props.memory])
  return <ExploreView query={props.query} setQuery={props.setQuery} families={props.recommendations.families} owned={props.owned}
    results={results} download={download} drafters={drafters} contexts={contexts} visions={visions} placements={placements} notices={notices} useOpened={useOpened} huggingFace={huggingFace}
    onExpand={setOpened} onPrefetch={setHovered} popularTab={popularTab} onPopularTabChange={handlePopularTabChange} />
}
