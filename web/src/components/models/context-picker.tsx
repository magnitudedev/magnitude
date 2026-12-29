import { useUiText, type UiTranslator } from "../../i18n/draft"
import { useState } from "react"
import { Option } from "effect"
import { Result, useAtomValue } from "@effect-atom/atom-react"
import {
  ArrowsOutLineHorizontalIcon,
  CaretDownIcon,
  CircleNotchIcon,
  LightningIcon,
} from "@phosphor-icons/react"
import {
  comparisonTokensPerSecond,
  type ContextCandidatesResponse,
  type ContextChoice,
  type ContextRungPreview as ProtocolContextRungPreview,
  type ContextTarget,
  type LocalModel,
  type ModelResidency,
} from "@magnitudedev/sdk"
import {
  formatContext,
  formatStorageSize,
  localModelResidency,
  useAgentClient,
  type ServingMemory,
} from "@magnitudedev/client-common"
import { cn } from "@/lib/utils"
import { Button } from "../ui/button"
import { Dialog, DialogContent, DialogTitle } from "../ui/dialog"
import { methodName, placementTiers } from "./data"
import { Badge, PlacementBar, formatSpeed } from "./parts"
import type { PlacementTier, QuantView } from "./view"

export type { ContextChoice }

export const AUTO_CONTEXT: ContextChoice = { _tag: "Auto" }

/** Pre-assessed fit, residency, and speed for one discrete context rung. */
export interface ContextRungPreview {
  readonly tokens: number
  readonly isNative?: boolean
  readonly fits: boolean
  readonly shortfallBytes?: number
  readonly memoryBytes: number
  readonly residency: "Resident" | "Streamed"
  readonly residentFraction?: number
  readonly speed: number | null
  readonly placement: readonly PlacementTier[]
  /** Whether picking this rung changes an Auto drafter's attachment compared to Auto context. */
  readonly drafterEffect?: {
    readonly kind: "unlocks" | "withholds"
    readonly method: string
  } | null
}

/** All candidate rungs for a model/quant, largest first (powers of two + half-steps down to 4K). */
export interface ContextRungsView {
  readonly nativeLimit: number
  /** The rung Auto selects (>= 32K), or null if the model doesn't fit at 32K+. */
  readonly autoRung: number | null
  readonly autoShortfallBytes?: number
  readonly rungs: readonly ContextRungPreview[]
}

export const CODING_AGENT_CONTEXT_FLOOR = 32_768

const mapRung = (rung: ProtocolContextRungPreview, memory: ServingMemory): ContextRungPreview => {
  const residency = Option.getOrUndefined(rung.residency)
  const placement = Option.getOrUndefined(rung.placement)
  const speed = residency
    ? Option.getOrNull(comparisonTokensPerSecond(residency.performance, rung.tokens))
    : null
  const residentFraction =
    residency?._tag === "Streamed" && residency.bank.experts > 0
      ? residency.bank.slots / residency.bank.experts
      : undefined
  const drafterEffect = Option.match(rung.drafterEffect, {
    onNone: () => null,
    onSome: (effect) => ({
      kind: effect._tag === "Unlocks" ? ("unlocks" as const) : ("withholds" as const),
      method: methodName[effect.method._tag],
    }),
  })
  return {
    tokens: rung.tokens,
    isNative: rung.isNative,
    fits: rung.fits,
    shortfallBytes: Option.getOrUndefined(rung.shortfallBytes),
    memoryBytes: rung.memoryBytes,
    residency: residency?._tag === "Streamed" ? "Streamed" : "Resident",
    residentFraction,
    speed,
    placement: placement ? placementTiers(placement, memory) : [],
    drafterEffect,
  }
}

export const mapContextRungsResponse = (
  response: ContextCandidatesResponse,
  memory: ServingMemory,
): ContextRungsView => ({
  nativeLimit: response.nativeLimit,
  autoRung: Option.getOrNull(response.autoRung),
  autoShortfallBytes: Option.getOrUndefined(response.autoShortfallBytes),
  rungs: response.rungs.map((rung) => mapRung(rung, memory)),
})

/** Queries the service for assessed context rungs of a model or candidate. */
export function useContextRungs(target: ContextTarget, memory: ServingMemory) {
  const client = useAgentClient()
  const result = useAtomValue(client.Models.ListContextRungs({ target })).result
  const view = Result.isSuccess(result) ? mapContextRungsResponse(result.value, memory) : null
  const loading = Result.isInitial(result) || (result.waiting && view === null)
  return { view, loading, failed: Result.isFailure(result) }
}

function Radio({ checked, disabled }: { checked: boolean; disabled?: boolean }) {
  return (
    <span
      className={cn(
        "flex size-4 shrink-0 items-center justify-center rounded-full border",
        checked
          ? "border-blue-600 dark:border-blue-400"
          : disabled
            ? "border-slate-200 dark:border-slate-700"
            : "border-slate-300 dark:border-slate-600",
      )}
    >
      {checked && <span className="size-2 rounded-full bg-blue-600 dark:bg-blue-400" />}
    </span>
  )
}

function placementSummary(rung: ContextRungPreview, trUi: UiTranslator): string {
  const residency =
    rung.residency === "Resident"
      ? trUi("All in memory")
      : rung.residentFraction !== undefined
        ? trUi("Streamed · {percent}% in memory", { percent: Math.round(rung.residentFraction * 100) })
        : trUi("Streamed")
  return `${residency} · ${formatStorageSize(rung.memoryBytes)}`
}

const rowFocus =
  "outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-blue-500"

function RungRow({
  rung,
  checked,
  isAutoPick,
  autoRung,
  onSelect,
}: {
  rung: ContextRungPreview
  checked: boolean
  isAutoPick: boolean
  autoRung: ContextRungPreview | null
  onSelect: () => void
}) {
  const trUi = useUiText()
  const flippedResident =
    rung.fits &&
    rung.residency === "Resident" &&
    autoRung !== null &&
    autoRung.residency === "Streamed"
  const speedupRatio =
    rung.fits &&
    rung.speed !== null &&
    autoRung !== null &&
    autoRung.speed !== null &&
    autoRung.speed > 0
      ? rung.speed / autoRung.speed
      : null
  const bigSpeedup = speedupRatio !== null && speedupRatio >= 1.35

  return (
    <button
      type="button"
      role="radio"
      aria-checked={checked}
      onClick={onSelect}
      className={cn(
        "flex w-full items-center gap-3 px-3 py-2 text-left text-[13px] transition-colors",
        rowFocus,
        checked
          ? "bg-blue-50/70 dark:bg-slate-800"
          : "hover:bg-slate-50 dark:hover:bg-slate-800/50",
      )}
    >
      <Radio checked={checked} />
      <span className="min-w-0 flex-1">
        <span className="flex flex-wrap items-center gap-1.5">
          <span className="font-medium tabular-nums">{formatContext(rung.tokens)}</span>
          {rung.isNative && <span className="text-[11px] text-slate-400">{trUi("Native")}</span>}
          {isAutoPick && <Badge>{trUi("Auto pick")}</Badge>}
          {flippedResident && (
            <span className="inline-flex items-center rounded bg-green-200/40 px-1.5 py-0.5 text-[11px] font-medium leading-4 text-green-700 dark:bg-green-800/35 dark:text-green-300">
              {trUi("Fits in memory")}
            </span>
          )}
          {rung.drafterEffect?.kind === "unlocks" && (
            <Badge>
              <LightningIcon weight="fill" className="size-3 text-orange-500" />
              {rung.drafterEffect.method}{" "}{trUi("drafter fits")}
            </Badge>
          )}
          {rung.drafterEffect?.kind === "withholds" && (
            <Badge>{trUi("Without {method} drafter", { method: rung.drafterEffect.method })}</Badge>
          )}
        </span>
        <span className="mt-0.5 block truncate text-xs text-slate-500">
          {placementSummary(rung, trUi)}
        </span>
      </span>
      <span className="shrink-0 text-right tabular-nums">
        {rung.speed !== null ? (
          <span className="flex flex-col items-end">
            <span
              className={cn(
                "text-xs font-medium",
                bigSpeedup
                  ? "text-green-700 dark:text-green-400"
                  : "text-slate-700 dark:text-slate-300",
              )}
            >
              ~{formatSpeed(rung.speed)}
            </span>
            {bigSpeedup && (
              <span className="text-[11px] font-medium text-green-700 dark:text-green-400">
                {trUi("{ratio}× faster", { ratio: speedupRatio.toFixed(1) })}
              </span>
            )}
          </span>
        ) : (
          <span className="text-xs text-slate-400">—</span>
        )}
      </span>
    </button>
  )
}

/**
 * Pure, uniform radio list of selectable context rungs: Automatic first (when it fits), then
 * every fitting rung from largest down to 4K.
 */
export function ContextPicker({
  view,
  selection,
  onSelect,
  compact = false,
}: {
  view: ContextRungsView
  selection: ContextChoice
  onSelect: (choice: ContextChoice) => void
  compact?: boolean
}) {
  const trUi = useUiText()
  const autoPreview =
    view.autoRung === null ? null : view.rungs.find((r) => r.tokens === view.autoRung) ?? null
  const fittingRungs = view.rungs.filter((r) => r.fits)
  const unfittingRungs = view.rungs.filter((r) => !r.fits)

  const unfittingRange =
    unfittingRungs.length === 1
      ? formatContext(unfittingRungs[0]!.tokens)
      : unfittingRungs.length > 1
        ? `${formatContext(unfittingRungs[unfittingRungs.length - 1]!.tokens)} to ${formatContext(unfittingRungs[0]!.tokens)}`
        : null

  return (
    <div>
      {fittingRungs.length === 0 ? (
        <p className="rounded-lg border border-slate-200 px-3 py-2.5 text-xs text-slate-500 dark:border-slate-750 dark:text-slate-400">
          {trUi("No context size fits on this computer.")}
        </p>
      ) : (
        <div
          role="radiogroup"
          aria-label={trUi("Context window")}
          className={cn(
            "divide-y divide-slate-200 overflow-hidden rounded-lg border border-slate-200 bg-white dark:divide-slate-750 dark:border-slate-750 dark:bg-slate-850",
            compact && "max-h-[340px] overflow-y-auto",
          )}
        >
          {autoPreview !== null && (
            <button
              type="button"
              role="radio"
              aria-checked={selection._tag === "Auto"}
              onClick={() => onSelect(AUTO_CONTEXT)}
              className={cn(
                "flex w-full items-center gap-3 px-3 py-2.5 text-left text-[13px] transition-colors",
                rowFocus,
                selection._tag === "Auto"
                  ? "bg-blue-50/70 dark:bg-slate-800"
                  : "hover:bg-slate-50 dark:hover:bg-slate-800/50",
              )}
            >
              <Radio checked={selection._tag === "Auto"} />
              <span className="min-w-0 flex-1">
                <span className="flex items-center gap-1.5 font-medium">
                  <span>{trUi("Automatic")}</span>
                  <span className="font-normal tabular-nums text-slate-500">
                    {formatContext(autoPreview.tokens)}
                  </span>
                  <Badge tone="blue">{trUi("Recommended")}</Badge>
                </span>
                <span className="mt-0.5 block truncate text-xs text-slate-500">
                  {placementSummary(autoPreview, trUi)}
                </span>
              </span>
              <span className="shrink-0 text-right text-xs tabular-nums text-slate-600 dark:text-slate-300">
                {autoPreview.speed !== null ? `~${formatSpeed(autoPreview.speed)}` : "—"}
              </span>
            </button>
          )}

          {fittingRungs.map((rung) => (
            <RungRow
              key={rung.tokens}
              rung={rung}
              checked={selection._tag === "Fixed" && selection.tokens === rung.tokens}
              isAutoPick={view.autoRung === rung.tokens}
              autoRung={autoPreview}
              onSelect={() => onSelect({ _tag: "Fixed", tokens: rung.tokens })}
            />
          ))}
        </div>
      )}

      {unfittingRange !== null && (
        <p className="mt-2.5 text-xs leading-5 text-slate-500 dark:text-slate-400">
          {trUi("{range} need more memory on this computer.", { range: unfittingRange })}
        </p>
      )}
    </div>
  )
}

/**
 * Explore footer trigger: mirrors DrafterSection, laying the ContextPicker across the full row
 * below when opened.
 */
export function ContextSection({
  view,
  selection,
  onSelect,
  defaultOpen = false,
}: {
  view: ContextRungsView
  selection: ContextChoice
  onSelect: (choice: ContextChoice) => void
  defaultOpen?: boolean
}) {
  const trUi = useUiText()
  const [open, setOpen] = useState(defaultOpen)
  const label =
    selection._tag === "Auto"
      ? view.autoRung !== null
        ? `Auto (${formatContext(view.autoRung)})`
        : "Auto (doesn’t fit)"
      : formatContext(selection.tokens)

  return (
    <>
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
        title={trUi("Choose the context window this model is served at.")}
        className="group inline-flex items-center gap-1.5 text-xs text-slate-600 dark:text-slate-400"
      >
        <ArrowsOutLineHorizontalIcon className="size-3.5 text-slate-400" />
        <span>
          {trUi("Context")}{" "}
          <span className="font-medium text-slate-800 underline decoration-slate-300 decoration-dotted underline-offset-2 group-hover:text-blue-700 group-hover:decoration-blue-700 dark:text-slate-200 dark:decoration-slate-600 dark:group-hover:text-blue-400">
            {label}
          </span>
        </span>
        <CaretDownIcon
          className={cn(
            "size-3 text-slate-400 transition-transform group-hover:text-slate-600",
            open && "rotate-180",
          )}
        />
      </button>
      {open && (
        <div className="order-last basis-full pt-1">
          <ContextPicker view={view} selection={selection} onSelect={onSelect} compact />
        </div>
      )}
    </>
  )
}

/** Live Explore footer trigger that loads context rungs from ICN when mounted. */
export function LiveContextSection({
  target,
  memory,
  selection,
  fallbackAutoContext,
  onSelect,
}: {
  target: ContextTarget
  memory: ServingMemory
  selection: ContextChoice
  fallbackAutoContext: number | null
  onSelect: (choice: ContextChoice) => void
}) {
  const trUi = useUiText()
  const [open, setOpen] = useState(false)
  const { view, loading, failed } = useContextRungs(target, memory)
  const autoTokens = view ? view.autoRung : fallbackAutoContext
  const label =
    selection._tag === "Auto"
      ? autoTokens !== null
        ? `Auto (${formatContext(autoTokens)})`
        : "Auto"
      : formatContext(selection.tokens)

  if (failed && view === null) return null

  return (
    <>
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
        title={trUi("Choose the context window this model is served at.")}
        className="group inline-flex items-center gap-1.5 text-xs text-slate-600 dark:text-slate-400"
      >
        <ArrowsOutLineHorizontalIcon className="size-3.5 text-slate-400" />
        <span>
          {trUi("Context")}{" "}
          <span className="font-medium text-slate-800 underline decoration-slate-300 decoration-dotted underline-offset-2 group-hover:text-blue-700 group-hover:decoration-blue-700 dark:text-slate-200 dark:decoration-slate-600 dark:group-hover:text-blue-400">
            {label}
          </span>
        </span>
        <CaretDownIcon
          className={cn(
            "size-3 text-slate-400 transition-transform group-hover:text-slate-600",
            open && "rotate-180",
          )}
        />
      </button>
      {open && (
        <div className="order-last basis-full pt-1">
          {loading || view === null ? (
            <p className="flex items-center gap-1.5 py-2 text-xs text-slate-500">
              <CircleNotchIcon className="size-3.5 motion-safe:animate-spin" />
              {trUi("Checking context options…")}
            </p>
          ) : (
            <ContextPicker view={view} selection={selection} onSelect={onSelect} compact />
          )}
        </div>
      )}
    </>
  )
}

/**
 * The Context row's modal dialog on an installed model in Your Models: mirrors DrafterDialog.
 */
export function ContextDialog({
  modelName,
  bits,
  view,
  current,
  runningState,
  onClose,
  onChoose,
  initialSelection,
}: {
  modelName: string
  bits: number
  view: ContextRungsView
  current: ContextChoice
  runningState?: "idle-loaded" | "generating" | "unloaded"
  onClose: () => void
  onChoose: (choice: ContextChoice) => void
  initialSelection?: ContextChoice
}) {
  const trUi = useUiText()
  const [selection, setSelection] = useState<ContextChoice>(initialSelection ?? current)
  const effectiveTokens =
    selection._tag === "Auto" ? view.autoRung : selection.tokens
  const previewRung =
    effectiveTokens === null
      ? null
      : view.rungs.find((r) => r.tokens === effectiveTokens) ?? null
  const unchanged =
    selection._tag === current._tag &&
    (selection._tag === "Auto" ||
      (current._tag === "Fixed" && selection.tokens === current.tokens))
  const canConfirm = selection._tag === "Auto" || (previewRung?.fits ?? false)

  const previewQuant: QuantView | null = previewRung
    ? {
        key: "preview",
        bits,
        publisher: null,
        name: "",
        repository: null,
        sizeBytes: previewRung.memoryBytes,
        downloadBytes: 0,
        drafterBytes: 0,
        drafterTarget: null,
        assessmentStatus: previewRung.fits ? "Fits" : "DoesNotFit",
        fits: previewRung.fits,
        measuring: false,
        speed: previewRung.speed,
        phrase: null,
        placement: previewRung.placement,
        servedContext: previewRung.tokens,
        quality: null,
        missingDiskBytes: 0,
      }
    : null

  const actionLabel = unchanged
    ? selection._tag === "Auto"
      ? trUi("Keep Automatic")
      : trUi("Keep {context} context", { context: formatContext(selection.tokens) })
    : selection._tag === "Auto"
      ? view.autoRung !== null
        ? trUi("Use Automatic ({context})", { context: formatContext(view.autoRung) })
        : trUi("Use Automatic")
      : trUi("Use {context} context", { context: formatContext(selection.tokens) })

  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open) onClose()
      }}
    >
      <DialogContent
        initialFocus={false}
        className="max-h-[88vh] overflow-y-auto sm:max-w-xl"
      >
        <DialogTitle className="pr-8 font-heading text-base font-semibold">
          {trUi("Context for {model}", { model: modelName })}
        </DialogTitle>

        <ContextPicker view={view} selection={selection} onSelect={setSelection} compact />

        {previewQuant && previewQuant.placement.length > 0 && (
          <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-3.5 py-3 dark:border-slate-750 dark:bg-slate-900/40">
            <PlacementBar quant={previewQuant} />
          </div>
        )}

        {!unchanged && runningState === "generating" && (
          <p className="text-xs text-slate-500">
            {trUi("Currently generating a reply. The new context will apply on the next request.")}
          </p>
        )}
        {!unchanged && runningState === "idle-loaded" && (
          <p className="text-xs text-slate-500">
            {trUi("This model is currently loaded. It will unload now and reload at {context} on the next request.", { context: effectiveTokens ? formatContext(effectiveTokens) : trUi("the new setting") })}
          </p>
        )}

        <div className="flex justify-end gap-2">
          <Button variant="ghost" onClick={onClose}>
            {trUi("Cancel")}
          </Button>
          <Button
            disabled={!canConfirm}
            onClick={() => {
              onChoose(selection)
              onClose()
            }}
          >
            {actionLabel}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  )
}

const runningStateOf = (residency: ModelResidency | undefined): "idle-loaded" | "unloaded" =>
  residency?._tag === "Ready" ? "idle-loaded" : "unloaded"

/** Live ContextDialog wired to ICN's `ListContextRungs` RPC for a local model. */
export function LiveContextDialog({
  model,
  bits,
  memory,
  onClose,
  onChoose,
}: {
  model: LocalModel
  bits: number
  memory: ServingMemory
  onClose: () => void
  onChoose: (choice: ContextChoice) => void
}) {
  const trUi = useUiText()
  const { view, loading, failed } = useContextRungs({ _tag: "Model", modelId: model.modelId }, memory)
  const residency = Option.getOrUndefined(localModelResidency(model))

  if (loading || view === null) {
    return (
      <Dialog
        open
        onOpenChange={(open) => {
          if (!open) onClose()
        }}
      >
        <DialogContent initialFocus={false} className="sm:max-w-xl">
          <DialogTitle className="pr-8 font-heading text-base font-semibold">
            {trUi("Context for {model}", { model: model.presentation.displayName })}
          </DialogTitle>
          {failed ? (
            <p className="text-xs text-red-600 dark:text-red-400">
              {trUi("Couldn’t load context options for this model. Try again.")}
            </p>
          ) : (
            <p className="flex items-center gap-2 py-4 text-xs text-slate-500">
              <CircleNotchIcon className="size-4 motion-safe:animate-spin" />
              {trUi("Checking context options…")}
            </p>
          )}
          <div className="flex justify-end">
            <Button variant="ghost" onClick={onClose}>
              {trUi("Close")}
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    )
  }

  return (
    <ContextDialog
      modelName={model.presentation.displayName}
      bits={bits}
      view={view}
      current={model.contextChoice}
      runningState={runningStateOf(residency)}
      onClose={onClose}
      onChoose={onChoose}
    />
  )
}
