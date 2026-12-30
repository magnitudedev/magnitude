import { useState } from "react"
import { useUiText } from "../../i18n/draft"
import { Option } from "effect"
import { CaretDownIcon, CircleNotchIcon, EyeIcon, EyeSlashIcon } from "@phosphor-icons/react"
import { localModelResidency, type LocalModel, type ModelResidency, type VisionChoice } from "@magnitudedev/sdk"
import { formatStorageSize, type ServingMemory } from "@magnitudedev/client-common"
import { cn } from "@/lib/utils"
import { Button } from "../ui/button"
import { Dialog, DialogContent, DialogTitle } from "../ui/dialog"
import { useContextRungs } from "./context-picker"
import { PlacementBar } from "./parts"
import type { QuantView } from "./view"

export const AUTO_VISION: VisionChoice = { _tag: "Auto" }

const rowFocus =
  "outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-blue-500"

function Radio({ checked }: { checked: boolean }) {
  return (
    <span
      className={cn(
        "flex size-4 shrink-0 items-center justify-center rounded-full border",
        checked ? "border-blue-600 dark:border-blue-400" : "border-slate-300 dark:border-slate-600",
      )}
    >
      {checked && <span className="size-2 rounded-full bg-blue-600 dark:bg-blue-400" />}
    </span>
  )
}

/**
 * Shared radio list for Vision On / Off, used inline in Explore (`VisionSection`) and inside Your Models (`VisionDialog`).
 */
export function VisionPicker({
  projectorBytes,
  onDisk,
  selection,
  onSelect,
}: {
  projectorBytes: number | null
  onDisk: boolean
  selection: VisionChoice
  onSelect: (choice: VisionChoice) => void
}) {
  const trUi = useUiText()
  const disabled = selection._tag === "Disabled"
  const sizeLabel = projectorBytes !== null && projectorBytes > 0 ? formatStorageSize(projectorBytes) : null
  const onDetail = onDisk
    ? trUi("Accepts images in chat and API requests")
    : sizeLabel
      ? trUi("Downloads the {size} projector to accept images in chat and API requests", { size: sizeLabel })
      : trUi("Downloads the vision projector to accept images in chat and API requests")
  const offDetail = onDisk
    ? sizeLabel
      ? trUi("Saves {size} of memory · projector stays on disk", { size: sizeLabel })
      : trUi("Runs text-only · projector stays on disk")
    : sizeLabel
      ? trUi("Skips downloading the projector · saves {size} of memory and disk", { size: sizeLabel })
      : trUi("Skips downloading the projector")

  return (
    <div
      role="radiogroup"
      aria-label={trUi("Vision")}
      className="divide-y divide-slate-200 overflow-hidden rounded-lg border border-slate-200 bg-white dark:divide-slate-750 dark:border-slate-750 dark:bg-slate-850"
    >
      <button
        type="button"
        role="radio"
        aria-checked={!disabled}
        onClick={() => onSelect(AUTO_VISION)}
        className={cn(
          "flex w-full items-center gap-3 px-3 py-2.5 text-left text-[13px] transition-colors",
          rowFocus,
          !disabled
            ? "bg-blue-50/70 dark:bg-slate-800"
            : "hover:bg-slate-50 dark:hover:bg-slate-800/50",
        )}
      >
        <Radio checked={!disabled} />
        <span className="min-w-0 flex-1">
          <span className="flex items-center gap-1.5 font-medium">
            <span>{trUi("On")}</span>
            <span className="font-normal text-slate-500">{trUi("Include vision projector")}</span>
          </span>
          <span className="mt-0.5 block text-xs text-slate-500">{onDetail}</span>
        </span>
        <span className="shrink-0 text-right text-xs tabular-nums text-slate-600 dark:text-slate-300">
          {sizeLabel ? (onDisk ? sizeLabel : `+${sizeLabel}`) : "—"}
        </span>
      </button>

      <button
        type="button"
        role="radio"
        aria-checked={disabled}
        onClick={() => onSelect({ _tag: "Disabled" })}
        className={cn(
          "flex w-full items-center gap-3 px-3 py-2.5 text-left text-[13px] transition-colors",
          rowFocus,
          disabled
            ? "bg-blue-50/70 dark:bg-slate-800"
            : "hover:bg-slate-50 dark:hover:bg-slate-800/50",
        )}
      >
        <Radio checked={disabled} />
        <span className="min-w-0 flex-1">
          <span className="flex items-center gap-1.5 font-medium">
            <span>{trUi("Off")}</span>
            <span className="font-normal text-slate-500">{trUi("Text only")}</span>
          </span>
          <span className="mt-0.5 block text-xs text-slate-500">{offDetail}</span>
        </span>
        <span className="shrink-0 text-right text-xs tabular-nums text-slate-500">—</span>
      </button>
    </div>
  )
}

/** Inline Vision dropdown in an opened Explore card, matching DrafterSection and LiveContextSection. */
export function VisionSection({
  projectorBytes,
  selection,
  onSelect,
}: {
  projectorBytes: number
  selection: VisionChoice
  onSelect: (choice: VisionChoice) => void
}) {
  const [open, setOpen] = useState(false)
  const trUi = useUiText()
  const disabled = selection._tag === "Disabled"
  return (
    <>
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
        title={trUi("Choose whether this model includes image input (vision projector).")}
        className="group inline-flex items-center gap-1.5 text-xs text-slate-600 dark:text-slate-400"
      >
        {disabled ? (
          <EyeSlashIcon aria-hidden="true" className="size-3.5 text-slate-400" />
        ) : (
          <EyeIcon aria-hidden="true" className="size-3.5 text-slate-400" />
        )}
        <span>
          {trUi("Vision")}{" "}
          <span className="font-medium text-slate-800 underline decoration-slate-300 decoration-dotted underline-offset-2 group-hover:text-blue-700 group-hover:decoration-blue-700 dark:text-slate-200 dark:decoration-slate-600 dark:group-hover:text-blue-400">
            {disabled ? trUi("Off") : trUi("On")}
          </span>
        </span>
        {!disabled && <span className="text-slate-500">· {formatStorageSize(projectorBytes)}</span>}
        <CaretDownIcon
          className={cn(
            "size-3 text-slate-400 transition-transform group-hover:text-slate-600",
            open && "rotate-180",
          )}
        />
      </button>
      {open && (
        <div className="order-last basis-full pt-1">
          <VisionPicker
            projectorBytes={projectorBytes}
            onDisk={false}
            selection={selection}
            onSelect={(next) => {
              onSelect(next)
              setOpen(false)
            }}
          />
        </div>
      )}
    </>
  )
}

const runningStateOf = (residency: ModelResidency | undefined): "idle-loaded" | "unloaded" =>
  residency?._tag === "Ready" ? "idle-loaded" : "unloaded"

/** Live memory placement preview inside VisionDialog for the currently chosen vision state. */
function VisionPlacementPreview({
  model,
  bits,
  vision,
  memory,
}: {
  model: LocalModel
  bits: number
  vision: VisionChoice
  memory: ServingMemory
}) {
  const trUi = useUiText()
  const { view, loading } = useContextRungs(
    { _tag: "Model", modelId: model.modelId, vision },
    memory,
  )
  const targetTokens =
    model.contextChoice._tag === "Fixed" ? model.contextChoice.tokens : view?.autoRung ?? null
  const previewRung =
    view && targetTokens !== null
      ? view.rungs.find((rung) => rung.tokens === targetTokens && rung.fits) ?? null
      : null

  if (loading && !previewRung) {
    return (
      <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-3.5 py-3 dark:border-slate-750 dark:bg-slate-900/40">
        <p className="flex items-center gap-1.5 text-xs text-slate-500">
          <CircleNotchIcon className="size-3.5 motion-safe:animate-spin" />
          {trUi("Checking memory placement…")}
        </p>
      </div>
    )
  }

  if (!previewRung || previewRung.placement.length === 0) return null

  const previewQuant: QuantView = {
    key: "vision-preview",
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

  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-3.5 py-3 dark:border-slate-750 dark:bg-slate-900/40">
      <PlacementBar quant={previewQuant} />
    </div>
  )
}

/**
 * The Vision row's modal dialog on an installed model in Your Models: exact sibling of ContextDialog and DrafterDialog.
 */
export function LiveVisionDialog({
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
  onChoose: (choice: VisionChoice) => void
}) {
  const trUi = useUiText()
  const [selection, setSelection] = useState<VisionChoice>(model.visionChoice)
  const onDisk = Option.isSome(model.projectorBytes)
  const exploreProjectorBytes = Option.getOrNull(
    Option.flatMap(model.explore, (explore) =>
      Option.map(explore.projector, (projector) => projector.sizeBytes),
    ),
  )
  const projectorBytes = Option.getOrNull(model.projectorBytes) ?? exploreProjectorBytes
  const residency = Option.getOrUndefined(localModelResidency(model))
  const runningState = runningStateOf(residency)
  const unchanged = selection._tag === model.visionChoice._tag

  const actionLabel = unchanged
    ? selection._tag === "Disabled"
      ? trUi("Keep vision off")
      : trUi("Keep vision on")
    : selection._tag === "Disabled"
      ? trUi("Turn off vision")
      : !onDisk && projectorBytes !== null && projectorBytes > 0
        ? trUi("Download {size} and turn on", { size: formatStorageSize(projectorBytes) })
        : trUi("Turn on vision")

  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open) onClose()
      }}
    >
      <DialogContent initialFocus={false} className="max-h-[88vh] overflow-y-auto sm:max-w-xl">
        <DialogTitle className="pr-8 font-heading text-base font-semibold">
          {trUi("Vision for {name}", { name: model.presentation.displayName })}
          {bits > 0 && <span className="font-normal text-slate-500"> · {trUi("{bits}-bit", { bits })}</span>}
        </DialogTitle>
        <p className="-mt-2 text-[13px] text-slate-600 dark:text-slate-400">
          {trUi("Choose whether to load this model’s vision projector for image input.")}
        </p>

        <VisionPicker
          projectorBytes={projectorBytes}
          onDisk={onDisk}
          selection={selection}
          onSelect={setSelection}
        />

        <VisionPlacementPreview
          key={selection._tag}
          model={model}
          bits={bits}
          vision={selection}
          memory={memory}
        />

        {!unchanged && runningState === "idle-loaded" && (
          <p className="text-xs text-slate-500">
            {selection._tag === "Disabled"
              ? trUi("This model is currently loaded. It will unload now and reload without vision on the next request.")
              : trUi("This model is currently loaded. It will unload now and reload with vision on the next request.")}
          </p>
        )}

        <div className="flex justify-end gap-2">
          <Button variant="ghost" onClick={onClose}>
            {trUi("Cancel")}
          </Button>
          <Button
            variant={!unchanged && selection._tag === "Disabled" ? "outline" : "default"}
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
