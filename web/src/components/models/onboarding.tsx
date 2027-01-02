import { useUiText } from "../../i18n/draft"
import { useRef, type ReactNode } from "react"
import { ArrowRightIcon, CheckIcon, CircleNotchIcon, DownloadSimpleIcon, FolderOpenIcon, InfoIcon, StarIcon } from "@phosphor-icons/react"
import { formatStorageSize } from "@magnitudedev/client-common"
import { Button } from "../ui/button"
import { HuggingFaceLogo, type ModelLab } from "../model-logo"
import { Dialog, DialogContent, DialogTitle } from "../ui/dialog"
import { cn } from "@/lib/utils"
import { Badge, bitWidthLabel, cardClass, fitLabel, formatEstSpeed, LabMark, MachineCard, PlacementBar, QuantLadder, quantSource, type MachineGpuPickerProps } from "./parts"
import { MachineCardSkeleton, OfferedModelsSkeleton } from "./skeletons"
import type { OfferedModel } from "./expanding-model"
import { useRecommendedSelection } from "./recommended-for-your-machine"
import type { Recommendation } from "./recommendations"
import { HARDWARE_BENCHMARK_TITLE, localizeBenchmarkText } from "./benchmark"
import { downloadContents } from "./data"
import type { UnrunnableFile } from "./your-models"
import type { MachineView, QuantView } from "./view"

/** A model found on this computer, as onboarding lists it: what it is and where it came from. */
export interface DiscoveredModel {
  readonly key: string
  readonly name: string
  readonly lab: ModelLab | undefined
  readonly bits: number
  readonly source: string
  readonly fromHuggingFaceCache: boolean
  readonly warning: string | null
}

/** One thing the service does before it can recommend: done, under way (with how far, when it knows), or still to come. */
export interface PreparationStep {
  readonly label: string
  readonly subtitle?: string | null
  readonly detail: string | null
  readonly state: "done" | "active" | "pending"
  readonly fraction: number | null
}

/** What the service does before it can recommend, in order. */
export const preparationLabels = [
  "Starting Magnitude",
  "Reading your hardware",
  "Looking for models already on this computer",
  HARDWARE_BENCHMARK_TITLE,
] as const

export function PreparationProgress({ steps }: { steps: readonly PreparationStep[] }) {
  const trUi = useUiText()
  return <div role="status" aria-live="polite" className={cn(cardClass, "mt-3 px-5 py-4")}>
    <ol className="space-y-2">
      {steps.map(step => <li key={step.label} className="flex items-center gap-2.5 text-[13px]">
        <span className="flex size-4 shrink-0 items-center justify-center">
          {step.state === "done" ? <CheckIcon weight="bold" className="size-3.5 text-green-600 dark:text-green-400" />
            : step.state === "active" ? <CircleNotchIcon className="size-4 text-blue-600 motion-safe:animate-spin dark:text-blue-400" />
            : <span className="size-1.5 rounded-full bg-slate-300 dark:bg-slate-600" />}
        </span>
        <span className={cn("shrink-0", step.state === "pending" ? "text-slate-500" : step.state === "active" ? "font-medium" : "text-slate-700 dark:text-slate-300")}>{localizeBenchmarkText(step.label, trUi)}</span>
        {step.state === "active" && step.subtitle && <span className="min-w-0 truncate text-xs text-slate-500 dark:text-slate-400">· {localizeBenchmarkText(step.subtitle, trUi)}</span>}
        <span className="ml-auto flex shrink-0 items-center gap-2.5">
          {step.state === "active" && step.fraction !== null && <span aria-hidden="true" className="h-1 w-20 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-750">
            <span className="block h-full rounded-full bg-blue-600 transition-[width] duration-300 dark:bg-blue-400" style={{ width: `${Math.max(0.04, step.fraction) * 100}%` }} />
          </span>}
          {step.detail && <span className={cn("text-xs tabular-nums text-slate-500", step.state === "active" && step.fraction !== null && "w-8 text-right")}>{localizeBenchmarkText(step.detail, trUi)}</span>}
        </span>
      </li>)}
    </ol>
  </div>
}

/** Onboarding before the app has reached the service: the first step under way, the rest to come. */
export function OnboardingStarting() {
  return <Onboarding machine={null} discovered={[]} unrunnable={[]} recommendations={[]} roomNote={null} usOnly={false} setUsOnly={() => {}} owned={new Set()}
    preparation={preparationLabels.map((label, index) => ({ label, detail: null, fraction: null, state: index === 0 ? "active" : "pending" }))}
    onDownload={() => {}} onUse={() => {}} onFinish={() => {}} />
}

export interface OnboardingProps {
  readonly machine: MachineView | null
  readonly gpuPicker?: MachineGpuPickerProps
  readonly preparation: readonly PreparationStep[] | null
  readonly startupAlert?: ReactNode
  readonly discovered: readonly DiscoveredModel[]
  readonly unrunnable: readonly UnrunnableFile[]
  readonly recommendations: readonly Recommendation[]
  readonly roomNote: string | null
  readonly usOnly: boolean
  readonly setUsOnly: (value: boolean) => void
  readonly owned: ReadonlySet<string>
  readonly storage?: ReactNode
  readonly onDownload: (model: OfferedModel, quant: QuantView) => void
  readonly onUse: (quant: QuantView) => void
  readonly onExploreHuggingFace?: () => void
  readonly onFinish: () => void
}

/** Inner modal layout for first-run onboarding: header exits, MachineCard, ranked 1·2·3 hero pick, and single-purpose footer. */
export function OnboardingSurface({
  machine,
  gpuPicker,
  preparation,
  startupAlert,
  discovered,
  recommendations,
  roomNote,
  usOnly,
  setUsOnly,
  owned,
  storage,
  onDownload,
  onUse,
  onExploreHuggingFace,
  onFinish,
  bodyRef,
  inDialog = false,
}: OnboardingProps & { readonly bodyRef?: React.RefObject<HTMLDivElement | null>; readonly inDialog?: boolean }) {
  const trUi = useUiText()
  const measuring = preparation !== null
  const selection = useRecommendedSelection(recommendations, owned)
  const activeEntry = recommendations.find(entry => entry.model.key === selection.selected) ?? recommendations[0]
  const picked = activeEntry?.model
  const pickedQuant = picked
    ? picked.quants.find(quant => quant.key === selection.quantChoice)
      ?? picked.quants.find(quant => owned.has(quant.key))
      ?? picked.quants.find(quant => quant.key === picked.recommended)
      ?? picked.quants[0]
    : undefined
  const activeRank = activeEntry ? recommendations.indexOf(activeEntry) + 1 : 1
  const existingCount = Math.max(discovered.length, owned.size)
  const quantBits = pickedQuant ? bitWidthLabel(pickedQuant.bits) : null
  const quantLine = pickedQuant
    ? [
        quantBits ? `${quantBits} ${quantSource(pickedQuant)}` : quantSource(pickedQuant),
        picked?.drafter && !pickedQuant.drafterWithheld ? `${picked.drafter.method} drafter` : null,
      ].filter(Boolean).join(" · ")
    : null

  return <>
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 px-6 py-4 dark:border-slate-750">
        <div className="min-w-0">
          {inDialog
            ? <DialogTitle className="font-heading text-lg font-semibold">{trUi("Start with a model")}</DialogTitle>
            : <h1 className="font-heading text-lg font-semibold">{trUi("Start with a model")}</h1>}
          <p className="mt-0.5 text-xs text-slate-500">
            {trUi("You can switch models or add more anytime in Models")}
          </p>
        </div>

        <div className="flex shrink-0 items-center gap-4 text-xs">
          {existingCount > 0 && (
            <button
              type="button"
              onClick={onFinish}
              className="group inline-flex cursor-pointer items-center gap-1.5 font-medium text-slate-500 transition-colors hover:text-blue-600 focus-visible:outline-2 focus-visible:outline-blue-500 dark:text-slate-400 dark:hover:text-blue-400"
            >
              <FolderOpenIcon aria-hidden="true" className="size-3.5 text-slate-400 transition-colors group-hover:text-blue-600 dark:group-hover:text-blue-400" />
              <span>{trUi("Existing ({count})", { count: existingCount })}</span>
              <ArrowRightIcon aria-hidden="true" className="size-3 text-slate-400 transition-colors group-hover:text-blue-600 dark:group-hover:text-blue-400" />
            </button>
          )}
          <button
            type="button"
            onClick={onExploreHuggingFace ?? onFinish}
            className="group inline-flex cursor-pointer items-center gap-1.5 font-medium text-slate-500 transition-colors hover:text-blue-600 focus-visible:outline-2 focus-visible:outline-blue-500 dark:text-slate-400 dark:hover:text-blue-400"
          >
            <HuggingFaceLogo className="size-3.5" />
            <span>{trUi("Hugging Face")}</span>
            <ArrowRightIcon aria-hidden="true" className="size-3 text-slate-400 transition-colors group-hover:text-blue-600 dark:group-hover:text-blue-400" />
          </button>
          <button
            type="button"
            onClick={onFinish}
            className="cursor-pointer font-medium text-slate-400 transition-colors hover:text-slate-800 focus-visible:outline-2 focus-visible:outline-blue-500 dark:text-slate-500 dark:hover:text-slate-200"
          >
            {trUi("Skip")}
          </button>
        </div>
      </div>

      <div ref={bodyRef} tabIndex={-1} className="min-h-0 flex-1 overflow-y-auto bg-slate-50 px-6 pb-6 pt-5 outline-none dark:bg-slate-900/40">
        <div>{machine ? <MachineCard machine={machine} gpuPicker={gpuPicker} /> : <MachineCardSkeleton />}</div>
        {roomNote && <p className="mt-3 flex items-center gap-2 px-1 text-sm text-slate-600 dark:text-slate-400"><InfoIcon className="size-4 shrink-0" />{roomNote}</p>}
        {startupAlert && <div className="mt-3">{startupAlert}</div>}
        {preparation && <PreparationProgress steps={preparation} />}

        <section className="mt-5">
          <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
            <h2 className="font-heading text-sm font-semibold text-slate-900 dark:text-slate-100">{trUi("Recommended for your machine")}</h2>
            {!measuring && recommendations.length > 1 && (
              <div role="tablist" data-ui-region="recommended-picks" aria-label={trUi("Recommended picks")} className="inline-flex max-w-full flex-wrap items-center gap-0.5 rounded-lg border border-slate-200 bg-white p-0.5 text-xs dark:border-slate-750 dark:bg-slate-850">
                {recommendations.map(({ model }, index) => {
                  const isActive = picked?.key === model.key
                  return (
                    <button
                      key={model.key}
                      type="button"
                      role="tab"
                      aria-selected={isActive}
                      onClick={() => { if (!isActive) selection.toggle(model.key) }}
                      className={cn(
                        "inline-flex cursor-pointer items-center gap-1.5 rounded-md px-2 py-1 transition-colors",
                        isActive
                          ? "bg-blue-50 font-medium text-blue-700 dark:bg-slate-800 dark:text-blue-400"
                          : "text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200",
                      )}
                    >
                      <span
                        className={cn(
                          "inline-flex size-4 shrink-0 items-center justify-center rounded text-[10px] font-semibold tabular-nums",
                          isActive
                            ? "bg-blue-600 text-white dark:bg-blue-500/30 dark:text-blue-300"
                            : "bg-slate-100 text-slate-500 dark:bg-slate-800 dark:text-slate-400",
                        )}
                      >
                        {index + 1}
                      </span>
                      <span className="max-w-36 truncate">{model.name}</span>
                    </button>
                  )
                })}
              </div>
            )}
          </div>

          {measuring ? (
            <OfferedModelsSkeleton count={1} firstOpened />
          ) : picked && pickedQuant ? (
            <div className="overflow-hidden rounded-xl border border-blue-500 bg-white ring-1 ring-blue-500/30 dark:border-blue-400 dark:bg-slate-850">
              <div className="flex items-center gap-3.5 px-4 py-3.5">
                <LabMark lab={picked.lab} className="size-9" />
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="truncate text-[15px] font-semibold">{picked.name}</span>
                    <span className="inline-flex shrink-0 items-center gap-1 rounded-full bg-blue-50 px-2 py-0.5 text-[11px] font-medium text-blue-700 dark:bg-blue-900/35 dark:text-blue-300">
                      <StarIcon weight="fill" aria-hidden="true" className="size-2.5" />
                      {trUi("Pick #{rank}", { rank: activeRank })}
                    </span>
                    {owned.has(pickedQuant.key) && <Badge>{trUi("Downloaded")}</Badge>}
                  </div>
                  {quantLine && (
                    <p className="mt-0.5 truncate text-xs text-slate-500">{quantLine}</p>
                  )}
                </div>
                <div className="shrink-0 text-right tabular-nums">
                  <p className="text-[13px] font-medium">
                    {pickedQuant.fits && pickedQuant.speed !== null ? formatEstSpeed(pickedQuant.speed, trUi) : fitLabel(pickedQuant, trUi)}
                  </p>
                  <p className="text-xs text-slate-500">{pickedQuant.phrase ?? formatStorageSize(pickedQuant.sizeBytes)}</p>
                </div>
              </div>

              <div className="border-t border-slate-200 bg-slate-50/60 px-4 py-4 dark:border-slate-750 dark:bg-slate-900/40">
                <QuantLadder
                  quants={picked.quants}
                  selected={pickedQuant.key}
                  recommended={picked.recommended}
                  owned={owned}
                  limit={picked.contextLimit}
                  onSelect={selection.chooseQuant}
                />
                {pickedQuant.fits && (
                  <div className="mt-3.5">
                    <PlacementBar quant={pickedQuant} />
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className={cn(cardClass, "px-5 py-6 text-center")}>
              <p className="text-[13px] text-slate-600 dark:text-slate-400">
                {trUi("No recommended model fits this computer yet.")}
              </p>
              <div className="mt-3">
                <Button variant="outline" size="sm" onClick={onExploreHuggingFace ?? onFinish}>
                  <HuggingFaceLogo className="size-3.5" />
                  {trUi("Explore Hugging Face")}
                  <ArrowRightIcon className="size-3.5" />
                </Button>
              </div>
            </div>
          )}

          {!measuring && (
            <div className="mt-3 flex items-center justify-end">
              <label className="flex shrink-0 cursor-pointer items-center gap-2 whitespace-nowrap text-xs text-slate-500 hover:text-slate-700 dark:text-slate-400 dark:hover:text-slate-300">
                <input type="checkbox" checked={usOnly} onChange={event => setUsOnly(event.target.checked)} className="accent-blue-600" />
                {trUi("Only models from US developers")}
              </label>
            </div>
          )}
        </section>
      </div>

      <div className="flex items-center justify-between gap-4 border-t border-slate-200 px-6 py-4 dark:border-slate-750">
        <div className="min-w-0 flex-1">{storage}</div>
        <div className="flex shrink-0 items-center gap-3">
          {measuring ? (
            <Button disabled><DownloadSimpleIcon />{trUi("Download")}</Button>
          ) : picked && pickedQuant && owned.has(pickedQuant.key) ? (
            <Button onClick={() => onUse(pickedQuant)}>{trUi("Start chatting")}</Button>
          ) : picked && pickedQuant ? (
            <>
              {downloadContents(picked, pickedQuant, trUi) && (
                <span className="text-xs text-slate-500">{downloadContents(picked, pickedQuant, trUi)}</span>
              )}
              <Button disabled={!pickedQuant.fits || pickedQuant.missingDiskBytes > 0} onClick={() => onDownload(picked, pickedQuant)}>
                <DownloadSimpleIcon />
                {trUi("Download")}{" "}{formatStorageSize(pickedQuant.downloadBytes)}
              </Button>
            </>
          ) : (
            <Button onClick={onFinish}>{trUi("Continue")}</Button>
          )}
        </div>
      </div>
    </>
}

/** First run, in a modal over the app: one clean hero pick with inline 1·2·3 switcher and clear header exits. */
export function Onboarding(props: OnboardingProps) {
  const body = useRef<HTMLDivElement>(null)
  return <Dialog open onOpenChange={open => { if (!open) props.onFinish() }} disablePointerDismissal>
    <DialogContent showCloseButton={false} initialFocus={body} className="flex max-h-[90vh] flex-col gap-0 overflow-hidden p-0 sm:max-w-4xl">
      <OnboardingSurface {...props} bodyRef={body} inDialog />
    </DialogContent>
  </Dialog>
}
