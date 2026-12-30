import { useUiText, translateUi, sharedUiText, type UiTranslator } from "../../i18n/draft"
import { useState, type ReactNode } from "react"
import { Button } from "../ui/button"
import { Skeleton } from "../ui/skeleton"
import { ActionTooltip } from "../ui/tooltip"
import { Switch } from "../ui/switch"
import { ArrowSquareOutIcon, CaretDownIcon, CheckIcon, CircleNotchIcon, CubeIcon, DesktopTowerIcon, DownloadSimpleIcon, GraphicsCardIcon, HardDrivesIcon, InfoIcon, LaptopIcon, LightningIcon, MemoryIcon, MonitorIcon, SlidersHorizontalIcon, WarningCircleIcon } from "@phosphor-icons/react"
import { formatContext, formatMemoryCapacity, formatStorageSize } from "@magnitudedev/client-common"
import { cn } from "@/lib/utils"
import { ErrorNotice } from "../error-notice"
import { modelLabs, type ModelLab } from "../model-logo"
import type { GpuInterconnect, MachineGpu, MachineView, PlacementTier, QuantView } from "./view"

export const cardClass = "rounded-xl border border-slate-200 bg-white dark:border-slate-750 dark:bg-slate-850"

export const formatSpeed = (speed: number) => speed < 1 ? "<1 tok/s" : `${Math.round(speed)} tok/s`

export const formatEstSpeed = (speed: number, trUi: UiTranslator = (source, params) => translateUi("en", source, params)) => trUi("Est. {speed}", { speed: formatSpeed(speed) })

export const formatDownloads = (count: number): string => {
  if (count >= 1_000_000) {
    const value = count / 1_000_000
    return `${value >= 100 ? Math.round(value) : value.toFixed(1).replace(/\.0$/, "")}M`
  }
  if (count >= 1_000) {
    const value = count / 1_000
    return `${value >= 100 ? Math.round(value) : value.toFixed(1).replace(/\.0$/, "")}K`
  }
  return `${count}`
}

export function DownloadsCount({ count }: { count: number }) {
  const trUi = useUiText()
  return <span title={trUi("{count} downloads on Hugging Face in the last 30 days", { count: count.toLocaleString() })} className="inline-flex items-center gap-0.5 whitespace-nowrap tabular-nums">
    <DownloadSimpleIcon aria-hidden="true" className="size-3 shrink-0" />
    {formatDownloads(count)}{" "}{trUi("/ mo")}
  </span>
}

export const bitWidthLabel = (bits: number): string | null => bits > 0 ? `${bits}-bit` : null

export const quantSource = (quant: Pick<QuantView, "publisher" | "name">) => quant.publisher ? `${quant.publisher} ${quant.name}` : quant.name

export function LabMark({ lab, className = "size-8" }: { lab: ModelLab | undefined; className?: string }) {
  return <span className={cn("flex shrink-0 items-center justify-center", className)}>
    {lab ? <img src={lab.src} alt="" className={cn("size-full object-contain", lab.theme)} /> : <CubeIcon className="size-full text-slate-400" />}
  </span>
}

export const labByName = (name: string | null) => name === null ? undefined : modelLabs.find(lab => lab.name === name)

/** What to say for a quant with no speed yet: measuring, or its assessment outcome. */
export const fitLabel = (quant: QuantView, trUi: UiTranslator = (source, params) => translateUi("en", source, params)) => {
  if (quant.measuring) return trUi("Measuring…")
  switch (quant.assessmentStatus) {
    case "Fits": return trUi("Speed unavailable")
    case "DoesNotFit": return trUi("Doesn’t fit")
    case "Unsupported": return trUi("Unsupported")
    case "Unassessed": return trUi("Not assessed")
  }
}

/** An estimate, so it stays small and muted. */
export function Speed({ quant }: { quant: QuantView }) {
  const trUi = useUiText()
  if (!quant.fits || quant.speed === null) return <span className="text-xs text-slate-500">{fitLabel(quant, trUi)}</span>
  return <span title={trUi("Estimated decode speed in a long agent conversation.{detail}", { detail: quant.phrase ? " " + quant.phrase + "." : "" })} className="whitespace-nowrap text-xs tabular-nums text-slate-500">{formatEstSpeed(quant.speed, trUi)}</span>
}

/** Context, with a quiet icon + ActionTooltip when custom or limited by this machine. */
export function ContextText({ quant, limit, modelName }: { quant: QuantView; limit: number | null; modelName: string }) {
  const trUi = useUiText()
  if (quant.servedContext === null) return null
  if (quant.customContext != null) {
    const tooltip = limit !== null && quant.servedContext < limit
      ? `Set to ${formatContext(quant.servedContext)} context. Supports up to ${formatContext(limit)}.`
      : `Set to ${formatContext(quant.servedContext)} context.`
    return (
      <ActionTooltip
        label={tooltip}
        trigger={
          <span data-context-tip="custom" className="inline-flex items-center gap-1 whitespace-nowrap">
            {formatContext(quant.servedContext)}{" "}{trUi("context")}
            <SlidersHorizontalIcon aria-hidden="true" className="size-3 text-slate-400 dark:text-slate-500" />
          </span>
        }
      />
    )
  }
  if (limit !== null && quant.servedContext < limit) {
    const tooltip = `${formatContext(quant.servedContext)} is the largest context that fits on this computer. ${modelName} supports up to ${formatContext(limit)}.`
    return (
      <ActionTooltip
        label={tooltip}
        trigger={
          <span data-context-tip="hardware-limited" className="inline-flex items-center gap-1 whitespace-nowrap">
            {formatContext(quant.servedContext)}{" "}{trUi("context")}
            <WarningCircleIcon aria-hidden="true" className="size-3 text-orange-600 dark:text-orange-400" />
          </span>
        }
      />
    )
  }
  return <span className="whitespace-nowrap">{formatContext(quant.servedContext)}{" "}{trUi("context")}</span>
}

/** A repository's page on Hugging Face as an icon alone, beside a name that does something else when clicked. */
export function RepositoryIconLink({ repository }: { repository: string }) {
  const trUi = useUiText()
  return <a href={`https://huggingface.co/${repository}`} target="_blank" rel="noreferrer" title={repository} aria-label={trUi("Open {repository} on Hugging Face", { repository })}
    className="relative z-10 inline-flex shrink-0 items-center rounded p-0.5 hover:text-blue-700 focus-visible:outline-2 focus-visible:outline-blue-500 dark:hover:text-blue-400">
    <ArrowSquareOutIcon className="size-3" />
  </a>
}

export function RepositoryLink({ repository, children }: { repository: string; children?: ReactNode }) {
  return <a href={`https://huggingface.co/${repository}`} target="_blank" rel="noreferrer" title={repository} onClick={event => event.stopPropagation()}
    className="inline-flex min-w-0 items-center gap-0.5 hover:text-blue-700 hover:underline dark:hover:text-blue-400">
    <span className="truncate">{children ?? repository}</span><ArrowSquareOutIcon className="size-3 shrink-0" />
  </a>
}

const tierColor: Record<PlacementTier["kind"], string> = {
  Device: "bg-blue-600 dark:bg-blue-400",
  Unified: "bg-blue-600 dark:bg-blue-400",
  Host: "bg-blue-300 dark:bg-blue-700",
  Disk: "bg-slate-300 dark:bg-slate-600",
  Lookup: "border border-dashed border-slate-400 dark:border-slate-500",
}
const tierHoverColor: Record<PlacementTier["kind"], string> = {
  Device: "bg-blue-500 ring-2 ring-blue-400/40 dark:bg-blue-300",
  Unified: "bg-blue-500 ring-2 ring-blue-400/40 dark:bg-blue-300",
  Host: "bg-blue-400 ring-2 ring-blue-400/35 dark:bg-blue-500",
  Disk: "bg-slate-400 ring-2 ring-slate-300/30 dark:bg-slate-450",
  Lookup: "border border-dashed border-slate-300 bg-slate-200/70 ring-2 ring-slate-400/25 dark:border-slate-300 dark:bg-slate-700/60",
}
const tierDotColor: Record<PlacementTier["kind"], string> = {
  Device: "bg-blue-600 dark:bg-blue-400",
  Unified: "bg-blue-600 dark:bg-blue-400",
  Host: "bg-blue-300 dark:bg-blue-700",
  Disk: "bg-slate-300 dark:bg-slate-500",
  Lookup: "border border-dashed border-slate-400",
}
const tierPhrase: Record<PlacementTier["kind"], string> = {
  Device: "held in GPU",
  Unified: "held in memory",
  Host: "held in RAM",
  Disk: "streamed from SSD",
  Lookup: "lookup table on SSD",
}
const tierHint: Partial<Record<PlacementTier["kind"], string>> = {
  Lookup: "Kept on SSD to save memory. Each token reads only a tiny part of it, so it barely affects speed.",
}

/**
 * Compact proportional placement bar for summary cards: hovering any segment subtly lifts and
 * highlights it, dims sibling segments, and reveals a tooltip with exact bytes and tier phrase.
 */
export function InteractiveMiniPlacementBar({
  tiers,
  gpuCount,
  className,
}: {
  tiers: readonly PlacementTier[]
  gpuCount?: number | undefined
  className?: string
}) {
  const [hovered, setHovered] = useState<PlacementTier["kind"] | null>(null)
  const nonZero = tiers.filter(tier => tier.bytes > 0)
  const total = nonZero.reduce((sum, tier) => sum + tier.bytes, 0)
  if (total === 0) return null
  const multiGpu = (gpuCount ?? 1) > 1
  const phraseFor = (kind: PlacementTier["kind"]) =>
    kind === "Device" && multiGpu ? `held across ${gpuCount} GPUs` : tierPhrase[kind]

  return (
    <span
      className={cn("relative flex w-full items-center gap-0.5 py-1", className)}
      onMouseLeave={() => setHovered(null)}
    >
      {nonZero.map((tier, index) => {
        const isHovered = hovered === tier.kind
        const dimmed = hovered !== null && !isHovered
        const widthPct = (tier.bytes / total) * 100
        const alignClass = nonZero.length === 1
          ? "left-1/2 -translate-x-1/2"
          : index === 0
            ? "left-0"
            : index === nonZero.length - 1
              ? "right-0"
              : "left-1/2 -translate-x-1/2"
        return (
          <span
            key={tier.kind}
            data-placement-segment={tier.kind}
            style={{ width: `${widthPct}%` }}
            onMouseEnter={() => setHovered(tier.kind)}
            className="relative flex min-w-2 cursor-pointer items-center py-1"
          >
            <span
              className={cn(
                "block h-1.5 w-full rounded-full transition-all duration-150",
                isHovered ? tierHoverColor[tier.kind] : tierColor[tier.kind],
                isHovered && "scale-y-125",
                dimmed && "opacity-40",
              )}
            />
            {isHovered && (
              <span
                role="tooltip"
                className={cn(
                  "pointer-events-none absolute bottom-full z-30 mb-1.5 whitespace-nowrap rounded-md border border-slate-200 bg-slate-900 px-2.5 py-1 text-[11px] font-medium text-slate-100 shadow-lg dark:border-slate-700 dark:bg-slate-925",
                  alignClass,
                )}
              >
                <span className="inline-flex items-center gap-1.5 tabular-nums">
                  <span className={cn("size-2 shrink-0 rounded-full", tierDotColor[tier.kind])} />
                  <span>{formatStorageSize(tier.bytes)}</span>
                  <span className="font-normal text-slate-400">{phraseFor(tier.kind)}</span>
                </span>
              </span>
            )}
          </span>
        )
      })}
    </span>
  )
}

/** Subtle numeric rank badge (`1`, `2`, `3`) for Magnitude Picks. */
export function RankBadge({ rank, active = false }: { rank: number; active?: boolean }) {
  return (
    <span
      className={cn(
        "inline-flex size-5 shrink-0 items-center justify-center rounded-md font-mono text-[11px] font-semibold tabular-nums",
        active
          ? "bg-blue-600 text-white dark:bg-blue-500/30 dark:text-blue-300"
          : "bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300",
      )}
    >
      {rank}
    </span>
  )
}

/**
 * How a quant runs: what stays in fast memory, what streams from the next tier while it runs, and a lookup table
 * kept on disk to save memory, where each token reads only a few rows.
 */
export function PlacementBar({ quant }: { quant: QuantView }) {
  const trUi = useUiText()
  const tiers = quant.placement.filter(tier => tier.bytes > 0)
  const total = tiers.reduce((sum, tier) => sum + tier.bytes, 0)
  if (total === 0) return null
  const bits = bitWidthLabel(quant.bits)
  const multiGpu = (quant.gpuCount ?? 1) > 1
  const devicePhrase = (kind: PlacementTier["kind"]) => {
    if (kind !== "Device") return tierPhrase[kind]
    if (multiGpu) return `held across ${quant.gpuCount} GPUs`
    return quant.singleGpuReason ? "held in GPU 1" : tierPhrase[kind]
  }
  const deviceHint = (kind: PlacementTier["kind"]): ReactNode | undefined => {
    if (kind === "Lookup") return tierHint.Lookup
    if (kind !== "Device") return undefined
    if (multiGpu && quant.gpuSplits && quant.gpuSplits.length > 1) {
      const equal = quant.gpuSplits.every(slice => slice.percent === quant.gpuSplits![0]!.percent)
      if (equal) return `Split evenly across ${quant.gpuSplits.length} GPUs (${formatStorageSize(quant.gpuSplits[0]!.bytes)} each).`
      return <span className="flex flex-col gap-0.5 tabular-nums">
        {quant.gpuSplits.map(slice => <span key={slice.label}>{slice.label}: {formatStorageSize(slice.bytes)} ({slice.percent}%)</span>)}
      </span>
    }
    if (!multiGpu && quant.singleGpuReason) return quant.singleGpuReason
    return undefined
  }
  const deviceHintLabel = (kind: PlacementTier["kind"]): string | undefined => {
    if (kind === "Lookup") return tierHint.Lookup
    if (kind !== "Device") return undefined
    if (multiGpu && quant.gpuSplits && quant.gpuSplits.length > 1) {
      const equal = quant.gpuSplits.every(slice => slice.percent === quant.gpuSplits![0]!.percent)
      if (equal) return `Split evenly across ${quant.gpuSplits.length} GPUs (${formatStorageSize(quant.gpuSplits[0]!.bytes)} each).`
      return quant.gpuSplits.map(slice => `${slice.label}: ${formatStorageSize(slice.bytes)} (${slice.percent}%)`).join(" · ")
    }
    if (!multiGpu && quant.singleGpuReason) return quant.singleGpuReason
    return undefined
  }
  return <div>
    <p className="mb-2 text-xs font-medium text-slate-700 dark:text-slate-300">{bits ? trUi("How {bits} runs on your machine", { bits }) : trUi("How this model runs on your machine")}</p>
    <div className="flex gap-0.5">
      {tiers.map(tier => <div key={tier.kind} className={cn("h-2 min-w-1 rounded-full", tierColor[tier.kind])} style={{ width: `${tier.bytes / total * 100}%` }} />)}
    </div>
    <p className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-[11px] text-slate-500">
      {tiers.map(tier => {
        const hint = deviceHint(tier.kind)
        const hintText = deviceHintLabel(tier.kind)
        return <span key={tier.kind} className="inline-flex items-center gap-1.5 whitespace-nowrap">
          <span className={cn("size-2 rounded-full", tierColor[tier.kind], "border-solid")} />
          <span className="font-medium text-slate-700 dark:text-slate-300">{formatStorageSize(tier.bytes)}</span>{devicePhrase(tier.kind)}
          {hint && hintText && <ActionTooltip
            label={hint}
            side="bottom"
            align="start"
            trigger={<button type="button" aria-label={hintText} className="inline-flex rounded-sm text-slate-400 hover:text-slate-600 focus-visible:outline-2 focus-visible:outline-blue-500 dark:text-slate-500 dark:hover:text-slate-300"><InfoIcon aria-hidden="true" className="size-3" /></button>}
          />}
        </span>
      })}
    </p>
  </div>
}

const MAX_LADDER_RUNGS = 4

/**
 * At most `max` rungs around the recommended choice (up to two faster below it and one smarter above, since anything
 * above the pick is already below the speed target), keeping any owned or currently selected rung in view.
 */
export function visibleLadderRungs(
  quants: readonly QuantView[],
  recommended: string | null,
  owned: ReadonlySet<string>,
  selected: string | null = null,
  max = MAX_LADDER_RUNGS,
): readonly QuantView[] {
  if (quants.length <= max) return quants
  const recommendedIndex = recommended === null ? -1 : quants.findIndex(quant => quant.key === recommended)
  const center = recommendedIndex === -1 ? 0 : recommendedIndex
  const start = Math.max(0, Math.min(center - 2, quants.length - max))
  const picked = new Set(Array.from({ length: max }, (_, offset) => start + offset))
  const pinned = new Set<number>([center])
  const selectedIndex = selected === null ? -1 : quants.findIndex(quant => quant.key === selected)
  if (selectedIndex !== -1) pinned.add(selectedIndex)
  quants.forEach((quant, index) => { if (owned.has(quant.key) || Boolean(quant.onThisComputer)) pinned.add(index) })
  for (const mustKeep of pinned) {
    if (picked.has(mustKeep)) continue
    let drop: number | null = null
    for (const candidate of picked) {
      if (pinned.has(candidate)) continue
      if (drop === null) { drop = candidate; continue }
      const candidateDistance = Math.abs(candidate - center)
      const dropDistance = Math.abs(drop - center)
      if (candidateDistance > dropDistance || (candidateDistance === dropDistance && candidate > drop)) drop = candidate
    }
    if (drop === null) break
    picked.delete(drop)
    picked.add(mustKeep)
  }
  return [...picked].sort((left, right) => left - right).map(index => quants[index]!)
}

/** Rungs side by side, smallest to largest: at most four around the pick, with bits, source, speed and size. */
export function QuantLadder({ quants, selected, recommended, owned, limit, onSelect }: {
  quants: readonly QuantView[]; selected: string | null; recommended: string | null; owned: ReadonlySet<string>; limit: number | null; onSelect: (key: string) => void
}) {
  const trUi = useUiText()
  const visible = visibleLadderRungs(quants, recommended, owned, selected)
  return <div className="grid gap-2" style={{ gridTemplateColumns: `repeat(${visible.length}, minmax(0, 1fr))` }}>
    {visible.map(quant => {
      const active = selected === quant.key
      const noRoom = quant.missingDiskBytes > 0
      const tightOnly = !quant.fits && !quant.measuring && quant.tightFitContext != null
      const selectable = (quant.fits || tightOnly) && !quant.measuring && !noRoom
      const metric = noRoom
        ? `Needs ${formatStorageSize(quant.missingDiskBytes)} more disk`
        : quant.measuring
          ? <span aria-label={trUi("Measuring")} title={trUi("Measuring speed on this computer")} className="inline-flex items-center gap-1.5 text-slate-400 dark:text-slate-500"><CircleNotchIcon className="size-3.5 motion-safe:animate-spin" /></span>
          : quant.fits && quant.speed !== null
            ? formatEstSpeed(quant.speed, trUi)
            : tightOnly && quant.tightFitContext!.speed !== null
              ? formatEstSpeed(quant.tightFitContext!.speed, trUi)
              : fitLabel(quant, trUi)
      return <button key={quant.key} type="button" disabled={!selectable} onClick={() => onSelect(quant.key)} title={quant.quality ?? undefined}
        className={cn("flex min-w-0 flex-col items-start rounded-lg border px-3 py-2.5 text-left", (!selectable && !quant.measuring) && "opacity-40", active ? "border-blue-600 bg-blue-50/60 ring-1 ring-blue-600/30 dark:border-blue-400 dark:bg-slate-800" : "border-slate-200 bg-white hover:border-slate-300 dark:border-slate-750 dark:bg-slate-850")}>
        <span className="flex w-full items-center justify-between gap-1 whitespace-nowrap text-[13px] font-medium"><span>{bitWidthLabel(quant.bits) ?? quant.name}</span>
          {owned.has(quant.key) || Boolean(quant.onThisComputer) ? <Badge>{trUi("Downloaded")}</Badge> : recommended === quant.key && <Badge tone="blue">{trUi("Best")}</Badge>}</span>
        <span className="w-full truncate text-[11px] text-slate-500">{quantSource(quant)}</span>
        {tightOnly ? (
          <span className="w-full truncate text-[11px] text-slate-500">{trUi("Fits at {context}", { context: formatContext(quant.tightFitContext!.tokens) })}</span>
        ) : quant.fits && quant.servedContext !== null && limit !== null && quant.servedContext < limit && (
          <span className="w-full truncate text-[11px] text-slate-500">{formatContext(quant.servedContext)}{" "}{trUi("context")}</span>
        )}
        <span className="mt-2.5 flex w-full items-baseline justify-between gap-2 tabular-nums">
          <span className={cn("whitespace-nowrap text-[13px] font-medium", (quant.measuring || noRoom) && "font-normal text-slate-500", noRoom && "truncate text-[11px]")}>{metric}</span>
          <span className="whitespace-nowrap text-xs text-slate-500">{formatStorageSize(quant.sizeBytes)}</span>
        </span>
      </button>
    })}
  </div>
}

/** Quants from different publishers, one row each in the order given: bits, publisher and quant name, then speed and size. */
export function QuantList({ quants, selected, recommended, owned, onSelect }: {
  quants: readonly QuantView[]; selected: string | null; recommended: string | null; owned: ReadonlySet<string>; onSelect: (key: string) => void
}) {
  const trUi = useUiText()
  return <div className="divide-y divide-slate-200 overflow-hidden rounded-lg border border-slate-200 bg-white dark:divide-slate-750 dark:border-slate-750 dark:bg-slate-850">
    {quants.map(quant => {
      const active = selected === quant.key
      const bits = bitWidthLabel(quant.bits)
      const source = quantSource(quant)
      const tightOnly = !quant.fits && !quant.measuring && quant.tightFitContext != null
      const selectable = (quant.fits || tightOnly) && !quant.measuring
      // The whole row chooses the size, from a button laid over it; only the icon beside the name opens Hugging Face.
      return <div key={quant.key} className={cn("relative isolate grid w-full grid-cols-[52px_minmax(0,1fr)_auto_96px_64px] items-center gap-3 px-3 py-2 text-left text-[13px]", active ? "bg-blue-50/60 dark:bg-slate-800" : "hover:bg-slate-50 dark:hover:bg-slate-800/50", !selectable && !quant.measuring && "opacity-40")}>
        <button type="button" aria-label={bits ? `${bits} ${source}` : source} aria-pressed={active} disabled={!selectable} onClick={() => onSelect(quant.key)}
          className="absolute inset-0 cursor-pointer focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-blue-500 disabled:cursor-default" />
        <span className={cn("font-medium", active && "text-blue-700 dark:text-blue-400")}>{bits ?? "—"}</span>
        <span className="flex min-w-0 items-center gap-1 text-xs text-slate-500"><span className="truncate">{source}</span>{quant.repository && <RepositoryIconLink repository={quant.repository} />}</span>
        <span>
          {owned.has(quant.key) || Boolean(quant.onThisComputer) ? <Badge>{trUi("Downloaded")}</Badge>
            : recommended === quant.key ? <Badge tone="blue">{trUi("Best")}</Badge>
            : tightOnly && <Badge>{formatContext(quant.tightFitContext!.tokens)}{" "}{trUi("context")}</Badge>}
        </span>
        <span className="whitespace-nowrap text-right text-xs tabular-nums text-slate-700 dark:text-slate-300">
          {quant.fits && quant.speed !== null
            ? formatEstSpeed(quant.speed, trUi)
            : tightOnly && quant.tightFitContext!.speed !== null
              ? formatEstSpeed(quant.tightFitContext!.speed, trUi)
              : fitLabel(quant, trUi)}
        </span>
        <span className="whitespace-nowrap text-right text-xs tabular-nums text-slate-500">{formatStorageSize(quant.sizeBytes)}</span>
      </div>
    })}
  </div>
}

export function Badge({ children, tone = "slate" }: { children: ReactNode; tone?: "slate" | "blue" | "amber" }) {
  const tones = {
    slate: "bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300",
    blue: "bg-blue-50 text-blue-700 dark:bg-slate-800 dark:text-blue-400",
    amber: "border border-orange-300 text-orange-700 dark:bg-slate-800 dark:text-orange-300",
  }
  return <span className={cn("inline-flex items-center gap-1 whitespace-nowrap rounded px-1.5 py-0.5 text-[11px] font-medium leading-4", tones[tone])}>{children}</span>
}

export function Section({ title, aside, children, className = "mt-8" }: { title: ReactNode; aside?: ReactNode; children: ReactNode; className?: string }) {
  return <section className={className}>
    <div className="mb-3 flex min-h-7 items-center justify-between gap-3">
      <h2 className="font-heading text-sm font-semibold text-slate-900 dark:text-slate-100">{title}</h2>
      {aside && <span className="flex items-center gap-3 text-xs text-slate-500">{aside}</span>}
    </div>
    {children}
  </section>
}

/** The machine's photo: a placeholder until it has loaded, and nothing if it can't load. */
function MachinePhoto({ photo }: { photo: NonNullable<MachineView["photo"]> }) {
  const [state, setState] = useState<"loading" | "loaded" | "failed">("loading")
  const frame = photo.framing
  if (!frame || state === "failed") return null
  return <div className="relative aspect-[4/3] w-16 shrink-0">
    {state === "loading" && <Skeleton className="absolute inset-0" />}
    <svg role="img" aria-label={photo.subject} viewBox={`${frame.x} ${frame.y} ${frame.width} ${frame.height}`} className={cn("h-full w-full", state === "loading" && "invisible")} preserveAspectRatio="xMidYMid meet">
      <image href={photo.src} width={frame.sourceWidth} height={frame.sourceHeight} onLoad={() => setState("loaded")} onError={() => setState("failed")} />
    </svg>
  </div>
}

export const interconnectLabel = (interconnect: GpuInterconnect | null | undefined): string | null => {
  switch (interconnect) {
    case "nvlink": return "NVLink"
    case "pcie_p2p": return "PCIe P2P"
    case "pcie": return "PCIe"
    default: return null
  }
}

const activeMachineGpus = (machine: MachineView): readonly MachineGpu[] => {
  if (machine.gpus.length === 0) return []
  const explicit = machine.gpus.some(gpu => gpu.active !== undefined)
  if (explicit) {
    const active = machine.gpus.filter(gpu => gpu.active)
    return active.length > 0 ? active : [machine.gpus[machine.servingGpu] ?? machine.gpus[0]!]
  }
  const single = machine.gpus[machine.servingGpu]
  return single ? [single] : machine.gpus
}

const shortGpuName = (name: string) => name.replace(/^NVIDIA\s+GeForce\s+/i, "").replace(/^AMD\s+Radeon\s+/i, "")

const formatMultiGpuLine = (machine: MachineView, active: readonly MachineGpu[]): string => {
  const link = active.length > 1 ? interconnectLabel(machine.interconnect) : null
  const withLink = (base: string) => link ? `${base} · ${link}` : base
  if (active.length === 1) {
    const only = active[0]!
    const idx = machine.gpus.indexOf(only)
    return `${only.name} · GPU ${idx + 1} of ${machine.gpus.length}`
  }
  const allSame = active.every(gpu => gpu.name === active[0]!.name && gpu.memoryBytes === active[0]!.memoryBytes)
  if (allSame) {
    return withLink(`${active.length}× ${shortGpuName(active[0]!.name)} · ${formatMemoryCapacity(active[0]!.memoryBytes)} each`)
  }
  return withLink(active.map(gpu => `${shortGpuName(gpu.name)} (${formatMemoryCapacity(gpu.memoryBytes)})`).join(" + "))
}

export interface MachineGpuPickerProps {
  readonly mode: "automatic" | "custom"
  readonly onModeChange: (mode: "automatic" | "custom") => void
  readonly onToggleGpu: (gpuId: string, enabled: boolean) => void
  readonly pending?: boolean
  readonly error?: string | null
  readonly defaultExpanded?: boolean
}

export interface MachineMemoryLimitDomain {
  readonly domainId: string
  readonly kind: "UnifiedMemory" | "System" | "PhysicalDevice"
  readonly label: string
  readonly shortLabel: string
  readonly systemLabel: string
  readonly totalGb: number
  readonly minGb: number
  readonly maxGb: number
  readonly stepGb: number
  readonly autoMaxGb: number
  readonly tightHeadroomGb: number
  readonly active: boolean
  readonly isCustom: boolean
  readonly configuredMaxGb: number
  readonly leftForSystemGb: number
  readonly gpuIndex?: number
  readonly gpuDeviceId?: string
  readonly sharePercent?: number
}

export interface MachineMemoryLimitsProps {
  readonly severalGpus: boolean
  readonly disclosureLabel: string
  readonly collapsedSummary: string
  readonly customized: boolean
  readonly domains: readonly MachineMemoryLimitDomain[]
  readonly isDirty: boolean
  readonly pending: boolean
  readonly justSaved: boolean
  readonly error: string | null
  readonly loadedModelName: string | null
  readonly defaultExpanded?: boolean
  readonly onToggleGpu: (gpuDeviceId: string, enabled: boolean) => void
  readonly onChangeMaxGb: (domainId: string, nextGb: number | null) => void
  readonly onResetToAuto: () => void
  readonly onCancelDraft: () => void
  readonly onApply: () => void
}

function MemoryLimitSliderRow({
  domain,
  showGpuToggle,
  disableGpuToggle,
  disabled,
  onToggleGpu,
  onChangeMaxGb,
}: {
  readonly domain: MachineMemoryLimitDomain
  readonly showGpuToggle: boolean
  readonly disableGpuToggle: boolean
  readonly disabled: boolean
  readonly onToggleGpu?: (enabled: boolean) => void
  readonly onChangeMaxGb: (next: number | null) => void
}) {
  const trUi = useUiText()
  const DomainIcon = domain.kind === "PhysicalDevice" ? GraphicsCardIcon : MemoryIcon
  const domainLabel = domain.kind === "PhysicalDevice" ? domain.shortLabel : trUi(domain.kind === "UnifiedMemory" ? "Unified memory" : "System RAM")
  const systemLabel = domain.kind === "PhysicalDevice" ? trUi("display & system") : trUi("{os} & other apps", { os: domain.systemLabel.replace(/ & other apps$/, "") })
  const rangeSpan = domain.maxGb - domain.minGb
  const fillPct = rangeSpan > 0
    ? Math.max(0, Math.min(100, ((domain.configuredMaxGb - domain.minGb) / rangeSpan) * 100))
    : 100
  const autoPct = rangeSpan > 0
    ? Math.max(0, Math.min(100, ((domain.autoMaxGb - domain.minGb) / rangeSpan) * 100))
    : 100
  const tightHeadroom = domain.isCustom && domain.leftForSystemGb < domain.tightHeadroomGb

  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-2">
          <DomainIcon
            className={cn(
              "size-3.5 shrink-0",
              domain.active ? "text-slate-400 dark:text-slate-500" : "text-slate-300 dark:text-slate-600",
            )}
          />
          <span
            className={cn(
              "truncate text-[13px] font-medium",
              domain.active ? "text-slate-800 dark:text-slate-200" : "text-slate-400 dark:text-slate-500",
            )}
          >
            {domainLabel}
          </span>
          {domain.active && domain.sharePercent !== undefined && (
            <span className="shrink-0 text-xs tabular-nums text-slate-400 dark:text-slate-500">
              · {trUi("{percent}% share", { percent: domain.sharePercent })}
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-3">
          {domain.active ? (
            <span className="text-xs tabular-nums">
              {domain.isCustom ? (
                <>
                  <strong className="font-semibold text-slate-900 dark:text-slate-100">
                    {domain.configuredMaxGb}{" "}{trUi("GB")}
                  </strong>
                  <span className="text-slate-400 dark:text-slate-500">{trUi(" of {size} GB", { size: domain.totalGb })}</span>
                </>
              ) : (
                <>
                  <span className="font-medium text-slate-600 dark:text-slate-300">{trUi("Auto")}</span>
                  <span className="text-slate-400 dark:text-slate-500">
                    {trUi(" · up to {size} GB", { size: domain.autoMaxGb })}
                  </span>
                </>
              )}
            </span>
          ) : (
            <span className="text-xs text-slate-400 dark:text-slate-500">{trUi("Off")}</span>
          )}

          {showGpuToggle && onToggleGpu && (
            <Switch
              aria-label={trUi("Use {domain}", { domain: domainLabel })}
              checked={domain.active}
              disabled={disabled || disableGpuToggle}
              onCheckedChange={onToggleGpu}
            />
          )}
        </div>
      </div>

      {domain.active && (
        <div className="pl-5.5">
          <div className="relative flex h-5 items-center">
            <div className="pointer-events-none absolute inset-x-0 h-1 rounded-full bg-slate-200 dark:bg-slate-750">
              <div
                className={cn(
                  "h-full rounded-full transition-[width] duration-75",
                  domain.isCustom
                    ? "bg-blue-600 dark:bg-blue-400"
                    : "bg-slate-400 dark:bg-slate-500",
                )}
                style={{ width: `${fillPct}%` }}
              />
              <span
                aria-hidden="true"
                className="absolute top-1/2 h-2.5 w-px -translate-x-1/2 -translate-y-1/2 bg-slate-400/75 dark:bg-slate-500/80"
                style={{ left: `${autoPct}%` }}
              />
            </div>
            <input
              type="range"
              aria-label={trUi("Maximum {domain} for Magnitude", { domain: domainLabel })}
              min={domain.minGb}
              max={domain.maxGb}
              step={domain.stepGb}
              disabled={disabled}
              value={Math.max(domain.minGb, Math.min(domain.maxGb, domain.configuredMaxGb))}
              onChange={event => {
                const next = Number(event.target.value)
                onChangeMaxGb(next === domain.autoMaxGb ? null : next)
              }}
              className="settings-limit-slider"
            />
          </div>

          <div className="flex items-center justify-between gap-2 text-[11px] tabular-nums">
            <span
              className={
                tightHeadroom
                  ? "text-orange-700 dark:text-orange-300"
                  : "text-slate-500 dark:text-slate-400"
              }
            >
              {tightHeadroom
                ? trUi("Only {size} GB left for {system} — may cause slowdown", { size: domain.leftForSystemGb, system: systemLabel })
                : trUi("{size} GB left for {system}", { size: domain.leftForSystemGb, system: systemLabel })}
            </span>
            {domain.isCustom && (
              <button
                type="button"
                disabled={disabled}
                onClick={() => onChangeMaxGb(null)}
                className="cursor-pointer text-[11px] font-medium text-slate-500 transition-colors hover:text-slate-800 focus-visible:outline-2 focus-visible:outline-blue-500 dark:text-slate-400 dark:hover:text-slate-200"
              >
                {trUi("Auto")}
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  )
}

/** Translate only trusted, generated memory summaries; never rewrite model names. */
export function localizeMemorySummary(source: string, trUi: UiTranslator): string {
  const reserve = /^Keep (.+) free$/.exec(source)
  if (reserve) return trUi("Keep {size} free", { size: reserve[1]! })
  return sharedUiText(trUi)(source)
}

/** Single-line summary of the machine for the Models page: name, memory tiers and free disk, separated by spacing. */
export function MachineStrip({ machine, formFactor }: { machine: MachineView; formFactor?: string }) {
  const trUi = useUiText()
  const active = activeMachineGpus(machine)
  const several = machine.gpus.length > 1
  const pooledBytes = active.reduce((sum, gpu) => sum + gpu.memoryBytes, 0)
  const DeviceIcon = formFactor === "Laptop" ? LaptopIcon : formFactor === "Server" ? HardDrivesIcon : formFactor === "Desktop" ? DesktopTowerIcon : MonitorIcon
  const gpuSpecLabel = active.length > 1
    ? trUi("{count} GPUs", { count: active.length })
    : several
      ? `GPU ${machine.gpus.indexOf(active[0]!) + 1}`
      : "GPU"
  const specs = [
    ...(machine.unifiedMemoryBytes !== null ? [{ icon: MemoryIcon, value: formatMemoryCapacity(machine.unifiedMemoryBytes), label: "memory" }] : []),
    ...(machine.unifiedMemoryBytes === null && active.length > 0 ? [{ icon: GraphicsCardIcon, value: formatMemoryCapacity(pooledBytes), label: gpuSpecLabel }] : []),
    ...(machine.unifiedMemoryBytes === null ? [{ icon: MemoryIcon, value: formatMemoryCapacity(machine.ramBytes), label: "RAM" }] : []),
    ...(machine.freeDiskBytes !== null ? [{ icon: HardDrivesIcon, value: formatStorageSize(machine.freeDiskBytes), label: "free disk" }] : []),
  ]
  const chipDetail = machine.chip && machine.chip !== machine.name ? machine.chip : null
  const subtitle = several
    ? active.length === machine.gpus.length
      ? null
      : trUi("{active} of {total} GPUs", { active: active.length, total: machine.gpus.length })
    : chipDetail
  return <div data-ui-region="your-machine" aria-label={trUi("Your machine: {machine}", { machine: machine.name })} className="mb-5 flex flex-wrap items-center gap-x-5 gap-y-1.5 text-xs text-slate-500">
    <span className="inline-flex min-w-0 items-center gap-1.5">
      <DeviceIcon aria-hidden="true" className="size-3.5 shrink-0 text-slate-400 dark:text-slate-500" />
      <span>{trUi("Your machine:")}</span>
      <span className="truncate font-medium text-slate-700 dark:text-slate-200">{machine.name}</span>
      {subtitle && <span className="truncate text-slate-500">{subtitle}</span>}
    </span>
    {specs.map(spec => <span key={spec.label} className="inline-flex items-center gap-1.5 whitespace-nowrap tabular-nums">
      <spec.icon aria-hidden="true" className="size-3.5 shrink-0 text-slate-400 dark:text-slate-500" />
      <span className="font-medium text-slate-700 dark:text-slate-200">{spec.value}</span>
      <span>{sharedUiText(trUi)(spec.label)}</span>
    </span>)}
  </div>
}

/** The machine everything is measured against: what it is and its numbers. */
export function MachineCard({
  machine,
  gpuPicker,
  memoryLimits,
}: {
  machine: MachineView
  gpuPicker?: MachineGpuPickerProps
  memoryLimits?: MachineMemoryLimitsProps
}) {
  const trUi = useUiText()
  const [drawerOpen, setDrawerOpen] = useState(
    memoryLimits?.defaultExpanded ?? gpuPicker?.defaultExpanded ?? false,
  )
  const active = activeMachineGpus(machine)
  const several = machine.gpus.length > 1
  const canManage = several && Boolean(gpuPicker) && !memoryLimits
  const pooledBytes = active.reduce((sum, gpu) => sum + gpu.memoryBytes, 0)
  const link = interconnectLabel(machine.interconnect)
  const chipDetail = machine.chip && machine.chip !== machine.name ? machine.chip : null
  const subtitle = several
    ? active.length === machine.gpus.length
      ? trUi("{count} GPUs", { count: machine.gpus.length })
      : trUi("{active} of {total} GPUs", { active: active.length, total: machine.gpus.length })
    : chipDetail
  const parts = [
    ...(machine.unifiedMemoryBytes !== null ? [{ icon: MemoryIcon, name: "Memory", value: formatMemoryCapacity(machine.unifiedMemoryBytes) }] : []),
    ...(machine.unifiedMemoryBytes === null && active.length > 0 ? [{ icon: GraphicsCardIcon, name: "GPU memory", value: formatMemoryCapacity(pooledBytes) }] : []),
    ...(machine.unifiedMemoryBytes === null ? [{ icon: MemoryIcon, name: "RAM", value: formatMemoryCapacity(machine.ramBytes) }] : []),
    ...(machine.freeDiskBytes !== null ? [{ icon: HardDrivesIcon, name: "Free disk", value: formatStorageSize(machine.freeDiskBytes) }] : []),
  ]
  const usable = machine.gpus.filter(gpu => !gpu.unavailableReason)
  const enabledCount = usable.filter(gpu => gpu.active !== false).length
  const heterogeneous = active.length > 1 && !active.every(
    gpu => gpu.name === active[0]!.name && gpu.memoryBytes === active[0]!.memoryBytes,
  )

  const singleGpuLine = !several && active.length === 1 ? active[0]!.name : null
  const gpuLine = several ? formatMultiGpuLine(machine, active) : singleGpuLine
  const pending = Boolean(gpuPicker?.pending)
  const pickerError = gpuPicker?.error ?? null
  const activeLimitGpuCount = memoryLimits
    ? memoryLimits.domains.filter(d => d.kind === "PhysicalDevice" && d.active).length
    : 0

  return <div className={cn(cardClass, "overflow-hidden")}>
    <div className="flex flex-wrap items-start justify-between gap-x-6 gap-y-3 px-5 py-4">
      <div className="flex min-w-52 flex-1 items-start gap-4">
        {machine.photo && <MachinePhoto photo={machine.photo} />}
        <div className="min-w-0 flex-1">
          <h2 className="font-heading text-base font-semibold leading-snug">{trUi("Your machine")}</h2>
          <p className="mt-1 truncate text-[13px] text-slate-700 dark:text-slate-300">
            {machine.name}
            {subtitle && <span className="text-slate-500"> · {subtitle}</span>}
          </p>
          {gpuLine && (
            <p className="mt-0.5 flex min-w-0 items-center gap-x-1.5 text-xs text-slate-500">
              <span className="min-w-0 truncate">{gpuLine}</span>
              {canManage && (
                <>
                  <span aria-hidden="true" className="shrink-0">·</span>
                  <button
                    type="button"
                    aria-expanded={drawerOpen}
                    onClick={() => setDrawerOpen(value => !value)}
                    className="inline-flex shrink-0 cursor-pointer items-center gap-0.5 whitespace-nowrap font-medium text-slate-700 transition-colors hover:text-slate-900 hover:underline underline-offset-2 focus-visible:outline-2 focus-visible:outline-blue-500 dark:text-slate-300 dark:hover:text-slate-100"
                  >
                    <span>{trUi("Manage")}</span>
                    <CaretDownIcon aria-hidden="true" className={cn("size-3 transition-transform", drawerOpen && "rotate-180")} />
                  </button>
                  {pending && (
                    <span role="status" aria-live="polite" className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap text-blue-600 dark:text-blue-400">
                      <CircleNotchIcon aria-hidden="true" className="size-3 shrink-0 motion-safe:animate-spin" />
                      <span>{trUi("Updating…")}</span>
                    </span>
                  )}
                </>
              )}
            </p>
          )}
        </div>
      </div>
      <div className={cn("grid shrink-0 items-start gap-6", parts.length >= 3 ? "grid-cols-3" : "grid-cols-2")}>
        {parts.map(part => <div key={part.name}>
          <p className="flex items-center gap-1.5 text-[11px] text-slate-500"><part.icon className="size-3.5" />{sharedUiText(trUi)(part.name)}</p>
          <p className="mt-0.5 font-heading text-[17px] font-semibold leading-tight tabular-nums">{part.value}</p>
        </div>)}
      </div>
    </div>
    {memoryLimits && (
      <>
        <button
          type="button"
          aria-expanded={drawerOpen}
          onClick={() => setDrawerOpen(value => !value)}
          className="flex w-full cursor-pointer items-center justify-between gap-4 border-t border-slate-200/80 px-5 py-2.5 text-left transition-colors hover:bg-slate-50/80 focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-blue-500 dark:border-slate-750/80 dark:hover:bg-slate-800/40"
        >
          <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
            {sharedUiText(trUi)(memoryLimits.disclosureLabel)}
          </span>
          <span className="inline-flex min-w-0 items-center gap-1.5 text-xs tabular-nums">
            <span
              className={cn(
                "truncate",
                memoryLimits.customized
                  ? "font-medium text-slate-700 dark:text-slate-200"
                  : "text-slate-400 dark:text-slate-500",
              )}
            >
              {localizeMemorySummary(memoryLimits.collapsedSummary, trUi)}
            </span>
            <CaretDownIcon
              aria-hidden="true"
              className={cn(
                "size-3 shrink-0 text-slate-400 transition-transform duration-150 dark:text-slate-500",
                drawerOpen && "rotate-180",
              )}
            />
          </span>
        </button>

        {!drawerOpen && memoryLimits.error && (
          <div className="border-t border-slate-200 px-5 py-3 dark:border-slate-750">
            <ErrorNotice title={trUi("Memory limits couldn’t be updated")} description={memoryLimits.error} />
          </div>
        )}

        {drawerOpen && (
          <div className="space-y-4 border-t border-slate-200/80 bg-slate-50/50 px-5 py-4 dark:border-slate-750/80 dark:bg-slate-900/25">
            {memoryLimits.error && (
              <ErrorNotice title={trUi("Memory limits couldn’t be updated")} description={memoryLimits.error} />
            )}

            <div className="flex items-center justify-between gap-2">
              <span className="text-xs text-slate-500 dark:text-slate-400">
                {trUi("Max memory Magnitude can use for models")}
              </span>
              {memoryLimits.customized ? (
                <button
                  type="button"
                  disabled={memoryLimits.pending}
                  onClick={memoryLimits.onResetToAuto}
                  className="cursor-pointer text-xs font-medium text-slate-500 transition-colors hover:text-slate-900 focus-visible:outline-2 focus-visible:outline-blue-500 dark:text-slate-400 dark:hover:text-slate-100"
                >
                  {trUi("Reset to Auto")}
                </button>
              ) : memoryLimits.justSaved ? (
                <span className="inline-flex items-center gap-1 text-xs font-medium text-green-600 dark:text-green-400">
                  <CheckIcon className="size-3.5" />
                  {trUi("Saved")}
                </span>
              ) : null}
            </div>

            <div className="space-y-4">
              {memoryLimits.domains.map(domain => {
                const isMultiGpuDevice = memoryLimits.severalGpus && domain.kind === "PhysicalDevice" && Boolean(domain.gpuDeviceId)
                const disableGpuToggle = domain.active && activeLimitGpuCount <= 1
                return (
                  <MemoryLimitSliderRow
                    key={domain.domainId}
                    domain={domain}
                    showGpuToggle={isMultiGpuDevice}
                    disableGpuToggle={disableGpuToggle}
                    disabled={memoryLimits.pending}
                    {...(isMultiGpuDevice && domain.gpuDeviceId
                      ? { onToggleGpu: next => memoryLimits.onToggleGpu(domain.gpuDeviceId!, next) }
                      : {})}
                    onChangeMaxGb={next => memoryLimits.onChangeMaxGb(domain.domainId, next)}
                  />
                )
              })}
            </div>

            {memoryLimits.isDirty && (
              <div className="flex flex-nowrap items-center justify-between gap-3 border-t border-slate-200/80 pt-3 dark:border-slate-750/80">
                <div
                  className="flex min-w-0 flex-1 items-center gap-1.5 text-xs"
                  title={
                    memoryLimits.loadedModelName
                      ? trUi("Applying new limits will stop {model}.", { model: memoryLimits.loadedModelName })
                      : trUi("Applies to the next loaded model.")
                  }
                >
                  {memoryLimits.loadedModelName ? (
                    <>
                      <WarningCircleIcon
                        aria-hidden="true"
                        className="size-3.5 shrink-0 text-orange-600 dark:text-orange-400"
                      />
                      <span className="min-w-0 truncate text-slate-600 dark:text-slate-300">
                        {trUi("Applying stops")}{" "}
                        <strong className="font-medium text-slate-900 dark:text-slate-100">
                          {memoryLimits.loadedModelName}
                        </strong>
                      </span>
                    </>
                  ) : (
                    <span className="min-w-0 truncate text-slate-500 dark:text-slate-400">
                      {trUi("Applies to the next loaded model.")}
                    </span>
                  )}
                </div>
                <div className="flex shrink-0 items-center gap-1.5 whitespace-nowrap">
                  <Button
                    size="sm"
                    variant="ghost"
                    disabled={memoryLimits.pending}
                    onClick={memoryLimits.onCancelDraft}
                  >
                    {trUi("Cancel")}
                  </Button>
                  <Button size="sm" disabled={memoryLimits.pending} onClick={memoryLimits.onApply}>
                    {memoryLimits.pending ? (
                      <>
                        <CircleNotchIcon className="motion-safe:animate-spin" />
                        {trUi("Applying…")}
                      </>
                    ) : (
                      trUi("Apply")
                    )}
                  </Button>
                </div>
              </div>
            )}
          </div>
        )}
      </>
    )}
    {!memoryLimits && several && gpuPicker && !drawerOpen && pickerError && (
      <div className="border-t border-slate-200 px-5 py-3 dark:border-slate-750">
        <ErrorNotice title={trUi("GPU selection couldn’t be updated")} description={pickerError} />
      </div>
    )}
    {!memoryLimits && several && gpuPicker && drawerOpen && (
      <div className="space-y-3 border-t border-slate-200 bg-slate-50/40 px-5 py-3.5 dark:border-slate-750 dark:bg-slate-900/25">
        {pickerError && <ErrorNotice title={trUi("GPU selection couldn’t be updated")} description={pickerError} />}
        <div className="flex items-center justify-between gap-4">
          <div>
            <p className="text-[13px] font-medium text-slate-800 dark:text-slate-200">{trUi("Automatic")}</p>
            <p className="text-xs text-slate-500">{trUi("Use all compatible GPUs and split models automatically based on memory and speed.")}</p>
          </div>
          <Switch
            aria-label={trUi("Automatic GPU selection")}
            checked={gpuPicker.mode === "automatic"}
            disabled={pending}
            onCheckedChange={checked => gpuPicker.onModeChange(checked ? "automatic" : "custom")}
          />
        </div>
        <div className="space-y-1.5">
          <div className="flex items-center justify-between gap-2 px-0.5 text-[11px] text-slate-500">
            <span className="font-medium uppercase tracking-wide">{trUi("Detected GPUs")}</span>
            {pending
              ? <span role="status" aria-live="polite" className="inline-flex items-center gap-1 text-blue-600 dark:text-blue-400">
                  <CircleNotchIcon aria-hidden="true" className="size-3 shrink-0 motion-safe:animate-spin" />
                  <span>{trUi("Updating GPU selection…")}</span>
                </span>
              : link && active.length > 1 && <span>{trUi("Connected via {link}", { link })}</span>}
          </div>
          <div className="divide-y divide-slate-200 rounded-lg border border-slate-200 bg-white dark:divide-slate-750 dark:border-slate-750 dark:bg-slate-850">
            {machine.gpus.map((gpu, index) => {
              const id = gpu.id ?? `gpu-${index}`
              const unavailable = Boolean(gpu.unavailableReason)
              const checked = !unavailable && gpu.active !== false
              const lastActive = checked && enabledCount <= 1
              return <div key={id} className="flex items-center justify-between gap-3 px-3.5 py-2.5">
                <div className="flex min-w-0 items-center gap-2.5">
                  <GraphicsCardIcon className="size-4 shrink-0 text-slate-400" />
                  <div className="min-w-0">
                    <p className={cn("truncate text-[13px] font-medium", checked ? "text-slate-800 dark:text-slate-200" : "text-slate-400 dark:text-slate-500")}>
                      {trUi("GPU")}{" "}{index + 1} · {gpu.name}
                    </p>
                    <p className="text-xs text-slate-500">
                      {formatMemoryCapacity(gpu.memoryBytes)}{" "}{trUi("VRAM")}
                      {gpu.backend ? ` · ${gpu.backend}` : ""}
                      {gpu.unavailableReason && <span className="text-orange-700 dark:text-orange-300"> · {gpu.unavailableReason}</span>}
                    </p>
                  </div>
                </div>
                {gpuPicker.mode === "automatic"
                  ? <span className="text-xs font-medium text-slate-500 dark:text-slate-400">{unavailable ? trUi("Not used") : trUi("Active")}</span>
                  : <Switch
                      aria-label={trUi("Use GPU {index} ({name})", { index: index + 1, name: gpu.name })}
                      checked={checked}
                      disabled={pending || unavailable || lastActive}
                      onCheckedChange={next => gpuPicker.onToggleGpu(id, next)}
                    />}
              </div>
            })}
          </div>
        </div>
        {gpuPicker.mode === "automatic" && heterogeneous && <p className="flex items-start gap-1.5 text-xs text-slate-500">
          <InfoIcon aria-hidden="true" className="mt-0.5 size-3.5 shrink-0 text-slate-400" />
          <span>{trUi("Mismatched GPUs are balanced automatically. Faster or larger GPUs take a larger share of each model.")}</span>
        </p>}
        {gpuPicker.mode === "custom" && <p className="text-xs text-slate-500">
          {trUi("Toggle individual GPUs on or off. Model fit and speed estimates update immediately for your selected GPUs.")}
        </p>}
      </div>
    )}
  </div>
}

/** A selectable model card whose header summarizes the chosen quant and whose body opens in place. */
export function ModelCardShell({ lab, title, badge, note, detail, quant, sizeLabel, disclosure = "check", featured = false, active, onSelect, children }: {
  lab: ModelLab | undefined; title: string; badge?: ReactNode; note?: string | undefined; detail: ReactNode; quant: QuantView
  sizeLabel?: ReactNode; disclosure?: "check" | "chevron"; featured?: boolean; active: boolean; onSelect: () => void; children?: ReactNode
}) {
  const trUi = useUiText()
  return <div className={cn(
    "overflow-hidden rounded-xl border bg-white transition-colors dark:bg-slate-850",
    active
      ? "border-blue-600 ring-1 ring-blue-600/30 dark:border-blue-400"
      : featured
        ? "border-blue-300 hover:border-blue-400 dark:border-blue-500/45 dark:hover:border-blue-400/70"
        : "border-slate-200 hover:border-slate-300 dark:border-slate-750 dark:hover:border-slate-700",
  )}>
    {/* The card opens from a button laid over it, so the repository link in its line is beside the button, not inside it. */}
    <div className="relative isolate grid w-full grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-4 px-4 py-3 text-left [&_a]:relative [&_a]:z-10">
      <button type="button" aria-expanded={active} aria-label={title} onClick={onSelect} className="absolute inset-0 cursor-pointer rounded-[inherit] focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-blue-500" />
      <LabMark lab={lab} className="size-10" />
      <span className="min-w-0">
        <span className="flex items-center gap-2 text-[14px] font-medium"><span className="max-w-full shrink-0 truncate">{title}</span>{badge}{note && <span className="min-w-0 truncate text-xs font-normal text-slate-500">{note}</span>}</span>
        <span className="mt-0.5 flex min-w-0 items-center gap-1.5 truncate text-xs text-slate-500">{detail}</span>
      </span>
      <span className="flex items-center gap-4">
        <span className="grid grid-cols-[96px_minmax(80px,130px)] gap-4 text-right">
          <span><span className="block whitespace-nowrap text-[14px] font-medium tabular-nums text-slate-900 dark:text-slate-100">{quant.fits && quant.speed !== null ? formatEstSpeed(quant.speed, trUi) : "—"}</span><span className="block whitespace-nowrap text-[11px] text-slate-500">{quant.phrase ?? fitLabel(quant, trUi)}</span></span>
          <span className="min-w-0"><span className="block whitespace-nowrap text-[14px] font-medium tabular-nums text-slate-900 dark:text-slate-100">{formatStorageSize(quant.sizeBytes)}</span><span className="block truncate whitespace-nowrap text-[11px] text-slate-500">{sizeLabel ?? trUi("on disk")}</span></span>
        </span>
        {disclosure === "chevron"
          ? <CaretDownIcon aria-hidden="true" className={cn("size-4 shrink-0 text-slate-400 transition-transform", active && "rotate-180 text-blue-600 dark:text-blue-400")} />
          : <span className={cn("flex size-5 items-center justify-center rounded-full border", active ? "border-blue-600 bg-blue-600 text-white dark:border-blue-400 dark:bg-blue-400 dark:text-slate-925" : "border-slate-300 dark:border-slate-700")}>{active && <CheckIcon className="size-3" />}</span>}
      </span>
    </div>
    {children}
  </div>
}

/** A catalog model's drafter withheld so the quant fits on this machine: quiet note + tooltip instead of vanishing. */
export function WithheldCatalogDrafter({ method, fits, note }: { method: string; fits: boolean; note?: string | null }) {
  const trUi = useUiText()
  const tooltip = note ?? `${method} drafter is turned off because this model only fits on your machine without it.`
  return <span className="inline-flex items-center gap-1.5 text-xs text-slate-500 dark:text-slate-400" title={tooltip}>
    <LightningIcon weight="fill" aria-hidden="true" className="size-3.5 text-slate-400 dark:text-slate-500" />
    <span>{method}{" "}{trUi("drafter off")}</span>
    <span className="text-slate-400 dark:text-slate-500">· {fits ? trUi("only fits without it") : trUi("doesn’t fit with it")}</span>
  </span>
}
