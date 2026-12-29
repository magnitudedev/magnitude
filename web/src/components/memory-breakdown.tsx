import { useUiText, sharedUiText } from "../i18n/draft"
import { Option } from "effect"
import type { LocalInferenceHardware, ModelInstanceAllocation, ModelStreamingStatus } from "@magnitudedev/sdk"
import {
  deriveHardwareMemoryView,
  formatMemoryCapacity,
  memoryDomainBarLayout,
  participatingMemoryDomains,
  streamingResidencySummary,
  type MemoryDomainBarLayout,
} from "@magnitudedev/client-common"
import { SkeletonLine } from "./page-skeletons"
import { Skeleton } from "./ui/skeleton"
import { interconnectLabel } from "./models/parts"
import type { GpuInterconnect } from "./models/view"

/** Optional multi-GPU placement metadata shown quietly on the Status card when 2+ GPUs exist. */
export interface ActivePlacementSummary {
  readonly activeGpuCount: number
  readonly totalGpuCount: number
  /** Per-domain percentage share keyed by `memoryDomainId` (shown when asymmetric). */
  readonly domainShares?: Readonly<Record<string, number>>
  /** Ordered split percentages (e.g. `[50, 50]` or `[66, 34]`). */
  readonly splitPercents?: readonly number[]
  readonly interconnect?: GpuInterconnect | null
  /** Plain-English note when the solver deliberately ran on 1 GPU on a multi-GPU machine. */
  readonly singleGpuReason?: string | null
}

function DomainMemoryBar({ layout, sharePercent }: { readonly layout: MemoryDomainBarLayout; readonly sharePercent?: number }) {
  const trUi = useUiText()
  const { domain, modelBytes, leftSegments, rightSegment, freeBytes, limitOverlay } = layout
  const visibleLeft = leftSegments.filter(segment => segment.bytes > 0)
  const hasRight = rightSegment !== null && rightSegment.bytes > 0
  const flushRight = hasRight && visibleLeft.length > 0 && freeBytes === 0
  return <div className="settings-memory-domain" data-memory-domain={domain.id}>
    <div className="settings-memory-header">
      <span className="settings-memory-domain-label">
        {domain.label}
        {sharePercent !== undefined && <span className="ml-1.5 font-normal text-slate-400 dark:text-slate-500">· {trUi("{percent}% share", { percent: sharePercent })}</span>}
      </span>
      <span className="settings-memory-total">
        {modelBytes !== null
          ? <><strong data-memory-bytes={modelBytes}>{formatMemoryCapacity(modelBytes)}</strong><span>{trUi("model · {total} total", { total: formatMemoryCapacity(domain.totalBytes) })}</span></>
          : <span>{trUi("{total} total", { total: formatMemoryCapacity(domain.totalBytes) })}</span>}
      </span>
    </div>
    <div className={`settings-memory-bar${limitOverlay ? " has-limit" : ""}`} aria-hidden="true">
      <div className="settings-memory-bar-clip">
        {visibleLeft.map(segment => <span
          key={segment.key}
          className={`settings-memory-segment model ${segment.key}`}
          style={{ width: `${segment.widthPercent}%` }}
        />)}
        {hasRight && <span
          className={`settings-memory-segment other${flushRight ? " flush" : ""}`}
          style={{ width: `${rightSegment.widthPercent}%` }}
        />}
        {limitOverlay && limitOverlay.shadedWidthPct > 0 && <span
          className="settings-memory-reserved"
          style={{
            left: `${limitOverlay.shadedLeftPct}%`,
            width: `${limitOverlay.shadedWidthPct}%`,
          }}
        />}
      </div>
      {limitOverlay && <span
        className="settings-memory-limit-tick"
        style={{ left: `${limitOverlay.tickLeftPct}%` }}
      />}
    </div>
    <div className="settings-memory-legend">
      {domain.status === "inconsistent"
        ? <span className="settings-memory-notice">{domain.notice}</span>
        : <>
          <div className="settings-memory-parts">
            {leftSegments.map(segment => <span key={segment.key} className="settings-memory-item">
              <span aria-hidden="true" className={`settings-memory-key ${segment.key}`} />
              <span>{sharedUiText(trUi)(segment.label)}</span>
              <strong data-memory-category={segment.label} data-bytes={segment.bytes}>{formatMemoryCapacity(segment.bytes)}</strong>
            </span>)}
            {freeBytes !== null && <span className="settings-memory-item">
              <span aria-hidden="true" className="settings-memory-key free" />
              <span>{trUi("Free")}</span>
              <strong data-memory-category="Free" data-bytes={freeBytes}>{formatMemoryCapacity(freeBytes)}</strong>
            </span>}
            {limitOverlay && <span className="settings-memory-item">
              <span aria-hidden="true" className="settings-memory-key reserved" />
              <span>{trUi("Limit")}</span>
              <strong data-memory-category="Limit" data-bytes={limitOverlay.limitBytes}>{formatMemoryCapacity(limitOverlay.limitBytes)}</strong>
            </span>}
            {rightSegment !== null && <span className="settings-memory-item">
              <span aria-hidden="true" className="settings-memory-key other" />
              <span>{sharedUiText(trUi)(rightSegment.label)}</span>
              <strong data-memory-category={rightSegment.label} data-bytes={rightSegment.bytes}>{formatMemoryCapacity(rightSegment.bytes)}</strong>
            </span>}
          </div>
          {domain.notice !== null && <span className="settings-memory-notice">{domain.notice}</span>}
        </>}
    </div>
  </div>
}

function StreamingSummaryRow({ status, gpuCount = 1 }: { readonly status: ModelStreamingStatus; readonly gpuCount?: number }) {
  const trUi = useUiText()
  const summary = streamingResidencySummary(status)
  const primary = gpuCount > 1 && summary.primary.endsWith(" GPU")
    ? summary.primary.replace(/ GPU$/, ` across ${gpuCount} GPUs`)
    : summary.primary
  const breakdown = gpuCount > 1
    ? summary.breakdown.replace(/ GPU\b/, " GPUs")
    : summary.breakdown
  return <div className="settings-memory-streaming" data-streaming-summary="">
    <span className="settings-memory-streaming-share">
      <span>{trUi("Experts in memory")}</span>
      <strong>{primary}</strong>
      <span className="settings-memory-streaming-range">{summary.range}</span>
      {summary.secondary !== null && <span className="settings-memory-streaming-secondary">· {summary.secondary}</span>}
    </span>
    <span className="settings-memory-streaming-bytes">{breakdown}</span>
  </div>
}

function PlacementSummaryRow({ placement }: { readonly placement: ActivePlacementSummary }) {
  const trUi = useUiText()
  if (placement.totalGpuCount < 2) return null
  const link = interconnectLabel(placement.interconnect)
  if (placement.activeGpuCount > 1) {
    const split = placement.splitPercents && placement.splitPercents.length > 1
      ? trUi("{split} split", { split: placement.splitPercents.map(p => `${p}%`).join(" / ") })
      : null
    const detail = [split, link].filter(Boolean).join(" · ")
    return <div className="settings-memory-placement" data-placement-summary="">
      <span><strong>{trUi("Across {count} GPUs", { count: placement.activeGpuCount })}</strong>{detail ? ` · ${detail}` : ""}</span>
    </div>
  }
  return <div className="settings-memory-placement" data-placement-summary="">
    <span>{trUi("Running on {gpu} of {total}", { gpu: "GPU 1", total: placement.totalGpuCount })}</span>
    {placement.singleGpuReason && <span className="settings-memory-placement-reason">{placement.singleGpuReason}</span>}
  </div>
}

function ModelOnlyMemoryBar({ allocation }: { readonly allocation: Option.Option<ModelInstanceAllocation> }) {
  const trUi = useUiText()
  const domains = Option.match(allocation, { onNone: () => [], onSome: value => value.memoryDomains })
  const segments = [
    { label: "Weights", bytes: domains.reduce((sum, domain) => sum + domain.modelBytes + domain.auxiliaryBytes, 0), color: "weights" },
    { label: "Context", bytes: domains.reduce((sum, domain) => sum + domain.contextBytes, 0), color: "cache" },
    { label: "Overhead", bytes: domains.reduce((sum, domain) => sum + domain.computeBytes, 0), color: "runtime" },
  ]
  const total = segments.reduce((sum, segment) => sum + segment.bytes, 0)
  return <>
    <div className="settings-memory-bar" aria-hidden="true">
      {segments.filter(segment => segment.bytes > 0).map(segment => <span
        key={segment.label}
        className={`settings-memory-segment model ${segment.color}`}
        style={{ width: `${total > 0 ? segment.bytes / total * 100 : 0}%` }}
      />)}
    </div>
    <div className="settings-memory-legend">
      <span className="settings-memory-total">
        <span>{trUi("Model memory")}</span>
        <strong data-memory-bytes={total}>{formatMemoryCapacity(total)}</strong>
      </span>
      <div className="settings-memory-parts">
        {segments.map(segment => <span key={segment.label} className="settings-memory-item">
          <span aria-hidden="true" className={`settings-memory-key ${segment.color}`} />
          <span>{sharedUiText(trUi)(segment.label)}</span>
          <strong data-memory-category={segment.label} data-bytes={segment.bytes}>{formatMemoryCapacity(segment.bytes)}</strong>
        </span>)}
      </div>
    </div>
  </>
}

export function MemoryFigures({ allocation, hardware, reading = false, pendingLabel = "Available once loaded", placement }: {
  readonly allocation: Option.Option<ModelInstanceAllocation> | null
  readonly hardware: Option.Option<LocalInferenceHardware>
  readonly reading?: boolean
  readonly pendingLabel?: string
  readonly placement?: ActivePlacementSummary
}) {
  const trUi = useUiText()
  if (allocation === null) {
    return <div className="settings-memory">
      <div className="settings-memory-bar" aria-hidden="true">
        {reading && <Skeleton className="h-full w-full" />}
      </div>
      <div className="settings-memory-legend">
        <span className="settings-memory-total">
          <span>{trUi("Model memory")}</span>
          {reading ? <SkeletonLine className="h-4 w-16" /> : <span className="settings-memory-pending">{pendingLabel}</span>}
        </span>
      </div>
    </div>
  }

  const serving = Option.getOrNull(allocation)
  const streaming = serving === null ? null : Option.getOrNull(serving.streaming)
  const layouts = Option.match(hardware, {
    onNone: () => null,
    onSome: hw => participatingMemoryDomains(deriveHardwareMemoryView(hw, allocation)).map(memoryDomainBarLayout),
  })
  const activeGpuCount = placement?.activeGpuCount
    ?? (layouts ? layouts.filter(layout => layout.domain.kind === "PhysicalDevice" && (layout.modelBytes ?? 0) > 0).length : 1)

  return <div className="settings-memory">
    {placement && serving !== null && <PlacementSummaryRow placement={placement} />}
    {layouts !== null && layouts.length > 0
      ? <div className="settings-memory-domains">
        {layouts.map(layout => <DomainMemoryBar
          key={layout.domain.id}
          layout={layout}
          sharePercent={placement?.domainShares?.[layout.domain.id]}
        />)}
      </div>
      : <ModelOnlyMemoryBar allocation={allocation} />}
    {streaming !== null && <StreamingSummaryRow status={streaming} gpuCount={activeGpuCount} />}
  </div>
}
