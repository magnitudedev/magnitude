import { useUiText } from "../i18n/draft"
import { ErrorNotice } from "./error-notice"
import { UsageActivity } from "./serving-usage-activity"
import { LoadingRegion, SkeletonLine } from "./page-skeletons"
import { pageLayout } from "./page-layout"
import { useState } from "react"
import { Result, useAtomValue } from "@effect-atom/atom-react"
import { Option } from "effect"
import { localModelAliases, ServingModelId, type ServingUsageSnapshot } from "@magnitudedev/sdk"
import { useAgentClient, useLocalModels, formatLocalModelDisplayName } from "@magnitudedev/client-common"
import { GaugeIcon, TimerIcon, ArrowDownIcon, ArrowUpIcon, StackIcon, InfoIcon, ArrowsLeftRightIcon } from "@phosphor-icons/react"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "./ui/select"

import { ActionTooltip } from "./ui/tooltip"

const number = (value: number) => value.toLocaleString()
const decimal = (value: number) => value.toLocaleString(undefined, { maximumFractionDigits: 1 })
export function ServingUsage() {
  const trUi = useUiText()
  const [period, setPeriod] = useState<"Today" | "AllTime">("Today")
  const [model, setModel] = useState("")
  const client = useAgentClient()
  const result = useAtomValue(client.Models.GetServingUsage({ period, timeZone: Intl.DateTimeFormat().resolvedOptions().timeZone, model: model ? Option.some(ServingModelId.make(model)) : Option.none() })).result
  const catalog = useLocalModels()
  const names = Result.isSuccess(catalog)
    ? new Map(catalog.value.models.flatMap(model => {
        const display = formatLocalModelDisplayName(model)
        return [[String(model.modelId), display] as const, ...localModelAliases(model).map(alias => [String(alias), display] as const)]
      }))
    : new Map<string, string>()
  const snapshot = Result.isSuccess(result) ? result.value : null
  return <section aria-label={trUi("Local usage")} className="mt-6 space-y-6">
    <div className="flex flex-wrap items-center justify-between gap-3">
      <Select value={model} onValueChange={value => setModel(value ?? "")}>
        <SelectTrigger aria-label={trUi("Usage model")} className="w-[240px] max-w-full">
          <SelectValue>{model ? names.get(model) ?? model : trUi("All models")}</SelectValue>
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="">{trUi("All models")}</SelectItem>
          {snapshot?._tag === "Available" && snapshot.models.map(item => <SelectItem key={item.id} value={item.id}>{names.get(item.id) ?? item.id}</SelectItem>)}
          {model && (snapshot?._tag !== "Available" || !snapshot.models.some(item => item.id === model)) && <SelectItem value={model}>{names.get(model) ?? model}</SelectItem>}
        </SelectContent>
      </Select>
      <div className="flex items-center gap-3">
        <span className="text-xs text-slate-500">{trUi("Totals")}</span>
        <div className="flex rounded-lg bg-slate-100 p-1 dark:bg-slate-900" aria-label={trUi("Usage period")}>
          {(["Today", "AllTime"] as const).map(value => <button key={value} aria-pressed={period === value} onClick={() => setPeriod(value)} className={`rounded-md px-3 py-1.5 text-sm ${period === value ? "bg-white text-blue-700 shadow-sm dark:bg-slate-750 dark:text-blue-300" : "text-slate-500"}`}>{value === "Today" ? trUi("Today") : trUi("All time")}</button>)}
        </div>
      </div>
    </div>
    {snapshot?._tag === "Available" ? <>
      <UsageActivity days={snapshot.dailyActivity} />
      <div className="space-y-6 border-t border-slate-200 pt-6 dark:border-slate-750">
        <UsageFigures usage={snapshot} />
      </div>
    </> : Result.isInitial(result) ? <LoadingRegion label={trUi("Loading usage")} pulse innerClassName="space-y-6">
      <UsageActivity days={null} />
      <div className="space-y-6 border-t border-slate-200 pt-6 dark:border-slate-750">
        <UsageFigures usage={null} />
      </div>
    </LoadingRegion> : <div className="space-y-6 border-t border-slate-200 pt-6 dark:border-slate-750">
      <ErrorNotice title={trUi("Couldn’t load usage history")} description={trUi("Usage information is unavailable right now. This does not mean there has been no activity.")} />
    </div>}
  </section>
}
export function UsageFigures({ usage }: { usage: Extract<ServingUsageSnapshot, { _tag: "Available" }> | null }) {
  const trUi = useUiText()
  const missingCache = usage ? usage.requests - usage.cachedInputRequests : 0
  const cachePercentage = !usage || usage.inputTokens === 0 ? trUi("No input tokens in this view yet.") : usage.cachedInputRequests === 0 ? trUi("Cache usage was not reported.") : trUi("{percent}% of input tokens served from cache.{detail}", { percent: decimal(usage.cachedInputTokens / usage.inputTokens * 100), detail: missingCache > 0 ? trUi(" Cache usage not reported for {count} requests.", { count: number(missingCache) }) : "" })
  const metrics = [
    { label: "Input tokens" as const, value: usage ? number(usage.inputTokens) : null, icon: ArrowDownIcon, note: null },
    { label: "Cached input" as const, value: !usage ? null : usage.cachedInputRequests === 0 && usage.requests > 0 ? "—" : number(usage.cachedInputTokens), icon: StackIcon, note: missingCache > 0 ? trUi("Not reported for {count} requests", { count: number(missingCache) }) : null },
    { label: "Output tokens" as const, value: usage ? number(usage.outputTokens) : null, icon: ArrowUpIcon, note: null },
  ]
  return <>
    <div className={pageLayout.usageTokens}>{metrics.map(({ label, value, icon: Icon, note }) => <div key={label} className="min-w-[min(100%,max-content)] flex-1 basis-44"><p className="flex items-center gap-2 text-sm text-slate-500"><Icon className="size-4" />{trUi(label)}{label === "Cached input" && usage && <ActionTooltip label={cachePercentage} trigger={<button type="button" aria-label={cachePercentage} className="inline-flex rounded-sm text-slate-500 hover:text-slate-700 focus-visible:outline-2 focus-visible:outline-blue-500 dark:hover:text-slate-300"><InfoIcon aria-hidden="true" className="size-3.5" /></button>} />}</p><p className="mt-3 font-heading text-2xl whitespace-nowrap tabular-nums" data-usage={label}>{value ?? <SkeletonLine className="h-8 text-2xl" width="100px" />}</p>{note && <p className="mt-1 text-xs text-slate-500">{note}</p>}</div>)}</div>
    <div className={`${pageLayout.usageTiming} border-t border-slate-200 pt-5 dark:border-slate-750`}>
      <div className="min-w-[min(100%,max-content)] flex-1 basis-44"><p className="flex items-center gap-2 text-sm text-slate-500"><ArrowsLeftRightIcon className="size-4" />{trUi("Requests")}</p><p className="mt-4 text-2xl whitespace-nowrap tabular-nums" data-usage="requests">{usage ? number(usage.requests) : <SkeletonLine className="h-8 text-2xl" width="100px" />}</p></div>
      <div className="min-w-[min(100%,max-content)] flex-1 basis-44"><p className="flex items-center gap-2 text-sm text-slate-500"><GaugeIcon className="size-4" />{trUi("Generation speed")}</p><p className="mt-4 text-2xl whitespace-nowrap tabular-nums" data-usage="speed">{!usage ? <SkeletonLine className="h-8 text-2xl" width="160px" /> : usage.tokensPerSecond === null ? "—" : trUi("{speed} tokens/s", { speed: decimal(usage.tokensPerSecond) })}</p></div>
      <div className="min-w-[min(100%,max-content)] flex-1 basis-44"><p className="flex items-center gap-2 text-sm text-slate-500"><TimerIcon className="size-4" />{trUi("Time to first token")}</p><p className="mt-4 text-2xl whitespace-nowrap tabular-nums" data-usage="ttft">{!usage ? <SkeletonLine className="h-8 text-2xl" width="120px" /> : usage.timeToFirstTokenMs === null ? "—" : usage.timeToFirstTokenMs < 1000 ? `${decimal(usage.timeToFirstTokenMs)} ms` : `${decimal(usage.timeToFirstTokenMs / 1000)} s`}</p></div>
    </div>
  </>
}
