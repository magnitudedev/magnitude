import { useState } from "react"
import { Option } from "effect"
import { Result, useAtomSet } from "@effect-atom/atom-react"
import type { HuggingFaceFormModelId } from "@magnitudedev/sdk"
import { deriveHardwareRoles, formatStorageSize, useLocalInferenceHardware, useLocalModelMutations, useLocalModels } from "@magnitudedev/client-common"
import { useSession } from "../../session"
import { formatStartupRetryDescription, useRetryNowMillis, useServiceObservation } from "../../service-view"
import { ErrorNotice, NoticeAction } from "../error-notice"
import { discoveredModel, onThisComputer, unrunnableFile } from "./data"
import { machineView } from "./machine"
import { useMachineGpuPicker } from "./gpu-picker"
import { ModelStorageInline } from "./model-storage-picker"
import { Onboarding, preparationLabels, type PreparationStep } from "./onboarding"
import { recordOnboardingCompleted } from "./onboarding-record"
import { recommendationsSettled, recommendedForYourMachine, useRecommendations } from "./recommendations"

/** First run on the service's data: the machine, models already found, and the top recommendations that run well here. */
export function OnboardingScreen() {
  const session = useSession()
  const complete = useAtomSet(session.completeOnboarding)
  const hardware = useLocalInferenceHardware()
  const models = useLocalModels()
  const { install } = useLocalModelMutations()
  const [usOnly, setUsOnly] = useState(false)
  const memory = Result.isSuccess(hardware) ? deriveHardwareRoles(hardware.value).servingMemory : "Device"
  const recommendations = useRecommendations(usOnly, memory)
  const local = Result.isSuccess(models) ? models.value : null
  const found = (local?.models ?? []).filter((model) => Option.exists(model.origin, origin => origin._tag === "Found"))
  const owned = new Set((local?.models ?? []).filter(onThisComputer).map(model => String(model.modelId)))
  const offered = recommendedForYourMachine(recommendations.offered, owned)
  const observation = useServiceObservation()
  const retryService = useAtomSet(session.retryService)
  const service = Result.isSuccess(observation.service) ? observation.service.value : null
  const startupRetry = service?._tag === "Starting" ? service.retry : undefined
  const now = useRetryNowMillis(startupRetry !== undefined)
  const startupAlert = startupRetry
    ? <ErrorNotice severity="warning" title="Magnitude is having trouble starting" description={formatStartupRetryDescription(startupRetry, now)} />
    : service?._tag === "Failed"
      ? <ErrorNotice title="Magnitude’s service couldn’t start" description={service.message}
          actions={observation.canRetry ? <NoticeAction onClick={() => retryService()}>Retry</NoticeAction> : undefined} />
      : service?._tag === "Unreachable"
        ? <ErrorNotice title="Can’t reach Magnitude" description="This page can’t connect to the Magnitude service and keeps trying." />
        : undefined
  const preparation = local?.preparation
  const plural = (count: number, noun: string) => `${count} ${noun}${count === 1 ? "" : "s"}`
  const benchmark = recommendations.benchmark
  const progress: readonly { label: string; subtitle?: string | null; done: boolean; detail: string | null; fraction: number | null }[] = [
    { label: preparationLabels[0], done: Result.isSuccess(observation.service) && observation.service.value._tag === "Ready", detail: null, fraction: null },
    { label: preparationLabels[1], done: Result.isSuccess(hardware), detail: null, fraction: null },
    { label: preparationLabels[2], done: preparation?.discovery.complete ?? false,
      detail: preparation && (preparation.discovery.complete || found.length > 0) ? `${plural(found.length, "model")} found` : null, fraction: null },
    // The models are offered once the hardware benchmark and ranking complete, so the list never shifts under the reader.
    { label: preparationLabels[3], done: recommendationsSettled(recommendations),
      subtitle: benchmark?.subtitle ?? null,
      detail: benchmark && benchmark.percent !== null ? `${benchmark.percent}%` : null,
      fraction: benchmark?.fraction ?? null },
  ]
  const active = progress.findIndex(step => !step.done)
  const steps: readonly PreparationStep[] | null = active === -1 ? null
    : progress.map((step, index) => ({ label: step.label, subtitle: step.subtitle, detail: step.detail, fraction: step.fraction, state: step.done ? "done" : index === active ? "active" : "pending" }))
  const measuring = steps !== null
  const machine = Result.isSuccess(hardware) ? machineView(hardware.value) : null
  const gpuPicker = useMachineGpuPicker(Result.isSuccess(hardware) ? hardware.value : null)
  return <Onboarding
    machine={machine}
    {...(gpuPicker ? { gpuPicker } : {})}
    preparation={steps}
    startupAlert={startupAlert}
    discovered={found.flatMap(model => { const view = discoveredModel(model); return view ? [view] : [] })}
    unrunnable={(local?.unsupported ?? []).map(unrunnableFile)}
    recommendations={offered}
    roomNote={recommendations.roomShortfall && !measuring
      ? `${recommendations.roomShortfall.name} would be the top pick here with ${formatStorageSize(recommendations.roomShortfall.missingBytes)} more free disk space.`
      : null}
    usOnly={usOnly}
    setUsOnly={setUsOnly}
    owned={owned}
    storage={<ModelStorageInline freeDiskBytes={machine?.freeDiskBytes ?? null} />}
    onDownload={(_, quant) => { install(quant.key as HuggingFaceFormModelId); recordOnboardingCompleted(true); complete({ download: Option.some(quant.key as HuggingFaceFormModelId), destination: "models" }) }}
    onUse={quant => { recordOnboardingCompleted(true); complete(Option.some(quant.key as HuggingFaceFormModelId)) }}
    onUseExisting={() => { recordOnboardingCompleted(true); complete({ download: Option.none(), destination: "models" }) }}
    onExploreHuggingFace={() => { recordOnboardingCompleted(true); complete({ download: Option.none(), destination: "explore" }) }}
    onFinish={() => { recordOnboardingCompleted(true); complete(Option.none()) }} />
}
