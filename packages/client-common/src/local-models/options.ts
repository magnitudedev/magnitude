import { Option } from "effect"
import type {
  LocalInferenceHardware,
  LocalModel,
  ProviderModelId,
} from "@magnitudedev/sdk"
import { formatLocalModelDisplayName } from "../utils/model-presentation"
import { localModelProviderModelId } from "./projection"

export const targetPhysicalMemoryBytes = (hardware: LocalInferenceHardware): number =>
  hardware.memoryDomains.reduce((total, domain) => total + domain.totalBytes, 0)

/** Every installed, fitting model an agent can use, catalog or custom. */
export const localModelConnectionOptions = (
  models: readonly LocalModel[],
): readonly { readonly id: ProviderModelId; readonly label: string }[] => models
  .flatMap(model => Option.toArray(Option.map(localModelProviderModelId(model), id => ({
    id,
    label: formatLocalModelDisplayName(model),
  }))))
  .sort((left, right) => left.label.localeCompare(right.label) || left.id.localeCompare(right.id))
