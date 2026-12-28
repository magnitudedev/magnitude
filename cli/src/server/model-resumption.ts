import {
  recordResidentModels,
  recordResidentModelsBestEffort,
  resumeResidentModels,
  type RecordResidentModelsOptions,
  type ResumeResidentModelsOptions,
  type ResumptionReason,
} from "@magnitudedev/daemon-management/desktop-native"

export {
  recordResidentModels,
  recordResidentModelsBestEffort,
  resumeResidentModels,
  type RecordResidentModelsOptions,
  type ResumeResidentModelsOptions,
  type ResumptionReason,
}

/** Records the loaded local models before the service stops to install an update. */
export const recordModelsBeforeUpdate = (endpoint: string, stateDirectory: string) =>
  recordResidentModelsBestEffort(endpoint, stateDirectory, "Update")
