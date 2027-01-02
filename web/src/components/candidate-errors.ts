import { translateUi, type UiTranslator } from "../i18n/draft"
import {
  DirectoryAccessDenied, DirectoryNotFound, DrafterNotUsable, HuggingFaceAccessRequired, InvalidDirectoryPath, InvalidModelReference, LocalModelMutationFailed,
  ModelRepositoryNotFound, ModelSourceUnavailable, ModelVersionNotRunnable, PathNotDirectory,
} from "@magnitudedev/sdk"
import { drafterNotUsableMessage, modelVersionNotRunnableMessage } from "@magnitudedev/client-common"
import type { NoticeContent } from "./error-notice"

/** A candidate failure in the user's terms; `access` is set when Hugging Face needs a sign-in or accepted terms first. */
export interface CandidateNotice extends NoticeContent {
  readonly retryable: boolean
  readonly access?: HuggingFaceAccessRequired
}

const english: UiTranslator = (source, params) => translateUi("en", source, params)
const unreachable = (trUi: UiTranslator) => ({ title: trUi("Couldn’t reach the Magnitude service"), description: trUi("Check the service in Settings, then try again."), retryable: true })

const sourceUnavailableNotice = (error: ModelSourceUnavailable, trUi: UiTranslator): CandidateNotice => {
  switch (error.reason) {
    case "ServiceUnreachable": return unreachable(trUi)
    case "SourceUnreachable": return { title: trUi("Couldn’t reach Hugging Face"), description: trUi("Check your internet connection, then try again."), retryable: true }
    case "Unreadable": return { title: trUi("Magnitude couldn’t read this model"), description: error.message, retryable: false }
    case "Refused": return { title: trUi("This model isn’t available"), description: error.message, retryable: false }
    case "Unavailable": return { title: trUi("This model isn’t available"), description: trUi("It may be private or removed. Check it on Hugging Face."), retryable: false }
  }
}

const accessNotice = (error: HuggingFaceAccessRequired, trUi: UiTranslator): CandidateNotice => error.access === "SignIn"
  ? { title: trUi("Sign in to Hugging Face to use this model"), description: trUi("This model is gated. Sign in, then try again."), retryable: true, access: error }
  : { title: trUi("Accept this model’s terms on Hugging Face"), description: trUi("Open the model on Hugging Face and accept its terms, then try again. Some models also need the author’s approval."), retryable: true, access: error }

/**
 * A Hugging Face or file reference that couldn't be read or added, in the user's terms. Service text
 * stays out; Magnitude's own product messages for a repository Hugging Face won't show and a file it
 * couldn't read are shown as written.
 */
export const candidateErrorNotice = (error: unknown, trUi: UiTranslator = english): CandidateNotice => {
  if (error instanceof InvalidModelReference) return { title: trUi("Magnitude can’t open this model"), description: trUi("Paste a Hugging Face link, owner/repo, or owner/repo:QUANT."), retryable: false }
  if (error instanceof ModelRepositoryNotFound) return { title: trUi("Magnitude can’t find this repository"), description: error.message, retryable: false }
  if (error instanceof ModelSourceUnavailable) return sourceUnavailableNotice(error, trUi)
  if (error instanceof HuggingFaceAccessRequired) return accessNotice(error, trUi)
  if (error instanceof ModelVersionNotRunnable) return { title: trUi("This version doesn’t run here"), description: modelVersionNotRunnableMessage(error), retryable: false }
  if (error instanceof DrafterNotUsable) return { title: trUi("This drafter can’t be used"), description: drafterNotUsableMessage(error), retryable: false }
  if (error instanceof LocalModelMutationFailed) return { title: trUi("Couldn’t add this model"), description: trUi("Nothing was changed. Try again."), retryable: error.retryable }
  return unreachable(trUi)
}

/** Why a folder couldn't be added or removed. */
export const modelLocationErrorNotice = (error: unknown, trUi: UiTranslator = english): NoticeContent => {
  if (error instanceof DirectoryNotFound) return { title: trUi("This folder doesn’t exist"), description: trUi("Choose a folder on the computer running Magnitude.") }
  if (error instanceof DirectoryAccessDenied) return { title: trUi("Magnitude can’t read this folder"), description: trUi("Check its permissions, then try again.") }
  if (error instanceof PathNotDirectory) return { title: trUi("This isn’t a folder"), description: trUi("Choose a folder rather than a file.") }
  if (error instanceof InvalidDirectoryPath) return { title: trUi("This path isn’t valid"), description: trUi("Choose a folder from the list.") }
  if (error instanceof LocalModelMutationFailed) return { title: trUi("Your folders weren’t changed"), description: trUi("Try again.") }
  return unreachable(trUi)
}
