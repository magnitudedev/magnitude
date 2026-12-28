import { rpcGroup } from "../rpc-tree"
import { Connection } from "./connection"
import { Models } from "./models"
import { Files } from "./files"
import { Changes } from "./changes"
import { Configuration } from "./configuration"
import { Connections } from "./connections"
import { Application } from "./application"
import { HuggingFace } from "./hugging-face"
import { Session } from "./session"
import { Skills } from "./skills"

export const MagnitudeRpcs = {
  session: Session,
  connection: Connection,
  models: Models,
  files: Files,
  changes: Changes,
  configuration: Configuration,
  connections: Connections,
  application: Application,
  huggingFace: HuggingFace,
  skills: Skills,
}
export const AcnRpcGroup = rpcGroup(MagnitudeRpcs)

/**
 * The strict allowlist of RPCs reachable by a signed-in remote web UI session.
 * Every other RPC in `AcnRpcGroup` is loopback-only by construction.
 */
export const RemoteMagnitudeRpcs = {
  session: Session,
  connection: Connection,
  models: Models,
  files: {
    listFiles: Files.listFiles,
    readFile: Files.readFile,
    listDirectory: Files.listDirectory,
    writeFile: Files.writeFile,
    checkFileExists: Files.checkFileExists,
    watchFile: Files.watchFile,
    resolvePath: Files.resolvePath,
    searchMentions: Files.searchMentions,
    searchDirectories: Files.searchDirectories,
  },
  changes: Changes,
  configuration: {
    getModelStorage: Configuration.getModelStorage,
    setModelStorage: Configuration.setModelStorage,
    getModelIdleTimeout: Configuration.getModelIdleTimeout,
    setModelIdleTimeout: Configuration.setModelIdleTimeout,
    browseDirectories: Configuration.browseDirectories,
    getNetworkAccess: Configuration.getNetworkAccess,
    getServerMachine: Configuration.getServerMachine,
    getDefaultChatMode: Configuration.getDefaultChatMode,
    setDefaultChatMode: Configuration.setDefaultChatMode,
    getMaxToolCallsPerTurn: Configuration.getMaxToolCallsPerTurn,
    setMaxToolCallsPerTurn: Configuration.setMaxToolCallsPerTurn,
    getChatInstructions: Configuration.getChatInstructions,
    setChatInstructions: Configuration.setChatInstructions,
    getChatFontSize: Configuration.getChatFontSize,
    setChatFontSize: Configuration.setChatFontSize,
    getOnboarding: Configuration.getOnboarding,
    completeOnboarding: Configuration.completeOnboarding,
  },
  connections: {
    describeHarnessSetup: Connections.describeHarnessSetup,
  },
  application: {
    watchApplicationOwner: Application.watchApplicationOwner,
    checkApplicationUpdate: Application.checkApplicationUpdate,
    restartApplication: Application.restartApplication,
  },
  huggingFace: {
    getHuggingFaceAccount: HuggingFace.getHuggingFaceAccount,
    startHuggingFaceDeviceSignIn: HuggingFace.startHuggingFaceDeviceSignIn,
    getHuggingFaceSignInAttempt: HuggingFace.getHuggingFaceSignInAttempt,
    cancelHuggingFaceSignIn: HuggingFace.cancelHuggingFaceSignIn,
    signOutOfHuggingFace: HuggingFace.signOutOfHuggingFace,
  },
  skills: Skills,
}
export const RemoteAcnRpcGroup = rpcGroup(RemoteMagnitudeRpcs)
