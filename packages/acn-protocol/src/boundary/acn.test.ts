import { Context, Schema } from "effect"
import { describe, expect, expectTypeOf, it } from "vitest"
import { RpcSchema, Rpc as RpcDefinition } from "@effect/rpc"
import { rpcGroup, type TreeRpcs } from "../rpc-tree"
import type * as Rpc from "@effect/rpc/Rpc"
import { AcnRpcRecoveryPolicyTag } from "../transport/recovery"
import { AcnRpcGroup, MagnitudeRpcs, RemoteAcnRpcGroup } from "./acn"
import { Connection } from "./connection"
import { Configuration } from "./configuration"
import { ReadBlobPayload, ReadToolOutputPayload, Session, SetSessionConfigPayload } from "./session"

describe("session configuration edits", () => {
  it("requires one bounded change and marks SetSessionConfig atMostOnce", () => {
    const decode = Schema.decodeUnknownEither(SetSessionConfigPayload)
    const sessionId = "session"
    const change = { field: "mode", mode: "read_only" }
    expect(decode({ sessionId, change })._tag).toBe("Right")
    for (const invalid of [
      {}, { field: "mode", mode: "unknown" },
      { field: "model", model: "x".repeat(1025) },
      { field: "reasoningEffort", reasoningEffort: "x".repeat(33) },
      { field: "model", model: "test", reasoningEffort: "x".repeat(33) },
    ]) expect(decode({ sessionId, change: invalid })._tag).toBe("Left")

    const setConfig = AcnRpcGroup.requests.get("SetSessionConfig")!
    expect(Context.getOption(setConfig.annotations, AcnRpcRecoveryPolicyTag)).toMatchObject({ _tag: "Some", value: "AtMostOnce" })
  })

  it("rejects traversal sessionId and blobId values at the RPC boundary", () => {
    const decodeRemove = Schema.decodeUnknownEither(Session.remove.payloadSchema)
    const decodeReadBlob = Schema.decodeUnknownEither(ReadBlobPayload)
    const decodeReadToolOutput = Schema.decodeUnknownEither(ReadToolOutputPayload)

    expect(decodeRemove({ sessionId: "session-1" })._tag).toBe("Right")
    expect(decodeReadBlob({ sessionId: "session-1", blobId: "blob-1" })._tag).toBe("Right")

    for (const unsafe of ["..", ".", "../escape", "..\\escape", "a/b", "/tmp/x", "C:evil", "bad\0id"]) {
      expect(decodeRemove({ sessionId: unsafe })._tag, `RemoveSession(${unsafe})`).toBe("Left")
      expect(decodeReadBlob({ sessionId: unsafe, blobId: "blob-1" })._tag).toBe("Left")
      expect(decodeReadBlob({ sessionId: "session-1", blobId: unsafe })._tag).toBe("Left")
      expect(decodeReadToolOutput({ sessionId: unsafe, blobId: "blob-1", offset: 0, limit: 10 })._tag).toBe("Left")
      expect(decodeReadToolOutput({ sessionId: "session-1", blobId: unsafe, offset: 0, limit: 10 })._tag).toBe("Left")
    }
  })
})

describe("ACN boundary lifecycle policy", () => {
  const healthTag: Extract<TreeRpcs<typeof MagnitudeRpcs>["_tag"], "Health"> = "Health"
  void healthTag
  type HealthRpc = Extract<TreeRpcs<typeof Connection>, { readonly _tag: "Health" }>
  type StorageQueryRpc = Extract<TreeRpcs<typeof Configuration>, { readonly _tag: "GetModelStorage" }>
  expectTypeOf<Rpc.Middleware<HealthRpc>>().toEqualTypeOf<never>()
  expectTypeOf<Rpc.Middleware<StorageQueryRpc>>().toEqualTypeOf<never>()
  it("derives finite recovery policy without lifecycle middleware", () => {
    for (const operation of AcnRpcGroup.requests.values()) {
      const recovery = Context.getOption(operation.annotations, AcnRpcRecoveryPolicyTag)

      if (RpcSchema.isStreamSchema(operation.successSchema)) {
        expect(recovery._tag).toBe("None")
      } else {
        expect(recovery._tag).toBe("Some")
      }
    }
  })

  it("derives exactly the ACN stream operations", () => {
    const streams = [...AcnRpcGroup.requests.values()]
      .filter((operation) => RpcSchema.isStreamSchema(operation.successSchema))
      .map((operation) => operation._tag)
      .sort()
    expect(streams).toEqual([
      "StreamChanges",
      "StreamModelCandidateInspection",
      "WatchApplicationOwner",
      "WatchFile",
      "WatchHarnessConnections",
      "WatchSession",
      "WatchSkills",
    ])
  })

  it("keeps RemoteAcnRpcGroup a strict subset of AcnRpcGroup excluding loopback-only operations", () => {
    const localTags = new Set(AcnRpcGroup.requests.keys())
    const remoteTags = new Set(RemoteAcnRpcGroup.requests.keys())
    for (const tag of remoteTags) {
      expect(localTags.has(tag)).toBe(true)
    }
    for (const loopbackOnly of [
      "SetNetworkAccess",
      "RegenerateNetworkApiKey",
      "GetGpuDevices",
      "SetGpuDevices",
      "GetMemoryLimits",
      "SetMemoryLimits",
      "WatchHarnessConnections",
      "ConnectHarness",
      "SyncHarnessConnections",
      "DisconnectHarness",
      "StartHuggingFaceSignIn",
      "GetServiceActivity",
      "DownloadApplicationUpdate",
      "DiscardApplicationUpdate",
      "InstallApplicationUpdate",
      "InstallApplicationVersion",
      "SetApplicationAutoDownload",
      "SetApplicationUpdatePin",
      "RefreshApplicationUpdateState",
      "SetLaunchAtLogin",
      "QuitApplication",
      "OpenPath",
      "RevealPath",
    ]) {
      expect(localTags.has(loopbackOnly)).toBe(true)
      expect(remoteTags.has(loopbackOnly)).toBe(false)
    }
  })

  it("rejects duplicate tags and malformed namespaces", () => {
    expect(() => rpcGroup({ a: Connection.health, b: Connection.health })).toThrow("Duplicate RPC tag")
    expect(() => rpcGroup({ a: null } as never)).toThrow("Invalid RPC namespace")
  })

  it("rejects an undeclared finite replay policy at group construction", () => {
    // @ts-expect-error A finite RPC cannot enter the tree without an explicit recovery declaration.
    expect(() => rpcGroup({ missing: RpcDefinition.make("MissingPolicy") })).toThrow("Missing RPC recovery policy")
  })
})
