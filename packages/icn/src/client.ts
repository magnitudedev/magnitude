import * as HttpClient from "@effect/platform/HttpClient"
import * as FetchHttpClient from "@effect/platform/FetchHttpClient"
import { Context, Effect, Layer } from "effect"
import { makeIcnApiClient } from "@magnitudedev/icn-protocol/client"
import { IcnProcess } from "./lifecycle/index.js"
import { bonsaiFetch, configureBonsaiRuntime } from "./bonsai-runtime.js"

export type IcnClientService = Effect.Effect.Success<ReturnType<typeof makeIcnApiClient>>

export class IcnClient extends Context.Tag("@magnitudedev/icn/IcnClient")<
  IcnClient,
  IcnClientService
>() {}

export const makeIcnClient = (): Layer.Layer<
  IcnClient,
  never,
  IcnProcess | HttpClient.HttpClient
> =>
  Layer.scoped(
    IcnClient,
    Effect.gen(function* () {
      const process = yield* IcnProcess
      yield* Effect.acquireRelease(
        Effect.sync(() => configureBonsaiRuntime(String(process.clientOptions.baseUrl), process.clientOptions.headers)),
        dispose => Effect.promise(dispose),
      )
      return yield* makeIcnApiClient(process.clientOptions).pipe(Effect.provide(
        FetchHttpClient.layer.pipe(Layer.provide(Layer.succeed(FetchHttpClient.Fetch, bonsaiFetch as typeof fetch))),
      ))
    }),
  )

