import { Context, Effect, Layer } from 'effect'

import { makeAuthStorage } from './auth/storage'
import { makeConfigStorage } from './config/storage'
import type { AuthStorageShape } from './auth/contracts'
import type { ConfigStorageShape } from './config/contracts'

export interface MagnitudeStorageShape {
  readonly auth: AuthStorageShape
  readonly config: ConfigStorageShape
}

export class MagnitudeStorage extends Context.Tag('MagnitudeStorage')<
  MagnitudeStorage,
  MagnitudeStorageShape
>() {}

export const StorageLive = Layer.effect(
  MagnitudeStorage,
  Effect.gen(function* () {
    return MagnitudeStorage.of({
      auth: yield* makeAuthStorage(),
      config: yield* makeConfigStorage(),
    })
  })
)
