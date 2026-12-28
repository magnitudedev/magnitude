import { Effect, Option, Stream } from 'effect'
import { diffDecoded } from './diff'
import type { CompiledMap, DecodedPatchOp, DecodedValue, PatchApplyError } from './types'

export type PatchStreamEvent<A> =
  | { readonly _tag: 'state'; readonly value: A }
  | { readonly _tag: 'patch'; readonly ops: readonly DecodedPatchOp[] }

/**
 * A stream of states as a first full state, then one patch batch per state that differs from the
 * one before. Each batch is the diff of two states, so a client applying them converges by
 * construction; a reconnect starts again from a full state.
 */
export const patchStream = <A extends DecodedValue, E, R>(
  states: Stream.Stream<A, E, R>,
  compiled: CompiledMap<DecodedValue>,
): Stream.Stream<PatchStreamEvent<A>, E | PatchApplyError, R> =>
  states.pipe(
    Stream.mapAccumEffect(Option.none<A>(), (previous, next) => Option.match(previous, {
      onNone: () => Effect.succeed([Option.some(next), Option.some<PatchStreamEvent<A>>({ _tag: 'state', value: next })] as const),
      onSome: (last) => last === next
        ? Effect.succeed([previous, Option.none<PatchStreamEvent<A>>()] as const)
        : Effect.map(diffDecoded(last, next, compiled), (ops) => [
            Option.some(next),
            ops.length === 0 ? Option.none<PatchStreamEvent<A>>() : Option.some<PatchStreamEvent<A>>({ _tag: 'patch', ops }),
          ] as const),
    })),
    Stream.filterMap((event) => event),
  )
