import { useMemo } from "react"
import { Option, type Equivalence } from "effect"
import { Atom, Result, useAtomValue } from "@effect-atom/atom-react"
import { type LocalModelsState } from "@magnitudedev/sdk"
import { useAgentClient } from "../state/agent-client-context"
import {
  LocalModels,
  useLocalModelMutations,
} from "../local-models/service"

export const useLocalInferenceHardware = () => {
  const client = useAgentClient()
  const hardware = useMemo(() => Atom.make((get) =>
    get(client.Models.GetLocalEnvironment({})).result), [client])
  return useAtomValue(hardware)
}
export type LocalInferenceHardwareResult = ReturnType<typeof useLocalInferenceHardware>

export const useLocalModels = () => {
  const client = useAgentClient()
  const service = useMemo(() => client.runtime.atom(LocalModels), [client])
  const state = useMemo(() => Atom.make((get) =>
    Result.flatMap(get(service), (models) => get(models.state))), [service])
  return useAtomValue(state)
}

export const useLocalModelsSelector = <Selection,>(
  selector: (state: LocalModelsState) => Selection,
  equivalent: Equivalence.Equivalence<Selection>,
) => {
  const client = useAgentClient()
  const service = useMemo(() => client.runtime.atom(LocalModels), [client])
  const selection = useMemo(() => {
    let previous = Option.none<Selection>()
    return Atom.make((get) => Option.map(
      Result.value(Result.flatMap(get(service), (models) => get(models.state))),
      (models) => {
        const next = selector(models)
        if (Option.isSome(previous) && equivalent(previous.value, next)) return previous.value
        previous = Option.some(next)
        return next
      },
    ))
  }, [equivalent, selector, service])
  return useAtomValue(selection)
}

export const useCatalogModels = () => {
  const client = useAgentClient()
  const service = useMemo(() => client.runtime.atom(LocalModels), [client])
  const catalog = useMemo(() => Atom.make((get) =>
    Result.flatMap(get(service), (models) => get(models.catalog))), [service])
  return useAtomValue(catalog)
}

export const useCustomModels = () => {
  const client = useAgentClient()
  const service = useMemo(() => client.runtime.atom(LocalModels), [client])
  const custom = useMemo(() => Atom.make((get) =>
    Result.flatMap(get(service), (models) => get(models.custom))), [service])
  return useAtomValue(custom)
}

export const useUnsupportedLocalModels = () => {
  const client = useAgentClient()
  const service = useMemo(() => client.runtime.atom(LocalModels), [client])
  const unsupported = useMemo(() => Atom.make((get) =>
    Result.flatMap(get(service), (models) => get(models.unsupported))), [service])
  return useAtomValue(unsupported)
}

/** Custom models the user hid, for My Models' Hidden filter with Unhide. */
export const useHiddenLocalModels = () => {
  const client = useAgentClient()
  const service = useMemo(() => client.runtime.atom(LocalModels), [client])
  const hidden = useMemo(() => Atom.make((get) =>
    Result.flatMap(get(service), (models) => get(models.hidden))), [service])
  return useAtomValue(hidden)
}

export function useLocalModelActions() {
  return useLocalModelMutations()
}
