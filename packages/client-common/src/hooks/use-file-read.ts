import { useMemo } from "react"
import { Atom, Result, useAtomValue } from "@effect-atom/atom-react"
import { Option } from "effect"
import { Files, type ReadInput } from "../files/service"
import { useAgentClient } from "../state/agent-client-context"

/** A read of a file that stays current while it is shown: it rereads whenever the file changes. */
export const useFileRead = (input: ReadInput) => {
  const client = useAgentClient()
  const service = useMemo(() => client.runtime.atom(Files), [client])
  const { cwd, path, format, offset } = input
  const limit = Option.getOrNull(input.limit)
  const read = useMemo(() => Atom.make((get) =>
    Result.flatMap(get(service), (files) => get(files.read({ cwd, path, format, offset, limit: Option.fromNullable(limit) })).result)),
  [service, cwd, path, format, offset, limit])
  return useAtomValue(read)
}
