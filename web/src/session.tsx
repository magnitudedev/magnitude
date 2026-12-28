import { createContext, useContext, useMemo, type ReactNode } from "react"
import { Atom, Result, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { useAgentClient, type ApplicationPage, type ApplicationSession } from "@magnitudedev/client-common"

const SessionContext = createContext<ApplicationSession | null>(null)

export function SessionProvider({ session, children }: { session: ApplicationSession; children: ReactNode }) {
  return <SessionContext.Provider value={session}>{children}</SessionContext.Provider>
}

/** The connection's application session, resolved once by the app root before pages render. */
export const useSession = (): ApplicationSession => {
  const session = useContext(SessionContext)
  if (session === null) throw new Error("useSession is used outside SessionProvider")
  return session
}

export const useNavigate = () => {
  const session = useSession()
  return useAtomSet(useMemo(() => Atom.fn((page: ApplicationPage) => session.navigate(page)), [session]))
}

/** The OS of the machine running Magnitude, for commands the user runs there; `linux` until it is known. */
export const useServerPlatform = (): string => {
  const client = useAgentClient()
  const query = client.Configuration?.GetServerMachine
  const machine = useAtomValue(query ? query({}) : unknownMachine).result
  return Result.isSuccess(machine) ? machine.value.platform : "linux"
}

/** The home folder of the machine running Magnitude, or undefined until known. */
export const useServerHomeDirectory = (): string | undefined => {
  const client = useAgentClient()
  const query = client.Configuration?.GetServerMachine
  const machine = useAtomValue(query ? query({}) : unknownMachine).result
  return Result.isSuccess(machine) ? machine.value.homeDirectory : undefined
}

const unknownMachine: Atom.Atom<{ readonly result: Result.Result<{ readonly platform: string; readonly homeDirectory: string }, unknown> }> = Atom.make({
  result: Result.initial<{ readonly platform: string; readonly homeDirectory: string }, unknown>(),
})
