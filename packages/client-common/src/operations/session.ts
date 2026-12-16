import { Session as Rpcs } from "@magnitudedev/sdk"
import { Group, QueryClient } from "@magnitudedev/effect-query"
import { applySessionWatch } from "../session/watch"
import { mutation, query, streamQuery } from "./bind"

const ListSessions = query(Rpcs.list, (client) => client.session.list)
const WatchSession = streamQuery(Rpcs.watch, (client) => client.session.watch, {
  reduce: applySessionWatch,
  gcTime: "1 second",
})
const SendMessage = mutation(Rpcs.send, (client) => client.session.send)
const SendNow = mutation(Rpcs.sendNow, (client) => client.session.sendNow)
const WithdrawMessage = mutation(Rpcs.withdraw, (client) => client.session.withdraw)
const StopTurn = mutation(Rpcs.stop, (client) => client.session.stop)
const SelectModel = mutation(Rpcs.selectModel, (client) => client.session.selectModel)
const RenameSession = mutation(Rpcs.rename, (client) => client.session.rename)
const RemoveSession = mutation(Rpcs.remove, (client) => client.session.remove)
const ReadToolOutput = query(Rpcs.readToolOutput, (client) => client.session.readToolOutput)
const ReadAttachment = query(Rpcs.readAttachment, (client) => client.session.readAttachment)
const ListModelDefaults = query(Rpcs.listModelDefaults, (client) => client.session.listModelDefaults)
const SaveModelDefaults = mutation(Rpcs.saveModelDefaults, (client) => client.session.saveModelDefaults, {
  synchronize: () => QueryClient.invalidate(ListModelDefaults.match({})),
})
const ClearModelDefaults = mutation(Rpcs.clearModelDefaults, (client) => client.session.clearModelDefaults, {
  synchronize: () => QueryClient.invalidate(ListModelDefaults.match({})),
})

export const Session = Group.make({
  ListSessions,
  WatchSession,
  SendMessage,
  SendNow,
  WithdrawMessage,
  StopTurn,
  SelectModel,
  RenameSession,
  RemoveSession,
  ReadToolOutput,
  ReadAttachment,
  ListModelDefaults,
  SaveModelDefaults,
  ClearModelDefaults,
})
