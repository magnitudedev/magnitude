import { applyChatUpdate, Chat as Rpcs } from "@magnitudedev/sdk"
import { Group, QueryClient } from "@magnitudedev/effect-query"
import { mutation, query, streamQuery } from "./bind"

const ListChats = query(Rpcs.list, (client) => client.chat.list)
const WatchChat = streamQuery(Rpcs.watch, (client) => client.chat.watch, {
  reduce: applyChatUpdate,
  gcTime: "5 seconds",
})
const StartChat = mutation(Rpcs.start, (client) => client.chat.start)
const SendChatMessage = mutation(Rpcs.send, (client) => client.chat.send)
const RetryChatResponse = mutation(Rpcs.retry, (client) => client.chat.retry)
const StopChatResponse = mutation(Rpcs.stop, (client) => client.chat.stop)
const RenameChat = mutation(Rpcs.rename, (client) => client.chat.rename)
const RemoveChat = mutation(Rpcs.remove, (client) => client.chat.remove)
const ReadChatAttachment = query(Rpcs.readAttachment, (client) => client.chat.readAttachment)
const ListChatModelDefaults = query(Rpcs.listModelDefaults, (client) => client.chat.listModelDefaults)
const SaveChatModelDefaults = mutation(Rpcs.saveModelDefaults, (client) => client.chat.saveModelDefaults, {
  synchronize: () => QueryClient.invalidate(ListChatModelDefaults.match({})),
})
const ClearChatModelDefaults = mutation(Rpcs.clearModelDefaults, (client) => client.chat.clearModelDefaults, {
  synchronize: () => QueryClient.invalidate(ListChatModelDefaults.match({})),
})

export const Chat = Group.make({
  ListChats,
  WatchChat,
  StartChat,
  SendChatMessage,
  RetryChatResponse,
  StopChatResponse,
  RenameChat,
  RemoveChat,
  ReadChatAttachment,
  ListChatModelDefaults,
  SaveChatModelDefaults,
  ClearChatModelDefaults,
})
