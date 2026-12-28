import { BunContext } from "@effect/platform-bun"
import { Effect } from "effect"
import { ToolCallId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { shellTool } from "../../src/tools/shell"
import { machineShell } from "../../src/tools/shell-select"

// Runs one shell command through the tool, printing its live output, so a test can kill this process mid-command.
const [root, command] = process.argv.slice(2)
await Effect.runPromise(shellTool.execute({ command: command! }, {
  callId: ToolCallId.make("fixture"),
  workingDirectory: root!,
  homeDirectory: root!,
  sessionDirectory: root!,
  limitBytes: 50 * 1024,
  shell: machineShell(),
  skills: [],
  saveImage: () => Effect.die("no images here"),
  reportOutput: (tail) => Effect.sync(() => console.log(tail)),
}).pipe(Effect.provide(BunContext.layer)))
