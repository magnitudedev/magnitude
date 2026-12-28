import { admitsPkexecCommand } from "./startup/pkexec-admission"
import { ignoreClosedOutput } from "./startup/closed-output"
import { createProgram } from "./program"

ignoreClosedOutput(process.stdout)

if (!admitsPkexecCommand(process.argv.slice(2), process.getuid?.(), process.env)) {
  process.stderr.write("Under pkexec, Magnitude runs only its update installer.\n")
  process.exit(1)
}

await createProgram().parseAsync()
