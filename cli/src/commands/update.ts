import { Argument, type Command } from "@commander-js/extra-typings"

const loadRuntime = () => import("./update-runtime")

export const registerUpdateCommand = (program: Command): void => {
  program
    .command("update")
    .description("Check, download, install, pin or unpin application updates")
    .addArgument(new Argument("[action]", "install [version]: installs the latest release or switches to and pins a specific version; pin/unpin freezes or resumes updates").choices(["check", "status", "download", "install", "discard", "pin", "unpin"]).default("check"))
    .addArgument(new Argument("[version]", "Specific version to install and pin (used with `install` or `pin`)"))
    .action((action, version) => loadRuntime().then(({ runUpdate }) => runUpdate(action, version)))
}
