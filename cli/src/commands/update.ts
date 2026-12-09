import { Argument, type Command } from "@commander-js/extra-typings"

const loadRuntime = () => import("./update-runtime")

export const registerUpdateCommand = (program: Command): void => {
  program
    .command("update")
    .description("Update Magnitude to the latest release or a specific version")
    .addArgument(new Argument("[actionOrVersion]", "Optional version (e.g. 0.3.23) or subcommand: check, status, download, install, discard, pin, unpin"))
    .addArgument(new Argument("[version]", "Specific version to install or pin (used with `install` or `pin`)"))
    .action((actionOrVersion, version) => loadRuntime().then(({ runUpdate }) => runUpdate(actionOrVersion, version)))
}
