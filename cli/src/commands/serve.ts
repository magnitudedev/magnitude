import type { Command } from "@commander-js/extra-typings"

export const registerServeCommand = (program: Command): void => {
  const loadRuntime = () => import("./serve-runtime")
  const serve = program.command("serve").description("Run Magnitude in the foreground")
    .action(() => loadRuntime().then(({ runServe }) => runServe()))
  serve.command("stop").description("Stop the Magnitude server started by `magnitude serve`")
    .action(() => loadRuntime().then(({ runServeStop }) => runServeStop()))
}
