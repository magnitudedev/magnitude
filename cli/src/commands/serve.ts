import type { Command } from "@commander-js/extra-typings"

export const registerServeCommand = (program: Command): void => {
  const loadRuntime = () => import("./serve-runtime")
  const serve = program.command("serve").description("Run Magnitude in the foreground")
    .action(() => loadRuntime().then(({ runServe }) => runServe()))
  serve.command("stop").description("Stop the foreground server started by `magnitude serve` (not Desktop or a service-managed server)")
    .action(() => loadRuntime().then(({ runServeStop }) => runServeStop()))
}
