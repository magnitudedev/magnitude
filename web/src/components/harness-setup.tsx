import { useUiText } from "../i18n/draft"
import { useId, useState, type ReactNode } from "react"
import { Result, useAtomValue } from "@effect-atom/atom-react"
import { Brand, Effect } from "effect"
import { CaretDownIcon, CheckIcon, CopyIcon } from "@phosphor-icons/react"
import { HARNESS_PRIORITY, type HarnessId, type HarnessSetupPlatform, type ProviderModelId } from "@magnitudedev/sdk"
import { useAgentClient } from "@magnitudedev/client-common"
import { writeClipboardText } from "../lib/clipboard"
import { CopyCommand } from "./copy-command"
import { ErrorNotice } from "./error-notice"
import { HarnessLogo } from "./harness-logo"
import { pageLayout } from "./page-layout"
import { Button } from "./ui/button"

const harnessNames: Record<Brand.Brand.Unbranded<HarnessId>, string> = {
  pi: "Pi",
  opencode: "OpenCode",
  hermes: "Hermes",
  openclaw: "OpenClaw",
  codex: "Codex",
  "claude-code": "Claude Code",
  "oh-my-pi": "Oh My Pi",
  cline: "Cline",
}

/**
 * A browser can't know where its viewer's agents run, so it never configures them in place. Each
 * harness offers a prompt to paste into an agent on the viewer's computer, which applies the setup
 * and ends by telling them how to start the harness.
 */
export function HarnessSetupList({ defaultModel, origin, remote, platform }: {
  defaultModel: ProviderModelId | undefined
  origin: string
  remote: boolean
  platform: HarnessSetupPlatform
}) {
  const trUi = useUiText()
  return <section aria-label={trUi("Agents")}>
    <p className="mb-4 text-sm text-slate-500">{trUi("Copy an agent’s setup prompt and paste it into that agent, or any coding agent, on the computer you’re using now.")}</p>
    <div className={pageLayout.harnessGrid}>
      {HARNESS_PRIORITY.map(harness => {
        const name = harnessNames[Brand.unbranded(harness)]
        return defaultModel === undefined
          ? <article key={harness} aria-label={name} className={pageLayout.harnessCard}>
            <SetupHeader harness={harness} name={name}><Button disabled>{trUi("Copy setup prompt")}</Button></SetupHeader>
          </article>
          : <SetupCard key={harness} harness={harness} name={name} model={defaultModel} origin={origin} remote={remote} platform={platform} />
      })}
    </div>
  </section>
}

function SetupHeader({ harness, name, children }: { harness: HarnessId; name: string; children: ReactNode }) {
  return <div className="flex flex-wrap items-center justify-between gap-4 md:flex-nowrap">
    <div className="flex min-w-0 items-center gap-3">
      <HarnessLogo id={harness} name={name} />
      <h3 className="text-lg font-semibold">{name}</h3>
    </div>
    <div className="ml-auto flex shrink-0 items-center gap-4">{children}</div>
  </div>
}

function SetupCard({ harness, name, model, origin, remote, platform }: {
  harness: HarnessId
  name: string
  model: ProviderModelId
  origin: string
  remote: boolean
  platform: HarnessSetupPlatform
}) {
  const trUi = useUiText()
  const client = useAgentClient()
  const setup = useAtomValue(client.Connections.DescribeHarnessSetup({ harness, model, platform, origin, remote })).result
  const [open, setOpen] = useState(false)
  const [copied, setCopied] = useState(false)
  const [failed, setFailed] = useState(false)
  const promptId = useId()
  const copy = (prompt: string) => Effect.runFork(writeClipboardText(prompt).pipe(
    Effect.tap(() => Effect.sync(() => { setCopied(true); setFailed(false) })),
    Effect.zipRight(Effect.sleep("3 seconds")),
    Effect.tap(() => Effect.sync(() => setCopied(false))),
    Effect.catchAll(() => Effect.sync(() => { setCopied(false); setFailed(true) })),
  ))
  const ready = Result.isSuccess(setup)
  return <article aria-label={name} className={pageLayout.harnessCard}>
    <SetupHeader harness={harness} name={name}>
      {!Result.isFailure(setup) && <>
        <button type="button" aria-expanded={open} aria-controls={promptId} disabled={!ready} onClick={() => setOpen(value => !value)} className="inline-flex cursor-pointer items-center gap-1 rounded text-sm font-medium text-slate-600 transition-colors hover:text-slate-900 focus-visible:text-slate-900 focus-visible:outline-2 focus-visible:outline-blue-500 disabled:cursor-default disabled:opacity-50 dark:text-slate-400 dark:hover:text-slate-100 dark:focus-visible:text-slate-100">{trUi("Show prompt")}<CaretDownIcon aria-hidden="true" className={`size-3.5 transition-transform ${open ? "rotate-180" : ""}`} /></button>
        <Button aria-label={trUi("Copy {name} setup prompt", { name })} disabled={!ready} onClick={() => ready && copy(setup.value.prompt)}>
          {copied ? <CheckIcon aria-hidden="true" /> : <CopyIcon aria-hidden="true" />}{copied ? trUi("Copied") : trUi("Copy setup prompt")}
        </Button>
      </>}
    </SetupHeader>
    {Result.isFailure(setup) && <ErrorNotice title={trUi("Couldn’t prepare the setup prompt")} description={trUi("Check that a model is still downloaded, then try again.")} className="mt-3" />}
    {copied && <span role="status" className="sr-only">{name}{" "}{trUi("setup prompt copied")}</span>}
    {failed && <ErrorNotice title={trUi("Couldn’t copy to the clipboard")} className="mt-3" />}
    {open && ready && <div id={promptId} className="mt-4"><CopyCommand multiline command={setup.value.prompt} label={trUi("Copy the {name} prompt shown", { name })} /></div>}
  </article>
}
