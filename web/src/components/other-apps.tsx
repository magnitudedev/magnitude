import { useUiText } from "../i18n/draft"
import { useState } from "react"
import { ArrowUpRightIcon, CaretDownIcon } from "@phosphor-icons/react"
import { CopyCommand } from "./copy-command"
import { exampleRequest } from "./example-request"

/** The inference API for other apps; from another device it describes the key that device must send. */
export function OtherApps({ origin, model, platform, remote = false, networkAccess = false, onOpenSettings }: {
  origin: string
  model: string | undefined
  platform: string
  remote?: boolean
  networkAccess?: boolean
  onOpenSettings: () => void
}) {
  const trUi = useUiText()
  const [protocol, setProtocol] = useState<"OpenAI" | "Anthropic">("OpenAI")
  const [example, toggle] = useState(false)
  const urls = { OpenAI: origin + "/inference/v1", Anthropic: origin + "/inference/anthropic" }
  const docs = "https://docs.magnitude.dev/integrations/other-agents"
  return (
    <section className="workspace-api" aria-label={trUi("Manual setup")}>
      <div className="workspace-sectionhead">
        <h2>{trUi("Manual setup")}</h2>
        <a href={docs} target="_blank" rel="noreferrer">
          {trUi("Learn more")}{" "}<ArrowUpRightIcon size={13} />
        </a>
      </div>
      <div className="workspace-api-body">
        <div className="workspace-protocols">
          {(["OpenAI", "Anthropic"] as const).map((p) => (
            <button key={p} aria-pressed={p === protocol} onClick={() => setProtocol(p)}>
              {trUi("{protocol} compatible", { protocol: p })}
            </button>
          ))}
        </div>

        <div className="workspace-endpoints">
          <div className="workspace-endpoint">
            <h3>{trUi("Base URL")}</h3>
            <CopyCommand key={protocol} label={trUi("Copy {protocol} base URL", { protocol })} command={urls[protocol]} />
          </div>
        </div>
        <div className="workspace-api-help">
          <span>
            {remote ? trUi("Send the Network access key · Copy the key from Network access in ") : networkAccess ? trUi("Any API key works · Other devices use the address and API key under Network access in ") : trUi("Any API key works · ")}
            <button onClick={onOpenSettings}>{remote || networkAccess ? trUi("Settings") : trUi("Network access in Settings")}</button>
          </span>
          {protocol === "OpenAI" && (
            <button aria-expanded={example} onClick={() => toggle(!example)}>
              {trUi("Example request")}
              <CaretDownIcon size={13} />
            </button>
          )}
        </div>
        {example && protocol === "OpenAI" && (
          <CopyCommand
            multiline
            command={exampleRequest(urls.OpenAI, model ?? "MODEL_ID", platform, remote)}
            label={trUi("Copy example request")}
          />
        )}
      </div>
    </section>
  )
}
