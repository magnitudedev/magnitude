import { useEffect, useMemo, useRef } from "react"
import { Effect } from "effect"
import { Atom, Result, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { DEFAULT_ACCENT_HUE } from "@magnitudedev/client-common"
import type { AccentPreference } from "@magnitudedev/sdk/desktop-host"
import { accentReadError } from "../appearance"
import { useSession } from "../session"
import { getAccentPreference, setAccentPreference, useAccentPreference } from "../stores/appearance-store"
import { ErrorNotice } from "./error-notice"
import { SettingsRow } from "./settings-row"
import { Button } from "./ui/button"

export function AccentColorRow() {
  const session = useSession()
  const accent = useAccentPreference()
  const saved = useRef(accent)
  const slider = useRef<HTMLInputElement>(null)
  const readError = useAtomValue(accentReadError)
  const saveAccent = useMemo(() => Atom.fn((next: AccentPreference) => session.saveAccent(next).pipe(
    Effect.tap(() => Effect.sync(() => { saved.current = next })),
    Effect.tapError(() => Effect.sync(() => setAccentPreference(saved.current))))), [session])
  const save = useAtomSet(saveAccent)
  const saving = useAtomValue(saveAccent)
  // React's onChange follows every step of a drag; the native event fires once the hue is settled.
  useEffect(() => {
    const input = slider.current
    const commit = () => save(getAccentPreference())
    input?.addEventListener("change", commit)
    return () => input?.removeEventListener("change", commit)
  }, [save])
  return <SettingsRow
    label="Accent color"
    hint="Colors buttons, links, and text, and lightly tints backgrounds. Text stays easy to read."
    alert={!saving.waiting && Result.isFailure(saving)
      ? <ErrorNotice title="Your accent color wasn’t saved" description="Your previous color is still in use." />
      : readError ? <ErrorNotice title="Couldn’t read your saved accent color" description="The default color is being used for this window." /> : undefined}
    control={<>
      {accent !== null && <Button size="sm" variant="ghost" onClick={() => { setAccentPreference(null); save(null) }}>Reset</Button>}
      <span aria-hidden className="size-4 shrink-0 rounded-full bg-blue-600 dark:bg-blue-500" />
      <div className="w-48">
        <input
          ref={slider}
          type="range"
          aria-label="Accent color hue"
          min={0}
          max={359}
          step={1}
          value={accent ?? DEFAULT_ACCENT_HUE}
          onChange={event => setAccentPreference(Number(event.target.value))}
          className="settings-limit-slider settings-hue-slider block"
        />
      </div>
    </>}
  />
}
