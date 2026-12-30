import { Effect, Option, Schema } from "effect"
import { AccentHue, AppearancePreference } from "@magnitudedev/sdk/desktop-host"
import { ApplicationHostFailed, type ApplicationHost } from "@magnitudedev/client-common"
import { renderApplication } from "../run"

const APPEARANCE_KEY = "magnitude:appearance"
const ACCENT_KEY = "magnitude:accent-hue"
const decodeAccent = Schema.decodeUnknownOption(Schema.compose(Schema.NumberFromString, AccentHue))

/** A browser keeps the viewer's preferences; everything about the server comes from ACN. */
const host: ApplicationHost = {
  window: Option.none(),
  appearance: {
    read: Effect.try({ try: () => window.localStorage.getItem(APPEARANCE_KEY), catch: () => new ApplicationHostFailed({ message: "The saved appearance could not be read." }) }).pipe(
      Effect.map(value => Schema.is(AppearancePreference)(value) ? value : "system" as const),
    ),
    save: preference => Effect.try({ try: () => window.localStorage.setItem(APPEARANCE_KEY, preference), catch: () => new ApplicationHostFailed({ message: "The appearance could not be saved in this browser." }) }),
    readAccent: Effect.try({ try: () => window.localStorage.getItem(ACCENT_KEY), catch: () => new ApplicationHostFailed({ message: "The saved accent color could not be read." }) }).pipe(
      Effect.map(value => Option.getOrNull(decodeAccent(value))),
    ),
    saveAccent: accent => Effect.try({
      try: () => accent === null ? window.localStorage.removeItem(ACCENT_KEY) : window.localStorage.setItem(ACCENT_KEY, String(accent)),
      catch: () => new ApplicationHostFailed({ message: "The accent color could not be saved in this browser." }),
    }),
  },
  zoom: Option.none(),
  shell: Option.none(),
}

renderApplication({ host, origin: Effect.succeed(window.location.origin), navigation: "location", canSignIn: true, reconnect: "OnConnect" })
