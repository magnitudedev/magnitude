/**
 * The source catalogue. Every other locale is typed against these keys, so a
 * missing or renamed message is a compile error, and the catalogue test guards
 * the placeholders.
 */
export const en = {
  "settings.title": "Settings",
  "settings.section": "Settings section",
  "settings.sections": "Settings sections",
  "settings.back": "Back",
  "settings.modelLocations": "Model locations",
  "settings.couldNotDisplay.title": "This section couldn’t be displayed",
  "settings.couldNotDisplay.description": "Try again, or switch to another Settings section.",
  "settings.tryAgain": "Try again",

  "settings.tab.general": "General",
  "settings.tab.chat": "Chat",
  "settings.tab.storage": "Storage",
  "settings.tab.network": "Network",
  "settings.tab.usage": "Usage",
  "settings.tab.about": "About",

  "settings.theme": "Theme",
  "settings.theme.system": "System",
  "settings.theme.light": "Light",
  "settings.theme.dark": "Dark",
  "settings.theme.notSaved": "Your theme wasn’t saved",
  "settings.theme.notSaved.description": "Your previous appearance setting is still in use.",
  "settings.theme.unreadable": "Couldn’t read your saved theme",
  "settings.theme.unreadable.description": "System appearance is being used for this window.",

  "settings.language": "Language",
  "settings.language.hint": "Follows your system language unless you choose one.",

  "settings.signOut": "Signed in from another device",
  "settings.signOut.hint": "This browser controls Magnitude at {host}.",
  "settings.signOut.action": "Sign out",
  "settings.signOut.failed": "Couldn’t sign out",
  "settings.signOut.failed.description": "Check that this device can still reach Magnitude, then try again.",
} as const

export type MessageKey = keyof typeof en
export type Messages = Record<MessageKey, string>
export type MessageParams = Record<string, string | number>

/** The `{name}` placeholders a message expects, in order and including repeats. */
export const placeholdersOf = (message: string): ReadonlyArray<string> =>
  [...message.matchAll(/\{(\w+)\}/g)].map(match => match[1] ?? "")

/** Fills `{name}` placeholders; an unknown placeholder is left untouched rather than swallowed. */
export const interpolate = (message: string, params?: MessageParams): string =>
  params === undefined
    ? message
    : message.replace(/\{(\w+)\}/g, (placeholder, name: string) =>
        params[name] === undefined ? placeholder : String(params[name]))
