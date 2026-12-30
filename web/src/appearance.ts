import { Atom } from "@effect-atom/atom-react"

/** Set at startup when the saved appearance couldn't be read; the window then follows the system. */
export const appearanceReadError = Atom.keepAlive(Atom.make<string | null>(null))

/** Set at startup when the saved accent color couldn't be read; the window then uses Magnitude's blue. */
export const accentReadError = Atom.keepAlive(Atom.make<string | null>(null))

/** Set at startup when the saved desktop zoom couldn't be read; the window then uses 100%. */
export const uiZoomReadError = Atom.keepAlive(Atom.make<string | null>(null))
