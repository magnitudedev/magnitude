/** Whether a key belongs to an IME composition (keyCode 229 where isComposing isn't set); such keys are the IME's. */
export const composingKey = (composing: boolean, keyCode: number) => composing || keyCode === 229

/** IME uses Enter to commit a composition; it must never submit the draft. */
export const submitsChatMessage = (key: string, shift: boolean, composing: boolean, keyCode: number) => key === "Enter" && !shift && !composingKey(composing, keyCode)

/** What a key does to a chat name being edited: Enter saves it and Escape drops the edit, but neither does while an IME composes the name. */
export const renameKey = (key: string, composing: boolean, keyCode: number): "save" | "cancel" | undefined => {
  if (composingKey(composing, keyCode)) return undefined
  return key === "Enter" ? "save" : key === "Escape" ? "cancel" : undefined
}
