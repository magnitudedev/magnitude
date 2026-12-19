/** Whether a key belongs to an IME composition (keyCode 229 where isComposing isn't set); such keys are the IME's. */
export const composingKey = (composing: boolean, keyCode: number) => composing || keyCode === 229

/** IME uses Enter to commit a composition; it must never submit the draft. */
export const submitsChatMessage = (key: string, shift: boolean, composing: boolean, keyCode: number) => key === "Enter" && !shift && !composingKey(composing, keyCode)
