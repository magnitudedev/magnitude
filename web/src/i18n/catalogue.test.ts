import { describe, expect, it } from "vitest"
import { en, locales, messagesFor, placeholdersOf, type MessageKey } from "./index"

const sourceKeys = Object.keys(en) as MessageKey[]

describe("message catalogues", () => {
  it("gives every locale exactly the source catalogue’s keys", () => {
    const source = [...sourceKeys].sort()
    for (const locale of locales) {
      expect(Object.keys(messagesFor(locale)).sort(), locale).toEqual(source)
    }
  })

  it("keeps every placeholder of the source message, including repeats", () => {
    for (const locale of locales) {
      for (const key of sourceKeys) {
        expect(placeholdersOf(messagesFor(locale)[key]), `${locale}: ${key}`).toEqual(placeholdersOf(en[key]))
      }
    }
  })

  it("has no empty messages", () => {
    for (const locale of locales) {
      for (const key of sourceKeys) {
        expect(messagesFor(locale)[key].trim(), `${locale}: ${key}`).not.toBe("")
      }
    }
  })
})
