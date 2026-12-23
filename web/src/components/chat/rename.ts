import { Option } from "effect"
import type { RenameSessionPayload, SessionId } from "@magnitudedev/sdk"

/**
 * A session's title being edited, with the title it had when editing began: a rename is a
 * compare-and-set from that title, so a rename made meanwhile fails rather than being overwritten.
 */
export interface SessionTitleEdit {
  readonly sessionId: SessionId
  readonly from: string
}

/** The rename an edit saves as, unless its title is blank. */
export const renameOf = (edit: SessionTitleEdit, title: string): Option.Option<RenameSessionPayload> =>
  Option.map(Option.liftPredicate(title.trim(), (trimmed) => trimmed !== ""), (trimmed) => ({ ...edit, title: trimmed }))
