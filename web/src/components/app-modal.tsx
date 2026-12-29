import { useUiText } from "../i18n/draft"
import type { ReactNode } from "react"
import { BookOpenIcon, ArrowUpRightIcon, XIcon } from "@phosphor-icons/react"
import { Button } from "./ui/button"
import { Dialog, DialogClose, DialogContent, DialogTitle } from "./ui/dialog"

/** The overlay Settings opens in over the page: onboarding's size, its title and close, and a body. */
export function AppModal({ title, onClose, children, kind }: { title: ReactNode; onClose: () => void; children: ReactNode; kind?: "settings" }) {
  const trUi = useUiText()
  return <Dialog open onOpenChange={open => { if (!open) onClose() }}>
    <DialogContent initialFocus={kind === "settings" ? () => document.querySelector<HTMLElement>('[data-ui-region="settings-sections"] [aria-current]') ?? true : undefined} showCloseButton={false} className="flex h-[88vh] flex-col gap-0 overflow-hidden p-0 sm:max-w-4xl">
      <div className="flex shrink-0 items-center justify-between gap-4 border-b border-slate-200 px-6 py-4 dark:border-slate-750">
        <DialogTitle className="truncate font-heading text-lg font-semibold">{title}</DialogTitle>
        {kind === "settings" && <a className="workspace-docs" href="https://docs.magnitude.dev" target="_blank" rel="noreferrer">
          <BookOpenIcon size={17} />{trUi("Docs")}<ArrowUpRightIcon size={14} />
        </a>}
        <DialogClose render={<Button variant="ghost" size="icon-sm" aria-label={trUi("Close")} />}><XIcon /></DialogClose>
      </div>
      <div className="flex min-h-0 flex-1 flex-col">{children}</div>
    </DialogContent>
  </Dialog>
}

/** A modal's scrolling content area. */
export function ModalBody({ children }: { children: ReactNode }) {
  return <div className="min-h-0 flex-1 overflow-y-auto px-6 pb-6 pt-5">{children}</div>
}
