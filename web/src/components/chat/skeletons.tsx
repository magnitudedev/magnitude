import { useUiText } from "../../i18n/draft"
import { CircleNotchIcon, PlusIcon } from "@phosphor-icons/react"
import { MagnitudeMark } from "../magnitude-mark"
import { LoadingRegion, SkeletonLine } from "../page-skeletons"
import { Skeleton } from "../ui/skeleton"

const SIDEBAR_WIDTHS = ["78%", "62%", "85%", "54%", "70%"] as const

/** Placeholder chat history rows in the sidebar while the service starts or chats load. */
export function ChatListSkeleton({ rows = 5 }: { rows?: number }) {
  const trUi = useUiText()
  return (
    <LoadingRegion label={trUi("Loading chats")} className="chat-list" innerClassName="flex flex-col gap-px">
      {Array.from({ length: rows }, (_, index) => (
        <div key={index} className="flex h-8 min-w-0 items-center px-2.5">
          <SkeletonLine className="h-4 w-full text-[13px]" width={SIDEBAR_WIDTHS[index % SIDEBAR_WIDTHS.length]} />
        </div>
      ))}
    </LoadingRegion>
  )
}

/** Placeholder matching the model-picker trigger inside its 32px control row. */
export function ModelPickerSkeleton() {
  return (
    <span className="inline-flex h-8 items-center gap-2 px-2">
      <Skeleton className="size-4 shrink-0 rounded-full" />
      <Skeleton className="h-4 w-44" />
    </span>
  )
}

/**
 * The Chat page before the service or its models are ready, matching either the centered empty-chat
 * geometry (for a new chat) or the bottom-anchored transcript geometry (for an existing chat) with
 * non-interactive placeholders so nothing jumps or becomes prematurely clickable.
 */
export function ChatSkeleton({ startingService = false, stoppingService = false, existing = false }: { startingService?: boolean; stoppingService?: boolean; existing?: boolean }) {
  const trUi = useUiText()
  const label = stoppingService ? trUi("Stopping Magnitude…") : startingService ? trUi("Starting Magnitude…") : trUi("Loading chat…")
  const composer = (
    <div className="chat-column mx-auto w-full shrink-0 pb-4 pt-3">
      <div className="chat-composer rounded-xl border border-slate-300 bg-white p-3 dark:border-slate-700 dark:bg-slate-850">
        <div className="min-h-14 select-none px-1 py-1 text-sm leading-6 text-slate-500 dark:text-slate-600">
          {trUi("Ask Magnitude to do something…")}
        </div>
        <div className="mt-3 flex items-end justify-end gap-2">
          <ModelPickerSkeleton />
          <Skeleton className="size-8 shrink-0" />
        </div>
      </div>
    </div>
  )
  if (!existing) {
    return (
      <section data-ui-region="chat" aria-label={trUi("Chat")} className="flex min-h-0 flex-1 flex-col" data-skeleton="new-chat">
        <div className="mb-4 flex shrink-0 items-center justify-between gap-3">
          <h1 className="min-w-0 truncate border border-transparent font-heading text-[13.5px] font-medium leading-6 tracking-tight">
            {trUi("Chat")}
          </h1>
        </div>
        <LoadingRegion
          label={label}
          className="relative flex min-h-0 flex-1"
          innerClassName="flex min-w-0 flex-1 flex-col"
        >
          <div className="chat-scroll relative min-h-0 flex-1 overflow-y-auto">
            <div className="flex h-full min-h-40 items-center justify-center">
              <MagnitudeMark className="chat-mark opacity-25" />
              <div className="chat-skeleton-welcome">
                <CircleNotchIcon className="size-3.5 shrink-0 motion-safe:animate-spin" />
                <span>{label}</span>
              </div>
            </div>
          </div>
          {composer}
        </LoadingRegion>
      </section>
    )
  }
  return (
    <section data-ui-region="chat" aria-label={trUi("Chat")} className="flex min-h-0 flex-1 flex-col" data-skeleton="existing-chat">
      <div className="mb-4 flex shrink-0 items-center justify-between gap-3">
        <SkeletonLine className="h-6 text-[13.5px]" width="12rem" />
        <span
          aria-hidden="true"
          className="inline-flex h-8 shrink-0 select-none items-center gap-1.5 px-2.5 text-[13px] font-medium text-slate-600 opacity-50 dark:text-slate-400"
        >
          <PlusIcon className="size-4 shrink-0" />
          {trUi("New chat")}
        </span>
      </div>
      <LoadingRegion label={label} className="flex min-h-0 flex-1 flex-col" innerClassName="flex min-h-0 flex-1 flex-col">
        <div className="chat-scroll min-h-0 flex-1 overflow-y-auto">
          {startingService || stoppingService ? (
            <div className="flex h-full min-h-40 items-center justify-center">
              <div className="flex items-center gap-2 whitespace-nowrap text-xs text-slate-500">
                <CircleNotchIcon className="size-3.5 shrink-0 motion-safe:animate-spin" />
                <span>{label}</span>
              </div>
            </div>
          ) : (
            <div className="chat-column mx-auto space-y-8 pb-8 pt-7 pr-1">
              <div className="ml-auto flex w-48 max-w-[88%] flex-col items-end">
                <div className="w-full rounded-2xl bg-slate-150 px-4 py-3 dark:bg-slate-800">
                  <SkeletonLine className="h-6 text-sm" width="82%" />
                </div>
              </div>
              <div className="space-y-2">
                <SkeletonLine className="h-5 text-sm" width="92%" />
                <SkeletonLine className="h-5 text-sm" width="76%" />
                <SkeletonLine className="h-5 text-sm" width="48%" />
              </div>
            </div>
          )}
        </div>
        {composer}
      </LoadingRegion>
    </section>
  )
}

/** Placeholder transcript shown while opening an existing conversation. */
export function ChatTranscriptSkeleton() {
  const trUi = useUiText()
  return (
    <LoadingRegion
      label={trUi("Loading conversation…")}
      className="chat-column mx-auto pb-8 pt-7 pr-1"
      innerClassName="space-y-8"
    >
      <div className="ml-auto flex w-48 max-w-[88%] flex-col items-end">
        <div className="w-full rounded-2xl bg-slate-150 px-4 py-3 dark:bg-slate-800">
          <SkeletonLine className="h-6 text-sm" width="82%" />
        </div>
      </div>
      <div className="space-y-2">
        <SkeletonLine className="h-5 text-sm" width="92%" />
        <SkeletonLine className="h-5 text-sm" width="76%" />
        <SkeletonLine className="h-5 text-sm" width="48%" />
      </div>
    </LoadingRegion>
  )
}

/** Placeholder for Settings → Chat while servable models and defaults are still loading. */
export function ChatModelSettingsSkeleton() {
  const trUi = useUiText()
  return (
    <LoadingRegion label={trUi("Loading chat settings")} className="mt-4">
      <div className="rounded-lg border border-slate-300 bg-white dark:border-slate-750 dark:bg-slate-850">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 px-4 py-3 dark:border-slate-800">
          <div className="min-w-0 flex-1 space-y-1">
            <SkeletonLine className="h-5 text-sm" width="4.5rem" />
            <SkeletonLine className="h-4 text-xs" width="18rem" />
          </div>
          <Skeleton className="h-8 w-72 max-w-full shrink-0" />
        </div>
        <div className="space-y-4 p-4">
          <div className="flex items-center justify-between gap-4">
            <SkeletonLine className="h-5 text-sm" width="8rem" />
            <Skeleton className="h-7 w-40 shrink-0" />
          </div>
          <SkeletonLine className="h-4 text-xs" width="14rem" />
          <Skeleton className="h-20 w-full" />
        </div>
      </div>
    </LoadingRegion>
  )
}
