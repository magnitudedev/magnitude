import type { ReactNode } from "react"
import { StarIcon } from "@phosphor-icons/react"
import { Skeleton } from "../ui/skeleton"
import { LoadingRegion, SkeletonLine } from "../page-skeletons"
import { cn } from "@/lib/utils"
import { cardClass, Section } from "./parts"

/** The machine card before the hardware report, laid out as `MachineCard`: its photo, name and two figures. */
export function MachineCardSkeleton({ disclosure = false }: { disclosure?: boolean } = {}) {
  return <LoadingRegion label="Reading your hardware" className={cn(cardClass, disclosure && "overflow-hidden", "px-5 py-4")}>
    <div className="flex flex-wrap items-center gap-x-4 gap-y-4">
      <Skeleton className="aspect-[4/3] w-16 shrink-0" />
      <div className="min-w-56 flex-1">
        <h2 className="font-heading text-base font-semibold">Your machine</h2>
        <SkeletonLine className="h-[21px] text-[14px]" width="14rem" />
      </div>
      <div className="grid shrink-0 grid-cols-2 items-start gap-8">
        {[0, 1].map(index => <div key={index}>
          <SkeletonLine className="h-4 text-xs" width={index ? "3.75rem" : "3.25rem"} />
          <SkeletonLine className="mt-0.5 h-7 text-xl" width="3.5rem" />
        </div>)}
      </div>
    </div>
    {disclosure && <div className="flex w-full items-center justify-between gap-4 border-t border-slate-200/80 px-5 py-2.5 dark:border-slate-750/80">
      <SkeletonLine className="h-4 w-20" />
      <SkeletonLine className="h-4 w-16" />
    </div>}
  </LoadingRegion>
}

/** An opened recommendation's body: its quant ladder, how the chosen quant runs, and its download when it has one. */
function OpenedModelSkeleton({ footer }: { footer: boolean }) {
  return <div className="border-t border-slate-200 bg-slate-50/60 px-4 py-4 dark:border-slate-750 dark:bg-slate-900/40">
    <div className="grid grid-cols-4 gap-2">
      {[0, 1, 2, 3].map(rung => <div key={rung} className="rounded-lg border border-slate-200 bg-white px-3 py-2.5 dark:border-slate-750 dark:bg-slate-850">
        <SkeletonLine className="h-5 text-[13px]" width="2.5rem" />
        <SkeletonLine className="h-4 text-[11px]" width="70%" />
        <span className="mt-2.5 flex items-baseline justify-between gap-2">
          <SkeletonLine className="h-5 text-[13px]" width="3.5rem" />
          <SkeletonLine className="h-4 text-xs" width="2.5rem" />
        </span>
      </div>)}
    </div>
    <div className="mt-4">
      <SkeletonLine className="mb-2 h-4 text-xs" width="11rem" />
      <Skeleton className="h-2 w-full rounded-full" />
      <SkeletonLine className="mt-2 h-4 text-[11px]" width="16rem" />
    </div>
    {footer && <div className="mt-4 flex justify-end"><Skeleton className="h-8 w-36" /></div>}
  </div>
}

/**
 * Offered models: lab mark, name and quant line, speed and size, and the selection mark. Recommendations open their
 * first model, so their skeleton opens its first card too (`firstOpened`), with the download it will offer (`footer`).
 */
export function OfferedModelsSkeleton({ count = 3, firstOpened = false, footer = false }: { count?: number; firstOpened?: boolean; footer?: boolean }) {
  return <LoadingRegion label="Choosing models for your machine" className="space-y-2">
    {Array.from({ length: count }, (_, index) => <div key={index} className={cn(cardClass, "overflow-hidden")}>
      <div className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-4 px-4 py-3">
        <Skeleton className="size-10" />
        <span className="min-w-0">
          <SkeletonLine className="h-[21px] text-[14px]" width={index % 2 ? "9rem" : "12rem"} />
          <SkeletonLine className="mt-0.5 h-4 text-xs" width="60%" />
        </span>
        <span className="flex items-center gap-4">
          <span className="grid grid-cols-[84px_64px] gap-4">
            {[0, 1].map(cell => <span key={cell} className="flex w-full flex-col items-end">
              <SkeletonLine className="h-[22px] justify-end text-[15px]" width={cell ? "3.5rem" : "4.5rem"} />
              <SkeletonLine className="h-[16px] justify-end text-[11px]" width={cell ? "2.5rem" : "4rem"} />
            </span>)}
          </span>
          <Skeleton className="size-5 rounded-full" />
        </span>
      </div>
      {firstOpened && index === 0 && <OpenedModelSkeleton footer={footer} />}
    </div>)}
  </LoadingRegion>
}

/**
 * The Models page under its title before its data, laid out as the page it becomes before any model is downloaded:
 * the card that says so, then "Recommended for your machine" with its filter and its cards, the first opened with its
 * download. While the service is still starting, only assistive technology hears so; nothing visible is added.
 */
export function ModelsSkeleton({ startingService = false, stoppingService = false }: { startingService?: boolean; stoppingService?: boolean }) {
  return <div>
    {stoppingService
      ? <span role="status" className="sr-only">Stopping Magnitude…</span>
      : startingService && <span role="status" className="sr-only">Starting Magnitude…</span>}
    <LoadingRegion label="Loading your models">
      <SkeletonLine className="h-5 text-sm" width="22rem" />
    </LoadingRegion>
    <Section title="Recommended for your machine" className="mt-6" aside={<Skeleton className="h-4 w-48" />}>
      <OfferedModelsSkeleton firstOpened footer />
    </Section>
  </div>
}

export function PicksLoading({
  overlay,
}: {
  overlay?: ReactNode
} = {}) {
  return (
      <section aria-label="Magnitude Picks" className="picks-skeleton">
        <div>
          <span className="font-heading">
            <StarIcon weight="fill" aria-hidden="true" />
            Magnitude Picks
          </span>
        </div>
        <div className="relative">
          <div className={overlay ? "opacity-45" : undefined}>
            <LoadingRegion label="Choosing models for your machine">
              {[0, 1, 2].map((i) => (
                <div key={i}>
                  <div>
                    <Skeleton />
                    <span>
                      <Skeleton />
                      <Skeleton />
                    </span>
                  </div>
                  <Skeleton />
                  <Skeleton />
                  <Skeleton />
                </div>
              ))}
            </LoadingRegion>
          </div>
          {overlay}
        </div>
      </section>
  )
}
