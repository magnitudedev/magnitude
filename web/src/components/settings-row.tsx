import type { ReactNode } from "react"

export function SettingsHeading({ label, children }: { label: string; children?: ReactNode }) {
  return <div className="mb-2 flex items-center justify-between gap-3">
    <h2 className="text-xs font-medium uppercase tracking-wide text-slate-500">{label}</h2>
    {children}
  </div>
}

export function SettingsGroup({ label, action, children }: { label?: string; action?: ReactNode; children: ReactNode }) {
  return <section aria-label={label} className={label === undefined ? "mt-4 first:mt-0" : "mt-7 first:mt-0"}>
    {label !== undefined && <SettingsHeading label={label}>{action}</SettingsHeading>}
    <div className="divide-y divide-slate-200 rounded-lg border border-slate-300 bg-white dark:divide-slate-800 dark:border-slate-750 dark:bg-slate-850">{children}</div>
  </section>
}
export function SettingsRow({ label, hint, alert, control, children, nested = false }: { label: ReactNode; hint?: ReactNode; alert?: ReactNode; control?: ReactNode; children?: ReactNode; nested?: boolean }) {
  return <div className={nested ? "bg-slate-50 py-2.5 pl-6 pr-4 dark:bg-slate-900/40 md:pl-10" : "px-4 py-3"}>
    <div className="flex flex-col items-start gap-2 md:flex-row md:items-center md:justify-between md:gap-6">
      <div className="min-w-0"><p className={nested ? "text-[13px] font-medium" : "text-sm font-medium"}>{label}</p>
        {hint && <div className="mt-0.5 text-xs text-slate-500">{hint}</div>}

      </div>
      {control && <div className="flex max-w-full shrink-0 flex-wrap items-center gap-2 md:flex-nowrap">{control}</div>}
    </div>
    {alert && <div className="mt-2">{alert}</div>}
    {children}
  </div>
}
