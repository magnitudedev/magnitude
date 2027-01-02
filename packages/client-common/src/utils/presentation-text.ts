/** Optional translator for first-party presentation text; never pass remote diagnostics. */
export type PresentationText = (source: string, params?: Record<string, string | number>) => string
export const englishPresentation: PresentationText = (source, params) => source.replace(/\{(\w+)\}/g, (placeholder, name: string) => params?.[name] === undefined ? placeholder : String(params[name]))
