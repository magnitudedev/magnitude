import { useMemo, type ReactNode } from "react"
import { EditProvider, File, WorkerPoolContextProvider, type FileOptions } from "@pierre/diffs/react"
import { Editor } from "@pierre/diffs/edit"
import DiffsWorker from "@pierre/diffs/worker/worker.js?worker"
import { useResolvedAppearance } from "../../stores/appearance-store"

const THEMES = { dark: "pierre-dark", light: "pierre-light" } as const

/** Highlighting runs in a small worker pool shared by every code view in the panel, so a large file never blocks typing. */
export function CodeHighlighting({ children }: { children: ReactNode }) {
  return (
    <WorkerPoolContextProvider poolOptions={{ workerFactory: () => new DiffsWorker(), poolSize: 2 }} highlighterOptions={{ theme: THEMES, useTokenTransformer: true }}>
      <EditProvider createEditor={(type, options, key) => new Editor(type, options, key)}>{children}</EditProvider>
    </WorkerPoolContextProvider>
  )
}

/**
 * A text file as code, in the app's light or dark theme. While editing, each change is reported with the whole text and
 * the editor's history is kept under `editKey`, so the tab can be left and come back to. The file shown is always the
 * one passed in, so a finished edit leaves the editor's own copy behind.
 */
export function CodeView({ name, text, edit, editKey, onEdit }: { name: string; text: string; edit: boolean; editKey?: string; onEdit?: (text: string) => void }) {
  const appearance = useResolvedAppearance()
  const file = useMemo(() => ({ name, contents: text }), [name, text])
  const options = useMemo((): FileOptions<undefined, undefined> => ({ theme: THEMES, themeType: appearance, disableFileHeader: true, overflow: "wrap", useTokenTransformer: true, unsafeCSS: "pre { --diffs-bg: var(--paper) !important; --diffs-dark-bg: var(--paper) !important; --diffs-light-bg: var(--paper) !important }" }), [appearance])
  return (
    <File
      className="panel-code"
      file={file}
      options={options}
      edit={edit}
      editStateKey={editKey}
      editorOptions={{ onAttach: editor => editor.focus({lineNumber: 1}) }}
      onEditChange={(event) => onEdit?.(event.file.contents)}
      onEditComplete={() => "reject"}
    />
  )
}
