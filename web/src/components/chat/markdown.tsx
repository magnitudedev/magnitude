import { useUiText } from "../../i18n/draft"
import { memo, useMemo } from "react"
import Markdown, { type Components, defaultUrlTransform } from "react-markdown"
import remarkGfm from "remark-gfm"
import { FileIcon } from "@phosphor-icons/react"
import { ChatCodeBlock } from "./code-block"
import { remarkMath, renderLatex } from "./math"

const REMARK_PLUGINS = [remarkGfm, remarkMath]

/** Memoized KaTeX equation renderer so completed formulas are not re-rendered on each streamed token. */
const ChatMath = memo(function ChatMath({ latex, display }: { latex: string; display: boolean }) {
  const html = useMemo(() => renderLatex(latex, display), [latex, display])
  return (
    <span
      className={display ? "chat-math-display" : "chat-math-inline"}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  )
})

/** Whether a link target names a file on this computer rather than a web page. */
export const filePathOf = (href: string | undefined): string | undefined => {
  if (href === undefined) return undefined
  if (href.startsWith("file://")) {
    try {
      return decodeURIComponent(new URL(href).pathname.replace(/^\/([A-Za-z]:)/, "$1"))
    } catch {
      return undefined
    }
  }
  // Markdown encodes a Windows path's backslashes (`C:%5CUsers`), so the target is decoded before it is tested.
  let decoded: string
  try {
    decoded = decodeURIComponent(href)
  } catch {
    return undefined
  }
  if (decoded.startsWith("/") || decoded.startsWith("~/") || /^[A-Za-z]:[\\/]/.test(decoded)) return decoded
  return undefined
}

/**
 * Links to local paths with spaces, such as `[notes](/Users/sam/Q4 notes.pdf)`, written the way markdown
 * accepts them (`](</Users/sam/Q4 notes.pdf>)`), outside fenced code. Models write file links this way and
 * paths often have spaces.
 */
export const bracketFilePaths = (content: string) =>
  content.split(/(^```[^\n]*\n[\s\S]*?^```)/m).map((part, index) => index % 2 === 1
    ? part
    : part.replace(/\]\(((?:\/|~\/|[A-Za-z]:[\\/])[^()\n<>"]*\s[^()\n<>"]*)\)/g, (_, path: string) => `](<${path}>)`)).join("")

/** A link's target as written when it names a local file (a Windows path reads as a scheme), else markdown's safe default, which drops `javascript:` and the like. */
const linkTarget = (url: string) => filePathOf(url) !== undefined ? url : defaultUrlTransform(url)

export const ChatMarkdown = memo(function ChatMarkdown({
  content,
  notify,
  openFile,
}: {
  content: string
  notify: (text: string) => void
  openFile: (path: string) => void
}) {
  const trUi = useUiText()
  // Stable renderer identities preserve copy feedback while new tokens arrive.
  const components = useMemo<Components>(
    () => ({
      pre: ({ node, children }) => {
        const code = node?.children.find((child) => child.type === "element" && child.tagName === "code")
        if (!code || code.type !== "element") return <pre>{children}</pre>
        const text = code.children
          .flatMap((child) => (child.type === "text" ? [child.value] : []))
          .join("")
          .replace(/\n$/, "")
        const classes = code.properties.className
        const language = Array.isArray(classes)
          ? String(classes.find((name) => String(name).startsWith("language-")) ?? "").slice(9)
          : ""
        return <ChatCodeBlock code={text} language={language} notify={notify} />
      },
      a: ({ children, href }) => {
        const path = filePathOf(href)
        if (path !== undefined) {
          return (
            <button
              type="button"
              className="chat-file-link"
              title={path}
              onClick={() => openFile(path)}
            >
              <FileIcon aria-hidden="true" className="chat-file-link-icon" />
              {children}
            </button>
          )
        }
        return (
          <a href={href} target="_blank" rel="noreferrer noopener">
            {children}
          </a>
        )
      },
      img: ({ alt }) => <span className="text-slate-500">{alt ? trUi("[Image: {alt}]", { alt }) : trUi("[Image]")}</span>,
      span: ({ children, node: _node, ...props }) => {
        const record = props as Record<string, unknown>
        const mode = record["data-math"]
        const latex = record["data-latex"]
        if ((mode === "inline" || mode === "display") && typeof latex === "string") {
          return <ChatMath latex={latex} display={mode === "display"} />
        }
        return <span {...props}>{children}</span>
      },
    }),
    [notify, openFile, trUi]
  )
  return (
    <div className="chat-prose text-sm leading-6">
      <Markdown remarkPlugins={REMARK_PLUGINS} components={components} urlTransform={linkTarget}>
        {bracketFilePaths(content)}
      </Markdown>
    </div>
  )
})
