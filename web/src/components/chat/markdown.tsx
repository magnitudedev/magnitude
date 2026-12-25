import { memo, useMemo } from "react"
import Markdown, { type Components, defaultUrlTransform } from "react-markdown"
import remarkGfm from "remark-gfm"
import { FileIcon } from "@phosphor-icons/react"
import { ChatCodeBlock } from "./code-block"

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

/** Code, which stays as written: a fenced block (to the end of the text while its end is still to come), or a span within one line. */
const CODE = /^(?:[ \t>*+-]|\d+[.)])*(`{3,}|~{3,}(?!~))[^`\n]*\n[\s\S]*?(?:^[ \t>]*\1[`~]*[ \t]*$|(?![\s\S]))|(?<![\\`])(`+)(?!`).*?(?<!`)\2(?!`)/
const PATH = /(?:[^()\n<>"]|\([^()\n<>"]*\))*?/
/** The target of a link to a local file, which may hold spaces and pairs of parentheses, and its title. */
const FILE_TARGET = new RegExp(`\\]\\(<?((?:/|~/|file://)${PATH.source}(?<!\\\\)|[A-Za-z]:[\\\\/]${PATH.source})>?([ \\t]+"[^"\\n]*")?[ \\t]*\\)`)
const CODE_OR_FILE_TARGET = new RegExp(`${CODE.source}|${FILE_TARGET.source}`, "gm")

/**
 * Links to local files, such as `[report](/Users/sam/Report (1).pdf)`, written the way markdown accepts them
 * (`](</Users/sam/Report (1).pdf>)`), outside code. Models write a path as it is, but markdown ends a target at a
 * space and drops a backslash before punctuation, so `C:\proj\.env` would open `C:\proj.env`. A path that already
 * has doubled backslashes is escaped.
 */
export const bracketFilePaths = (content: string) =>
  content.replace(CODE_OR_FILE_TARGET, (match, _fence, _ticks, path: string | undefined, title = "") => {
    if (path === undefined || !/[\s()\\]/.test(path)) return match
    const literal = /^[A-Za-z]:\\/.test(path) && !path.includes("\\\\")
    return `](<${literal ? path.replaceAll("\\", "\\\\") : path}>${title})`
  })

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
      img: ({ alt }) => <span className="text-slate-500">{alt ? `[Image: ${alt}]` : "[Image]"}</span>,
    }),
    [notify, openFile]
  )
  return (
    <div className="chat-prose text-sm leading-6">
      <Markdown remarkPlugins={[remarkGfm]} components={components} urlTransform={linkTarget}>
        {bracketFilePaths(content)}
      </Markdown>
    </div>
  )
})
