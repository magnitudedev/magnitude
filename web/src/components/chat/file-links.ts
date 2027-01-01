/** The parts of a parsed markdown node read here. */
interface MarkdownNode {
  readonly type: string
  readonly position?: { readonly start: { readonly offset?: number }; readonly end: { readonly offset?: number } }
  readonly children?: readonly MarkdownNode[]
}

interface Edit {
  readonly start: number
  readonly end: number
  readonly text: string
  /** Whether the edit only holds if it makes the text around it a link. */
  readonly makesLink: boolean
}

/**
 * The end of a label and a target as a model writes it: a local path, which may hold spaces and pairs of
 * parentheses, and a title. A backtick or the target of another link is never part of the path.
 */
const FILE_TARGET = /\]\(<?((?:\/|~\/|file:\/\/|[A-Za-z]:[\\/])(?:(?!\]\()[^()\r\n<>"`]|\([^()\r\n<>"`]*\))*)(?:>[ \t]*)?(?:(?<=[ \t])("[^"\r\n]*")[ \t]*)?\)/g
/** Nodes whose source stays as written. */
const LITERAL = new Set(["code", "inlineCode", "html", "link", "image", "linkReference", "imageReference", "footnoteReference", "definition"])
/** Whether a target is a Windows path with its backslashes as they are. With doubled ones it is already escaped. */
const isLiteralWindowsPath = (path: string) => /^[A-Za-z]:\\/.test(path) && !path.includes("\\\\")
const escaped = (path: string) => path.replaceAll("\\", "\\\\")
const hasPairedParentheses = (path: string) => {
  let open = 0
  for (const character of path) {
    if (character === "(") open++
    else if (character === ")" && --open < 0) return false
  }
  return open === 0
}

/** Where a link's or definition's target starts, or -1 when it has none in the source. */
const targetStart = (node: MarkdownNode, source: string, start: number, end: number): number => {
  if (node.type === "definition") {
    const label = /^\[(?:[^\\[\]]|\\[\s\S])*\]:/.exec(source.slice(start, end))
    return label ? start + label[0].length : -1
  }
  const label = node.children?.at(-1)?.position?.end.offset ?? start + 1
  return source.startsWith("](", label) ? label + 2 : -1
}

/** The edits to the source that make its links to local files open the path as the model wrote it. */
const repairs = (tree: MarkdownNode, source: string): readonly Edit[] => {
  const edits: Edit[] = []
  const literals: Array<readonly [start: number, end: number]> = []
  const visit = (node: MarkdownNode): void => {
    if (!LITERAL.has(node.type)) return node.children?.forEach(visit)
    const start = node.position?.start.offset
    const end = node.position?.end.offset
    if (start === undefined || end === undefined) return
    const target = node.type === "link" || node.type === "definition" ? targetStart(node, source, start, end) : -1
    if (target !== -1) {
      const inner = source.slice(target, node.type === "link" ? end - 1 : end)
      const [before, path] = /^(\s*<)([^<>]*)/.exec(inner)?.slice(1) ?? /^(\s*)(\S*)/.exec(inner)!.slice(1)
      if (isLiteralWindowsPath(path!) && /\\[!-/:-@[-`{-~]/.test(path!)) {
        // An escaped parenthesis ended the link early or late (`C:\app\(group)\page.tsx`), so it is read as text.
        if (!before!.endsWith("<") && !hasPairedParentheses(path!)) {
          literals.push([start, target - 2])
          return
        }
        const from = target + before!.length
        edits.push({ start: from, end: from + path!.length, text: escaped(path!), makesLink: false })
      }
    }
    literals.push([start, end])
  }
  visit(tree)

  let next = 0
  for (const match of source.matchAll(FILE_TARGET)) {
    while (next < literals.length && literals[next]![1] <= match.index) next++
    if (next < literals.length && literals[next]![0] <= match.index) continue
    const path = match[1]!.trimEnd()
    if (!/[\s()\\]/.test(path)) continue
    const target = isLiteralWindowsPath(path) ? escaped(path) : path
    edits.push({
      start: match.index,
      end: match.index + match[0].length,
      text: `](<${target}>${match[2] === undefined ? "" : ` ${match[2]}`})`,
      makesLink: true,
    })
  }
  return edits.sort((a, b) => a.start - b.start)
}

/** The edited source, and where each edit ends in it. */
const applied = (source: string, edits: readonly Edit[]) => {
  let text = ""
  let from = 0
  const ends = edits.map((edit) => {
    text += source.slice(from, edit.start) + edit.text
    from = edit.end
    return text.length
  })
  return { text: text + source.slice(from), ends }
}

const linkEnds = (node: MarkdownNode, ends = new Set<number | undefined>()) => {
  if (node.type === "link" || node.type === "image") ends.add(node.position?.end.offset)
  node.children?.forEach((child) => linkEnds(child, ends))
  return ends
}

/**
 * Repairs links to local files, such as `[report](/Users/sam/Report (1).pdf)`, once markdown is parsed. Models write
 * a path as it is, but markdown ends a target at a space and drops a backslash before punctuation, so `C:\proj\.env`
 * would open `C:\proj.env`. The parsed tree tells which text is a link, and which is code or anything else that stays
 * as written; the repaired source is parsed again, and a repair that made no link is undone.
 */
export function remarkFileLinks(this: { parse: (source: string) => unknown }) {
  const parse = (source: string) => this.parse(source) as MarkdownNode
  return (tree: MarkdownNode, file: { toString: () => string }): MarkdownNode => {
    // The parser does not count a byte order mark, which a file may start with.
    const source = String(file).replace(/^\uFEFF/, "")
    const edits = repairs(tree, source)
    if (edits.length === 0) return tree
    const { text, ends } = applied(source, edits)
    const repaired = parse(text)
    const links = linkEnds(repaired)
    const kept = edits.filter((edit, index) => !edit.makesLink || links.has(ends[index]))
    if (kept.length === edits.length) return repaired
    return kept.length === 0 ? tree : parse(applied(source, kept).text)
  }
}
