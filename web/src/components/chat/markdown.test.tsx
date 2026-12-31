import { renderToStaticMarkup } from "react-dom/server"
import { describe, expect, it } from "vitest"
import { ChatMarkdown } from "./markdown"
import { codeLanguageLabel, highlightCode } from "./code-highlight"
const render = (content: string, _running = false) =>
  renderToStaticMarkup(<ChatMarkdown content={content} notify={() => {}} openFile={() => {}} />)
const codeContents = (html: string) =>
  html.match(/<pre[^>]*><code>([\s\S]*?)<\/code><\/pre>/g) ?? []
const text = (html: string) => html.replace(/<[^>]+>/g, "")
describe("Chat Markdown links", () => {
  it("keeps web and file links, and drops a script link", () => {
    const html = render("[site](http://localhost:8765/) [doc](C:\\Users\\sam\\notes.txt) [x](javascript:alert(1)) <script>alert(2)</script>")
    expect(html).toContain('href="http://localhost:8765/"')
    expect(html).toContain('title="C:\\Users\\sam\\notes.txt"')
    expect(html).not.toContain("javascript:")
    expect(html).not.toContain("<script>")
  })
})

describe("Chat Markdown code blocks", () => {
  it("gives each fenced block its own language label and copy control", () => {
    const html = render(
      "```python\ndef fib(n):\n    return n\n```\n\n```js\nconst n = 1\n```"
    )
    expect(html.match(/aria-label="Copy code"/g)).toHaveLength(2)
    expect(html).toContain('aria-label="Python code"')
    expect(html).toContain('aria-label="JavaScript code"')
    expect(html).toContain('class="hljs-keyword"')
    expect(text(codeContents(html)[0]!)).toBe("def fib(n):\n    return n")
  })
  it("keeps inline code simple, without a copy button", () => {
    const html = render("Use `README.md` and `n` here.")
    expect(html).toContain("<code>README.md</code>")
    expect(html).not.toContain('aria-label="Copy code"')
    expect(html).not.toContain("chat-code-block")
  })
  it("labels unlabelled and indented code as Text without guessing", () => {
    for (const content of ["```\nx = 1\n```", "    x = 1"]) {
      const html = render(content)
      expect(html).toContain('aria-label="Text code"')
      expect(html).toContain('aria-label="Copy code"')
      expect(html).not.toContain("hljs-")
    }
  })
  it("preserves exact code whitespace and literal Markdown while omitting fences", () => {
    const code = "# Heading\n\n- Item  \n\n"
    const html = render("```markdown\n" + code + "\n```")
    expect(text(codeContents(html)[0]!)).toBe(code)
    expect(html).not.toContain("<h1>")
  })
  it("keeps unknown languages readable and copyable", () => {
    const html = render("```unfamiliar-lang\n  x = 1\n```")
    expect(html).toContain('aria-label="unfamiliar-lang code"')
    expect(html).toContain('aria-label="Copy code"')
    expect(html).toContain("<code>  x = 1</code>")
  })
  it("escapes executable HTML in syntax-highlighted code", () => {
    const html = render(
      '```html\n<script>alert("x")</script>\n<img src=x onerror=alert(1)>\n```'
    )
    expect(html).not.toContain("<script>")
    expect(html).not.toContain("<img")
    expect(html).toContain("&lt;")
    expect(html).toContain("hljs-")
  })
  it("supports empty fences and unfinished fences while streaming", () => {
    expect(render("```python\n\n```")).toContain('aria-label="Copy code"')
    const html = render("```python\ndef fib(n):\n    return ", true)
    expect(html).toContain('aria-label="Copy code"')
    expect(html).not.toContain('aria-label="Copy response"')
    expect(text(codeContents(html)[0]!)).toBe("def fib(n):\n    return ")
  })
  it("handles a code block nested in a quote or list", () => {
    const html = render(
      '> ```json\n> {"x": 1}\n> ```\n\n- Example\n\n  ```sh\n  echo hello\n  ```'
    )
    expect(html.match(/aria-label="Copy code"/g)).toHaveLength(2)
    expect(html).toContain('aria-label="JSON code"')
    expect(html).toContain('aria-label="Shell code"')
  })
  it.each([
    ["py", "Python"],
    ["js", "JavaScript"],
    ["ts", "TypeScript"],
    ["md", "Markdown"],
    ["yml", "YAML"],
    ["", "Text"],
    ["HTML", "HTML"],
  ])("labels the %s language alias as %s", (language, label) => {
    expect(codeLanguageLabel(language!)).toBe(label)
  })
  it.each([
    ["python", "def f():\n    return 42"],
    ["js", "const f = () => 42"],
    ["ts", "const n: number = 42"],
    ["tsx", "const x = <div>hi</div>"],
    ["bash", "if true; then echo hello; fi"],
    ["json", '{"x": true}'],
    ["rust", "fn main() { let x = 42; }"],
    ["go", "func main() { return }"],
    ["yaml", "name: hello"],
    ["sql", "SELECT * FROM users"],
  ])("colors %s without changing its text", (language, code) => {
    const html = renderToStaticMarkup(
      <code>{highlightCode(code!, language!)}</code>
    )
    expect(html).toContain("hljs-")
    // Decode XML escapes using the same React renderer for a fair comparison.
    const plain = renderToStaticMarkup(<code>{code}</code>)
    expect(html.replace(/<\/?span[^>]*>/g, "")).toBe(plain)
  })
  it("leaves large blocks as text to keep streaming responsive", () => {
    const code = "const x = 1;\n".repeat(5000)
    expect(highlightCode(code, "js")).toBe(code)
  })
})
describe("Chat Markdown structure", () => {
  it("retains all heading levels and paragraphs inside lists and quotes", () => {
    const html = render(
      "# One\n\n## Two\n\n### Three\n\n#### Four\n\n##### Five\n\n###### Six\n\n> First\n>\n> Second\n\n- First\n\n  Second\n\n  - Nested"
    )
    for (let i = 1; i <= 6; i++) expect(html).toContain(`<h${i}>`)
    expect(html).toContain("<blockquote>\n<p>First</p>\n<p>Second</p>")
    expect(html).toContain("<li>\n<p>First</p>\n<p>Second</p>\n<ul>")
  })
})
describe("Chat Markdown file links", () => {
  it("links local paths with spaces, but leaves fenced code as written", () => {
    const html = render("See [Q4 planning.pdf](/Users/sam/Docs/Q4 planning.pdf).\n\n```\n[raw](/a b)\n```")
    expect(html).toContain('title="/Users/sam/Docs/Q4 planning.pdf"')
    expect(html).toContain("[raw](/a b)")
    expect(html).not.toContain('title="/a b"')
  })

  it("links Windows paths, whose backslashes markdown encodes", () => {
    const html = render("[budget.csv](C:\\Users\\sam\\Docs\\budget.csv)")
    expect(html).toContain('title="C:\\Users\\sam\\Docs\\budget.csv"')
  })

  it.each([
    "C:\\Users\\sam\\.vscode\\settings.json",
    "C:\\proj\\app\\(group)\\[slug]\\_page.tsx",
    "C:\\Program Files (x86)\\App\\config.ini",
    "C:\\Users\\sam\\",
    "/Users/sam/Downloads/Report (1).pdf",
  ])("opens %s, exactly as the model wrote it", (path) => {
    expect(render(`[file](${path})`)).toContain(`title="${path}"`)
    expect(render(`[file](<${path}>)`)).toContain(`title="${path}"`)
  })

  it("keeps markdown's own escapes in a path that is already written for markdown", () => {
    const html = render("[a](C:\\\\proj\\\\.env) and [b](/docs/foo\\_\\(1\\).md)")
    expect(html).toContain('title="C:\\proj\\.env"')
    expect(html).toContain('title="/docs/foo_(1).md"')
  })

  it("tells apart several links on a line, and a link's title from its path", () => {
    const html = render('([a](/x/a (1).txt "First")), (see [b](C:\\p\\.env)), [web](https://example.com/a_(b))')
    expect(html).toContain('title="/x/a (1).txt"')
    expect(html).toContain('title="C:\\p\\.env"')
    expect(html).toContain('href="https://example.com/a_(b)"')
  })

  it("links a file between list items that hold a lone backtick and inline code", () => {
    const html = render("- the ` character\n- see [r](/x/Report (1).pdf)\n- run `ls`")
    expect(html).toContain('title="/x/Report (1).pdf"')
    expect(html).toContain("<code>ls</code>")
  })

  it("leaves alone a link that needs no change, where it is shown as text", () => {
    expect(text(render("\\[notes](/Users/sam/notes.md)"))).toContain("[notes](/Users/sam/notes.md)")
  })

  it.each([
    ["inline code", "`", "`"],
    ["a fence in a list", "- Example\n\n  ```md\n  ", "\n  ```"],
    ["a longer fence around a fence", "````md\n```\n", "\n```\n````"],
    ["a fence that is still arriving", "```md\n", ""],
    ["a longer fence that is still arriving", "````md\n```\nx\n```\n", ""],
    ["an indented block", "Example:\n\n    ", "\n\nend"],
    ["an indented block in a list", "- Example\n\n      ", ""],
    ["code that wraps a line", "`a\n", "`"],
  ])("shows a link inside %s as written", (_, before, after) => {
    for (const link of ["[raw](C:\\my app\\.env)", "[raw](C:\\a\\.b)", "[raw](/a/b c.pdf)"]) {
      const html = render(before + link + after)
      expect(text(html)).toContain(link)
      expect(html).not.toContain("chat-file-link")
    }
  })

  it.each([
    ["a list item", "- ```md\n  x\n\n"],
    ["a quote", "> ```md\n> x\n\n"],
  ])("links a file after an unfinished fence that ended with %s", (_, before) => {
    expect(render(`${before}See [r](/x/Report (1).pdf)`)).toContain('title="/x/Report (1).pdf"')
  })

  it.each(['"Title"', "'Title'", "(Title)"])("keeps the title %s out of the path", (title) => {
    expect(render(`[x](/a/b.pdf ${title})`)).toContain('title="/a/b.pdf"')
    expect(render(`[x](C:\\dir\\.env ${title})`)).toContain('title="C:\\dir\\.env"')
    expect(render(`[x](<C:\\my dir\\.env> ${title})`)).toContain('title="C:\\my dir\\.env"')
  })

  it("keeps the formatting of a link's label, and links inside other blocks", () => {
    const label = render("[**Q4** `raw` me@example.com](/a/Report (1).pdf)")
    expect(label).toContain('title="/a/Report (1).pdf"')
    expect(label).toContain("<strong>Q4</strong> <code>raw</code> me@example.com</button>")

    const blocks = render("> 1. see\n>    [a](/a/b (1).pdf)\n\n# [b](C:\\p\\.b)\n\n| f |\n|---|\n| [c](/c/d (1).pdf) |\n\n*[d](/a_b/*x* (1).md)*")
    for (const path of ["/a/b (1).pdf", "C:\\p\\.b", "/c/d (1).pdf", "/a_b/*x* (1).md"]) expect(blocks).toContain(`title="${path}"`)
    expect(blocks).toContain("<table>")
  })

  it("tells apart two folders whose last backslash escapes the end of the link", () => {
    const html = render("[a](C:\\a\\)\\_[b](C:\\b\\.c)")
    expect(html).toContain('title="C:\\a\\"')
    expect(html).toContain('title="C:\\b\\.c"')
    expect(text(html)).toBe("a_b")
  })

  it("links the files of a document that starts with a byte order mark", () => {
    const html = render("\uFEFF[a](/a/b (1).md) [b](C:\\p\\.env)")
    expect(html).toContain('title="/a/b (1).md"')
    expect(html).toContain('title="C:\\p\\.env"')
  })

  it("opens the exact Windows path of a reference link", () => {
    expect(render("[env][e]\n\n[e]: C:\\proj\\.env 'Title'")).toContain('title="C:\\proj\\.env"')
  })

  it("decodes percent and character references in a path as markdown does", () => {
    const html = render("[a](C:\\R%20D\\.a&amp;b) [b](/x/a&amp;b (1).txt) [c](file:///C:/My%20Docs/a (1).txt)")
    expect(html).toContain('title="C:\\R D\\.a&amp;b"')
    expect(html).toContain('title="/x/a&amp;b (1).txt"')
    expect(html).toContain('title="C:/My Docs/a (1).txt"')
  })

  it.each([
    ["an escaped bracket", "\\[x](/a b.pdf)", "[x](/a b.pdf)"],
    ["no label", "x](/a b.pdf)", "x](/a b.pdf)"],
    ["a target that is still arriving", "[x](/a/Report (1", "[x](/a/Report (1"],
    ["a target that is not a file", "[x](javascript:a b (1))", "[x](javascript:a b (1))"],
    ["a table cell that ends inside it", "| a | b |\n|---|---|\n| [x](/a | b c) |", "[x](/ab c)"],
  ])("leaves text with %s as written", (_, content, shown) => {
    const html = render(content)
    expect(text(html).replaceAll("\n", "")).toContain(shown)
    expect(html).not.toContain("chat-file-link")
  })

  it("leaves a link as it is when its label looks like a file link", () => {
    const html = render("[see [a](/x y.pdf)](https://example.com/)")
    expect(html).toContain('href="https://example.com/"')
    expect(text(html)).toContain("see [a](/x y.pdf)")
  })

  it("stays fast on a long target that is still arriving", () => {
    for (const part of [" ", "(", "a ", "\\"]) {
      const start = performance.now()
      const html = render(`[x](/x${part.repeat(50_000)}\n\n[r](/x/Report (1).pdf)`)
      expect(html).toContain('title="/x/Report (1).pdf"')
      expect(performance.now() - start).toBeLessThan(5_000)
    }
  }, 30_000)

  it("links files beside math, and reads a dollar sign in a path as part of the path", () => {
    const html = render(
      "Energy $E = mc^2$ is in [notes](/Users/sam/Q4 notes.pdf), [env](C:\\proj\\.env)\n\n$$\nx^2\n$$\n\n" +
      "[a](/data/my files$/a.txt) or [b](/data/my files$/b.txt)"
    )
    expect(html).toContain('title="/Users/sam/Q4 notes.pdf"')
    expect(html).toContain('title="C:\\proj\\.env"')
    expect(html).toContain('title="/data/my files$/a.txt"')
    expect(html).toContain('title="/data/my files$/b.txt"')
    expect(html.match(/class="chat-math-inline"/g)).toHaveLength(1)
    expect(html.match(/class="chat-math-display"/g)).toHaveLength(1)
  })

  it("leaves math that looks like the end of a file link as written", () => {
    const math = "$f[x](/2 + y)$ and \\(g[x](/2 (a) b)\\)\n\n$$\nh[x](/2 + y)\n$$"
    const html = render(math)
    expect(html.match(/class="chat-math-/g)).toHaveLength(3)
    expect(render(math + "\n\n[notes](/Users/sam/Q4 notes.pdf)")).toContain(html.replace(/<\/div>$/, ""))
  })
})

describe("Chat Markdown LaTeX math", () => {
  it("renders inline $...$ and mid-paragraph $$...$$ display math", () => {
    const html = render(
      "Sí, para una **cadena de $n$ péndulos** acoplados: la masa $m_i$ cuelga de $m_{i-1}$ y $\\theta_i$ es el ángulo.\n\n" +
      "Entonces $$T = \\frac12 \\sum_{i=1}^{n} m_i v_i^2$$ con $$M_{jk} = l_j l_k \\cos(\\theta_j-\\theta_k)$$\n\n" +
      "Por tanto $$\\boxed{L = T - V}$$"
    )
    expect(html).toContain("<strong>cadena de <span class=\"chat-math-inline\">")
    expect(html).toContain('class="katex"')
    expect(html).toContain('class="chat-math-display"')
    expect(html).toContain('class="katex-display"')
    expect(html).toContain("<annotation encoding=\"application/x-tex\">\\boxed{L = T - V}</annotation>")
    // Subscripts inside math must not become markdown emphasis.
    expect(html).not.toContain("<em>")
  })

  it("renders LaTeX backslash delimiters \\(...\\) and \\[...\\] including multi-line aligned blocks", () => {
    const html = render(
      "Inline \\(\\nabla \\cdot \\mathbf{E} = \\frac{\\rho}{\\varepsilon_0}\\) and block:\n\n" +
      "\\[\n\\begin{aligned}\na &= 1 \\\\\nb &= 2\n\\end{aligned}\n\\]"
    )
    expect(html).toContain('class="chat-math-inline"')
    expect(html).toContain('class="chat-math-display"')
    expect(html).toContain('class="katex-display"')
    expect(html).toContain("a &amp;= 1 \\\\")
    expect(html).not.toContain("katex-error")
  })

  it("protects multi-line display math blocks from list and blockquote interruption", () => {
    const html = render(
      "$$\nR(\\theta) = \\begin{pmatrix}\n\\cos\\theta & -\\sin\\theta \\\\\n- 1 & 2\n\\end{pmatrix}\n$$"
    )
    expect(html).toContain('class="chat-math-display"')
    expect(html).not.toContain("<li>")
    expect(html).not.toContain("katex-error")
  })

  it("renders math inside lists, blockquotes, and GFM tables", () => {
    const html = render(
      "- $\\mathbf{r}'(t)$:\n  - $x' = e^{-t}(\\cos t - \\sin t)$\n\n" +
      "> Gaussian: $$\\int_{-\\infty}^{\\infty} e^{-x^2}\\,dx = \\sqrt{\\pi}$$\n\n" +
      "| Name | Formula |\n| --- | --- |\n| Energy | $E = mc^2$ |"
    )
    expect(html).toContain("<li>")
    expect(html).toContain("<blockquote>")
    expect(html).toContain("<table>")
    expect(html).toContain('class="katex-display"')
    expect(html).not.toContain("katex-error")
  })

  it("does not misparse currency, escaped dollars, or bare escaped brackets as math", () => {
    const html = render(
      "Prices range from $5 to $10 ($50-$100 per day), saving $1,000 and $2,500.\n\n" +
      "Total: $50 and formula $x = 1$ on one line, plus \\$y\\$ literal and \\[1] note."
    )
    expect(html).toContain("$5 to $10 ($50-$100 per day), saving $1,000 and $2,500.")
    expect(html).toContain("Total: $50 and formula <span class=\"chat-math-inline\">")
    expect(html).toContain("$y$ literal")
    expect(html).toContain("[1] note.")
    // Only `$x = 1$` should have been rendered as math.
    expect(html.match(/class="chat-math-inline"/g)).toHaveLength(1)
    expect(html).not.toContain('class="chat-math-display"')
  })

  it("leaves math syntax inside inline code and fenced code blocks untouched", () => {
    const html = render(
      "Inline `$x^2$` and `\\(a + b\\)`.\n\n```latex\n$$E = mc^2$$\n```\n\n```bash\necho $$ $5 $10\n```"
    )
    expect(html).toContain("<code>$x^2$</code>")
    expect(html).toContain("<code>\\(a + b\\)</code>")
    expect(html).not.toContain("katex")
  })

  it("handles escaped dollars inside math and double backslashes before closing delimiters", () => {
    const html = render("Cost $P = \\$100$ and line break $$a \\\\$$ and \\(b \\\\\\)")
    expect(html.match(/class="chat-math-inline"/g)).toHaveLength(2)
    expect(html.match(/class="chat-math-display"/g)).toHaveLength(1)
    expect(html).toContain("P = \\$100")
    expect(html).not.toContain("katex-error")
  })

  it("keeps unclosed streaming math as plain text without flashing KaTeX errors", () => {
    for (const streaming of [
      "$$\n\\frac{1}{2",
      "\\[\n\\sum_{i=1}^{n",
      "Inline $x + ",
      "Inline \\(\\alpha + ",
    ]) {
      const html = render(streaming, true)
      expect(html).not.toContain("katex-error")
      expect(html).not.toContain("chat-math-")
    }
  })

  it("blocks unsafe LaTeX link/HTML commands via KaTeX trust: false", () => {
    const html = render("$\\href{javascript:alert(1)}{click}$ $\\htmlClass{evil}{x}$")
    expect(html).not.toMatch(/<a[\s>]/)
    expect(html).not.toContain("href=")
    expect(html).not.toContain('class="evil"')
  })

  it("renders invalid LaTeX gracefully without throwing", () => {
    const html = render("$\\unknowncommand{1}$ $$\\frac{1}$$")
    expect(html).toContain("chat-math-inline")
    expect(html).toContain("chat-math-display")
  })
})
