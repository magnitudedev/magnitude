import katex from "katex"
import type { Extension as FromMarkdownExtension, Handle } from "mdast-util-from-markdown"
import type { Code, Construct, Extension as MicromarkExtension, State, TokenizeContext } from "micromark-util-types"
import type { Processor } from "unified"

// Extend micromark token types for math flow and inline/mid-paragraph math constructs.
declare module "micromark-util-types" {
  interface TokenTypeMap {
    mathFlow: "mathFlow"
    mathFlowFence: "mathFlowFence"
    mathFlowFenceClose: "mathFlowFenceClose"
    mathFlowValue: "mathFlowValue"
    mathText: "mathText"
    mathTextDisplay: "mathTextDisplay"
    mathTextSequence: "mathTextSequence"
    mathTextData: "mathTextData"
  }
}

const CODE_DOLLAR = 36 // $
const CODE_LPAREN = 40 // (
const CODE_RPAREN = 41 // )
const CODE_LBRACKET = 91 // [
const CODE_BACKSLASH = 92 // \
const CODE_RBRACKET = 93 // ]

const isLineEnding = (code: Code): boolean => code !== null && code < -2
const isSpace = (code: Code): boolean => code === -2 || code === -1 || code === 32
const isDigit = (code: Code): boolean => code !== null && code >= 48 && code <= 57
const isAsciiAlnum = (code: Code): boolean =>
  code !== null && ((code >= 48 && code <= 57) || (code >= 65 && code <= 90) || (code >= 97 && code <= 122))

const nonLazyContinuation: Construct = {
  partial: true,
  tokenize(effects, ok, nok) {
    const self = this
    return start
    function start(code: Code): State | undefined {
      if (code === null) return nok(code)
      effects.enter("lineEnding")
      effects.consume(code)
      effects.exit("lineEnding")
      return lineStart
    }
    function lineStart(code: Code): State | undefined {
      return self.parser.lazy[self.now().line] ? nok(code) : ok(code)
    }
  },
}

/**
 * Block-level display math (`$$...$$` or `\[...\]` on its own line(s)).
 * Protects multi-line math blocks (matrices, aligned environments, negative row prefixes)
 * from being interrupted by CommonMark list/blockquote/heading syntax, while preserving
 * container continuations inside blockquotes and lists.
 */
const mathFlowConstruct: Construct = {
  concrete: true,
  name: "mathFlow",
  tokenize(this: TokenizeContext, effects, ok, nok) {
    const self = this
    const tail = self.events[self.events.length - 1]
    const initialPrefix = tail && tail[1].type === "linePrefix" ? tail[2].sliceSerialize(tail[1], true).length : 0
    let mode: "dollar" | "bracket" = "dollar"
    let hasContentOnOpenLine = false
    let inValue = false

    const enterValue = () => {
      if (!inValue) {
        effects.enter("mathFlowValue")
        inValue = true
      }
    }

    const exitValue = () => {
      if (inValue) {
        effects.exit("mathFlowValue")
        inValue = false
      }
    }

    const closeSequence: Construct = {
      partial: true,
      tokenize(closeEffects, closeOk, closeNok) {
        return startClose
        function startClose(code: Code): State | undefined {
          if (mode === "dollar") {
            if (code !== CODE_DOLLAR) return closeNok(code)
            closeEffects.enter("mathFlowFenceClose")
            closeEffects.consume(code)
            return secondDollar
          }
          if (code !== CODE_BACKSLASH) return closeNok(code)
          closeEffects.enter("mathFlowFenceClose")
          closeEffects.consume(code)
          return closeBracket
        }
        function secondDollar(code: Code): State | undefined {
          if (code !== CODE_DOLLAR) return closeNok(code)
          closeEffects.consume(code)
          return afterDollarClose
        }
        function afterDollarClose(code: Code): State | undefined {
          if (code === CODE_DOLLAR) return closeNok(code)
          return trailingSpaces(code)
        }
        function closeBracket(code: Code): State | undefined {
          if (code !== CODE_RBRACKET) return closeNok(code)
          closeEffects.consume(code)
          return trailingSpaces
        }
        function trailingSpaces(code: Code): State | undefined {
          if (isSpace(code)) {
            closeEffects.consume(code)
            return trailingSpaces
          }
          if (code === null || isLineEnding(code)) {
            closeEffects.exit("mathFlowFenceClose")
            return closeOk(code)
          }
          return closeNok(code)
        }
      },
    }

    const closeFenceLine: Construct = {
      partial: true,
      tokenize(closeEffects, closeOk, closeNok) {
        let indent = 0
        return lineBreak
        function lineBreak(code: Code): State | undefined {
          closeEffects.enter("lineEnding")
          closeEffects.consume(code)
          closeEffects.exit("lineEnding")
          return leadingSpaces
        }
        function leadingSpaces(code: Code): State | undefined {
          if (isSpace(code) && indent < 3) {
            indent++
            closeEffects.consume(code)
            return leadingSpaces
          }
          return closeEffects.attempt(closeSequence, closeOk, closeNok)(code)
        }
      },
    }

    return start

    function start(code: Code): State | undefined {
      if (code === CODE_DOLLAR) {
        mode = "dollar"
        effects.enter("mathFlow")
        effects.enter("mathFlowFence")
        effects.consume(code)
        return openSecondDollar
      }
      if (code === CODE_BACKSLASH) {
        mode = "bracket"
        effects.enter("mathFlow")
        effects.enter("mathFlowFence")
        effects.consume(code)
        return openBracket
      }
      return nok(code)
    }

    function openSecondDollar(code: Code): State | undefined {
      if (code !== CODE_DOLLAR) return nok(code)
      effects.consume(code)
      return afterOpenDollar
    }

    function afterOpenDollar(code: Code): State | undefined {
      if (code === CODE_DOLLAR) return nok(code)
      effects.exit("mathFlowFence")
      return openLineSpaces(code)
    }

    function openBracket(code: Code): State | undefined {
      if (code !== CODE_LBRACKET) return nok(code)
      effects.consume(code)
      effects.exit("mathFlowFence")
      return openLineSpaces
    }

    function openLineSpaces(code: Code): State | undefined {
      if (isSpace(code)) {
        effects.consume(code)
        return openLineSpaces
      }
      // Multi-line block: opening delimiter followed only by optional spaces and EOL.
      if (isLineEnding(code)) {
        if (self.interrupt) return ok(code)
        return effects.check(nonLazyContinuation, atNonLazyBreak, finish)(code)
      }
      if (code === null) return nok(code)
      // Single-line standalone block: must close cleanly on the same line with no trailing text.
      return singleLineContent(code)
    }

    function singleLineContent(code: Code): State | undefined {
      if (code === null || isLineEnding(code)) {
        exitValue()
        return nok(code)
      }
      if (mode === "dollar" && code === CODE_DOLLAR) {
        exitValue()
        if (!hasContentOnOpenLine) return nok(code)
        return effects.attempt(closeSequence, finish, singleLineNotClose)(code)
      }
      if (mode === "bracket" && code === CODE_BACKSLASH) {
        exitValue()
        return effects.attempt(closeSequence, singleLineBracketClosed, singleLineBackslashNotClose)(code)
      }
      if (mode === "dollar" && code === CODE_BACKSLASH) {
        enterValue()
        hasContentOnOpenLine = true
        effects.consume(code)
        return singleLineDollarEscape
      }
      enterValue()
      if (!isSpace(code)) hasContentOnOpenLine = true
      effects.consume(code)
      return singleLineContent
    }

    function singleLineDollarEscape(code: Code): State | undefined {
      if (code === null || isLineEnding(code)) {
        exitValue()
        return nok(code)
      }
      effects.consume(code)
      return singleLineContent
    }

    function singleLineNotClose(code: Code): State | undefined {
      enterValue()
      hasContentOnOpenLine = true
      effects.consume(code)
      return singleLineContent
    }

    function singleLineBracketClosed(code: Code): State | undefined {
      if (!hasContentOnOpenLine) return nok(code)
      return finish(code)
    }

    function singleLineBackslashNotClose(code: Code): State | undefined {
      enterValue()
      hasContentOnOpenLine = true
      effects.consume(code)
      return singleLineAfterBackslash
    }

    function singleLineAfterBackslash(code: Code): State | undefined {
      if (code === null || isLineEnding(code)) {
        exitValue()
        return nok(code)
      }
      if (code === CODE_BACKSLASH) {
        effects.consume(code)
        return singleLineContent
      }
      return singleLineContent(code)
    }

    function atNonLazyBreak(code: Code): State | undefined {
      return effects.attempt(closeFenceLine, finish, bodyLineStart)(code)
    }

    function bodyLineStart(code: Code): State | undefined {
      effects.enter("lineEnding")
      effects.consume(code)
      effects.exit("lineEnding")
      let stripped = 0
      return stripIndent
      function stripIndent(next: Code): State | undefined {
        if (stripped < initialPrefix && isSpace(next)) {
          stripped++
          effects.consume(next)
          return stripIndent
        }
        return beforeBodyChunk(next)
      }
    }

    function beforeBodyChunk(code: Code): State | undefined {
      if (code === null || isLineEnding(code)) {
        return effects.check(nonLazyContinuation, atNonLazyBreak, finish)(code)
      }
      return bodyChunk(code)
    }

    function bodyChunk(code: Code): State | undefined {
      if (code === null || isLineEnding(code)) {
        exitValue()
        return beforeBodyChunk(code)
      }
      if (mode === "dollar" && code === CODE_DOLLAR) {
        exitValue()
        return effects.attempt(closeSequence, finish, bodyResumeConsume)(code)
      }
      if (mode === "bracket" && code === CODE_BACKSLASH) {
        exitValue()
        return effects.attempt(closeSequence, finish, bodyResumeBackslash)(code)
      }
      if (mode === "dollar" && code === CODE_BACKSLASH) {
        enterValue()
        effects.consume(code)
        return bodyDollarEscape
      }
      enterValue()
      effects.consume(code)
      return bodyChunk
    }

    function bodyDollarEscape(code: Code): State | undefined {
      if (code === null || isLineEnding(code)) {
        exitValue()
        return beforeBodyChunk(code)
      }
      effects.consume(code)
      return bodyChunk
    }

    function bodyResumeConsume(code: Code): State | undefined {
      enterValue()
      effects.consume(code)
      return bodyChunk
    }

    function bodyResumeBackslash(code: Code): State | undefined {
      enterValue()
      effects.consume(code)
      return bodyAfterBackslash
    }

    function bodyAfterBackslash(code: Code): State | undefined {
      if (code === null || isLineEnding(code)) {
        exitValue()
        return beforeBodyChunk(code)
      }
      if (code === CODE_BACKSLASH) {
        effects.consume(code)
        return bodyChunk
      }
      return bodyChunk(code)
    }

    function finish(code: Code): State | undefined {
      exitValue()
      effects.exit("mathFlow")
      return ok(code)
    }
  },
}

/**
 * Inline `$...$` and mid-paragraph display `$$...$$` math.
 * Single-dollar math follows Pandoc's currency-safe rules: no whitespace immediately inside
 * the delimiters, no ASCII alphanumeric immediately before opening `$`, no ASCII digit
 * immediately after closing `$`, and no line breaks or unescaped `$` inside.
 */
const mathTextDollarConstruct: Construct = {
  name: "mathTextDollar",
  tokenize(this: TokenizeContext, effects, ok, nok) {
    const previous = this.previous

    const inlineBranch: Construct = {
      partial: true,
      tokenize(e, bOk, bNok) {
        let lastCode: Code = null
        return open
        function open(code: Code): State | undefined {
          if (code !== CODE_DOLLAR || isAsciiAlnum(previous)) return bNok(code)
          e.enter("mathText")
          e.enter("mathTextSequence")
          e.consume(code)
          e.exit("mathTextSequence")
          return firstChar
        }
        function firstChar(code: Code): State | undefined {
          if (code === null || code === CODE_DOLLAR || isLineEnding(code) || isSpace(code)) return bNok(code)
          e.enter("mathTextData")
          return scan(code)
        }
        function scan(code: Code): State | undefined {
          if (code === null || isLineEnding(code)) return bNok(code)
          if (code === CODE_BACKSLASH) {
            e.consume(code)
            return escapeNext
          }
          if (code === CODE_DOLLAR) {
            if (isSpace(lastCode)) return bNok(code)
            e.exit("mathTextData")
            e.enter("mathTextSequence")
            e.consume(code)
            e.exit("mathTextSequence")
            return afterClose
          }
          lastCode = code
          e.consume(code)
          return scan
        }
        function escapeNext(code: Code): State | undefined {
          if (code === null || isLineEnding(code)) return bNok(code)
          lastCode = code
          e.consume(code)
          return scan
        }
        function afterClose(code: Code): State | undefined {
          if (isDigit(code) || code === CODE_DOLLAR) return bNok(code)
          e.exit("mathText")
          return bOk(code)
        }
      },
    }

    const displayBranch: Construct = {
      partial: true,
      tokenize(e, bOk, bNok) {
        let hasNonSpace = false
        let inData = false
        const enterData = () => {
          if (!inData) {
            e.enter("mathTextData")
            inData = true
          }
        }
        const exitData = () => {
          if (inData) {
            e.exit("mathTextData")
            inData = false
          }
        }
        const closeDouble: Construct = {
          partial: true,
          tokenize(ce, cOk, cNok) {
            return first
            function first(code: Code): State | undefined {
              if (code !== CODE_DOLLAR) return cNok(code)
              ce.enter("mathTextSequence")
              ce.consume(code)
              return second
            }
            function second(code: Code): State | undefined {
              if (code !== CODE_DOLLAR) return cNok(code)
              ce.consume(code)
              return checkThird
            }
            function checkThird(code: Code): State | undefined {
              if (code === CODE_DOLLAR) return cNok(code)
              ce.exit("mathTextSequence")
              return cOk(code)
            }
          },
        }
        return openFirst
        function openFirst(code: Code): State | undefined {
          if (code !== CODE_DOLLAR) return bNok(code)
          e.enter("mathTextDisplay")
          e.enter("mathTextSequence")
          e.consume(code)
          return openSecond
        }
        function openSecond(code: Code): State | undefined {
          if (code !== CODE_DOLLAR) return bNok(code)
          e.consume(code)
          return rejectThird
        }
        function rejectThird(code: Code): State | undefined {
          if (code === CODE_DOLLAR || code === null) return bNok(code)
          e.exit("mathTextSequence")
          return scan(code)
        }
        function scan(code: Code): State | undefined {
          if (code === null) return bNok(code)
          if (code === CODE_BACKSLASH) {
            enterData()
            hasNonSpace = true
            e.consume(code)
            return escapeNext
          }
          if (code === CODE_DOLLAR) {
            exitData()
            return e.attempt(closeDouble, closed, notClose)(code)
          }
          enterData()
          if (!isSpace(code) && !isLineEnding(code)) hasNonSpace = true
          e.consume(code)
          return scan
        }
        function escapeNext(code: Code): State | undefined {
          if (code === null) return bNok(code)
          e.consume(code)
          return scan
        }
        function notClose(code: Code): State | undefined {
          enterData()
          hasNonSpace = true
          e.consume(code)
          return scan
        }
        function closed(code: Code): State | undefined {
          if (!hasNonSpace) return bNok(code)
          e.exit("mathTextDisplay")
          return bOk(code)
        }
      },
    }

    return start
    function start(code: Code): State | undefined {
      return effects.attempt(displayBranch, ok, fallbackInline)(code)
    }
    function fallbackInline(code: Code): State | undefined {
      return effects.attempt(inlineBranch, ok, nok)(code)
    }
  },
}

/**
 * LaTeX backslash delimiters: inline `\(...\)` and display `\[...\]`.
 */
const makeBackslashTextConstruct = (): Construct => {
  const branch = (openCode: number, closeCode: number, tokenType: "mathText" | "mathTextDisplay"): Construct => ({
    partial: true,
    tokenize(e, bOk, bNok) {
      let hasNonSpace = false
      let inData = false
      const enterData = () => {
        if (!inData) {
          e.enter("mathTextData")
          inData = true
        }
      }
      const exitData = () => {
        if (inData) {
          e.exit("mathTextData")
          inData = false
        }
      }
      const closeDelim: Construct = {
        partial: true,
        tokenize(ce, cOk, cNok) {
          return slash
          function slash(code: Code): State | undefined {
            if (code !== CODE_BACKSLASH) return cNok(code)
            ce.enter("mathTextSequence")
            ce.consume(code)
            return closer
          }
          function closer(code: Code): State | undefined {
            if (code !== closeCode) return cNok(code)
            ce.consume(code)
            ce.exit("mathTextSequence")
            return cOk(code)
          }
        },
      }

      return openSlash
      function openSlash(code: Code): State | undefined {
        if (code !== CODE_BACKSLASH) return bNok(code)
        e.enter(tokenType)
        e.enter("mathTextSequence")
        e.consume(code)
        return openChar
      }
      function openChar(code: Code): State | undefined {
        if (code !== openCode) return bNok(code)
        e.consume(code)
        e.exit("mathTextSequence")
        return scan
      }
      function scan(code: Code): State | undefined {
        if (code === null) return bNok(code)
        if (code === CODE_BACKSLASH) {
          exitData()
          return e.attempt(closeDelim, closed, notClose)(code)
        }
        enterData()
        if (!isSpace(code) && !isLineEnding(code)) hasNonSpace = true
        e.consume(code)
        return scan
      }
      function notClose(code: Code): State | undefined {
        enterData()
        hasNonSpace = true
        e.consume(code)
        return afterBackslash
      }
      function afterBackslash(code: Code): State | undefined {
        if (code === null) return bNok(code)
        if (code === CODE_BACKSLASH) {
          e.consume(code)
          return scan
        }
        return scan(code)
      }
      function closed(code: Code): State | undefined {
        if (!hasNonSpace) return bNok(code)
        e.exit(tokenType)
        return bOk(code)
      }
    },
  })

  const parenBranch = branch(CODE_LPAREN, CODE_RPAREN, "mathText")
  const bracketBranch = branch(CODE_LBRACKET, CODE_RBRACKET, "mathTextDisplay")

  return {
    name: "mathTextBackslash",
    tokenize(effects, ok, nok) {
      return start
      function start(code: Code): State | undefined {
        return effects.attempt(parenBranch, ok, tryBracket)(code)
      }
      function tryBracket(code: Code): State | undefined {
        return effects.attempt(bracketBranch, ok, nok)(code)
      }
    },
  }
}

const mathSyntax = (): MicromarkExtension => ({
  flow: {
    [CODE_DOLLAR]: mathFlowConstruct,
    [CODE_BACKSLASH]: mathFlowConstruct,
  },
  text: {
    [CODE_DOLLAR]: mathTextDollarConstruct,
    [CODE_BACKSLASH]: makeBackslashTextConstruct(),
  },
})

const mathNodeData = (latex: string, display: boolean) => ({
  hName: "span",
  hProperties: {
    "data-math": display ? "display" : "inline",
    "data-latex": latex,
  },
})

const mathFromMarkdown = (): FromMarkdownExtension => {
  let flowClosed = false
  let flowFence = ""

  const enterMathFlow: Handle = function (token) {
    flowClosed = false
    flowFence = ""
    this.enter({ type: "math" as "text", value: "" }, token)
    this.buffer()
  }

  const exitMathFlowFence: Handle = function (token) {
    flowFence = this.sliceSerialize(token)
  }

  const exitMathFlowFenceClose: Handle = function () {
    flowClosed = true
  }

  const exitMathFlowValue: Handle = function (token) {
    this.config.enter.data.call(this, token)
    this.config.exit.data.call(this, token)
  }

  const exitMathFlow: Handle = function (token) {
    const raw = this.resume()
    const node = this.stack[this.stack.length - 1]
    this.exit(token)
    if (!node) return
    const latex = raw.trim()
    if (flowClosed && latex.length > 0) {
      Object.assign(node, {
        type: "math",
        value: latex,
        data: mathNodeData(latex, true),
      })
    } else {
      // Unclosed block (e.g. while streaming): keep as plain text without flashing KaTeX errors.
      const text = raw.length > 0 ? `${flowFence}\n${raw}` : flowFence
      delete (node as { value?: unknown }).value
      Object.assign(node, {
        type: "paragraph",
        children: [{ type: "text", value: text }],
      })
    }
  }

  const enterMathInline: Handle = function (token) {
    this.enter({ type: "inlineMath" as "text", value: "" }, token)
    this.buffer()
  }

  const exitMathInline: Handle = function (token) {
    const latex = this.resume().trim()
    const node = this.stack[this.stack.length - 1]
    this.exit(token)
    if (node) {
      Object.assign(node, { value: latex, data: mathNodeData(latex, false) })
    }
  }

  const enterMathTextDisplay: Handle = function (token) {
    this.enter({ type: "math" as "text", value: "" }, token)
    this.buffer()
  }

  const exitMathTextDisplay: Handle = function (token) {
    const latex = this.resume().trim()
    const node = this.stack[this.stack.length - 1]
    this.exit(token)
    if (node) {
      Object.assign(node, { value: latex, data: mathNodeData(latex, true) })
    }
  }

  const exitMathTextData: Handle = function (token) {
    this.config.enter.data.call(this, token)
    this.config.exit.data.call(this, token)
  }

  return {
    enter: {
      mathFlow: enterMathFlow,
      mathText: enterMathInline,
      mathTextDisplay: enterMathTextDisplay,
    },
    exit: {
      mathFlow: exitMathFlow,
      mathFlowFence: exitMathFlowFence,
      mathFlowFenceClose: exitMathFlowFenceClose,
      mathFlowValue: exitMathFlowValue,
      mathText: exitMathInline,
      mathTextDisplay: exitMathTextDisplay,
      mathTextData: exitMathTextData,
    },
  }
}

/** Remark plugin adding `$...$`, `$$...$$`, `\(...\)`, and `\[...\]` LaTeX math support. */
export function remarkMath(this: Processor) {
  const data = this.data() as {
    micromarkExtensions?: MicromarkExtension[]
    fromMarkdownExtensions?: FromMarkdownExtension[]
  }
  const micromarkExtensions = data.micromarkExtensions ?? (data.micromarkExtensions = [])
  const fromMarkdownExtensions = data.fromMarkdownExtensions ?? (data.fromMarkdownExtensions = [])
  micromarkExtensions.push(mathSyntax())
  fromMarkdownExtensions.push(mathFromMarkdown())
}

/** Renders a LaTeX expression to trusted KaTeX HTML (no `\url`/`\href`/`\htmlClass`). */
export const renderLatex = (latex: string, displayMode: boolean): string =>
  katex.renderToString(latex, {
    displayMode,
    throwOnError: false,
    strict: "ignore",
    trust: false,
    errorColor: "var(--chat-math-error)",
  })
