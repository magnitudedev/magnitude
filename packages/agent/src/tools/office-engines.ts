/// <reference path="./office-wasm.d.ts" />
import { readFile } from "node:fs/promises"
import docxEditWasm from "@betteroffice/docx/wasm/edit.wasm" with { type: "file" }
import pptxWasm from "@betteroffice/pptx/wasm/pptx.wasm" with { type: "file" }
import xlsxWasm from "@betteroffice/xlsx/wasm/xlsx.wasm" with { type: "file" }

// Each engine is given its WebAssembly as bytes read from a file Bun embeds in the service executable. Left to
// find it themselves, the engines look beside their own module, which a compiled executable does not keep.

const once = <A>(start: () => Promise<A>) => {
  let started: Promise<A> | undefined
  return () => started ??= start().catch((error: unknown) => {
    started = undefined
    throw error
  })
}

/** The Word engine; its markdown export runs in the document-editing module. */
export const wordEngine = once(async () => {
  const [{ preloadEditWasm }, bytes] = await Promise.all([import("@betteroffice/docx/wasm-edit"), readFile(docxEditWasm)])
  await preloadEditWasm(bytes)
  return import("@betteroffice/docx")
})

export const excelEngine = once(async () => {
  const [engine, bytes] = await Promise.all([import("@betteroffice/xlsx"), readFile(xlsxWasm)])
  await engine.initWasm(bytes)
  return engine
})

export const powerPointEngine = once(async () => {
  const [engine, bytes] = await Promise.all([import("@betteroffice/pptx"), readFile(pptxWasm)])
  await engine.initWasm(bytes)
  return engine
})
