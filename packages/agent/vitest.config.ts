import { defineConfig } from "vitest/config"

export default defineConfig({
  // The document engines import their WebAssembly with Bun's file loader, which gives the file's path.
  plugins: [{ name: "file-paths", enforce: "pre", load(id) { if (id.endsWith(".wasm")) return `export default ${JSON.stringify(id)}` } }],
})
