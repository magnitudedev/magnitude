/** A WebAssembly file imported with Bun's file loader: its path on disk, or inside a compiled executable. */
declare module "*.wasm" {
  const path: string
  export default path
}
