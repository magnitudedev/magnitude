import { createRequire } from "node:module"
import { spawn } from "node:child_process"
import { existsSync, mkdirSync } from "node:fs"
import { resolve } from "node:path"
import { fileURLToPath } from "node:url"
import { Effect, Schema } from "effect"

class NativeBuildFailed extends Schema.TaggedError<NativeBuildFailed>()("NativeBuildFailed", {
  message: Schema.String,
}) {}

const TargetArch = Schema.Literal("arm64", "x64")

const build = Effect.gen(function* () {
  const root = fileURLToPath(new URL("../", import.meta.url))
  const headers: string = process.env.MAGNITUDE_NODE_HEADERS ?? createRequire(import.meta.url)("node-api-headers").include_dir
  if (!headers || !existsSync(resolve(headers, "node_api.h"))) {
    return yield* new NativeBuildFailed({ message: "Set MAGNITUDE_NODE_HEADERS to a Node-API include directory containing node_api.h" })
  }
  const requestedArch = process.env.MAGNITUDE_NATIVE_ARCH ?? process.arch
  const arch = yield* Schema.decodeUnknown(TargetArch)(requestedArch).pipe(
    Effect.mapError(() => new NativeBuildFailed({ message: `Unsupported native target architecture: ${requestedArch}` })),
  )
  if (arch !== process.arch && process.platform !== "darwin" && process.platform !== "win32") {
    return yield* new NativeBuildFailed({ message: `Cross-compiling native addons for ${arch} on ${process.platform}-${process.arch} is only supported on macOS and Windows` })
  }
  const darwinArchArgs = process.platform === "darwin" ? ["-arch", arch === "arm64" ? "arm64" : "x86_64"] : []
  const output = resolve(root, "dist/native", `${process.platform}-${arch}`, "desktop-host.node")
  yield* Effect.try({
    try: () => mkdirSync(resolve(output, ".."), { recursive: true }),
    catch: error => new NativeBuildFailed({ message: String(error) }),
  })
  if (process.platform === "win32") {
    const library = process.env.MAGNITUDE_NODE_LIBRARY
    const windowsArch = arch === "arm64" ? "arm64" : "amd64"
    if (!library || !existsSync(library)) {
      return yield* new NativeBuildFailed({ message: `Windows ${arch} native build requires Visual Studio C++ tools and MAGNITUDE_NODE_LIBRARY pointing to a verified ${arch} node.lib` })
    }
    for (const args of [
      [resolve(root, "scripts/build-windows-native.ps1"), "-Headers", headers, "-NodeLibrary", library, "-Output", output, "-TargetArchitecture", windowsArch],
      [resolve(root, "scripts/build-windows-cli-launcher.ps1"), "-Output", resolve(output, "..", "magnitude-launcher.exe"), "-TargetArchitecture", windowsArch],
    ]) yield* Effect.async<void, NativeBuildFailed>(resume => {
      const child = spawn("pwsh", ["-NoProfile", "-File", ...args], { stdio: "inherit" })
      child.once("error", error => resume(Effect.fail(new NativeBuildFailed({ message: error.message }))))
      child.once("exit", code => resume(code === 0 ? Effect.void : Effect.fail(new NativeBuildFailed({ message: `Windows native build exited ${code}` }))))
      return Effect.sync(() => { if (child.exitCode === null) child.kill() })
    })
    yield* Effect.log(`Built ${output}`)
    return
  }
  const args = ["-std=c11", "-D_GNU_SOURCE", "-DNAPI_VERSION=8", "-O2", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared", "-pthread",
    ...darwinArchArgs,
    ...(process.platform === "darwin" ? ["-undefined", "dynamic_lookup", "-mmacosx-version-min=13.0",
      "-framework", "Security", "-framework", "CoreFoundation",
      resolve(root, "native/mac-update-validation.c"), resolve(root, "native/mac-update-napi.c"),
      resolve(root, "native/mac-update-filesystem.c"), resolve(root, "native/mac-update-lease.c")] : []),
    "-I", headers, resolve(root, "native/desktop-host.c"), resolve(root, "native/application-memory.c"), "-o", output]
  yield* Effect.async<void, NativeBuildFailed>(resume => {
    const child = spawn(process.env.CC ?? "cc", args, { stdio: "inherit" })
    child.once("error", error => resume(Effect.fail(new NativeBuildFailed({ message: error.message }))))
    child.once("exit", code => resume(code === 0 ? Effect.void : Effect.fail(new NativeBuildFailed({ message: `Compiler exited ${code}` }))))
    return Effect.sync(() => { if (child.exitCode === null) child.kill() })
  })
  const helpers = [
    { name: "magnitude-command", source: "owned-command.c", libraries: [] as string[] },
    ...(process.platform === "darwin" ? [{ name: "magnitude-extract", source: "mac-update-extract.c", libraries: ["-larchive"] }] : []),
  ]
  for (const specification of helpers) {
    const helper = resolve(output, "..", specification.name)
    yield* Effect.async<void, NativeBuildFailed>(resume => {
      const child = spawn(process.env.CC ?? "cc", ["-std=c11", "-D_GNU_SOURCE", "-O2", "-Wall", "-Wextra", "-Werror",
        ...darwinArchArgs,
        ...(process.platform === "darwin" ? ["-mmacosx-version-min=13.0"] : []),
        resolve(root, "native", specification.source), ...specification.libraries, "-o", helper], { stdio: "inherit" })
      child.once("error", error => resume(Effect.fail(new NativeBuildFailed({ message: error.message }))))
      child.once("exit", code => resume(code === 0 ? Effect.void : Effect.fail(new NativeBuildFailed({ message: `Command helper compiler exited ${code}` }))))
      return Effect.sync(() => { if (child.exitCode === null) child.kill() })
    })
  }
  yield* Effect.log(`Built ${output}`)
})
Effect.runPromise(build).catch(error => { console.error(String(error)); process.exitCode = 1 })
