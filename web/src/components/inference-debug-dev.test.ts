import { createServer as createHttpServer } from "node:http"
import type { AddressInfo } from "node:net"
import { fileURLToPath } from "node:url"
import { createServer } from "vite"
import { expect, it, vi } from "vitest"

it("proxies local diagnostic reads and capture controls through the actual development server", async () => {
  const upstream = createHttpServer((request, response) => {
    const denied = request.headers["x-magnitude-debug"] !== "1" || request.headers["x-forwarded-for"] !== undefined
    response.writeHead(denied ? 403 : 200, {"content-type": "application/json"})
    response.end(JSON.stringify({path: request.url, method: request.method}))
  })
  await new Promise<void>(resolve => upstream.listen(0, "127.0.0.1", resolve))
  vi.stubEnv("MAGNITUDE_DEV_SERVICE", "http://127.0.0.1:" + (upstream.address() as AddressInfo).port)
  let vite: Awaited<ReturnType<typeof createServer>> | undefined
  try {
    vite = await createServer({
      configFile: fileURLToPath(new URL("../../vite.config.ts", import.meta.url)),
      server: {host: "127.0.0.1", port: 0, hmr: false},
      optimizeDeps: {noDiscovery: true, include: []},
    })
    await vite.listen(0)
    const origin = "http://127.0.0.1:" + (vite.httpServer!.address() as AddressInfo).port
    const headers = {"x-magnitude-debug": "1"}
    const read = await fetch(origin + "/api/inference-debug", {headers})
    expect(read.status).toBe(200)
    expect(await read.json()).toEqual({path: "/api/inference-debug", method: "GET"})
    const start = await fetch(origin + "/api/inference-debug/start", {method: "POST", headers})
    expect(start.status).toBe(200)
    expect(await start.json()).toEqual({path: "/api/inference-debug/start", method: "POST"})
    expect((await fetch(origin + "/api/inference-debug", {headers: {...headers, "x-forwarded-for": "192.0.2.1"}})).status).toBe(403)
    expect((await fetch(origin + "/api/inference-debug")).status).toBe(403)
  } finally {
    await vite?.close()
    upstream.closeAllConnections()
    await new Promise<void>(resolve => upstream.close(() => resolve()))
    vi.unstubAllEnvs()
  }
}, 15000)
