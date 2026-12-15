import { mkdtemp, rm, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { Option, Schema } from "effect"
import { describe, expect, it } from "vitest"
import { NetworkAccessConfigSchema } from "../types/config"
import { LOOPBACK_ONLY, resolveNetworkAccess } from "./network-access"
import {
  DEFAULT_ACCEPTANCE_SERVICE_PORT,
  DEFAULT_ISOLATED_SERVICE_PORT,
  DEFAULT_SERVICE_PORT,
  formatPortAccessDeniedMessage,
  parseServicePort,
  readConfiguredServicePortSync,
  resolveServicePort,
} from "./service-port"

describe("service port parsing and single-owner resolution", () => {
  it("parses valid TCP ports and rejects out-of-range or malformed strings", () => {
    expect(parseServicePort("10100")).toEqual(Option.some(10100))
    expect(parseServicePort("  10200 \n")).toEqual(Option.some(10200))
    expect(parseServicePort("1")).toEqual(Option.some(1))
    expect(parseServicePort("65535")).toEqual(Option.some(65535))
    for (const bad of [undefined, "", "   ", "0", "-1", "65536", "10100.5", "abc", "10100px"]) {
      expect(parseServicePort(bad)).toEqual(Option.none())
    }
  })

  it("reads network.port from config.json and ignores missing, malformed, or invalid values", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-service-port-"))
    try {
      expect(readConfiguredServicePortSync(root)).toEqual(Option.none())

      await writeFile(join(root, "config.json"), JSON.stringify({ network: { port: 10200 } }))
      expect(readConfiguredServicePortSync(root)).toEqual(Option.some(10200))

      await writeFile(join(root, "config.json"), JSON.stringify({ network: { port: 70000 } }))
      expect(readConfiguredServicePortSync(root)).toEqual(Option.none())

      await writeFile(join(root, "config.json"), "{invalid json")
      expect(readConfiguredServicePortSync(root)).toEqual(Option.none())
    } finally {
      await rm(root, { recursive: true, force: true })
    }
  })

  it("resolves precedence across explicit port, env overrides, config.json, and defaults", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-resolve-port-"))
    try {
      // Production defaults to 10100 and ignores MAGNITUDE_DEV_PORT.
      expect(resolveServicePort({ dataDirectory: root, environment: { MAGNITUDE_DEV_PORT: "12345" } }))
        .toBe(DEFAULT_SERVICE_PORT)

      // config.json network.port overrides default even when network.enabled is omitted/false.
      await writeFile(join(root, "config.json"), JSON.stringify({ network: { port: 10250 } }))
      expect(resolveServicePort({ dataDirectory: root, environment: {} })).toBe(10250)

      // MAGNITUDE_PORT overrides config.json; invalid MAGNITUDE_PORT falls back to config.json.
      expect(resolveServicePort({ dataDirectory: root, environment: { MAGNITUDE_PORT: "10300" } })).toBe(10300)
      expect(resolveServicePort({ dataDirectory: root, environment: { MAGNITUDE_PORT: "not-a-port" } })).toBe(10250)

      // Windows case-insensitive environment lookup.
      expect(resolveServicePort({
        dataDirectory: root,
        platform: "win32",
        environment: { magnitude_port: "10350" },
      })).toBe(10350)

      // Explicit port overrides everything.
      expect(resolveServicePort({
        dataDirectory: root,
        explicitPort: 10400,
        environment: { MAGNITUDE_PORT: "10300" },
      })).toBe(10400)

      // Isolated profiles prefer MAGNITUDE_DEV_PORT, then MAGNITUDE_PORT, then config.json, then isolated default.
      expect(resolveServicePort({
        dataDirectory: root,
        isolated: true,
        environment: { MAGNITUDE_DEV_PORT: "11200", MAGNITUDE_PORT: "10300" },
      })).toBe(11200)
      expect(resolveServicePort({
        dataDirectory: root,
        isolated: true,
        environment: { MAGNITUDE_PORT: "10300" },
      })).toBe(10300)
      expect(resolveServicePort({
        dataDirectory: root,
        isolated: true,
        environment: {},
      })).toBe(10250)

      const emptyDir = join(root, "empty")
      expect(resolveServicePort({ dataDirectory: emptyDir, isolated: true, environment: {} }))
        .toBe(DEFAULT_ISOLATED_SERVICE_PORT)
      expect(resolveServicePort({ dataDirectory: emptyDir, isolated: true, acceptance: true, environment: {} }))
        .toBe(DEFAULT_ACCEPTANCE_SERVICE_PORT)
    } finally {
      await rm(root, { recursive: true, force: true })
    }
  })

  it("allows network.port in config.json without enabling remote network access", () => {
    const decoded = Schema.decodeUnknownSync(NetworkAccessConfigSchema)({ port: 10200 })
    expect(decoded.port).toBe(10200)
    expect(decoded.enabled).toBe(false)
    expect(resolveNetworkAccess(Option.some(decoded))).toEqual(LOOPBACK_ONLY)
  })

  it("formats actionable Windows WSAEACCES and non-Windows EACCES messages without falsely claiming port-in-use", () => {
    const win = formatPortAccessDeniedMessage("127.0.0.1:10100", 10100, "win32")
    expect(win).toContain("WSAEACCES 10013")
    expect(win).toContain("Hyper-V/WinNAT")
    expect(win).toContain("netsh int ipv4 show excludedportrange protocol=tcp")
    expect(win).toContain("MAGNITUDE_PORT")
    expect(win).toContain("network.port")
    expect(win.toLowerCase()).not.toContain("in use")
    expect(win.length).toBeLessThanOrEqual(240)

    const linux = formatPortAccessDeniedMessage("127.0.0.1:80", 80, "linux")
    expect(linux).toContain("EACCES")
    expect(linux).toContain("MAGNITUDE_PORT")
    expect(linux).toContain("network.port")
    expect(linux.toLowerCase()).not.toContain("in use")
  })
})
