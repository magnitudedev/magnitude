import { appendFile } from "node:fs/promises"
import { releaseHosts, type ReleaseHost } from "../src/targets"

const buildEntry = (host: ReleaseHost) => ({
  id: host.id,
  runner: host.runner,
  rustTarget: host.rustTarget,
})

const consumerEntry = (host: ReleaseHost) => ({
  id: host.id,
  runner: host.consumerRunner,
})

export const buildReleaseMatrices = (hosts: readonly ReleaseHost[] = releaseHosts) => ({
  hosts: {
    include: hosts.map(buildEntry),
  },
  linuxBuildHosts: {
    include: hosts.filter((host) => host.id.startsWith("linux-")).map(buildEntry),
  },
  appleBuildHosts: {
    include: hosts.filter((host) => host.id.startsWith("darwin-")).map(buildEntry),
  },
  windowsBuildHosts: {
    include: hosts.filter((host) => host.id.startsWith("windows-")).map(buildEntry),
  },
  appleHosts: {
    include: hosts.filter((host) => host.id.startsWith("darwin-")).map(consumerEntry),
  },
  linuxHosts: {
    include: hosts.filter((host) => host.id.startsWith("linux-")).map(consumerEntry),
  },
  windowsHosts: {
    include: hosts.filter((host) => host.id.startsWith("windows-")).map(consumerEntry),
  },
})

if (import.meta.main) {
  const matrices = buildReleaseMatrices()
  const output = process.env.GITHUB_OUTPUT
  if (output) {
    for (const [key, value] of Object.entries(matrices)) {
      await appendFile(output, `${key}=${JSON.stringify(value)}\n`)
    }
  } else {
    console.log(JSON.stringify(matrices, null, 2))
  }
}
