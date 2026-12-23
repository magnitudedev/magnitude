import { Option } from "effect"
import { describe, expect, it } from "vitest"
import { renderServeReady, type ServerReach } from "./server-reach"

const reach = (overrides: Partial<ServerReach> = {}): ServerReach => ({
  endpoint: "http://127.0.0.1:10100", configPath: "/home/ada/.magnitude/config.json", service: false, kubernetes: false,
  network: Option.some({ enabled: true, bind: Option.none(), port: 10100, pending: false, container: false, remoteApp: false, interfaces: [
    { name: "eth0", address: "192.168.1.5", kind: "lan" },
    { name: "tailscale0", address: "100.64.0.3", kind: "tailscale" },
    { name: "docker0", address: "172.17.0.1", kind: "virtual" },
  ] }),
  ...overrides,
})

describe("serve ready output", () => {
  it("lists this computer and every inference address other devices can use, plus the SSH tunnel for the browser app", () => {
    const output = renderServeReady(reach())
    expect(output).toContain("On this computer:   http://127.0.0.1:10100")
    expect(output).toContain("  http://192.168.1.5:10100/inference/v1")
    expect(output).toContain("  http://100.64.0.3:10100/inference/v1  (Tailscale)")
    expect(output).not.toContain("172.17.0.1")
    expect(output).toContain("send the network access key as a Bearer token")
    expect(output).toContain("ssh -N -L 10100:127.0.0.1:10100")
    expect(output).toContain("Press Ctrl+C to stop.")
  })
  it("lists direct browser app URLs when remoteApp is enabled on a native install", () => {
    const output = renderServeReady(reach({
      network: Option.some({ enabled: true, bind: Option.none(), port: 10100, pending: false, container: false, remoteApp: true, interfaces: [
        { name: "eth0", address: "192.168.1.5", kind: "lan" },
        { name: "tailscale0", address: "100.64.0.3", kind: "tailscale" },
      ] }),
    }))
    expect(output).toContain("Browser app from another device (sign in with the network access key):")
    expect(output).toContain("  http://192.168.1.5:10100\n")
    expect(output).toContain("  http://100.64.0.3:10100  (Tailscale)")
    expect(output).not.toContain("ssh -N")
  })
  it("explains how to turn network access on with the profile's real config path, and the SSH tunnel", () => {
    const off = Option.some({ enabled: false, bind: Option.none(), port: 10100, pending: false, container: false, remoteApp: false, interfaces: [] })
    const server = renderServeReady(reach({ network: off, configPath: "/var/lib/magnitude/config.json", service: true }))
    expect(server).toContain("Only this computer can reach it.")
    expect(server).toContain("/var/lib/magnitude/config.json")
    expect(server).toContain("ssh -N -L 10100:127.0.0.1:10100")
    expect(renderServeReady(reach({ network: off }))).toContain("/home/ada/.magnitude/config.json")
  })
  it("tunnels to the port the service actually listens on", () => {
    const off = Option.some({ enabled: false, bind: Option.none(), port: 10100, pending: false, container: false, remoteApp: false, interfaces: [] })
    const output = renderServeReady(reach({ endpoint: "http://127.0.0.1:11188", network: off }))
    expect(output).toContain("ssh -N -L 11188:127.0.0.1:11188 <you>@<this machine>")
    expect(output).not.toContain("10100")
  })
  it("tells the service how to stop instead of Ctrl+C", () => {
    const linux = renderServeReady(reach({ service: true }), "linux")
    expect(linux).not.toContain("Ctrl+C")
    expect(linux).toContain("systemctl --user stop magnitude")
    expect(renderServeReady(reach({ service: true }), "darwin")).toContain("launchctl bootout")
  })
  it("never prints the network access key", () => {
    const settings = { enabled: true, bind: Option.none(), port: 10100, pending: false, container: false, remoteApp: false, interfaces: [], apiKey: Option.some("secret-key"), requireApiKey: true }
    expect(renderServeReady(reach({ network: Option.some(settings) }))).not.toContain("secret-key")
  })
  it("describes a container's reach from the host and other containers, never its own addresses", () => {
    const settings = { enabled: true, bind: Option.none(), port: 10100, pending: false, container: true, remoteApp: true, interfaces: [{ name: "eth0", address: "172.17.0.2", kind: "lan" as const }] }
    const output = renderServeReady(reach({ network: Option.some(settings), configPath: "/data/.magnitude/config.json" }))
    expect(output).toContain("On the host:        http://localhost:10100, or the host port you published")
    expect(output).toContain("http://<this container's name>:10100")
    expect(output).toContain("docker exec <container> cat /data/.magnitude/config.json")
    expect(output).toContain("Stop it with `docker stop <container>`.")
    expect(output).not.toContain("172.17.0.2")
    expect(output).not.toContain("Ctrl+C")
    const off = renderServeReady(reach({ network: Option.some({ ...settings, enabled: false }), configPath: "/data/.magnitude/config.json" }))
    expect(off).toContain("Only this container can reach it")
    expect(off).not.toContain("ssh -N")
  })
  it("tells a Kubernetes pod how to reach, read and stop it with kubectl, never Docker", () => {
    const settings = { enabled: true, bind: Option.none(), port: 10100, pending: false, container: true, remoteApp: true, interfaces: [] }
    const output = renderServeReady(reach({ network: Option.some(settings), configPath: "/data/.magnitude/config.json", kubernetes: true }))
    expect(output).toContain("http://<the Service's name>:10100")
    expect(output).toContain("kubectl port-forward <pod> 10100")
    expect(output).toContain("kubectl exec <pod> -- cat /data/.magnitude/config.json")
    expect(output).toContain("kubectl scale deployment <name> --replicas=0")
    expect(output).not.toContain("docker")
    expect(output).not.toContain("Docker")
  })
  it("notes a network access change that waits for a restart", () => {
    expect(renderServeReady(reach({ network: Option.some({ enabled: false, bind: Option.none(), port: 10100, pending: true, container: false, remoteApp: false, interfaces: [] }) })))
      .toContain("applies when Magnitude restarts")
  })
  it("reports a loopback fallback warning instead of claiming LAN addresses are reachable", () => {
    const output = renderServeReady(reach({
      network: Option.some({
        enabled: true,
        bind: Option.some("192.0.2.1"),
        port: 10100,
        pending: true,
        container: false,
        remoteApp: false,
        interfaces: [{ name: "eth0", address: "192.168.1.5", kind: "lan" }],
        reachableAddresses: [],
        warning: Option.some('Configured network.bind "192.0.2.1" is not available on this computer. Listening on 127.0.0.1 only.'),
      }),
    }))
    expect(output).toContain("Warning: Configured network.bind \"192.0.2.1\" is not available")
    expect(output).not.toContain("http://192.168.1.5:10100/inference/v1")
  })
  it("lists only the actually bound https address on a multi-homed TLS host", () => {
    const output = renderServeReady(reach({
      network: Option.some({
        enabled: true,
        bind: Option.some("100.64.0.3"),
        port: 10100,
        pending: false,
        container: false,
        remoteApp: true,
        tls: true,
        reachableAddresses: ["100.64.0.3"],
        interfaces: [
          { name: "eth0", address: "192.168.1.5", kind: "lan" },
          { name: "tailscale0", address: "100.64.0.3", kind: "tailscale" },
          { name: "docker0", address: "172.17.0.1", kind: "virtual" },
        ],
      }),
    }))
    expect(output).toContain("  https://100.64.0.3:10100/inference/v1  (Tailscale)")
    expect(output).toContain("  https://100.64.0.3:10100  (Tailscale)")
    expect(output).not.toContain("192.168.1.5")
    expect(output).not.toContain("172.17.0.1")
  })
  it("lists an explicitly bound virtual interface address when TLS binds it", () => {
    const output = renderServeReady(reach({
      network: Option.some({
        enabled: true,
        bind: Option.some("172.17.0.1"),
        port: 10100,
        pending: false,
        container: false,
        remoteApp: false,
        tls: true,
        reachableAddresses: ["172.17.0.1"],
        interfaces: [
          { name: "eth0", address: "192.168.1.5", kind: "lan" },
          { name: "docker0", address: "172.17.0.1", kind: "virtual" },
        ],
      }),
    }))
    expect(output).toContain("  https://172.17.0.1:10100/inference/v1")
    expect(output).not.toContain("192.168.1.5")
    expect(output).not.toContain("https://<this machine>")
  })
  it("brackets an IPv6 address bound with TLS even when omitted from IPv4 interfaces", () => {
    const output = renderServeReady(reach({
      network: Option.some({
        enabled: true,
        bind: Option.some("2001:db8::1"),
        port: 10100,
        pending: false,
        container: false,
        remoteApp: true,
        tls: true,
        reachableAddresses: ["2001:db8::1"],
        interfaces: [
          { name: "eth0", address: "192.168.1.5", kind: "lan" },
        ],
      }),
    }))
    expect(output).toContain("  https://[2001:db8::1]:10100/inference/v1")
    expect(output).toContain("  https://[2001:db8::1]:10100")
    expect(output).not.toContain("192.168.1.5")
  })
  it("omits virtual adapters on a non-TLS all-interfaces bind when real interfaces are present", () => {
    const output = renderServeReady(reach({
      network: Option.some({
        enabled: true,
        bind: Option.none(),
        port: 10100,
        pending: false,
        container: false,
        remoteApp: false,
        tls: false,
        reachableAddresses: ["192.168.1.5", "100.64.0.3", "172.17.0.1"],
        interfaces: [
          { name: "eth0", address: "192.168.1.5", kind: "lan" },
          { name: "tailscale0", address: "100.64.0.3", kind: "tailscale" },
          { name: "docker0", address: "172.17.0.1", kind: "virtual" },
        ],
      }),
    }))
    expect(output).toContain("  http://192.168.1.5:10100/inference/v1")
    expect(output).toContain("  http://100.64.0.3:10100/inference/v1  (Tailscale)")
    expect(output).not.toContain("172.17.0.1")
  })
})
