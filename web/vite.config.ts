import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { resolve } from "node:path";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: [
      {
        find: "@",
        replacement: resolve(__dirname, "src"),
      },
      {
        find: /^@magnitudedev\/sdk$/,
        replacement: resolve(__dirname, "../packages/sdk/src/index.ts"),
      },
    ],
  },
  define: {
    "process.platform": JSON.stringify("browser"),
    "process.arch": JSON.stringify("browser"),
    "process.pid": "0",
    "process.env": "{}",
    "process.versions": "{}",
  },
  optimizeDeps: {
    exclude: [
      "@betteroffice/docx",
      "@betteroffice/docx-react",
      "@betteroffice/xlsx",
      "@betteroffice/xlsx-react",
      "@betteroffice/pptx",
      "@betteroffice/pptx-react",
      "@betteroffice/fonts",
      "@betteroffice/fonts-cjk",
      "@magnitudedev/sdk",
      "@magnitudedev/client-common",
      "@magnitudedev/generate-id",
    ],
  },
  // `bun run dev` serves the browser app against the development service started by the desktop dev app or `magnitude serve`.
  server: {
    proxy: {
      ...Object.fromEntries(["/rpc", "/health", "/inference", "/auth"].map(path => [path, { target: process.env.MAGNITUDE_DEV_SERVICE ?? "http://127.0.0.1:11101", changeOrigin: false }])),
      "/api/inference-debug": {
        target: process.env.MAGNITUDE_DEV_SERVICE ?? "http://127.0.0.1:11101",
        changeOrigin: false,
        configure(proxy) {
          // The service must not mistake an external browser routed through Vite
          // for its own local operator. Mark actual non-loopback peers explicitly.
          proxy.on("proxyReq", (outgoing, incoming) => {
            const peer = incoming.socket.remoteAddress;
            if (!(peer === "::1" || peer?.startsWith("127.") || peer?.startsWith("::ffff:127."))) {
              outgoing.setHeader("x-forwarded-for", peer ?? "unknown");
            }
          });
        },
      },
    },
  },
  build: {
    outDir: "dist",
    target: "esnext",
  },
  // Workers are modules: the code view's highlighter and the Office viewers' engines split into chunks.
  worker: {
    format: "es",
  },
});
