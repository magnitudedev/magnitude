import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import type { Plugin } from "vite";

// Font binaries are redistributed by both renderer builds. Ship the OFL text with them.
export const koreanFontLicense = (): Plugin => ({
  name: "korean-font-license",
  generateBundle() {
    const require = createRequire(import.meta.url);
    this.emitFile({
      type: "asset",
      fileName: "licenses/NotoSansKR-OFL-1.1.txt",
      source: readFileSync(require.resolve("@fontsource-variable/noto-sans-kr/LICENSE")),
    });
  },
});
