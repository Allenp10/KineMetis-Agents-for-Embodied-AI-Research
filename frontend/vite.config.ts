import { readFileSync } from "node:fs";
import { createRequire } from "node:module";

const resolve = createRequire(import.meta.url).resolve;

export default {
  plugins: [
    {
      name: "local-api-reference",
      generateBundle() {
        for (const file of ["LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"]) {
          this.emitFile({
            type: "asset",
            fileName: file,
            source: readFileSync(new URL("../" + file, import.meta.url)),
          });
        }
        for (const file of [
          "swagger-ui-bundle.js",
          "swagger-ui-bundle.js.LICENSE.txt",
          "swagger-ui.css",
          "LICENSE",
          "NOTICE",
        ]) {
          this.emitFile({
            type: "asset",
            fileName: "reference/" + file,
            source: readFileSync(resolve("swagger-ui-dist/" + file)),
          });
        }
      },
    },
  ],
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: { "/api": { target: "http://127.0.0.1:8765", changeOrigin: false } },
  },
  build: {
    license: { fileName: "DEPENDENCY_LICENSES.md" },
    rollupOptions: {
      output: {
        manualChunks(id: string) {
          if (id.includes("highlight.js")) return "languages";
          if (id.includes("recharts") || id.includes("d3-")) return "charts";
          if (
            id.includes("react-markdown") ||
            id.includes("micromark") ||
            id.includes("mdast")
          )
            return "markdown";
        },
      },
    },
  },
};
