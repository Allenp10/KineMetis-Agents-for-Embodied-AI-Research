export default {
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: { "/api": { target: "http://127.0.0.1:8765", changeOrigin: false } },
  },
  build: {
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
