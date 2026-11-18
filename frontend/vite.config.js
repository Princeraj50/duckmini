import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import { loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  const projectRoot = resolve(fileURLToPath(new URL("..", import.meta.url)));
  const env = loadEnv(mode, projectRoot, "");
  const apiToken =
    process.env.DUCKMINI_API_TOKEN ||
    env.DUCKMINI_API_TOKEN ||
    "local-dev-token";
  return {
    plugins: [react()],
    server: {
      host: "127.0.0.1",
      port: 5173,
      strictPort: true,
      proxy: {
        "/api": {
          target: process.env.DUCKMINI_API_URL || env.DUCKMINI_API_URL || "http://127.0.0.1:7860",
          changeOrigin: true,
          headers: { Authorization: `Bearer ${apiToken}` },
        },
      },
    },
  };
});
