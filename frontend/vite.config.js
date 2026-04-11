import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const apiProxy = {
  "/chat": { target: "http://127.0.0.1:8000", changeOrigin: true },
  "/chat/stream": { target: "http://127.0.0.1:8000", changeOrigin: true },
  "/health": { target: "http://127.0.0.1:8000", changeOrigin: true },
};

export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    strictPort: false,
    proxy: { ...apiProxy },
  },
  preview: {
    proxy: { ...apiProxy },
  },
});
