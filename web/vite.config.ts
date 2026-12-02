import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// During development, /api requests are forwarded to the FastAPI server, so the
// browser never makes a cross-origin request and no CORS setup is needed.
export default defineConfig({
  plugins: [react()],
  server: {
    host: true,
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
    },
  },
});
