import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    host: '0.0.0.0',
    port: 5173,
    proxy: {
      '/api/chain': {
        target: 'http://127.0.0.1:8010',
        changeOrigin: true,
      },
      '/api/ddi': {
        target: 'http://127.0.0.1:8002',
        changeOrigin: true,
      },
      '/api/docking': {
        target: 'http://127.0.0.1:8088',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api\/docking/, ''),
      },
      '/api/ag2': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api\/ag2/, ''),
      },
    },
  },
});
