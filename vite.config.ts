import { defineConfig } from 'vite';

export default defineConfig({
  // 使用相对路径，无缝支持 GitHub Pages 项目子路径与本地预览
  base: './',
  build: {
    outDir: 'dist',
    assetsDir: 'assets',
    target: 'es2022',
    sourcemap: false,
  },
  server: {
    host: true,
    port: 5173,
  },
});
