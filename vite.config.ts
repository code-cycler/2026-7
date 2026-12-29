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
  resolve: {
    // 选用 onnxruntime-web 官方外部 WASM 入口，避免将 29MB 冗余 .wasm 打包进 dist/assets/
    conditions: ['onnxruntime-web-use-extern-wasm'],
  },
  worker: {
    format: 'es',
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
});
