#!/usr/bin/env node
/**
 * 67 · 2026→2027 零 npm 依赖 Node.js 备用启动器
 * 仅使用 Node 内置模块（http / https / fs / os / path / child_process），
 * 用于无 Python 3 的 Windows / macOS / Linux 环境直接托管 dist/。
 */

import fs from 'node:fs';
import http from 'node:http';
import https from 'node:https';
import os from 'node:os';
import path from 'node:path';
import { execFile, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, '..');
const DIST_DIR = path.join(ROOT_DIR, 'dist');
const CERT_DIR = path.join(ROOT_DIR, '.tmp-cert');

const MIME_MAP = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.webmanifest': 'application/manifest+json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.webp': 'image/webp',
  '.ico': 'image/x-icon',
  '.wasm': 'application/wasm',
};

const args = process.argv.slice(2);
const forceHttp = args.includes('--http');
const forceHttps = args.includes('--https');
const noOpen = args.includes('--no-open');
const portIdx = args.indexOf('--port');
const preferredPort = portIdx >= 0 && args[portIdx + 1] ? Number.parseInt(args[portIdx + 1], 10) || 4173 : 4173;

function getLanIp() {
  const nets = os.networkInterfaces();
  for (const list of Object.values(nets)) {
    if (!list) continue;
    for (const info of list) {
      if (info.family === 'IPv4' && !info.internal && info.address) {
        return info.address;
      }
    }
  }
  return '127.0.0.1';
}

function isTermux() {
  return Boolean(process.env.TERMUX_VERSION);
}

function ensureSelfSignedCert(lanIp) {
  try {
    const ver = spawnSync('openssl', ['version'], { stdio: 'ignore' });
    if (ver.status !== 0) return null;

    fs.mkdirSync(CERT_DIR, { recursive: true });
    const certPath = path.join(CERT_DIR, 'cert.pem');
    const keyPath = path.join(CERT_DIR, 'key.pem');
    const markerPath = path.join(CERT_DIR, 'lan-ip.txt');
    const cachedIp = fs.existsSync(markerPath) ? fs.readFileSync(markerPath, 'utf8').trim() : '';

    if (fs.existsSync(certPath) && fs.existsSync(keyPath) && cachedIp === lanIp) {
      return { cert: fs.readFileSync(certPath), key: fs.readFileSync(keyPath) };
    }

    const san = ['DNS:localhost', 'IP:127.0.0.1'];
    if (lanIp !== '127.0.0.1') san.push(`IP:${lanIp}`);
    const confPath = path.join(CERT_DIR, 'openssl.cnf');
    fs.writeFileSync(
      confPath,
      [
        '[req]',
        'distinguished_name = req_distinguished_name',
        'x509_extensions = v3_req',
        'prompt = no',
        '',
        '[req_distinguished_name]',
        'CN = 67-local-preview',
        '',
        '[v3_req]',
        `subjectAltName = ${san.join(', ')}`,
        'basicConstraints = CA:FALSE',
        'keyUsage = digitalSignature, keyEncipherment',
        'extendedKeyUsage = serverAuth',
        '',
      ].join('\n'),
    );

    const res = spawnSync(
      'openssl',
      ['req', '-x509', '-nodes', '-newkey', 'rsa:2048', '-days', '30', '-keyout', keyPath, '-out', certPath, '-config', confPath],
      { stdio: 'ignore' },
    );
    if (res.status !== 0) return null;

    fs.writeFileSync(markerPath, lanIp, 'utf8');
    return { cert: fs.readFileSync(certPath), key: fs.readFileSync(keyPath) };
  } catch {
    return null;
  }
}

function openBrowser(url) {
  if (isTermux()) {
    execFile('termux-open-url', [url], () => {});
    return;
  }
  const plat = process.platform;
  if (plat === 'darwin') execFile('open', [url], () => {});
  else if (plat === 'win32') execFile('cmd', ['/c', 'start', '', url], () => {});
  else execFile('xdg-open', [url], () => {});
}

if (!fs.existsSync(path.join(DIST_DIR, 'index.html'))) {
  console.error(`[Error] Missing build output: ${path.join(DIST_DIR, 'index.html')}`);
  console.error('Please run: npm install && npm run build');
  process.exit(1);
}

const termuxEnv = isTermux();
const lanIp = getLanIp();
const wantHttps = forceHttps || (!forceHttp && !termuxEnv);
const certPair = wantHttps ? ensureSelfSignedCert(lanIp) : null;
const scheme = certPair ? 'https' : 'http';

let currentPort = preferredPort;

const requestHandler = (req, res) => {
  const urlPath = decodeURIComponent((req.url || '/').split('?')[0]);
  if (urlPath === '/api/launch-info') {
    const localUrl = `${scheme}://127.0.0.1:${currentPort}/`;
    const mobileUrl = lanIp !== '127.0.0.1' ? `${scheme}://${lanIp}:${currentPort}/` : localUrl;
    const payload = JSON.stringify({
      scheme,
      https: Boolean(certPair),
      port: currentPort,
      lanIp,
      localUrl,
      mobileUrl,
      termux: termuxEnv,
    });
    res.writeHead(200, {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
    });
    res.end(payload);
    return;
  }

  let filePath = path.join(DIST_DIR, urlPath === '/' ? 'index.html' : urlPath);
  // 防目录穿越
  if (!filePath.startsWith(DIST_DIR)) {
    res.writeHead(403);
    res.end('Forbidden');
    return;
  }
  if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
    filePath = path.join(DIST_DIR, 'index.html');
  }
  const ext = path.extname(filePath).toLowerCase();
  res.writeHead(200, {
    'Content-Type': MIME_MAP[ext] || 'application/octet-stream',
    'X-Content-Type-Options': 'nosniff',
  });
  fs.createReadStream(filePath).pipe(res);
};

const server = certPair ? https.createServer(certPair, requestHandler) : http.createServer(requestHandler);

function listenWithRetry(port, attemptsLeft) {
  currentPort = port;
  server.once('error', (err) => {
    if (err && err.code === 'EADDRINUSE' && attemptsLeft > 0) {
      listenWithRetry(port + 1, attemptsLeft - 1);
    } else {
      console.error(err);
      process.exit(1);
    }
  });
  server.listen(port, '0.0.0.0', () => {
    const localUrl = `${scheme}://127.0.0.1:${port}/`;
    const mobileUrl = lanIp !== '127.0.0.1' ? `${scheme}://${lanIp}:${port}/` : localUrl;
    console.log('');
    console.log('============================================================');
    console.log('  67 · 2026→2027 跨年互动已启动（Node 零依赖模式）');
    console.log('============================================================');
    console.log(`  电脑访问: ${localUrl}`);
    if (lanIp !== '127.0.0.1') console.log(`  手机访问: ${mobileUrl}`);
    if (scheme === 'https') {
      console.log('  安全提示: 已启用自签名 HTTPS，手机首次访问点「高级 → 继续前往」。');
    } else if (!termuxEnv) {
      console.log('  注意: 当前为 HTTP，手机局域网调摄像头需 HTTPS。');
    }
    console.log('  停止服务: 按 Ctrl + C');
    console.log('============================================================');
    console.log('');
    if (!noOpen) {
      setTimeout(() => openBrowser(localUrl), 400);
    }
  });
}

listenWithRetry(preferredPort, 25);
