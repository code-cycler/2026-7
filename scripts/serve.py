#!/usr/bin/env python3
"""
67 · 2026→2027 零依赖一键启动静态服务
- 默认优先使用 Python 3 标准库托管 dist/（无需 npm install）
- 自动探测本机局域网 IP，并优先用 openssl 生成带 SAN 的临时 HTTPS 证书（手机浏览器调前置摄像头必须 HTTPS）
- 兼容 Android Termux：自动识别并使用 http://127.0.0.1 本地安全上下文一键唤起手机浏览器
- 若本机已安装 qrcode 库，直接在终端打印手机扫码二维码
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import mimetypes
import os
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT_DIR / "dist"
CERT_DIR = ROOT_DIR / ".tmp-cert"

# 补充 PWA / 模块常见 MIME 类型，避免老旧系统识别错误
mimetypes.add_type("application/manifest+json", ".webmanifest")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("image/svg+xml", ".svg")


def is_termux() -> bool:
    return bool(os.environ.get("TERMUX_VERSION")) or shutil.which("termux-open-url") is not None


def get_lan_ip() -> str:
    """探测本机当前主网卡局域网 IP（不发出真实外网流量）"""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    return "127.0.0.1"


def find_free_port(preferred: int) -> int:
    for port in range(preferred, preferred + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("0.0.0.0", port))
                return port
            except OSError:
                continue
    return preferred


def ensure_self_signed_cert(lan_ip: str) -> tuple[Path, Path] | None:
    """使用 openssl 生成包含 localhost / 127.0.0.1 / 局域网 IP 的临时自签名证书"""
    if shutil.which("openssl") is None:
        return None

    CERT_DIR.mkdir(parents=True, exist_ok=True)
    cert_path = CERT_DIR / "cert.pem"
    key_path = CERT_DIR / "key.pem"
    ip_marker = CERT_DIR / "lan-ip.txt"

    cached_ip = ip_marker.read_text(encoding="utf-8").strip() if ip_marker.exists() else ""
    if cert_path.exists() and key_path.exists() and cached_ip == lan_ip:
        return cert_path, key_path

    conf_path = CERT_DIR / "openssl.cnf"
    san_entries = ["DNS:localhost", "IP:127.0.0.1"]
    if lan_ip != "127.0.0.1":
        san_entries.append(f"IP:{lan_ip}")

    conf_content = f"""[req]
distinguished_name = req_distinguished_name
x509_extensions = v3_req
prompt = no

[req_distinguished_name]
CN = 67-local-preview

[v3_req]
subjectAltName = {", ".join(san_entries)}
basicConstraints = CA:FALSE
keyUsage = digitalSignature, keyEncipherment
extendedKeyUsage = serverAuth
"""
    conf_path.write_text(conf_content, encoding="utf-8")

    cmd = [
        "openssl",
        "req",
        "-x509",
        "-nodes",
        "-newkey",
        "rsa:2048",
        "-days",
        "30",
        "-keyout",
        str(key_path),
        "-out",
        str(cert_path),
        "-config",
        str(conf_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if res.returncode != 0 or not cert_path.exists() or not key_path.exists():
        return None

    ip_marker.write_text(lan_ip, encoding="utf-8")
    return cert_path, key_path


def print_qr_if_available(url: str) -> bool:
    try:
        import qrcode  # type: ignore
    except ImportError:
        return False

    try:
        qr = qrcode.QRCode(border=1)
        qr.add_data(url)
        qr.make(fit=True)
        print("扫码用手机打开（需同一 Wi-Fi）：")
        qr.print_ascii(invert=True)
        return True
    except Exception:
        return False


def open_browser_url(url: str) -> None:
    if is_termux() and shutil.which("termux-open-url"):
        subprocess.run(["termux-open-url", url], check=False)
        return
    try:
        webbrowser.open(url, new=2)
    except Exception:
        pass


class QuietStaticHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, launch_info: dict, **kwargs):
        self._launch_info = launch_info
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        if self.path.split("?", 1)[0] == "/api/launch-info":
            payload = json.dumps(self._launch_info, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        super().do_GET()

    def end_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def log_message(self, format: str, *args) -> None:
        # 仅静默常规静态资源请求日志，保持启动控制台清爽
        pass


def main() -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="67 · 2026→2027 免安装一键启动服务")
    parser.add_argument("--port", type=int, default=4173, help="起始监听端口（默认 4173）")
    parser.add_argument("--http", action="store_true", help="强制使用 HTTP（适合 Termux 本机或仅电脑调试）")
    parser.add_argument("--https", action="store_true", help="优先开启自签名 HTTPS（手机局域网调摄像头推荐）")
    parser.add_argument("--no-open", action="store_true", help="不自动打开浏览器")
    parser.add_argument("--host", default="0.0.0.0", help="绑定地址（默认 0.0.0.0）")
    parser.add_argument("--tunnel", action="store_true", help="若本机安装 cloudflared，额外开启公网 HTTPS 隧道")
    args = parser.parse_args()

    if not (DIST_DIR / "index.html").exists():
        print(f"[错误] 未找到构建产物: {DIST_DIR / 'index.html'}")
        print("请先运行 npm install && npm run build 后重试。")
        return 1

    termux_env = is_termux()
    port = find_free_port(args.port)
    lan_ip = get_lan_ip()

    # Termux 手机本机访问 127.0.0.1 属于安全上下文，直接 HTTP 无证书警告即可调前置摄像头
    want_https = args.https or (not args.http and not termux_env)
    cert_pair = ensure_self_signed_cert(lan_ip) if want_https else None
    scheme = "https" if cert_pair else "http"

    local_url = f"{scheme}://127.0.0.1:{port}/"
    mobile_url = f"{scheme}://{lan_ip}:{port}/" if lan_ip != "127.0.0.1" else local_url

    launch_info = {
        "scheme": scheme,
        "https": bool(cert_pair),
        "port": port,
        "lanIp": lan_ip,
        "localUrl": local_url,
        "mobileUrl": mobile_url,
        "termux": termux_env,
    }

    handler = functools.partial(
        QuietStaticHandler,
        directory=str(DIST_DIR),
        launch_info=launch_info,
    )
    server = http.server.ThreadingHTTPServer((args.host, port), handler)

    if cert_pair:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile=str(cert_pair[0]), keyfile=str(cert_pair[1]))
        server.socket = ctx.wrap_socket(server.socket, server_side=True)

    print("")
    print("============================================================")
    print("  67 · 2026→2027 跨年互动已启动（免安装零依赖模式）")
    print("============================================================")
    print(f"  电脑访问: {local_url}")
    if lan_ip != "127.0.0.1":
        print(f"  手机访问: {mobile_url}")
    if termux_env:
        print("  环境识别: Android Termux（本机 127.0.0.1 可直接调前置摄像头）")
    elif scheme == "https":
        print("  安全提示: 已自动生成本地自签名 HTTPS 证书，手机可调用前置摄像头。")
        print("            手机首次打开点「高级 → 继续访问」即可。")
    else:
        print("  注意: 当前为 HTTP。手机局域网调摄像头需 HTTPS（可加 --https 或部署 GitHub Pages）。")
    print("  停止服务: 按 Ctrl + C")
    print("============================================================")
    if not termux_env and lan_ip != "127.0.0.1":
        print_qr_if_available(mobile_url)
    print("")

    tunnel_proc = None
    if args.tunnel:
        cf = shutil.which("cloudflared")
        if cf:
            print("正在启动 cloudflared 公网 HTTPS 隧道...")
            tunnel_cmd = [cf, "tunnel", "--url", local_url]
            if scheme == "https":
                tunnel_cmd.append("--no-tls-verify")
            tunnel_proc = subprocess.Popen(tunnel_cmd)
        else:
            print("[提示] 未检测到 cloudflared，已跳过公网隧道。可使用上面的局域网地址或 GitHub Pages。")

    if not args.no_open:
        threading.Timer(0.45, open_browser_url, args=(local_url,)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止 67 服务，祝跨年快乐！")
    finally:
        if tunnel_proc:
            tunnel_proc.terminate()
        server.server_close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
