import type { Point2D } from '../types.ts';

/**
 * 超轻量低分辨率帧差运动质心追踪器（< 0.3ms / 帧，零模型依赖）
 * 专门解决高速上下挥舞产生运动模糊时 MediaPipe 暂时漏检导致的「6/7 不跟手」：
 * - 静止背景（墙、床、椅子）帧差为 0
 * - 高速挥动的手即使糊成残影，帧差能量反而最强！
 * - 在上一帧手部 ROI 内直接锁定真实像素运动质心，像磁铁一样紧跟手部残影。
 */
export interface MotionCentroidResult {
  point: Point2D;
  /** 0..1 运动置信度 */
  energy: number;
}

const GRID_W = 64;
const GRID_H = 80;

export class MotionTracker {
  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  private prevLuma: Uint8Array | null = null;
  private diffMap: Uint8Array = new Uint8Array(GRID_W * GRID_H);
  private lastVideoTime = -1;
  private ready = false;

  private ensureCanvas(): boolean {
    if (typeof document === 'undefined') return false;
    if (!this.canvas) {
      this.canvas = document.createElement('canvas');
      this.canvas.width = GRID_W;
      this.canvas.height = GRID_H;
      this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    }
    return Boolean(this.ctx);
  }

  /** 更新当前视频帧的灰度差分图 */
  update(video: HTMLVideoElement, mirror: boolean): void {
    if (!this.ensureCanvas() || !this.ctx || video.readyState < 2) return;
    if (video.currentTime === this.lastVideoTime && this.ready) return;

    // 视频循环跳回开头时重置上一帧避免整屏假差分
    if (video.currentTime < this.lastVideoTime - 0.1) {
      this.prevLuma = null;
    }
    this.lastVideoTime = video.currentTime;

    const ctx = this.ctx;
    ctx.save();
    if (mirror) {
      ctx.translate(GRID_W, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(video, 0, 0, GRID_W, GRID_H);
    ctx.restore();

    let pixels: Uint8ClampedArray;
    try {
      pixels = ctx.getImageData(0, 0, GRID_W, GRID_H).data;
    } catch {
      return;
    }

    const total = GRID_W * GRID_H;
    const currLuma = new Uint8Array(total);
    for (let i = 0; i < total; i++) {
      const p = i * 4;
      // 快速整数亮度近似（Y ≈ 0.25R + 0.5G + 0.25B）
      currLuma[i] = (pixels[p] + (pixels[p + 1] << 1) + pixels[p + 2]) >> 2;
    }

    if (this.prevLuma) {
      const prev = this.prevLuma;
      const diff = this.diffMap;
      let activeCount = 0;
      for (let i = 0; i < total; i++) {
        const d = Math.abs(currLuma[i] - prev[i]);
        // 阈值 18 过滤摄像头暗光噪点与轻微压缩抖动
        if (d > 18) {
          diff[i] = d;
          activeCount += 1;
        } else {
          diff[i] = 0;
        }
      }
      // 全局光照/自动曝光突变保护（如走廊灯光闪烁发绿）：
      // 若整屏超过 42% 像素同时剧变，直接清空本帧差分避免拉偏 6/7 贴纸
      if (activeCount / total > 0.42) {
        diff.fill(0);
        this.ready = false;
      } else {
        this.ready = true;
      }
    }

    this.prevLuma = currLuma;
  }

  /**
   * 在指定归一化搜索区域内寻找真实帧差运动像素质心。
   * - minX..maxX 限定左右半屏，确保左手绝不会抢到右手的运动能量！
   */
  findMotionCentroid(
    center: Point2D,
    radiusX: number,
    radiusY: number,
    minX = 0,
    maxX = 1,
  ): MotionCentroidResult | null {
    if (!this.ready) return null;

    const x0 = Math.max(Math.floor(minX * GRID_W), Math.floor((center.x - radiusX) * GRID_W));
    const x1 = Math.min(Math.ceil(maxX * GRID_W), Math.ceil((center.x + radiusX) * GRID_W));
    const y0 = Math.max(0, Math.floor((center.y - radiusY) * GRID_H));
    const y1 = Math.min(GRID_H - 1, Math.ceil((center.y + radiusY) * GRID_H));
    if (x1 <= x0 || y1 <= y0) return null;

    let sumW = 0;
    let sumX = 0;
    let sumY = 0;
    let activePixels = 0;
    const diff = this.diffMap;

    for (let y = y0; y <= y1; y++) {
      const rowOffset = y * GRID_W;
      for (let x = x0; x <= x1; x++) {
        const v = diff[rowOffset + x];
        if (v === 0) continue;
        // 平方加权，让高速甩动核心残影压倒边缘微弱噪点
        const w = v * v;
        sumW += w;
        sumX += x * w;
        sumY += y * w;
        activePixels += 1;
      }
    }

    const area = Math.max(1, (x1 - x0 + 1) * (y1 - y0 + 1));
    const activeRatio = activePixels / area;
    // 至少有 1.5% 的像素在剧烈运动才认为是真手在挥舞，防止画面抖动误吸附
    if (activePixels < 6 || activeRatio < 0.015 || sumW < 3000) return null;

    const nx = (sumX / sumW) / GRID_W;
    const ny = (sumY / sumW) / GRID_H;
    const energy = Math.min(1, activeRatio / 0.22);

    return {
      point: {
        x: Math.max(0.03, Math.min(0.97, nx)),
        y: Math.max(0.05, Math.min(0.95, ny)),
      },
      energy,
    };
  }

  reset(): void {
    this.prevLuma = null;
    this.lastVideoTime = -1;
    this.ready = false;
  }
}
