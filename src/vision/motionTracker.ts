import type { Point2D } from '../types.ts';

/**
 * 超轻量低分辨率帧差运动质心追踪器（< 0.2ms / 帧，零 GC 双缓冲，零模型依赖）
 * 专门解决高速上下挥舞产生运动模糊时 MediaPipe 暂时漏检的问题，并同时提供平均亮度供低光照自适应提亮：
 * - 双缓冲复用 Uint8Array（零每帧分配）
 * - 全局光照/曝光突变过滤（如走廊灯光闪烁发绿）
 * - 支持「上下优先（vertical-priority）」窄横条搜索，防止横向乱飘或串到旁边朋友的手
 */
export interface MotionCentroidResult {
  point: Point2D;
  /** 0..1 运动置信度 */
  energy: number;
}

const GRID_W = 64;
const GRID_H = 80;
const TOTAL_PIXELS = GRID_W * GRID_H;

export class MotionTracker {
  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  private bufA: Uint8Array = new Uint8Array(TOTAL_PIXELS);
  private bufB: Uint8Array = new Uint8Array(TOTAL_PIXELS);
  private useBufA = true;
  private hasPrev = false;
  private diffMap: Uint8Array = new Uint8Array(TOTAL_PIXELS);
  private lastVideoTime = -1;
  private ready = false;
  private avgLuma = 128;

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

  /** 当前画面平均亮度（0..255），供低光照自动增强使用 */
  getAverageLuma(): number {
    return this.avgLuma;
  }

  /** 更新当前视频帧的灰度差分图与平均亮度 */
  update(video: HTMLVideoElement, mirror: boolean): void {
    if (!this.ensureCanvas() || !this.ctx || video.readyState < 2) return;
    if (video.currentTime === this.lastVideoTime && this.ready) return;

    // 视频循环跳回开头时重置上一帧避免整屏假差分
    if (video.currentTime < this.lastVideoTime - 0.1) {
      this.hasPrev = false;
      this.ready = false;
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

    const curr = this.useBufA ? this.bufA : this.bufB;
    const prev = this.useBufA ? this.bufB : this.bufA;
    let lumaSum = 0;

    for (let i = 0; i < TOTAL_PIXELS; i++) {
      const p = i * 4;
      // 快速整数亮度近似（Y ≈ 0.25R + 0.5G + 0.25B）
      const y = (pixels[p] + (pixels[p + 1] << 1) + pixels[p + 2]) >> 2;
      curr[i] = y;
      lumaSum += y;
    }
    this.avgLuma = lumaSum / TOTAL_PIXELS;

    if (this.hasPrev) {
      const diff = this.diffMap;
      let activeCount = 0;
      // 低光照下适度放宽差分阈值，保留弱对比暗部运动信号
      const diffThresh = this.avgLuma < 90 ? 12 : 16;
      for (let i = 0; i < TOTAL_PIXELS; i++) {
        const d = Math.abs(curr[i] - prev[i]);
        if (d > diffThresh) {
          diff[i] = d;
          activeCount += 1;
        } else {
          diff[i] = 0;
        }
      }
      // 全局光照/自动曝光突变保护（如走廊灯光闪烁发绿）：
      if (activeCount / TOTAL_PIXELS > 0.42) {
        diff.fill(0);
        this.ready = false;
      } else {
        this.ready = true;
      }
    }

    this.hasPrev = true;
    this.useBufA = !this.useBufA;
  }

  /**
   * 在指定归一化搜索区域内寻找真实帧差运动像素质心。
   * - minX..maxX 严格限定所属人的半侧区域，确保多人肩并肩绝不串手
   * - horizontalWeight < 1 实现「上下优先」：防止横向背景干扰拉偏 6/7
   */
  findMotionCentroid(
    center: Point2D,
    radiusX: number,
    radiusY: number,
    minX = 0,
    maxX = 1,
    verticalPriority = true,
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
        // 平方加权：让高速甩动核心残影压倒微弱背景噪点
        const w = v * v;
        sumW += w;
        sumX += x * w;
        sumY += y * w;
        activePixels += 1;
      }
    }

    const area = Math.max(1, (x1 - x0 + 1) * (y1 - y0 + 1));
    const activeRatio = activePixels / area;
    if (activePixels < 5 || activeRatio < 0.012 || sumW < 2400) return null;

    const rawNx = (sumX / sumW) / GRID_W;
    const rawNy = (sumY / sumW) / GRID_H;
    // 上下优先约束：水平方向仅跟随 28% 的质心偏移，纵向 100% 紧咬上下挥舞！
    const nx = verticalPriority ? center.x + (rawNx - center.x) * 0.28 : rawNx;
    const energy = Math.min(1, activeRatio / 0.2);

    return {
      point: {
        x: Math.max(0.0, Math.min(1.0, nx)),
        y: Math.max(0.0, Math.min(1.0, rawNy)),
      },
      energy,
    };
  }

  reset(): void {
    this.hasPrev = false;
    this.lastVideoTime = -1;
    this.ready = false;
    this.avgLuma = 128;
    this.diffMap.fill(0);
  }
}
