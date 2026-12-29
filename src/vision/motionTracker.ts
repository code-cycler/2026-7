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

const GRID_W = 80;
const GRID_H = 96;
const TOTAL_PIXELS = GRID_W * GRID_H;

/**
 * 方向感知前缘质心计算（专治暗光 + 低快门模糊拖尾导致贴纸滞后半拍）：
 * - 先用平方加权算基础质心 (baseYGrid) 与活跃像素统计
 * - 当 |velocityY| > 0.35 时，位于运动前缘方向的像素给予 2.8x 权重，后方旧残影仅 0.3x
 *   让 6/7 贴纸紧咬大幅度挥动的手掌最前缘，而不是停留在长拖尾中点！
 */
export function computeLeadingEdgeCentroid(
  diff: Uint8Array,
  gridW: number,
  gridH: number,
  x0: number,
  x1: number,
  y0: number,
  y1: number,
  center: Point2D,
  verticalPriority = true,
  velocityY = 0,
): MotionCentroidResult | null {
  if (x1 <= x0 || y1 <= y0) return null;

  let sumW = 0;
  let sumX = 0;
  let sumY = 0;
  let activePixels = 0;

  for (let y = y0; y <= y1; y++) {
    const rowOffset = y * gridW;
    for (let x = x0; x <= x1; x++) {
      const v = diff[rowOffset + x];
      if (v === 0) continue;
      const w = v * v;
      sumW += w;
      sumX += x * w;
      sumY += y * w;
      activePixels += 1;
    }
  }

  const area = Math.max(1, (x1 - x0 + 1) * (y1 - y0 + 1));
  const activeRatio = activePixels / area;
  // 放宽暗光低对比度门限，保留弱光模糊手影信号
  if (activePixels < 4 || activeRatio < 0.008 || sumW < 900) return null;

  const baseXGrid = sumX / sumW;
  const baseYGrid = sumY / sumW;
  let finalXGrid = baseXGrid;
  let finalYGrid = baseYGrid;

  // 方向感知前缘加权：根治低快门长拖尾滞后半拍
  if (Math.abs(velocityY) > 0.3) {
    const dirY = Math.sign(velocityY);
    let edgeSumW = 0;
    let edgeSumX = 0;
    let edgeSumY = 0;
    for (let y = y0; y <= y1; y++) {
      const ahead = (y - baseYGrid) * dirY >= 0;
      const dirMult = ahead ? 3.0 : 0.25;
      const rowOffset = y * gridW;
      for (let x = x0; x <= x1; x++) {
        const v = diff[rowOffset + x];
        if (v === 0) continue;
        const w = v * v * dirMult;
        edgeSumW += w;
        edgeSumX += x * w;
        edgeSumY += y * w;
      }
    }
    if (edgeSumW > 0) {
      finalXGrid = edgeSumX / edgeSumW;
      finalYGrid = edgeSumY / edgeSumW;
    }
  }

  const rawNx = finalXGrid / gridW;
  const rawNy = finalYGrid / gridH;
  // 上下优先约束：水平方向仅跟随 28% 的质心偏移，纵向 100% 紧咬上下挥舞！
  const nx = verticalPriority ? center.x + (rawNx - center.x) * 0.28 : rawNx;
  const energy = Math.min(1, activeRatio / 0.18);

  return {
    point: {
      x: Math.max(0.0, Math.min(1.0, nx)),
      y: Math.max(0.0, Math.min(1.0, rawNy)),
    },
    energy,
  };
}

export class MotionTracker {
  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  private bufA: Uint8Array = new Uint8Array(TOTAL_PIXELS);
  private bufB: Uint8Array = new Uint8Array(TOTAL_PIXELS);
  private useBufA = true;
  private hasPrev = false;
  private diffMap: Uint8Array = new Uint8Array(TOTAL_PIXELS);
  private lastRgba: Uint8ClampedArray | null = null;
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

  /** 当前画面平均亮度（0..255） */
  getAverageLuma(): number {
    return this.avgLuma;
  }

  /**
   * 复用帧差采样出的低分辨率 RGBA 缓冲（已按 mirror 翻转，坐标与归一化屏幕坐标完全一致）。
   * 零额外 GPU getImageData 开销。
   */
  getColorGrid(): { width: number; height: number; rgba: Uint8ClampedArray } | null {
    if (!this.lastRgba) return null;
    return { width: GRID_W, height: GRID_H, rgba: this.lastRgba };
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

    if (!this.lastRgba || this.lastRgba.length !== TOTAL_PIXELS * 4) {
      this.lastRgba = new Uint8ClampedArray(TOTAL_PIXELS * 4);
    }
    this.lastRgba.set(pixels.subarray(0, TOTAL_PIXELS * 4));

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
      // 固定稳健差分阈值：保留低帧率低快门运动模糊响应，不再在暗部放宽阈值放大传感噪点
      const diffThresh = 10;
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
    velocityY = 0,
  ): MotionCentroidResult | null {
    if (!this.ready) return null;

    const x0 = Math.max(Math.floor(minX * GRID_W), Math.floor((center.x - radiusX) * GRID_W));
    const x1 = Math.min(Math.ceil(maxX * GRID_W) - 1, Math.ceil((center.x + radiusX) * GRID_W));
    const y0 = Math.max(0, Math.floor((center.y - radiusY) * GRID_H));
    const y1 = Math.min(GRID_H - 1, Math.ceil((center.y + radiusY) * GRID_H));
    return computeLeadingEdgeCentroid(
      this.diffMap,
      GRID_W,
      GRID_H,
      x0,
      x1,
      y0,
      y1,
      center,
      verticalPriority,
      velocityY,
    );
  }

  reset(): void {
    this.hasPrev = false;
    this.lastVideoTime = -1;
    this.ready = false;
    this.avgLuma = 128;
    this.diffMap.fill(0);
    this.lastRgba = null;
  }
}
