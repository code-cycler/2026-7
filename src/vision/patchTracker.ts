import type { Point2D } from '../types.ts';

interface PatchTemplate {
  data: Float32Array;
  denom: number;
  lastUpdatedMs: number;
}

export interface PatchTrackResult {
  point: Point2D;
  corr: number;
}

const PATCH_RADIUS = 4;
const PATCH_SIDE = PATCH_RADIUS * 2 + 1; // 9×9 = 81 像素
const PATCH_LEN = PATCH_SIDE * PATCH_SIDE;
const MIN_PATCH_STD = 5.5;
const MIN_CORR = 0.48;
const MAX_TEMPLATES = 12;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function parabolaSubpixel(left: number, center: number, right: number): number {
  const denom = left - 2 * center + right;
  if (Math.abs(denom) < 1e-6) return 0;
  return clamp((0.5 * (left - right)) / denom, -0.5, 0.5);
}

/**
 * 超轻量局部 ZNCC（零均值归一化互相关）模板追踪器（零 DOM 依赖）：
 * - 直接在 MotionTracker 复用的 80×96 灰度图上运行，抗整体明暗/曝光闪烁；
 * - 两级粗精搜索（步长 2 的 5×5 子采样 → 3×3 邻域全 9×9 精搜）+ 抛物线亚像素插值；
 * - 在两次 ONNX 异步推理之间提供低延迟 60Hz 跟手位移估计，停顿或微动不丢信号。
 */
export class PatchTracker {
  private templates = new Map<string, PatchTemplate>();

  updateTemplate(
    trackId: string,
    centerNorm: Point2D,
    luma: Uint8Array,
    width: number,
    height: number,
    nowMs: number,
  ): boolean {
    if (width < PATCH_SIDE + 2 || height < PATCH_SIDE + 2) return false;
    if (luma.length < width * height) return false;

    const cx = Math.round(centerNorm.x * width);
    const cy = Math.round(centerNorm.y * height);
    if (
      cx < PATCH_RADIUS ||
      cx >= width - PATCH_RADIUS ||
      cy < PATCH_RADIUS ||
      cy >= height - PATCH_RADIUS
    ) {
      return false;
    }

    let sum = 0;
    for (let dy = -PATCH_RADIUS; dy <= PATCH_RADIUS; dy++) {
      const rowOff = (cy + dy) * width + cx;
      for (let dx = -PATCH_RADIUS; dx <= PATCH_RADIUS; dx++) {
        sum += luma[rowOff + dx];
      }
    }
    const mean = sum / PATCH_LEN;

    const existing = this.templates.get(trackId);
    const data = existing ? existing.data : new Float32Array(PATCH_LEN);
    let varSum = 0;
    let idx = 0;
    for (let dy = -PATCH_RADIUS; dy <= PATCH_RADIUS; dy++) {
      const rowOff = (cy + dy) * width + cx;
      for (let dx = -PATCH_RADIUS; dx <= PATCH_RADIUS; dx++) {
        const diff = luma[rowOff + dx] - mean;
        data[idx++] = diff;
        varSum += diff * diff;
      }
    }

    const std = Math.sqrt(varSum / PATCH_LEN);
    // 平坦墙面/过曝无纹理区域不更新模板，避免漂移
    if (std < MIN_PATCH_STD) return false;

    const denom = Math.sqrt(varSum);
    if (existing) {
      existing.denom = denom;
      existing.lastUpdatedMs = nowMs;
      return true;
    }

    if (this.templates.size >= MAX_TEMPLATES) {
      let oldestKey: string | null = null;
      let oldestMs = Infinity;
      for (const [k, tpl] of this.templates.entries()) {
        if (tpl.lastUpdatedMs < oldestMs) {
          oldestMs = tpl.lastUpdatedMs;
          oldestKey = k;
        }
      }
      if (oldestKey) this.templates.delete(oldestKey);
    }
    this.templates.set(trackId, { data, denom, lastUpdatedMs: nowMs });
    return true;
  }

  private evalZnccCoarse(
    tpl: Float32Array,
    luma: Uint8Array,
    width: number,
    cx: number,
    cy: number,
  ): number {
    // 5×5 隔行子采样（-4, -2, 0, 2, 4）
    let sumI = 0;
    let sumI2 = 0;
    let dot = 0;
    let sumT = 0;
    let sumT2 = 0;
    for (let dy = -PATCH_RADIUS; dy <= PATCH_RADIUS; dy += 2) {
      const imgRow = (cy + dy) * width + cx;
      const tplRow = (dy + PATCH_RADIUS) * PATCH_SIDE + PATCH_RADIUS;
      for (let dx = -PATCH_RADIUS; dx <= PATCH_RADIUS; dx += 2) {
        const v = luma[imgRow + dx];
        const t = tpl[tplRow + dx];
        sumI += v;
        sumI2 += v * v;
        dot += v * t;
        sumT += t;
        sumT2 += t * t;
      }
    }
    const n = 25;
    const varI = sumI2 - (sumI * sumI) / n;
    const varT = sumT2 - (sumT * sumT) / n;
    if (varI <= 1e-3 || varT <= 1e-3) return -1;
    const num = dot - (sumI * sumT) / n;
    return num / Math.sqrt(varI * varT);
  }

  private evalZnccFull(
    tpl: PatchTemplate,
    luma: Uint8Array,
    width: number,
    cx: number,
    cy: number,
  ): number {
    let sumI = 0;
    let sumI2 = 0;
    let dot = 0;
    const data = tpl.data;
    let idx = 0;
    for (let dy = -PATCH_RADIUS; dy <= PATCH_RADIUS; dy++) {
      const imgRow = (cy + dy) * width + cx;
      for (let dx = -PATCH_RADIUS; dx <= PATCH_RADIUS; dx++) {
        const v = luma[imgRow + dx];
        sumI += v;
        sumI2 += v * v;
        dot += v * data[idx++];
      }
    }
    const varI = sumI2 - (sumI * sumI) / PATCH_LEN;
    if (varI <= PATCH_LEN * 12) return -1;
    // 因模板已零均值，sum(v * t) 等于 sum((v - meanI) * t)
    return dot / (Math.sqrt(varI) * tpl.denom);
  }

  track(
    trackId: string,
    luma: Uint8Array,
    width: number,
    height: number,
    predNorm: Point2D,
    searchRxNorm: number,
    searchRyNorm: number,
    minXNorm = 0,
    maxXNorm = 1,
  ): PatchTrackResult | null {
    const tpl = this.templates.get(trackId);
    if (!tpl || width < PATCH_SIDE + 2 || height < PATCH_SIDE + 2) return null;
    if (luma.length < width * height) return null;

    const minPxX = Math.max(PATCH_RADIUS, Math.floor(minXNorm * width));
    const maxPxX = Math.min(width - PATCH_RADIUS - 1, Math.ceil(maxXNorm * width) - 1);
    const minPxY = PATCH_RADIUS;
    const maxPxY = height - PATCH_RADIUS - 1;
    if (maxPxX < minPxX || maxPxY < minPxY) return null;

    const predX = clamp(Math.round(predNorm.x * width), minPxX, maxPxX);
    const predY = clamp(Math.round(predNorm.y * height), minPxY, maxPxY);
    const rx = Math.max(2, Math.min(18, Math.ceil(searchRxNorm * width)));
    const ry = Math.max(2, Math.min(22, Math.ceil(searchRyNorm * height)));

    const x0 = Math.max(minPxX, predX - rx);
    const x1 = Math.min(maxPxX, predX + rx);
    const y0 = Math.max(minPxY, predY - ry);
    const y1 = Math.min(maxPxY, predY + ry);

    // 1) 粗搜（步长 2）
    let bestCoarseX = predX;
    let bestCoarseY = predY;
    let bestCoarseCorr = -1;
    for (let y = y0; y <= y1; y += 2) {
      for (let x = x0; x <= x1; x += 2) {
        const c = this.evalZnccCoarse(tpl.data, luma, width, x, y);
        if (c > bestCoarseCorr) {
          bestCoarseCorr = c;
          bestCoarseX = x;
          bestCoarseY = y;
        }
      }
    }

    // 2) 围绕粗峰 3×3 邻域做全 9×9 精搜
    let bestX = bestCoarseX;
    let bestY = bestCoarseY;
    let bestCorr = -1;
    const fx0 = Math.max(minPxX, bestCoarseX - 2);
    const fx1 = Math.min(maxPxX, bestCoarseX + 2);
    const fy0 = Math.max(minPxY, bestCoarseY - 2);
    const fy1 = Math.min(maxPxY, bestCoarseY + 2);
    for (let y = fy0; y <= fy1; y++) {
      for (let x = fx0; x <= fx1; x++) {
        const c = this.evalZnccFull(tpl, luma, width, x, y);
        if (c > bestCorr) {
          bestCorr = c;
          bestX = x;
          bestY = y;
        }
      }
    }

    if (bestCorr < MIN_CORR) return null;

    // 3) 抛物线亚像素插值
    let subDx = 0;
    let subDy = 0;
    if (bestX - 1 >= minPxX && bestX + 1 <= maxPxX) {
      const cL = this.evalZnccFull(tpl, luma, width, bestX - 1, bestY);
      const cR = this.evalZnccFull(tpl, luma, width, bestX + 1, bestY);
      if (cL > -0.9 && cR > -0.9) subDx = parabolaSubpixel(cL, bestCorr, cR);
    }
    if (bestY - 1 >= minPxY && bestY + 1 <= maxPxY) {
      const cU = this.evalZnccFull(tpl, luma, width, bestX, bestY - 1);
      const cD = this.evalZnccFull(tpl, luma, width, bestX, bestY + 1);
      if (cU > -0.9 && cD > -0.9) subDy = parabolaSubpixel(cU, bestCorr, cD);
    }

    return {
      point: {
        x: clamp((bestX + subDx) / width, 0, 1),
        y: clamp((bestY + subDy) / height, 0, 1),
      },
      corr: bestCorr,
    };
  }

  remove(trackId: string): void {
    this.templates.delete(trackId);
  }

  reset(): void {
    this.templates.clear();
  }
}
