export interface ColorGridSnapshot {
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
}

export interface NormalizedRect {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface SkinPatchMetrics {
  skinRatio: number;
  achromaticRatio: number;
  sampleCount: number;
  calibrated: boolean;
}

/**
 * 标准 BT.601 RGB → YCbCr 转换（输入输出均在 0..255）。
 */
export function rgbToYCbCr(r: number, g: number, b: number): { y: number; cb: number; cr: number } {
  const y = 0.299 * r + 0.587 * g + 0.114 * b;
  const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
  const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
  return { y, cb, cr };
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * 人脸自校准 YCbCr 肤色色度模型（纯数学，无 DOM 依赖）：
 * - 每帧从已检出的 Face 框中心 50% 区域动态采样，自动适应当前灯色、肤色与白平衡；
 * - 超过 3500ms 未见人脸自动衰减回未校准状态，确保纯双手特写（03）绝不误杀；
 * - 校验候选框中心 60% 区域，兼顾手背/阴影/运动模糊偏色，强力过滤白/蓝/绿/黑塑料袋。
 */
export class SkinColorModel {
  private meanCb = 112;
  private meanCr = 148;
  private varCb = 42;
  private varCr = 42;
  private covCbCr = 0;
  private calibrated = false;
  private lastUpdateMs = -1;

  isCalibrated(nowMs?: number): boolean {
    if (!this.calibrated) return false;
    if (nowMs !== undefined && this.lastUpdateMs >= 0 && nowMs - this.lastUpdateMs > 3500) {
      this.calibrated = false;
      return false;
    }
    return true;
  }

  getStats(): {
    meanCb: number;
    meanCr: number;
    varCb: number;
    varCr: number;
    covCbCr: number;
    calibrated: boolean;
  } {
    return {
      meanCb: this.meanCb,
      meanCr: this.meanCr,
      varCb: this.varCb,
      varCr: this.varCr,
      covCbCr: this.covCbCr,
      calibrated: this.calibrated,
    };
  }

  updateFromFaceBoxes(
    grid: ColorGridSnapshot | null,
    faceBoxes: NormalizedRect[],
    nowMs: number,
  ): void {
    if (this.calibrated && this.lastUpdateMs >= 0 && nowMs - this.lastUpdateMs > 3500) {
      this.calibrated = false;
    }
    if (!grid || faceBoxes.length === 0) return;

    const { width, height, rgba } = grid;
    if (width <= 0 || height <= 0 || rgba.length < width * height * 4) return;

    let count = 0;
    let sumCb = 0;
    let sumCr = 0;
    let sumCb2 = 0;
    let sumCr2 = 0;
    let sumCbCr = 0;

    for (const box of faceBoxes) {
      const bw = box.x2 - box.x1;
      const bh = box.y2 - box.y1;
      if (bw < 0.03 || bh < 0.03) continue;

      // 取中心 50% 内核，避开头发、背景墙和反光边缘
      const ix1 = box.x1 + bw * 0.25;
      const ix2 = box.x2 - bw * 0.25;
      const iy1 = box.y1 + bh * 0.25;
      const iy2 = box.y2 - bh * 0.25;

      const x0 = Math.max(0, Math.floor(ix1 * width));
      const x1 = Math.min(width - 1, Math.ceil(ix2 * width) - 1);
      const y0 = Math.max(0, Math.floor(iy1 * height));
      const y1 = Math.min(height - 1, Math.ceil(iy2 * height) - 1);

      for (let y = y0; y <= y1; y++) {
        const rowOff = y * width * 4;
        for (let x = x0; x <= x1; x++) {
          const p = rowOff + x * 4;
          const { y: luma, cb, cr } = rgbToYCbCr(rgba[p], rgba[p + 1], rgba[p + 2]);
          // 排除过曝、死黑与纯灰白反光像素
          if (luma < 22 || luma > 245) continue;
          const chromaDist = Math.hypot(cb - 128, cr - 128);
          if (chromaDist < 4.5) continue;

          count += 1;
          sumCb += cb;
          sumCr += cr;
          sumCb2 += cb * cb;
          sumCr2 += cr * cr;
          sumCbCr += cb * cr;
        }
      }
    }

    if (count < 8) return;

    const batchMeanCb = sumCb / count;
    const batchMeanCr = sumCr / count;
    const batchVarCb = Math.max(16, sumCb2 / count - batchMeanCb * batchMeanCb);
    const batchVarCr = Math.max(16, sumCr2 / count - batchMeanCr * batchMeanCr);
    const rawCov = sumCbCr / count - batchMeanCb * batchMeanCr;
    const maxCov = 0.88 * Math.sqrt(batchVarCb * batchVarCr);
    const batchCov = clamp(rawCov, -maxCov, maxCov);

    if (!this.calibrated) {
      this.meanCb = batchMeanCb;
      this.meanCr = batchMeanCr;
      this.varCb = batchVarCb;
      this.varCr = batchVarCr;
      this.covCbCr = batchCov;
    } else {
      const alpha = 0.25;
      this.meanCb = this.meanCb * (1 - alpha) + batchMeanCb * alpha;
      this.meanCr = this.meanCr * (1 - alpha) + batchMeanCr * alpha;
      this.varCb = this.varCb * (1 - alpha) + batchVarCb * alpha;
      this.varCr = this.varCr * (1 - alpha) + batchVarCr * alpha;
      const mergedMaxCov = 0.88 * Math.sqrt(Math.max(16, this.varCb) * Math.max(16, this.varCr));
      this.covCbCr = clamp(this.covCbCr * (1 - alpha) + batchCov * alpha, -mergedMaxCov, mergedMaxCov);
    }

    this.calibrated = true;
    this.lastUpdateMs = nowMs;
  }

  evaluateRegion(
    grid: ColorGridSnapshot | null,
    box: NormalizedRect,
    nowMs?: number,
  ): SkinPatchMetrics {
    const active = this.isCalibrated(nowMs);
    if (!grid || !active) {
      return { skinRatio: 0, achromaticRatio: 0, sampleCount: 0, calibrated: false };
    }

    const { width, height, rgba } = grid;
    if (width <= 0 || height <= 0 || rgba.length < width * height * 4) {
      return { skinRatio: 0, achromaticRatio: 0, sampleCount: 0, calibrated: false };
    }

    const bw = Math.max(0.01, box.x2 - box.x1);
    const bh = Math.max(0.01, box.y2 - box.y1);
    // 采样中心 60% 区域，减少背景墙溢出干扰
    const ix1 = box.x1 + bw * 0.2;
    const ix2 = box.x2 - bw * 0.2;
    const iy1 = box.y1 + bh * 0.2;
    const iy2 = box.y2 - bh * 0.2;

    const x0 = Math.max(0, Math.floor(ix1 * width));
    const x1 = Math.min(width - 1, Math.ceil(ix2 * width) - 1);
    const y0 = Math.max(0, Math.floor(iy1 * height));
    const y1 = Math.min(height - 1, Math.ceil(iy2 * height) - 1);

    // 正则化 2×2 协方差矩阵，精确刻画光照变化下 Cb/Cr 斜椭圆肤色分布（马氏距离² <= 6.25 ≈ 2.5σ）
    const sVarCb = clamp(this.varCb, 36, 140);
    const sVarCr = clamp(this.varCr, 36, 140);
    const scaleCb = Math.sqrt(sVarCb / Math.max(16, this.varCb));
    const scaleCr = Math.sqrt(sVarCr / Math.max(16, this.varCr));
    const maxCov = 0.88 * Math.sqrt(sVarCb * sVarCr);
    const sCov = clamp(this.covCbCr * scaleCb * scaleCr, -maxCov, maxCov);
    const det = Math.max(1e-3, sVarCb * sVarCr - sCov * sCov);
    const mahalanobis2Thresh = 6.25;

    let sampleCount = 0;
    let skinCount = 0;
    let achromaticCount = 0;

    for (let y = y0; y <= y1; y++) {
      const rowOff = y * width * 4;
      for (let x = x0; x <= x1; x++) {
        const p = rowOff + x * 4;
        const { y: luma, cb, cr } = rgbToYCbCr(rgba[p], rgba[p + 1], rgba[p + 2]);
        sampleCount += 1;

        const isAchromatic =
          luma > 238 || (Math.abs(cb - 128) < 7 && Math.abs(cr - 128) < 7 && (luma > 185 || luma < 40));
        if (isAchromatic) {
          achromaticCount += 1;
        }

        if (luma < 18 || luma > 248) continue;
        const dCb = cb - this.meanCb;
        const dCr = cr - this.meanCr;
        const m2 = (sVarCr * dCb * dCb - 2 * sCov * dCb * dCr + sVarCb * dCr * dCr) / det;
        if (m2 <= mahalanobis2Thresh) {
          skinCount += 1;
        }
      }
    }

    if (sampleCount <= 0) {
      return { skinRatio: 0, achromaticRatio: 0, sampleCount: 0, calibrated: true };
    }

    return {
      skinRatio: skinCount / sampleCount,
      achromaticRatio: achromaticCount / sampleCount,
      sampleCount,
      calibrated: true,
    };
  }

  reset(): void {
    this.meanCb = 112;
    this.meanCr = 148;
    this.varCb = 42;
    this.varCr = 42;
    this.covCbCr = 0;
    this.calibrated = false;
    this.lastUpdateMs = -1;
  }
}
