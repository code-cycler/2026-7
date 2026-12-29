import type { Point2D } from '../types.ts';

export interface LowLightProfile {
  brightness: number;
  contrast: number;
  saturate: number;
  gamma: number;
  sharpen: number;
  cssFilter: string;
}

export interface RoiCropBox {
  sx: number;
  sy: number;
  sw: number;
  sh: number;
}

const gammaLutCache = new Map<number, Uint8Array>();
let sharpenScratch: Uint8ClampedArray | null = null;

/**
 * 预处理参数：
 * - 已按需求彻底关闭全图、ONNX 与 ROI 的暗部提亮与 Gamma 曲线（不再放大暗部噪点与塑料袋反光）
 * - 仅在 ROI 局部裁切保留不改变亮度的轻度 4-邻域边缘锐化
 */
export function computeLowLightProfile(_avgLuma: number): LowLightProfile {
  return {
    brightness: 1,
    contrast: 1,
    saturate: 1,
    gamma: 1,
    sharpen: 0.24,
    cssFilter: 'none',
  };
}

/** 生成并缓存 256 项 Gamma 提亮查表（按 0.05 步长缓存，零重复 Math.pow） */
export function buildGammaLut(gamma: number): Uint8Array {
  const clamped = Math.max(0.35, Math.min(2.2, Number.isFinite(gamma) ? gamma : 0.8));
  const key = Math.round(clamped * 20);
  const cached = gammaLutCache.get(key);
  if (cached) return cached;
  const effectiveGamma = key / 20;
  const lut = new Uint8Array(256);
  for (let i = 0; i < 256; i++) {
    lut[i] = Math.min(255, Math.max(0, Math.round(Math.pow(i / 255, effectiveGamma) * 255)));
  }
  gammaLutCache.set(key, lut);
  return lut;
}

/**
 * 面向 ROI 小画布（如 192×192）的原地轻量 4-邻域边缘锐化：
 * 零暗部提亮、零 Gamma 曲线，保持整体平均亮度不变，仅强化模糊手掌轮廓边缘。
 */
export function applyRoiEdgeSharpenRGBA(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  sharpenAmount = 0.24,
): void {
  const len = width * height * 4;
  if (data.length < len || width < 3 || height < 3 || sharpenAmount <= 0.05) return;

  if (!sharpenScratch || sharpenScratch.length < len) {
    sharpenScratch = new Uint8ClampedArray(len);
  }
  const src = sharpenScratch;
  src.set(data.subarray(0, len));

  const a = Math.min(0.45, sharpenAmount * 0.55);
  const centerW = 1 + 4 * a;
  const stride = width * 4;

  for (let y = 1; y < height - 1; y++) {
    const rowOff = y * stride;
    for (let x = 1; x < width - 1; x++) {
      const idx = rowOff + x * 4;
      for (let c = 0; c < 3; c++) {
        const v =
          src[idx + c] * centerW -
          (src[idx - 4 + c] + src[idx + 4 + c] + src[idx - stride + c] + src[idx + stride + c]) * a;
        data[idx + c] = v < 0 ? 0 : v > 255 ? 255 : v;
      }
    }
  }
}

/**
 * 兼容导出：已关闭非线性暗部提亮，仅保留 ROI 轻量 4-邻域边缘锐化。
 */
export function applyLowLightSharpenRGBA(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  _lut: Uint8Array,
  sharpenAmount: number,
): void {
  applyRoiEdgeSharpenRGBA(data, width, height, sharpenAmount);
}

/**
 * 由已镜像的屏幕归一化中心点计算原始 `<video>` 上的正方形 ROI 裁剪框。
 * （绘制进 roiCanvas 时不做镜像翻转，保持原视频像素方向，避免左右混淆。）
 */
export function computeRoiCropBox(
  screenCenter: Point2D,
  videoW: number,
  videoH: number,
  mirror: boolean,
  boxNormRatio = 0.4,
): RoiCropBox {
  const safeW = Math.max(1, Math.round(videoW));
  const safeH = Math.max(1, Math.round(videoH));
  const minDim = Math.min(safeW, safeH);
  const side = Math.min(minDim, Math.round(Math.max(120, minDim * boxNormRatio)));

  const rawCx = mirror ? 1 - screenCenter.x : screenCenter.x;
  const rawCy = screenCenter.y;
  const sx = Math.max(0, Math.min(safeW - side, Math.round(rawCx * safeW - side * 0.5)));
  const sy = Math.max(0, Math.min(safeH - side, Math.round(rawCy * safeH - side * 0.5)));

  return { sx, sy, sw: side, sh: side };
}

/** 将未镜像 ROI 画布上的归一化坐标精确映射回已镜像的屏幕归一化坐标 */
export function mapRoiPointToNormalized(
  roiPt: Point2D,
  crop: RoiCropBox,
  videoW: number,
  videoH: number,
  mirror: boolean,
): Point2D {
  const rawX = (crop.sx + roiPt.x * crop.sw) / Math.max(1, videoW);
  const rawY = (crop.sy + roiPt.y * crop.sh) / Math.max(1, videoH);
  return {
    x: mirror ? 1 - rawX : rawX,
    y: rawY,
  };
}
