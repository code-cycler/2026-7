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
 * 默认常开的暗光抗模糊预处理参数曲线（双通道防过曝）：
 * - 全图 CSS 滤镜：仅 avgLuma < 128 才温和提亮，正常光照直接 'none'（不洗白人脸/上衣、省 GPU）
 * - ROI 局部画布：始终启用非线性暗部 Gamma 提亮与轻量锐化（拉暗部不爆高光）
 * - 仅作用于喂给 AI 模型的离屏画布，不改变用户看到的原画
 */
export function computeLowLightProfile(avgLuma: number): LowLightProfile {
  const safeLuma = Number.isFinite(avgLuma) ? avgLuma : 128;
  const fullDarkness = Math.max(0, Math.min(1, (128 - safeLuma) / 88));
  const brightness = 1.03 + fullDarkness * 0.45;
  const contrast = 1.03 + fullDarkness * 0.17;
  const saturate = 1.02 + fullDarkness * 0.06;

  const roiDarkness = Math.max(0, Math.min(1, (165 - safeLuma) / 115));
  const gamma = 0.88 - roiDarkness * 0.24;
  const sharpen = 0.22 + roiDarkness * 0.26;
  return {
    brightness,
    contrast,
    saturate,
    gamma,
    sharpen,
    cssFilter:
      fullDarkness <= 0.01
        ? 'none'
        : `brightness(${brightness.toFixed(2)}) contrast(${contrast.toFixed(2)}) saturate(${saturate.toFixed(2)})`,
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
 * 面向 ROI 小画布（如 192×192）的原地 Gamma 提亮 + 轻量 4-邻域锐化：
 * 显著强化暗光与运动模糊手掌的轮廓边缘，单帧耗时 < 0.6ms。
 */
export function applyLowLightSharpenRGBA(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  lut: Uint8Array,
  sharpenAmount: number,
): void {
  const len = width * height * 4;
  if (data.length < len || width < 3 || height < 3) return;

  // 1) 非线性暗部提亮（原地查表）
  for (let i = 0; i < len; i += 4) {
    data[i] = lut[data[i]];
    data[i + 1] = lut[data[i + 1]];
    data[i + 2] = lut[data[i + 2]];
  }

  if (sharpenAmount <= 0.05) return;

  // 2) 轻量 4-邻域锐化（复用静态缓冲避免覆盖相邻像素与高频 GC）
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
