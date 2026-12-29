import type { Translations } from '../i18n.ts';
import type {
  AppSettings,
  ColorTheme,
  FontPreset,
  HandState,
  PersonPose,
  TrackingFrame,
  WaveMetrics,
} from '../types.ts';
import { formatDurationCompact, type ClockSnapshot } from '../utils/time.ts';
import { computeRhythmGrade } from '../utils/waveDetector.ts';
import { ParticleSystem } from './particles.ts';

interface SmoothedSticker {
  x: number;
  y: number;
  angle: number;
  scale: number;
  alpha: number;
  lastSeenMs: number;
  label: '6' | '7';
  anatomicalSide: 'Left' | 'Right';
  personIndex: number;
}

// 简化的人体上半身与手臂荧光骨架连线（突出肢体与双手）
const POSE_CONNECTIONS: Array<[number, number]> = [
  [11, 12], // 双肩
  [11, 13], [13, 15], // 左臂
  [12, 14], [14, 16], // 右臂
  [11, 23], [12, 24], [23, 24], // 躯干
];

// 手掌 21 点荧光连线
const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

export interface RenderInput {
  ctx: CanvasRenderingContext2D;
  width: number;
  height: number;
  video: HTMLVideoElement | null;
  frame: TrackingFrame;
  wave: WaveMetrics;
  clock: ClockSnapshot;
  settings: AppSettings;
  palette: ColorTheme;
  font: FontPreset;
  particles: ParticleSystem;
  nowMs: number;
  dt: number;
  flashAlpha: number;
  shakeAmount: number;
  beatPulse: number;
  bannerAlpha: number;
  t: Translations;
  lowFx?: boolean;
  /** 视频缩放留白比例（预览默认 0.86，高清导出可设 0.94 让源画面更饱满） */
  videoPadScale?: number;
}

export interface VideoRect {
  dx: number;
  dy: number;
  dw: number;
  dh: number;
}

/**
 * 计算视频在画布内的真实绘制矩形：
 * - 优先适应视频宽度（fit-width），并居中缩小留出安全外框（default padScale = 0.86），
 *   方便手部挥出视频边界时 6/7 贴纸在暗场外框上依然完整可见并持续预测！
 * - 当竖屏视频放进极矮宽屏时，自动回退等比 contain，避免头脚和双手被裁切。
 */
export function computeVideoRect(
  canvasW: number,
  canvasH: number,
  videoW: number,
  videoH: number,
  padScale = 0.86,
): VideoRect {
  if (videoW <= 0 || videoH <= 0 || canvasW <= 0 || canvasH <= 0) {
    return { dx: 0, dy: 0, dw: canvasW, dh: canvasH };
  }
  const safePad = Math.max(0.65, Math.min(1.0, padScale));
  const availW = canvasW * safePad;
  const availH = canvasH * safePad;

  // 优先适应视频可用宽度
  const fitWidthScale = availW / videoW;
  let dw = availW;
  let dh = videoH * fitWidthScale;

  // 若按宽度缩放后高度超过可用高度，则等比 contain 居中完整容纳
  if (dh > availH) {
    const containScale = Math.min(availW / videoW, availH / videoH);
    dw = videoW * containScale;
    dh = videoH * containScale;
  }

  return {
    dx: (canvasW - dw) * 0.5,
    dy: (canvasH - dh) * 0.5,
    dw,
    dh,
  };
}

export class SceneRenderer {
  private stickers = new Map<string, SmoothedSticker>();
  private grainCanvas: HTMLCanvasElement | null = null;
  private bgCacheCanvas: HTMLCanvasElement | null = null;
  private bgCacheKey = '';
  private vignetteCacheCanvas: HTMLCanvasElement | null = null;
  private vignetteCacheKey = '';
  private personById = new Map<number, PersonPose>();
  private yearFlipProgress = 0;
  private rgbaCache = new Map<string, string>();

  /** 切换视频或重置追踪时清空残留贴纸状态 */
  resetStickers(): void {
    this.stickers.clear();
  }

  private ensureGrainCanvas(): HTMLCanvasElement {
    if (this.grainCanvas) return this.grainCanvas;
    const c = document.createElement('canvas');
    c.width = 128;
    c.height = 128;
    const g = c.getContext('2d');
    if (g) {
      const img = g.createImageData(128, 128);
      for (let i = 0; i < img.data.length; i += 4) {
        const v = Math.random() > 0.5 ? 255 : 0;
        img.data[i] = v;
        img.data[i + 1] = v;
        img.data[i + 2] = v;
        img.data[i + 3] = Math.floor(Math.random() * 26);
      }
      g.putImageData(img, 0, 0);
    }
    this.grainCanvas = c;
    return c;
  }

  render(input: RenderInput): void {
    const {
      ctx,
      width,
      height,
      video,
      frame,
      wave,
      clock,
      settings,
      palette,
      font,
      particles,
      nowMs,
      dt,
      flashAlpha,
      shakeAmount,
      beatPulse,
      bannerAlpha,
      t,
      lowFx = false,
      videoPadScale = 0.86,
    } = input;

    const timeSec = nowMs / 1000;
    const isCelebration = clock.phase === 'celebration';
    const isCountdown = clock.phase === 'countdown';

    // 平滑 2026→2027 翻牌进度
    const targetFlip = isCelebration ? 1 : 0;
    this.yearFlipProgress += (targetFlip - this.yearFlipProgress) * Math.min(1, dt * 4.5);

    // 计算当前帧视频真实矩形（演示模式铺满整个画布；摄像头/导入视频优先适应宽度并对齐所有识别点）
    const hasVideo =
      frame.source !== 'demo' && Boolean(video && video.readyState >= 2 && video.videoWidth > 0);
    const vRect: VideoRect = hasVideo && video
      ? computeVideoRect(width, height, video.videoWidth, video.videoHeight, videoPadScale)
      : { dx: 0, dy: 0, dw: width, dh: height };

    ctx.save();
    try {
      // 轻微震屏（仅爆发瞬间）
      if (shakeAmount > 0.01) {
        const sx = (Math.random() - 0.5) * shakeAmount * 20;
        const sy = (Math.random() - 0.5) * shakeAmount * 16;
        ctx.translate(sx, sy);
      }

      // 1. 视频底图（优先适应宽度 + 暗场延展衬底） / 演示氛围背景
      this.drawBackdrop(ctx, width, height, video, vRect, frame.source === 'demo', settings, palette, timeSec, wave.intensity, lowFx);

      // 2. 暗角与狂欢霓虹光边
      this.drawVignetteAndEdges(ctx, width, height, palette, wave.intensity, isCelebration, beatPulse, lowFx);

      // 3. 荧光骨架与手掌连线（精确映射至视频矩形 vRect）
      if (settings.showSkeleton) {
        this.drawSkeletons(ctx, vRect, frame.persons, frame.hands, palette, wave.intensity);
      }

      // 4. 手部霓虹拖尾
      particles.renderTrails(ctx, palette, nowMs);

      // 5. 震波光环、烟花火花与 67 雪花粒子（置于贴纸后方，保证 202 与双手 6/7 始终清晰突出）
      particles.renderShockwaves(ctx);
      particles.renderSparks(ctx);
      particles.renderSnow(ctx, font, !lowFx);

      // 6. 艺术字「202」（2026→2027 横幅已上移至顶部时间与 202 之间，互不遮挡）
      this.drawYearAnchor(
        ctx,
        width,
        height,
        settings,
        palette,
        font,
        clock,
        wave,
        timeSec,
        beatPulse,
        t,
        lowFx,
      );

      // 7. 手部超大号「6」/「7」弹性艺术字贴纸（精确映射至视频矩形 vRect，彻底消除比例错位！）
      this.drawHandStickers(ctx, width, height, vRect, frame, settings, palette, font, nowMs, dt, wave.intensity, lowFx);

      // 9. 顶部当前时间 + 距跨年倒数（纯净拍摄模式下依然保留用户需求的核心时间与 202）
      this.drawTopClock(ctx, width, height, clock, palette, font, settings.hideUi, t, lowFx);

      // 10. 倒计时巨字 10..1
      if (isCountdown && clock.countdownSeconds > 0) {
        this.drawCountdownOverlay(ctx, width, height, clock.countdownSeconds, palette, font, nowMs, lowFx);
      }

      // 11. 跨年零点闪现「2026 → 2027」狂欢大字
      if (bannerAlpha > 0.02) {
        this.drawCelebrationBanner(ctx, width, height, palette, font, bannerAlpha, timeSec, t, lowFx);
      }

      // 12. 可选：极客节奏挑战与挥舞能量槽 HUD（hideUi 开启时自动隐藏）
      if (!settings.hideUi && settings.showRhythmHud) {
        this.drawRhythmHud(ctx, width, height, wave, palette, font, isCelebration, t, lowFx);
      }

      // 13. 能量满格 / 跨年零点闪白 & 色差边缘冲击
      if (flashAlpha > 0.01) {
        ctx.save();
        ctx.globalAlpha = flashAlpha * 0.52;
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(-30, -30, width + 60, height + 60);
        ctx.restore();
      }
    } finally {
      ctx.restore();
    }
  }

  private drawBackdrop(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    video: HTMLVideoElement | null,
    vRect: VideoRect,
    isDemo: boolean,
    settings: AppSettings,
    palette: ColorTheme,
    timeSec: number,
    intensity: number,
    lowFx: boolean,
  ): void {
    // 离屏缓存静态底图（仅尺寸或主题变化时重建一次，替代每帧全屏 createRadialGradient）
    const bgKey = `${width}x${height}|${palette.glow}`;
    if (!this.bgCacheCanvas || this.bgCacheKey !== bgKey) {
      if (!this.bgCacheCanvas) this.bgCacheCanvas = document.createElement('canvas');
      this.bgCacheCanvas.width = Math.max(1, width);
      this.bgCacheCanvas.height = Math.max(1, height);
      const bCtx = this.bgCacheCanvas.getContext('2d');
      if (bCtx) {
        const bgGrad = bCtx.createRadialGradient(
          width * 0.5,
          height * 0.5,
          Math.min(width, height) * 0.15,
          width * 0.5,
          height * 0.5,
          Math.max(width, height) * 0.78,
        );
        bgGrad.addColorStop(0, this.hexToRgba(palette.glow, 0.2));
        bgGrad.addColorStop(1, '#06060b');
        bCtx.fillStyle = bgGrad;
        bCtx.fillRect(0, 0, width, height);
      }
      this.bgCacheKey = bgKey;
    }
    ctx.drawImage(this.bgCacheCanvas, 0, 0, width, height);

    const hasVideo = !isDemo && video && video.readyState >= 2 && video.videoWidth > 0;

    if (hasVideo) {
      const { dx, dy, dw, dh } = vRect;

      ctx.save();
      // lowFx 及默认 dark-neon 均跳过全屏像素级 ctx.filter 卷积，改用下方轻量色罩大幅提帧
      if (!lowFx) {
        switch (settings.filterMode) {
          case 'vaporwave':
            ctx.filter = 'contrast(1.12) saturate(1.45) brightness(0.76) hue-rotate(-14deg)';
            break;
          case 'thermal':
            ctx.filter = 'contrast(1.55) saturate(2.4) hue-rotate(175deg) brightness(0.82)';
            break;
          case 'noir-grain':
            ctx.filter = 'grayscale(1) contrast(1.42) brightness(0.72)';
            break;
          case 'dark-neon':
          case 'none':
          default:
            ctx.filter = 'none';
            break;
        }
      }

      if (settings.mirror) {
        ctx.translate(width, 0);
        ctx.scale(-1, 1);
      }
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(video, dx, dy, dw, dh);
      ctx.restore();

      // 给居中缩小的视频画一圈精致微光边框，清晰区分视频区与边缘手部追踪缓冲带
      ctx.save();
      ctx.strokeStyle = this.hexToRgba(palette.accent, 0.28);
      ctx.lineWidth = 1.5;
      ctx.strokeRect(dx, dy, dw, dh);
      ctx.restore();

      // 叠加主题暗场色罩让 67 霓虹字炸裂跳出来（替代昂贵的全屏 ctx.filter 卷积）
      if (settings.filterMode === 'dark-neon') {
        ctx.fillStyle = 'rgba(6, 5, 16, 0.34)';
        ctx.fillRect(dx, dy, dw, dh);
        ctx.fillStyle = palette.bgTint;
        ctx.fillRect(dx, dy, dw, dh);
      } else if (settings.filterMode === 'vaporwave') {
        const grad = ctx.createLinearGradient(0, 0, width, height);
        grad.addColorStop(0, lowFx ? 'rgba(255, 46, 151, 0.32)' : 'rgba(255, 46, 151, 0.24)');
        grad.addColorStop(1, lowFx ? 'rgba(0, 229, 255, 0.32)' : 'rgba(0, 229, 255, 0.26)');
        ctx.fillStyle = grad;
        ctx.fillRect(dx, dy, dw, dh);
      } else if (settings.filterMode === 'thermal' && lowFx) {
        const grad = ctx.createLinearGradient(0, 0, width, height);
        grad.addColorStop(0, 'rgba(255, 0, 110, 0.28)');
        grad.addColorStop(1, 'rgba(0, 245, 255, 0.32)');
        ctx.fillStyle = grad;
        ctx.fillRect(dx, dy, dw, dh);
      } else if (settings.filterMode === 'noir-grain') {
        if (lowFx) {
          ctx.fillStyle = 'rgba(10, 10, 14, 0.42)';
          ctx.fillRect(dx, dy, dw, dh);
        } else {
          const pat = ctx.createPattern(this.ensureGrainCanvas(), 'repeat');
          if (pat) {
            ctx.save();
            ctx.globalAlpha = 0.72;
            ctx.fillStyle = pat;
            ctx.fillRect(dx, dy, dw, dh);
            ctx.restore();
          }
        }
      }
    } else {
      // 演示模式：潮酷动态极光透视网格背景
      const grad = ctx.createRadialGradient(
        width * (0.32 + Math.sin(timeSec * 0.45) * 0.12),
        height * 0.36,
        20,
        width * 0.5,
        height * 0.5,
        Math.max(width, height) * 0.85,
      );
      grad.addColorStop(0, this.hexToRgba(palette.primary, 0.22 + intensity * 0.18));
      grad.addColorStop(0.45, this.hexToRgba(palette.glow, 0.18));
      grad.addColorStop(1, '#06060c');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, width, height);

      const grad2 = ctx.createRadialGradient(
        width * (0.72 + Math.cos(timeSec * 0.4) * 0.12),
        height * 0.65,
        20,
        width * 0.72,
        height * 0.65,
        Math.max(width, height) * 0.65,
      );
      grad2.addColorStop(0, this.hexToRgba(palette.secondary, 0.25 + intensity * 0.2));
      grad2.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = grad2;
      ctx.fillRect(0, 0, width, height);

      // 赛博透视网格
      ctx.save();
      ctx.strokeStyle = this.hexToRgba(palette.accent, 0.1 + intensity * 0.08);
      ctx.lineWidth = 1;
      const horizonY = height * 0.58;
      const step = Math.max(38, width / 16);
      const offset = (timeSec * (28 + intensity * 90)) % step;
      for (let i = -8; i <= 8; i++) {
        ctx.beginPath();
        ctx.moveTo(width * 0.5 + i * 24, horizonY);
        ctx.lineTo(width * 0.5 + i * 190, height + 20);
        ctx.stroke();
      }
      for (let y = horizonY + offset; y < height + 20; y += step * (0.35 + ((y - horizonY) / height) * 1.4)) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(width, y);
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  private drawVignetteAndEdges(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    palette: ColorTheme,
    intensity: number,
    isCelebration: boolean,
    beatPulse: number,
    _lowFx: boolean,
  ): void {
    // 离屏缓存静态暗角（仅尺寸变化时重建一次）
    const vigKey = `${width}x${height}`;
    if (!this.vignetteCacheCanvas || this.vignetteCacheKey !== vigKey) {
      if (!this.vignetteCacheCanvas) this.vignetteCacheCanvas = document.createElement('canvas');
      this.vignetteCacheCanvas.width = Math.max(1, width);
      this.vignetteCacheCanvas.height = Math.max(1, height);
      const vCtx = this.vignetteCacheCanvas.getContext('2d');
      if (vCtx) {
        const vig = vCtx.createRadialGradient(
          width / 2,
          height / 2,
          Math.min(width, height) * 0.3,
          width / 2,
          height / 2,
          Math.max(width, height) * 0.72,
        );
        vig.addColorStop(0, 'rgba(0,0,0,0)');
        vig.addColorStop(1, 'rgba(0,0,0,0.58)');
        vCtx.fillStyle = vig;
        vCtx.fillRect(0, 0, width, height);
      }
      this.vignetteCacheKey = vigKey;
    }
    ctx.drawImage(this.vignetteCacheCanvas, 0, 0, width, height);

    const glowStrength = (isCelebration ? 0.25 : 0.05) + intensity * 0.45 + beatPulse * 0.2;
    if (glowStrength > 0.08) {
      // 双层描边模拟霓虹光边（彻底消除每帧全屏 shadowBlur = 24）
      ctx.save();
      ctx.strokeStyle = palette.secondary;
      ctx.globalAlpha = Math.min(0.24, glowStrength * 0.2);
      ctx.lineWidth = 24 + intensity * 20;
      ctx.strokeRect(0, 0, width, height);

      ctx.strokeStyle = palette.primary;
      ctx.globalAlpha = Math.min(0.62, glowStrength * 0.52);
      ctx.lineWidth = 8 + intensity * 12;
      ctx.strokeRect(0, 0, width, height);
      ctx.restore();
    }
  }

  private drawSkeletons(
    ctx: CanvasRenderingContext2D,
    vRect: VideoRect,
    persons: PersonPose[],
    hands: HandState[],
    palette: ColorTheme,
    intensity: number,
  ): void {
    if (persons.length === 0 && hands.length === 0) return;
    const { dx, dy, dw, dh } = vRect;
    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    // 合并所有人体骨架为 1 条 Path，双层描边模拟发光，零 shadowBlur
    if (persons.length > 0) {
      ctx.beginPath();
      for (const p of persons) {
        const lm = p.landmarks;
        for (const [a, b] of POSE_CONNECTIONS) {
          const pa = lm[a];
          const pb = lm[b];
          if (!pa || !pb) continue;
          if (pa.x < 0.01 || pa.x > 0.99 || pb.x < 0.01 || pb.x > 0.99) continue;
          ctx.moveTo(dx + pa.x * dw, dy + pa.y * dh);
          ctx.lineTo(dx + pb.x * dw, dy + pb.y * dh);
        }
      }
      ctx.strokeStyle = this.hexToRgba(palette.accent, 0.22 + intensity * 0.16);
      ctx.lineWidth = 9 + intensity * 3;
      ctx.stroke();

      ctx.strokeStyle = this.hexToRgba(palette.accent, 0.68 + intensity * 0.28);
      ctx.lineWidth = 2.8 + intensity * 1.4;
      ctx.stroke();

      // 关节点微光圆点
      for (const p of persons) {
        const lm = p.landmarks;
        for (const idx of [11, 12, 13, 14, 15, 16]) {
          const pt = lm[idx];
          if (!pt) continue;
          ctx.fillStyle = idx === 15 ? palette.primary : idx === 16 ? palette.secondary : '#ffffff';
          ctx.beginPath();
          ctx.arc(dx + pt.x * dw, dy + pt.y * dh, idx >= 15 ? 6 : 4, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // 精密 21 点手部荧光线框：每只手合并为 1 条 Path，零 shadowBlur
    for (const h of hands) {
      if (!h.landmarks || h.landmarks.length < 21) continue;
      const color = h.label === '6' ? palette.primary : palette.secondary;
      ctx.beginPath();
      for (const [a, b] of HAND_CONNECTIONS) {
        const pa = h.landmarks[a];
        const pb = h.landmarks[b];
        ctx.moveTo(dx + pa.x * dw, dy + pa.y * dh);
        ctx.lineTo(dx + pb.x * dw, dy + pb.y * dh);
      }
      ctx.strokeStyle = this.hexToRgba(color, 0.25);
      ctx.lineWidth = 6;
      ctx.stroke();
      ctx.strokeStyle = this.hexToRgba(color, 0.85);
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    ctx.restore();
  }

  private drawYearAnchor(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    settings: AppSettings,
    palette: ColorTheme,
    font: FontPreset,
    clock: ClockSnapshot,
    wave: WaveMetrics,
    timeSec: number,
    beatPulse: number,
    t: Translations,
    lowFx: boolean,
  ): void {
    const isPortrait = height > width;
    const yearScaleFactor = 0.72 + Math.max(0.45, Math.min(2.4, settings.stickerScale)) * 0.28;
    const baseSize =
      (isPortrait
        ? Math.max(44, Math.min(78, width * 0.14))
        : Math.max(54, Math.min(112, width * 0.085))) * yearScaleFactor;

    const padX = isPortrait ? 20 : Math.max(28, width * 0.036);
    const placement =
      settings.yearPlacement === 'right' || settings.yearPlacement === 'right-mid'
        ? 'right-mid'
        : settings.yearPlacement === 'left-bottom'
          ? 'left-bottom'
          : 'left-mid';
    const isLeft = placement !== 'right-mid';
    const x = isLeft ? padX : width - padX;
    let y: number;
    if (placement === 'left-bottom') {
      // 放在左下角，并自动避开底部 Dock 与能量槽 HUD
      const showHud = !settings.hideUi && settings.showRhythmHud;
      y = height - (showHud ? (isPortrait ? 235 : 210) : 112);
    } else {
      // 左中 / 右中：横竖屏都位于中部左侧/右侧，避免与顶部时间与举起的双手冲突
      y = isPortrait ? height * 0.46 : height * 0.5;
    }
    const align: CanvasTextAlign = isLeft ? 'left' : 'right';

    ctx.save();
    ctx.translate(x, y);
    const pulseScale = 1 + beatPulse * 0.04 + wave.intensity * 0.06;
    ctx.scale(pulseScale, pulseScale);
    if (font.skewX !== 0) {
      ctx.transform(1, 0, Math.tan((font.skewX * Math.PI) / 180), 1, 0, 0);
    }

    ctx.font = `${font.weight} ${Math.round(baseSize)}px ${font.family}`;
    ctx.textAlign = align;
    ctx.textBaseline = 'middle';

    // 主体「202」
    const text202 = '202';
    if (lowFx) {
      ctx.lineWidth = Math.max(8, baseSize * (font.strokeWidthRatio + 0.05));
      ctx.strokeStyle = this.hexToRgba(palette.accent, 0.28);
      ctx.strokeText(text202, 0, 0);
    } else {
      ctx.shadowColor = palette.accent;
      ctx.shadowBlur = 14 + wave.intensity * 8;
    }
    ctx.lineWidth = Math.max(4, baseSize * font.strokeWidthRatio);
    ctx.strokeStyle = 'rgba(6, 6, 12, 0.85)';
    ctx.strokeText(text202, 0, 0);

    const textGrad = ctx.createLinearGradient(0, -baseSize * 0.55, 0, baseSize * 0.55);
    textGrad.addColorStop(0, '#ffffff');
    textGrad.addColorStop(0.55, palette.accent);
    textGrad.addColorStop(1, palette.primary);
    ctx.fillStyle = textGrad;
    ctx.fillText(text202, 0, 0);

    // 故障重影
    if (font.useGlitch || wave.intensity > 0.65) {
      const shift = Math.sin(timeSec * 30) * (2 + wave.intensity * 5);
      ctx.save();
      ctx.globalAlpha = 0.42;
      ctx.fillStyle = palette.secondary;
      ctx.fillText(text202, shift, -2);
      ctx.fillStyle = palette.accent;
      ctx.fillText(text202, -shift, 2);
      ctx.restore();
    }

    // 侧边小字槽位指示：日常待机显示虚线「6 / 7」，跨年狂欢态直接闪耀翻转成「6→7」或随挥舞切换！
    const w202 = ctx.measureText(text202).width;
    const slotOffsetY = baseSize * 0.64;
    const labelFontSize = Math.max(13, Math.round(baseSize * 0.19));

    ctx.font = `800 ${labelFontSize}px "Orbitron", "Syne", system-ui, sans-serif`;
    ctx.shadowBlur = 10;

    if (clock.phase === 'celebration') {
      // 跨年态：在 202 旁边动态展示闪耀大号「6 → 7」/ 实时切换「2026 / 2027」
      const activeDigit = wave.smoothedHz > 0.9 && Math.floor(timeSec * (1.8 + wave.smoothedHz)) % 2 === 0 ? '6' : '7';
      const digitColor = activeDigit === '6' ? palette.primary : palette.secondary;
      const dx = isLeft ? w202 + baseSize * 0.08 : -w202 - baseSize * 0.08;
      ctx.font = `${font.weight} ${Math.round(baseSize * 1.04)}px ${font.family}`;
      if (!lowFx) {
        ctx.shadowColor = digitColor;
        ctx.shadowBlur = 20;
      }
      ctx.lineWidth = Math.max(4, baseSize * font.strokeWidthRatio);
      ctx.strokeStyle = 'rgba(6, 6, 12, 0.85)';
      ctx.strokeText(activeDigit, dx, -Math.sin(timeSec * 6) * (3 + wave.intensity * 6));
      ctx.fillStyle = digitColor;
      ctx.fillText(activeDigit, dx, -Math.sin(timeSec * 6) * (3 + wave.intensity * 6));

      ctx.font = `800 ${labelFontSize}px "Orbitron", "Syne", system-ui, sans-serif`;
      ctx.fillStyle = palette.secondary;
      ctx.fillText('2026 ⟶ 2027', 0, slotOffsetY);
    } else {
      ctx.fillStyle = this.hexToRgba('#ffffff', 0.72);
      ctx.shadowColor = 'transparent';
      ctx.fillText(t.canvasYearPrompt, 0, slotOffsetY);
    }

    ctx.restore();
  }

  private drawHandStickers(
    ctx: CanvasRenderingContext2D,
    _width: number,
    _height: number,
    vRect: VideoRect,
    frame: TrackingFrame,
    settings: AppSettings,
    palette: ColorTheme,
    font: FontPreset,
    nowMs: number,
    dt: number,
    intensity: number,
    lowFx: boolean,
  ): void {
    const activeIds = new Set<string>();
    // O(1) 构建人物索引 Map，消除内层循环反复 persons.find 的 O(H·P) 开销
    this.personById.clear();
    const uniquePersonIds = new Set<number>();
    for (const p of frame.persons) {
      this.personById.set(p.personIndex, p);
      uniquePersonIds.add(p.personIndex);
    }
    for (const h of frame.hands) uniquePersonIds.add(h.personIndex);
    const peopleCount = Math.max(1, uniquePersonIds.size);

    const scaleSmoothRate = 1 - Math.exp(-20 * dt);

    for (const h of frame.hands) {
      activeIds.add(h.id);
      // 关键：精确映射到真实视频矩形 vRect，彻底消除横/竖屏比例不一致造成的贴纸偏移！
      const tx = vRect.dx + h.anchor.x * vRect.dw;
      const ty = vRect.dy + h.anchor.y * vRect.dh;
      const person = this.personById.get(h.personIndex);
      // 竖屏近景/坐姿下 shoulderWidth 常达 0.6–0.78，柔和映射避免 6/7 贴纸过大遮脸
      const shoulderFactor = person
        ? Math.max(0.82, Math.min(1.16, 0.78 + person.shoulderWidth * 0.52))
        : 1.0;

      // 速度自适应跟手系数：低速稳住微颤，中高速大幅提速（消除贴纸偏内侧 12% 拖尾，同时避免 1 帧硬切）
      const handSpeed = Math.hypot(h.vx ?? 0, h.vy);
      const speedT = Math.max(0, Math.min(1, (handSpeed - 0.2) / 0.9));
      const xRate = 18 + speedT * 26;
      const yRate =
        (peopleCount === 1 ? 20.0 : 18.0) +
        speedT * (peopleCount === 1 ? 30 : 25) +
        Math.min(10, intensity * 10);
      let xSmoothRate = 1 - Math.exp(-xRate * dt);
      let ySmoothRate = 1 - Math.exp(-yRate * dt);
      const angleSmoothRate = 1 - Math.exp(-(12 + speedT * 16) * dt);

      // 弹性缩放与连续动态倾角（使用 tanh 消除换向过零时的左右甩抽）
      const absVy = Math.abs(h.vy);
      const moveFactor = Math.max(0, absVy - 0.45);
      const speedBoost = Math.min(0.18, moveFactor * 0.05);
      const targetScale = h.raised ? (1 + intensity * 0.14 + speedBoost) * shoulderFactor : 0;
      const tiltEnvelope = Math.min(1, moveFactor / 0.8);
      const dynamicTilt =
        (h.anatomicalSide === 'Left' ? 1 : -1) * Math.tanh(h.vy * 0.65) * tiltEnvelope * 0.22;
      const targetAngle = h.angle + dynamicTilt;

      const existing = this.stickers.get(h.id);
      if (existing && Number.isFinite(tx) && Number.isFinite(ty)) {
        // 像素级微动死区（仅在真正静止微颤时生效，起手零发黏）
        if (handSpeed < 0.25) {
          const pxDist = Math.hypot(tx - existing.x, ty - existing.y);
          if (pxDist < 4.5) {
            const bandT = Math.max(0, Math.min(1, (pxDist - 1.5) / 3.0));
            const smoothGain = 0.28 + 0.72 * (bandT * bandT * (3 - 2 * bandT));
            xSmoothRate *= smoothGain;
            ySmoothRate *= smoothGain;
          }
        }
        existing.x += (tx - existing.x) * xSmoothRate;
        existing.y += (ty - existing.y) * ySmoothRate;
        existing.angle += (targetAngle - existing.angle) * angleSmoothRate;
        existing.scale += (targetScale - existing.scale) * scaleSmoothRate;
        existing.alpha += ((h.raised ? 1 : 0) - existing.alpha) * (1 - Math.exp(-16 * dt));
        existing.lastSeenMs = nowMs;
        existing.label = h.label;
        existing.anatomicalSide = h.anatomicalSide;
        existing.personIndex = h.personIndex;
      } else if (Number.isFinite(tx) && Number.isFinite(ty)) {
        this.stickers.set(h.id, {
          x: tx,
          y: ty,
          angle: targetAngle,
          scale: h.raised ? 0.72 : 0,
          alpha: h.raised ? 0.9 : 0,
          lastSeenMs: nowMs,
          label: h.label,
          anatomicalSide: h.anatomicalSide,
          personIndex: h.personIndex,
        });
      }
    }

    // 淡出离开画面或放下的手部贴纸（干脆收起，不拖长尾）
    for (const [id, st] of this.stickers.entries()) {
      if (!activeIds.has(id)) {
        st.alpha -= dt * 7.5;
        st.scale *= Math.pow(0.08, dt);
        if (st.alpha <= 0.02 || nowMs - st.lastSeenMs > 320) {
          this.stickers.delete(id);
          continue;
        }
      }

      if (
        !Number.isFinite(st.x) ||
        !Number.isFinite(st.y) ||
        !Number.isFinite(st.angle) ||
        !Number.isFinite(st.scale) ||
        !Number.isFinite(st.alpha)
      ) {
        this.stickers.delete(id);
        continue;
      }

      if (st.alpha <= 0.03 || st.scale <= 0.05) continue;

      // 多人自动微缩贴纸：按去重后的 personIndex 数量稳定排版，避免人数抖动造成贴纸骤缩
      const crowdScale = peopleCount >= 3 ? 0.58 : peopleCount === 2 ? 0.76 : 1.0;
      const refSpan = Math.min(vRect.dw, vRect.dh);
      const baseDigitSize = refSpan * 0.26 * settings.stickerScale * crowdScale;
      const digitSize = Math.max(28, Math.min(360, baseDigitSize));
      const color = st.label === '6' ? palette.primary : palette.secondary;
      const oppColor = st.label === '6' ? palette.secondary : palette.primary;

      ctx.save();
      ctx.translate(st.x, st.y);
      ctx.rotate(st.angle);
      ctx.scale(st.scale, st.scale);
      ctx.globalAlpha = Math.max(0, Math.min(1, st.alpha));

      if (font.skewX !== 0) {
        ctx.transform(1, 0, Math.tan((font.skewX * Math.PI) / 180), 1, 0, 0);
      }

      ctx.font = `${font.weight} ${Math.round(digitSize)}px ${font.family}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';

      // 根据 visualStyle 渲染 7 款截然不同的艺术字视觉风格（离线回退字体下依然一眼区分！）
      const vStyle = font.visualStyle;
      if (vStyle === 'outline') {
        // 先锋镂空：外层粗荧光描边 + 内层亮白细描边，通透中空
        ctx.lineJoin = 'round';
        ctx.lineWidth = Math.max(11, digitSize * 0.11);
        ctx.strokeStyle = this.hexToRgba(color, 0.92);
        ctx.strokeText(st.label, 0, 0);
        ctx.lineWidth = Math.max(3, digitSize * 0.032);
        ctx.strokeStyle = '#ffffff';
        ctx.strokeText(st.label, 0, 0);
        ctx.fillStyle = this.hexToRgba(color, 0.12);
        ctx.fillText(st.label, 0, 0);
      } else if (vStyle === 'glitch') {
        // 故障赛博：强烈 RGB 错位重影 + 扫描抖动
        const jitter = 6 + intensity * 12 + Math.sin(nowMs * 0.04) * 3;
        ctx.save();
        ctx.globalAlpha *= 0.82;
        ctx.fillStyle = '#ff0055';
        ctx.fillText(st.label, -jitter, 3);
        ctx.fillStyle = '#00f5ff';
        ctx.fillText(st.label, jitter, -3);
        ctx.restore();
        ctx.lineWidth = Math.max(6, digitSize * 0.06);
        ctx.strokeStyle = '#090910';
        ctx.strokeText(st.label, 0, 0);
        ctx.fillStyle = '#ffffff';
        ctx.fillText(st.label, 0, 0);
      } else if (vStyle === 'chrome') {
        // 机甲镀铬：高反差金属三段反射渐变 + 冰锐描边
        ctx.fillStyle = 'rgba(0, 0, 0, 0.65)';
        ctx.fillText(st.label, 10, 12);
        ctx.lineWidth = Math.max(8, digitSize * 0.075);
        ctx.strokeStyle = '#0b1020';
        ctx.strokeText(st.label, 0, 0);
        const chromeGrad = ctx.createLinearGradient(0, -digitSize * 0.5, 0, digitSize * 0.5);
        chromeGrad.addColorStop(0, '#ffffff');
        chromeGrad.addColorStop(0.38, color);
        chromeGrad.addColorStop(0.5, '#0b1224');
        chromeGrad.addColorStop(0.62, '#ffffff');
        chromeGrad.addColorStop(1, oppColor);
        ctx.fillStyle = chromeGrad;
        ctx.fillText(st.label, 0, 0);
      } else if (vStyle === 'neon-tube') {
        // 霓虹灯管：深暗管壁 + 极亮细白灯芯
        ctx.lineWidth = Math.max(16, digitSize * 0.14);
        ctx.lineJoin = 'round';
        ctx.strokeStyle = this.hexToRgba(color, 0.35);
        ctx.strokeText(st.label, 0, 0);
        ctx.lineWidth = Math.max(9, digitSize * 0.08);
        ctx.strokeStyle = color;
        ctx.strokeText(st.label, 0, 0);
        ctx.lineWidth = Math.max(3, digitSize * 0.025);
        ctx.strokeStyle = '#ffffff';
        ctx.strokeText(st.label, 0, 0);
        ctx.fillStyle = 'rgba(8, 8, 16, 0.8)';
        ctx.fillText(st.label, 0, 0);
      } else if (vStyle === 'retro') {
        // 酸性复古：双层偏移硬阴影 + 粗白复古外框
        ctx.fillStyle = oppColor;
        ctx.fillText(st.label, 12, 12);
        ctx.fillStyle = '#15081d';
        ctx.fillText(st.label, 6, 6);
        ctx.lineWidth = Math.max(10, digitSize * 0.09);
        ctx.lineJoin = 'round';
        ctx.strokeStyle = '#ffffff';
        ctx.strokeText(st.label, 0, 0);
        ctx.fillStyle = color;
        ctx.fillText(st.label, 0, 0);
      } else {
        // 街头积木 (solid) / 像素街机 (pixel)：双层描边外发光（零 shadowBlur 高性能版）+ 立体硬投影
        ctx.lineWidth = Math.max(12, digitSize * (font.strokeWidthRatio + 0.055));
        ctx.lineJoin = vStyle === 'pixel' ? 'miter' : 'round';
        ctx.strokeStyle = this.hexToRgba(color, lowFx ? 0.28 : 0.34);
        ctx.strokeText(st.label, 0, 0);
        if (intensity > 0.55) {
          const offset = 4 + intensity * 8;
          ctx.save();
          ctx.globalAlpha *= 0.45;
          ctx.fillStyle = oppColor;
          ctx.fillText(st.label, -offset, 2);
          ctx.fillStyle = palette.accent;
          ctx.fillText(st.label, offset, -2);
          ctx.restore();
        }
        const shadowStep = vStyle === 'pixel' ? 10 : 7;
        ctx.fillStyle = vStyle === 'pixel' ? '#090910' : 'rgba(0, 0, 0, 0.58)';
        ctx.fillText(st.label, shadowStep, shadowStep + 2);
        ctx.lineWidth = Math.max(8, digitSize * font.strokeWidthRatio);
        ctx.lineJoin = vStyle === 'pixel' ? 'miter' : 'round';
        ctx.strokeStyle = '#090910';
        ctx.strokeText(st.label, 0, 0);
        const grad = ctx.createLinearGradient(0, -digitSize * 0.45, 0, digitSize * 0.45);
        grad.addColorStop(0, '#ffffff');
        grad.addColorStop(0.28, color);
        grad.addColorStop(1, color);
        ctx.fillStyle = grad;
        ctx.fillText(st.label, 0, 0);
      }

      // 多人同框时显示 P1/P2/P3 小角标（同时参考手数，避免 Pose 漏人时隐藏多人编号）
      if (peopleCount > 1) {
        const badgeText = `P${st.personIndex + 1}`;
        ctx.shadowBlur = 0;
        ctx.font = '800 13px "Orbitron", system-ui, sans-serif';
        const bw = ctx.measureText(badgeText).width + 16;
        const by = digitSize * 0.48;
        ctx.fillStyle = 'rgba(10, 10, 18, 0.78)';
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;
        this.roundRect(ctx, -bw / 2, by - 11, bw, 22, 11);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = color;
        ctx.fillText(badgeText, 0, by + 0.5);
      }

      ctx.restore();
    }
  }

  private drawTopClock(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    clock: ClockSnapshot,
    palette: ColorTheme,
    font: FontPreset,
    hideUi: boolean,
    t: Translations,
    lowFx: boolean,
  ): void {
    const isPortrait = height > width;
    const isShortLandscape = !isPortrait && height <= 520;
    const topY = isShortLandscape ? 8 : isPortrait ? Math.max(18, height * 0.026) : 18;
    const timeSize = isShortLandscape
      ? Math.max(16, Math.min(26, height * 0.062))
      : Math.max(22, Math.min(42, width * (isPortrait ? 0.064 : 0.03)));
    const dateSize = Math.max(10, Math.round(timeSize * 0.34));

    ctx.save();
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';

    // 底部状态副行（非隐藏 UI 时展示倒计时，倒计时/狂欢态始终展示）
    let subText = '';
    if (clock.phase === 'celebration') {
      subText = clock.isSimulated ? t.canvasClockSimCelebration : t.canvasClockRealCelebration;
    } else if (clock.phase === 'countdown') {
      subText = clock.isSimulated ? t.canvasClockSimCountdown : t.canvasClockRealCountdown;
    } else if (clock.msUntil2027 > 0 && !hideUi) {
      subText = `${t.canvasClockUntilPrefix} ${formatDurationCompact(clock.msUntil2027, t.dayUnit)}`;
    }

    const capsuleW = Math.max(236, timeSize * 6.8);
    const capsuleH = dateSize + timeSize + (subText ? 36 : 22);
    ctx.fillStyle = 'rgba(6, 7, 14, 0.56)';
    ctx.strokeStyle = this.hexToRgba(palette.accent, 0.38);
    ctx.lineWidth = 1.5;
    this.roundRect(ctx, width / 2 - capsuleW / 2, topY, capsuleW, capsuleH, Math.min(26, capsuleH / 2));
    ctx.fill();
    ctx.stroke();

    // 第一行：完整日期 + 星期（始终显示）
    ctx.font = `700 ${dateSize}px "Orbitron", "PingFang SC", system-ui, sans-serif`;
    ctx.fillStyle = this.hexToRgba('#ffffff', 0.84);
    ctx.fillText(`${clock.dateText} · ${clock.weekdayText}`, width / 2, topY + 8);

    // 第二行：实时时间 HH:MM:SS（轻描边替代高频 shadowBlur）
    ctx.font = `900 ${Math.round(timeSize)}px "Orbitron", ${font.family}`;
    if (!lowFx) {
      ctx.lineWidth = 4;
      ctx.strokeStyle = this.hexToRgba(palette.accent, 0.32);
      ctx.strokeText(clock.timeText, width / 2, topY + dateSize + 13);
    }
    ctx.fillStyle = '#ffffff';
    ctx.fillText(clock.timeText, width / 2, topY + dateSize + 13);

    // 第三行：倒计时 / 跨年提示
    if (subText) {
      ctx.shadowBlur = 0;
      ctx.font = '700 11px "Orbitron", "PingFang SC", system-ui, sans-serif';
      ctx.fillStyle = clock.phase === 'celebration' ? palette.primary : this.hexToRgba(palette.accent, 0.9);
      ctx.fillText(subText, width / 2, topY + dateSize + timeSize + 17);
    }
    ctx.restore();
  }

  private drawCountdownOverlay(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    seconds: number,
    palette: ColorTheme,
    font: FontPreset,
    nowMs: number,
    lowFx: boolean,
  ): void {
    const frac = (nowMs % 1000) / 1000;
    const scale = 1.35 - Math.min(1, frac * 2.2) * 0.35;
    const size = Math.min(width, height) * 0.42;
    const color = seconds <= 3 ? palette.secondary : palette.primary;

    ctx.save();
    ctx.translate(width / 2, height / 2);
    ctx.scale(scale, scale);
    ctx.font = `${font.weight} ${Math.round(size)}px ${font.family}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    if (!lowFx) {
      ctx.shadowColor = color;
      ctx.shadowBlur = 36;
    }
    ctx.lineWidth = 14;
    ctx.strokeStyle = '#07070c';
    ctx.strokeText(String(seconds), 0, 0);

    ctx.fillStyle = color;
    ctx.fillText(String(seconds), 0, 0);
    ctx.restore();
  }

  private drawCelebrationBanner(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    palette: ColorTheme,
    font: FontPreset,
    alpha: number,
    timeSec: number,
    t: Translations,
    lowFx: boolean,
  ): void {
    const isPortrait = height > width;
    const isShortLandscape = !isPortrait && height <= 520;
    const leftTxt = '2026';
    const rightTxt = '2027';

    // 精确测量三段宽度（2026 + 矢量居中箭头 + 2027），自适应不溢出屏幕
    let fittedSize = isShortLandscape
      ? Math.min(width * 0.08, height * 0.145, 58)
      : Math.min(width * 0.095, height * 0.105, 92);
    ctx.font = `${font.weight} ${Math.round(fittedSize)}px ${font.family}`;
    const gapRatio = 0.28;
    const arrowRatio = 0.62;
    const rawTotalW =
      ctx.measureText(leftTxt).width +
      ctx.measureText(rightTxt).width +
      fittedSize * (arrowRatio + gapRatio * 2);
    const maxAllowedW = width * (isShortLandscape ? 0.72 : 0.78);
    if (rawTotalW > maxAllowedW && rawTotalW > 0) {
      fittedSize = Math.max(20, fittedSize * (maxAllowedW / rawTotalW));
      ctx.font = `${font.weight} ${Math.round(fittedSize)}px ${font.family}`;
    }
    const size = fittedSize;
    const wLeft = ctx.measureText(leftTxt).width;
    const wRight = ctx.measureText(rightTxt).width;
    const gap = size * gapRatio;
    const arrowW = size * arrowRatio;
    const totalW = wLeft + gap + arrowW + gap + wRight;

    // 定位在「顶部日期时间胶囊」与「左中 202」之间的黄金区域，手机横屏同样紧凑居中
    const topY = isShortLandscape ? 8 : isPortrait ? Math.max(18, height * 0.026) : 18;
    const timeSize = isShortLandscape
      ? Math.max(16, Math.min(26, height * 0.062))
      : Math.max(22, Math.min(42, width * (isPortrait ? 0.064 : 0.03)));
    const dateSize = Math.max(10, Math.round(timeSize * 0.34));
    const clockBottomY = topY + dateSize + timeSize + (isShortLandscape ? 26 : 38);
    const yearTopY = height * (isPortrait ? 0.46 : 0.5) - Math.min(width * 0.09, 90) * 0.6;
    const idealMidY = (clockBottomY + yearTopY) * 0.5;
    const bannerY = isShortLandscape
      ? Math.max(clockBottomY + size * 0.62, Math.min(height * 0.34, idealMidY + 6))
      : Math.max(clockBottomY + size * 0.68, Math.min(height * 0.31, idealMidY));

    // 左右完全对称：以 totalW/2 为原点展开
    const startX = -totalW * 0.5;
    const leftCenterX = startX + wLeft * 0.5;
    const arrowCenterX = startX + wLeft + gap + arrowW * 0.5;
    const rightCenterX = startX + wLeft + gap + arrowW + gap + wRight * 0.5;

    ctx.save();
    ctx.globalAlpha = Math.max(0, Math.min(1, alpha));
    ctx.translate(width / 2, bannerY);
    const scale = 1 + (1 - alpha) * 0.1;
    ctx.scale(scale, scale);

    ctx.font = `${font.weight} ${Math.round(size)}px ${font.family}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    if (!lowFx) {
      ctx.shadowColor = palette.primary;
      ctx.shadowBlur = 20;
    }

    // 1) 左侧 2026
    const gLeft = ctx.createLinearGradient(leftCenterX - wLeft * 0.5, 0, leftCenterX + wLeft * 0.5, 0);
    gLeft.addColorStop(0, palette.primary);
    gLeft.addColorStop(1, '#ffffff');
    ctx.lineWidth = Math.max(5, size * 0.1);
    ctx.lineJoin = 'round';
    ctx.strokeStyle = 'rgba(0,0,0,0.86)';
    ctx.strokeText(leftTxt, leftCenterX, 0);
    ctx.fillStyle = gLeft;
    ctx.fillText(leftTxt, leftCenterX, 0);

    // 2) 中间矢量箭头：严格上下左右居中 (arrowCenterX, 0)，不受任何艺术字体基线偏移影响！
    const shaftHalf = arrowW * 0.42;
    const headLen = arrowW * 0.42;
    const headHalfH = size * 0.25;
    const shaftHalfH = size * 0.085;
    const aLeft = arrowCenterX - shaftHalf;
    const aRight = arrowCenterX + shaftHalf;
    const aNeck = aRight - headLen;

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(aLeft, -shaftHalfH);
    ctx.lineTo(aNeck, -shaftHalfH);
    ctx.lineTo(aNeck, -headHalfH);
    ctx.lineTo(aRight, 0);
    ctx.lineTo(aNeck, headHalfH);
    ctx.lineTo(aNeck, shaftHalfH);
    ctx.lineTo(aLeft, shaftHalfH);
    ctx.closePath();

    const arrowGrad = ctx.createLinearGradient(aLeft, 0, aRight, 0);
    arrowGrad.addColorStop(0, palette.primary);
    arrowGrad.addColorStop(0.5 + Math.sin(timeSec * 4) * 0.12, '#ffffff');
    arrowGrad.addColorStop(1, palette.secondary);
    ctx.lineWidth = Math.max(3, size * 0.06);
    ctx.strokeStyle = 'rgba(0,0,0,0.86)';
    ctx.stroke();
    ctx.fillStyle = arrowGrad;
    ctx.fill();
    ctx.restore();

    // 3) 右侧 2027
    const gRight = ctx.createLinearGradient(rightCenterX - wRight * 0.5, 0, rightCenterX + wRight * 0.5, 0);
    gRight.addColorStop(0, '#ffffff');
    gRight.addColorStop(1, palette.secondary);
    ctx.strokeStyle = 'rgba(0,0,0,0.86)';
    ctx.strokeText(rightTxt, rightCenterX, 0);
    ctx.fillStyle = gRight;
    ctx.fillText(rightTxt, rightCenterX, 0);

    // 4) 副标题
    ctx.font = `800 ${isShortLandscape ? 11 : 15}px "Orbitron", "PingFang SC", system-ui, sans-serif`;
    ctx.shadowBlur = lowFx ? 0 : 10;
    ctx.fillStyle = palette.accent;
    ctx.fillText(t.canvasBannerSubtitle, 0, size * (isShortLandscape ? 0.8 : 0.74));
    ctx.restore();
  }

  private drawRhythmHud(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    wave: WaveMetrics,
    palette: ColorTheme,
    font: FontPreset,
    isCelebration: boolean,
    t: Translations,
    lowFx: boolean,
  ): void {
    // 得分 / Combo / 评级（动态加宽 HUD 面板，手机横屏自动紧凑贴左下避免遮挡）
    const isPortrait = height > width;
    const isShortLandscape = !isPortrait && height <= 520;
    const barW = isShortLandscape ? Math.min(238, width * 0.32) : Math.min(316, width * (isPortrait ? 0.62 : 0.28));
    const barH = isShortLandscape ? 66 : 82;
    const x = isPortrait ? 16 : isShortLandscape ? 14 : 26;
    const y = isShortLandscape ? height - 118 : isPortrait ? height - 150 : height - 122;

    ctx.save();
    // 面板背景
    ctx.fillStyle = 'rgba(8, 9, 18, 0.62)';
    ctx.strokeStyle = this.hexToRgba(wave.isAlternating ? palette.primary : palette.accent, 0.42);
    ctx.lineWidth = 1.2;
    this.roundRect(ctx, x, y, barW, barH, isShortLandscape ? 12 : 16);
    ctx.fill();
    ctx.stroke();

    // 标题与频率
    ctx.font = '800 11px "Orbitron", "PingFang SC", system-ui, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillStyle = this.hexToRgba('#ffffff', 0.8);
    ctx.fillText(
      wave.isAlternating ? t.canvasAltWaveBadge : isCelebration ? t.canvasWaveBadge : t.canvasHypeBadge,
      x + 14,
      y + 18,
    );

    ctx.textAlign = 'right';
    ctx.fillStyle = palette.primary;
    ctx.fillText(`${wave.smoothedHz.toFixed(1)} Hz`, x + barW - 14, y + 18);

    // 能量槽进度条
    const trackX = x + 14;
    const trackY = y + 30;
    const trackW = barW - 28;
    const trackH = 10;
    ctx.fillStyle = 'rgba(255,255,255,0.12)';
    this.roundRect(ctx, trackX, trackY, trackW, trackH, 5);
    ctx.fill();

    const fillW = Math.max(0, (trackW * Math.min(100, wave.hype)) / 100);
    if (fillW > 2) {
      const grad = ctx.createLinearGradient(trackX, 0, trackX + trackW, 0);
      grad.addColorStop(0, palette.accent);
      grad.addColorStop(0.55, palette.primary);
      grad.addColorStop(1, palette.secondary);
      ctx.fillStyle = grad;
      this.roundRect(ctx, trackX, trackY, fillW, trackH, 5);
      ctx.fill();
      if (!lowFx) {
        ctx.strokeStyle = this.hexToRgba(palette.primary, 0.35);
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    }

    // 得分 / Combo / 评级
    const grade = computeRhythmGrade(wave.score);
    ctx.textAlign = 'left';
    ctx.font = `700 ${isShortLandscape ? 11 : 13}px "Orbitron", ${font.family}`;
    ctx.fillStyle = '#ffffff';
    ctx.fillText(`SCORE ${wave.score}`, x + 14, y + (isShortLandscape ? 49 : 60));

    ctx.textAlign = 'right';
    ctx.fillStyle = wave.combo >= 8 ? palette.secondary : palette.accent;
    ctx.fillText(`${wave.combo > 1 ? `${wave.combo} COMBO · ` : ''}${grade}`, x + barW - 14, y + (isShortLandscape ? 49 : 60));

    ctx.font = '600 10px "Orbitron", system-ui, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillStyle = this.hexToRgba('#ffffff', 0.55);
    ctx.fillText(`${t.canvasBestLabel} ${wave.bestScore}`, x + 14, y + (isShortLandscape ? 60 : 75));

    ctx.restore();
  }

  private roundRect(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    w: number,
    h: number,
    r: number,
  ): void {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  private hexToRgba(hex: string, alpha: number): string {
    const safeAlpha = Number.isFinite(alpha) ? Math.max(0, Math.min(1, alpha)) : 1;
    const aKey = Math.round(safeAlpha * 100);
    const key = `${hex}|${aKey}`;
    const cached = this.rgbaCache.get(key);
    if (cached) return cached;

    let result = `rgba(255, 255, 255, ${safeAlpha})`;
    const clean = hex.replace('#', '');
    if (clean.length === 3) {
      const r = Number.parseInt(clean[0] + clean[0], 16);
      const g = Number.parseInt(clean[1] + clean[1], 16);
      const b = Number.parseInt(clean[2] + clean[2], 16);
      result = `rgba(${r}, ${g}, ${b}, ${safeAlpha})`;
    } else if (clean.length === 6) {
      const r = Number.parseInt(clean.slice(0, 2), 16);
      const g = Number.parseInt(clean.slice(2, 4), 16);
      const b = Number.parseInt(clean.slice(4, 6), 16);
      result = `rgba(${r}, ${g}, ${b}, ${safeAlpha})`;
    }
    if (this.rgbaCache.size > 128) this.rgbaCache.clear();
    this.rgbaCache.set(key, result);
    return result;
  }
}
