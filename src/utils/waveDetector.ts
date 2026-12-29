import type { HandState, WaveMetrics } from '../types.ts';

interface MotionSample {
  t: number; // ms
  y6: number | null;
  y7: number | null;
  vy6: number;
  vy7: number;
}

const HISTORY_WINDOW_MS = 2200;
const BEST_SCORE_STORAGE_KEY = 'six-seven-best-score-v1';

function readBestScore(): number {
  try {
    if (typeof localStorage === 'undefined') return 0;
    const raw = localStorage.getItem(BEST_SCORE_STORAGE_KEY);
    const n = raw ? Number.parseInt(raw, 10) : 0;
    return Number.isFinite(n) && n > 0 ? n : 0;
  } catch {
    return 0;
  }
}

function saveBestScore(score: number): void {
  try {
    if (typeof localStorage === 'undefined') return;
    localStorage.setItem(BEST_SCORE_STORAGE_KEY, String(Math.floor(score)));
  } catch {
    // 忽略无痕模式或存储受限错误
  }
}

/**
 * 挥舞频率与「上下交替挥舞（反相振荡）」检测器。
 * - 支持多人同框：每帧取所有 6 手 / 7 手的垂直运动信号合成（或取运动最剧烈的代表手）
 * - 零 DOM 依赖，可直接用 Node test runner 做单元测试
 */
export class WaveDetector {
  private samples: MotionSample[] = [];
  private smoothedHz = 0;
  private hype = 0;
  private waveCount = 0;
  private combo = 0;
  private maxCombo = 0;
  private score = 0;
  private bestScore = readBestScore();
  private lastDirSign: -1 | 0 | 1 = 0;
  private lastZeroCrossMs = 0;
  private lastEmitMs = 0;
  private prevY6: number | null = null;
  private prevY7: number | null = null;
  private prevTimeMs = 0;
  private recentCrossTimestamps: number[] = [];
  private emitCarryLeft = 0;
  private emitCarryRight = 0;
  private lastActiveWaveMs = 0;
  private burstCooldownUntilMs = 0;

  resetScore(): void {
    this.score = 0;
    this.combo = 0;
    this.maxCombo = 0;
    this.waveCount = 0;
    this.hype = 0;
  }

  getBestScore(): number {
    return this.bestScore;
  }

  /** 每帧输入当前所有识别到的手部与时间戳，返回频率、连击、能量槽与粒子发射数量 */
  update(hands: HandState[], nowMs: number, isCelebration: boolean): WaveMetrics {
    const dtSec = this.prevTimeMs > 0 ? Math.min(0.1, Math.max(0.008, (nowMs - this.prevTimeMs) / 1000)) : 1 / 60;

    // 聚合同框多人中的 6 手与 7 手：优先取置信度较高且速度绝对值最大的一只，过滤掉低置信度延续伪峰
    let hand6: HandState | null = null;
    let hand7: HandState | null = null;
    for (const h of hands) {
      if (h.confidence < 0.25) continue;
      if (h.label === '6') {
        if (!hand6 || Math.abs(h.vy) > Math.abs(hand6.vy)) hand6 = h;
      } else {
        if (!hand7 || Math.abs(h.vy) > Math.abs(hand7.vy)) hand7 = h;
      }
    }

    const y6 = hand6 ? hand6.wrist.y : null;
    const y7 = hand7 ? hand7.wrist.y : null;

    const vy6 =
      hand6 && Number.isFinite(hand6.vy) && Math.abs(hand6.vy) > 0.001
        ? hand6.vy
        : y6 !== null && this.prevY6 !== null && Number.isFinite(y6)
          ? (y6 - this.prevY6) / dtSec
          : 0;
    const vy7 =
      hand7 && Number.isFinite(hand7.vy) && Math.abs(hand7.vy) > 0.001
        ? hand7.vy
        : y7 !== null && this.prevY7 !== null && Number.isFinite(y7)
          ? (y7 - this.prevY7) / dtSec
          : 0;

    this.prevY6 = y6;
    this.prevY7 = y7;
    this.prevTimeMs = nowMs;

    this.samples.push({ t: nowMs, y6, y7, vy6, vy7 });
    while (this.samples.length > 0 && nowMs - this.samples[0].t > HISTORY_WINDOW_MS) {
      this.samples.shift();
    }

    // 1) 反相交替检测：一手向上 (vy < -thresh) 且另一手向下 (vy > +thresh)
    const speedThresh = 0.28;
    const diffVy = vy6 - vy7;
    const bothMoving = Math.abs(vy6) > speedThresh && Math.abs(vy7) > speedThresh;
    const isAntiPhaseInstant = bothMoving && vy6 * vy7 < 0;

    // 主振荡信号：双手都有时取差值的一半（放大反相交替）；只有单手时取单手速度
    let driverSignal = 0;
    if (y6 !== null && y7 !== null) {
      driverSignal = Math.abs(diffVy) * 0.5 >= Math.max(Math.abs(vy6), Math.abs(vy7)) * 0.85
        ? diffVy * 0.5
        : Math.abs(vy6) >= Math.abs(vy7)
          ? vy6
          : vy7;
    } else if (y6 !== null) {
      driverSignal = vy6;
    } else if (y7 !== null) {
      driverSignal = vy7;
    }

    // 过零点翻转计数（每个完整上下周期有 2 次方向翻转），并限制瞬时速度毛刺
    const safeSignal = Math.max(-4.5, Math.min(4.5, driverSignal));
    const flipThresh = 0.24;
    let dirSign: -1 | 0 | 1 = this.lastDirSign;
    if (safeSignal > flipThresh) dirSign = 1;
    else if (safeSignal < -flipThresh) dirSign = -1;

    let flippedThisFrame = false;
    if (dirSign !== 0 && this.lastDirSign !== 0 && dirSign !== this.lastDirSign) {
      if (nowMs - this.lastZeroCrossMs >= 95) {
        flippedThisFrame = true;
        this.lastZeroCrossMs = nowMs;
        this.recentCrossTimestamps.push(nowMs);
        this.waveCount += 1;
        this.lastActiveWaveMs = nowMs;
      }
    }
    if (dirSign !== 0) this.lastDirSign = dirSign;

    // 清理过期翻转时间戳
    while (
      this.recentCrossTimestamps.length > 0 &&
      nowMs - this.recentCrossTimestamps[0] > 1600
    ) {
      this.recentCrossTimestamps.shift();
    }

    // 2) 计算瞬时频率（Hz）：2 次方向翻转 = 1 个完整挥舞周期
    let frequencyHz = 0;
    if (this.recentCrossTimestamps.length >= 2) {
      const spanSec = Math.max(
        0.25,
        (nowMs - this.recentCrossTimestamps[0]) / 1000,
      );
      const halfCycles = this.recentCrossTimestamps.length - 1;
      frequencyHz = (halfCycles / 2) / spanSec;
      // 若最近超过 700ms 没有新翻转，加速衰减
      if (nowMs - this.recentCrossTimestamps[this.recentCrossTimestamps.length - 1] > 700) {
        frequencyHz *= 0.4;
      }
    }
    // 加上即时速度兜底，让刚开始挥第一下就能看到雪花冒出
    const safeDriver = Number.isFinite(driverSignal) ? driverSignal : 0;
    const instantFallbackHz = Math.min(4.5, Math.abs(safeDriver) / 1.4);
    const targetHz = Math.min(6.0, Math.max(Number.isFinite(frequencyHz) ? frequencyHz : 0, instantFallbackHz * 0.72));

    // 平滑滤波：加速响应快，停止时丝滑衰减，并兜底防御 NaN 污染
    if (!Number.isFinite(this.smoothedHz)) this.smoothedHz = 0;
    const alpha = targetHz > this.smoothedHz ? 0.28 : 0.08;
    this.smoothedHz = this.smoothedHz + (targetHz - this.smoothedHz) * alpha;
    if (!Number.isFinite(this.smoothedHz) || this.smoothedHz < 0.03) this.smoothedHz = 0;

    // 3) 窗口内判断双手是否处于交替挥舞状态（反相相关）
    const isAlternating = this.computeIsAlternating(isAntiPhaseInstant);

    // 4) 强度 0..1 与能量槽
    const intensity = Math.min(1, this.smoothedHz / 3.4);
    const hypeGainRate = isAlternating ? 34 : 18;
    if (this.smoothedHz > 0.35) {
      this.hype = Math.min(100, this.hype + intensity * hypeGainRate * dtSec);
    } else {
      this.hype = Math.max(0, this.hype - 9.5 * dtSec);
    }

    let hypeBurst = false;
    if (this.hype >= 100 && nowMs > this.burstCooldownUntilMs) {
      hypeBurst = true;
      this.hype = 22; // 爆裂后保留余温，鼓励连续狂欢
      this.burstCooldownUntilMs = nowMs + 1800;
      this.score += isCelebration ? 1000 : 500;
      if (this.score > this.bestScore) {
        this.bestScore = this.score;
        saveBestScore(this.bestScore);
      }
    }

    // 5) 节奏挑战连击 & 得分
    if (flippedThisFrame) {
      this.combo += 1;
      if (this.combo > this.maxCombo) this.maxCombo = this.combo;
      const bonusMult = (isAlternating ? 2 : 1) * (isCelebration ? 1.5 : 1);
      const gain = Math.round((12 + Math.min(80, this.combo * 3)) * bonusMult);
      this.score += gain;
      if (this.score > this.bestScore) {
        this.bestScore = this.score;
        saveBestScore(this.bestScore);
      }
    } else if (this.lastActiveWaveMs > 0 && nowMs - this.lastActiveWaveMs > 1300) {
      this.combo = 0;
    }

    // 6) 计算左右侧本帧要发射的「6 / 7 雪花粒子」数量（越快越多！）
    const emitDt = this.lastEmitMs > 0 ? Math.min(0.08, Math.max(0.008, (nowMs - this.lastEmitMs) / 1000)) : dtSec;
    this.lastEmitMs = nowMs;

    let emitRateLeft = 0;
    let emitRateRight = 0;

    if (isCelebration) {
      // 跨年态基础柔和飘雪 + 随挥舞频率指数级暴走！
      const baseSnow = 1.6;
      const dynamicBurst = Math.pow(this.smoothedHz, 1.45) * 16;
      const altBoost = isAlternating ? 1.45 : 1.0;
      emitRateLeft = (baseSnow + dynamicBurst * (Math.abs(vy6) >= Math.abs(vy7) ? 1.15 : 0.85)) * altBoost;
      emitRateRight = (baseSnow + dynamicBurst * (Math.abs(vy7) >= Math.abs(vy6) ? 1.15 : 0.85)) * altBoost;
    } else if (this.smoothedHz > 0.35) {
      // 非跨年态：大力挥手也能提前喷出炫酷 67 雪花！
      const dynamicBurst = Math.pow(this.smoothedHz, 1.3) * 10;
      emitRateLeft = dynamicBurst * (y6 !== null ? 1.1 : 0.5);
      emitRateRight = dynamicBurst * (y7 !== null ? 1.1 : 0.5);
    }

    // 限制单帧粒子发射速度防止低端手机掉帧
    emitRateLeft = Math.min(52, emitRateLeft);
    emitRateRight = Math.min(52, emitRateRight);

    this.emitCarryLeft += emitRateLeft * emitDt;
    this.emitCarryRight += emitRateRight * emitDt;

    const emitLeft = Math.floor(this.emitCarryLeft);
    const emitRight = Math.floor(this.emitCarryRight);
    this.emitCarryLeft -= emitLeft;
    this.emitCarryRight -= emitRight;

    return {
      frequencyHz,
      smoothedHz: this.smoothedHz,
      intensity,
      isAlternating,
      hype: this.hype,
      hypeBurst,
      waveCount: this.waveCount,
      combo: this.combo,
      maxCombo: this.maxCombo,
      score: this.score,
      bestScore: this.bestScore,
      emitLeft,
      emitRight,
    };
  }

  private computeIsAlternating(instantAntiPhase: boolean): boolean {
    if (instantAntiPhase) return true;
    let antiCount = 0;
    let bothCount = 0;
    for (let i = Math.max(0, this.samples.length - 28); i < this.samples.length; i++) {
      const s = this.samples[i];
      if (s.y6 === null || s.y7 === null) continue;
      if (Math.abs(s.vy6) > 0.2 && Math.abs(s.vy7) > 0.2) {
        bothCount += 1;
        if (s.vy6 * s.vy7 < 0) antiCount += 1;
      }
    }
    return bothCount >= 3 && antiCount / bothCount >= 0.45;
  }
}

export function computeRhythmGrade(score: number): string {
  if (score >= 8000) return 'S+';
  if (score >= 5000) return 'S';
  if (score >= 2800) return 'A';
  if (score >= 1200) return 'B';
  if (score >= 400) return 'C';
  return 'START';
}
