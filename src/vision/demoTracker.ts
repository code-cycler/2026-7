import type { HandState, MappingMode, PersonPose, Point2D, TrackingFrame } from '../types.ts';
import { sideToLabel } from './tracker.ts';

/**
 * 零摄像头演示模式追踪器：
 * - 没摄像头、拒授权、或者想在桌面端轻松试玩时自动启用
 * - 支持自动交替挥舞演示、鼠标/手指拖动左右手、键盘 Q/A/6 和 E/D/7/Space 狂按挥舞
 */
export class DemoTracker {
  private leftY = 0.42;
  private rightY = 0.62;
  private leftTargetY = 0.42;
  private rightTargetY = 0.62;
  private leftX = 0.34;
  private rightX = 0.66;
  private autoWave = true;
  private autoSpeed = 1.6;
  private lastMs = 0;
  private prevLeftY = 0.42;
  private prevRightY = 0.62;
  private impulseLeft = 0;
  private impulseRight = 0;
  private alternateFlip = false;

  setPointer(nx: number, ny: number): void {
    // 鼠标/触控靠近左半边控制左手，靠近右半边控制右手
    this.autoWave = false;
    if (nx < 0.5) {
      this.leftTargetY = Math.max(0.16, Math.min(0.84, ny));
      this.leftX = Math.max(0.18, Math.min(0.46, nx));
    } else {
      this.rightTargetY = Math.max(0.16, Math.min(0.84, ny));
      this.rightX = Math.max(0.54, Math.min(0.82, nx));
    }
  }

  /** 模拟挥动左手 (6) 或右手 (7)，或交替挥动 */
  nudge(side: 'Left' | 'Right' | 'alternate'): void {
    if (side === 'alternate') {
      this.alternateFlip = !this.alternateFlip;
      this.impulseLeft = this.alternateFlip ? -0.34 : 0.34;
      this.impulseRight = this.alternateFlip ? 0.34 : -0.34;
    } else if (side === 'Left') {
      this.impulseLeft = this.leftTargetY > 0.5 ? -0.36 : 0.36;
    } else {
      this.impulseRight = this.rightTargetY > 0.5 ? -0.36 : 0.36;
    }
  }

  setAutoWave(enabled: boolean): void {
    this.autoWave = enabled;
  }

  isAutoWave(): boolean {
    return this.autoWave;
  }

  step(nowMs: number, mappingMode: MappingMode, isCelebration: boolean, yearIsLeft = true): TrackingFrame {
    const dt =
      this.lastMs > 0 ? Math.min(0.08, Math.max(0.008, (nowMs - this.lastMs) / 1000)) : 1 / 60;
    this.lastMs = nowMs;

    if (this.autoWave) {
      const freq = isCelebration ? 2.15 : 0.95;
      const amp = isCelebration ? 0.24 : 0.14;
      const t = nowMs / 1000;
      this.autoSpeed = freq;
      this.leftTargetY = 0.45 + Math.sin(t * Math.PI * 2 * this.autoSpeed) * amp;
      this.rightTargetY = 0.45 + Math.sin(t * Math.PI * 2 * this.autoSpeed + Math.PI) * amp;
      this.leftX = 0.34 + Math.cos(t * 1.4) * 0.02;
      this.rightX = 0.66 - Math.cos(t * 1.4) * 0.02;
    } else if (Math.abs(this.impulseLeft) > 0.01 || Math.abs(this.impulseRight) > 0.01) {
      this.leftTargetY = Math.max(0.18, Math.min(0.82, 0.48 + this.impulseLeft));
      this.rightTargetY = Math.max(0.18, Math.min(0.82, 0.48 + this.impulseRight));
      this.impulseLeft *= Math.pow(0.06, dt);
      this.impulseRight *= Math.pow(0.06, dt);
    }

    this.prevLeftY = this.leftY;
    this.prevRightY = this.rightY;

    const spring = 1 - Math.exp(-14 * dt);
    this.leftY += (this.leftTargetY - this.leftY) * spring;
    this.rightY += (this.rightTargetY - this.rightY) * spring;

    const vyLeft = (this.leftY - this.prevLeftY) / dt;
    const vyRight = (this.rightY - this.prevRightY) / dt;

    const leftWrist: Point2D = { x: this.leftX, y: this.leftY };
    const rightWrist: Point2D = { x: this.rightX, y: this.rightY };

    // 生成一个逼真的虚拟荧光骨架用于演示暗场霓虹与骨架效果
    const nose: Point2D = { x: 0.5, y: 0.31 };
    const leftShoulder: Point2D = { x: 0.42, y: 0.46 };
    const rightShoulder: Point2D = { x: 0.58, y: 0.46 };
    const leftElbow: Point2D = { x: (leftShoulder.x + leftWrist.x) / 2 - 0.04, y: 0.54 };
    const rightElbow: Point2D = { x: (rightShoulder.x + rightWrist.x) / 2 + 0.04, y: 0.54 };
    const leftHip: Point2D = { x: 0.44, y: 0.78 };
    const rightHip: Point2D = { x: 0.56, y: 0.78 };

    const lm: Point2D[] = new Array(33).fill(null).map(() => ({ x: 0.5, y: 0.5 }));
    lm[0] = nose;
    lm[11] = leftShoulder;
    lm[12] = rightShoulder;
    lm[13] = leftElbow;
    lm[14] = rightElbow;
    lm[15] = leftWrist;
    lm[16] = rightWrist;
    lm[23] = leftHip;
    lm[24] = rightHip;

    const person: PersonPose = {
      personIndex: 0,
      landmarks: lm,
      shoulderWidth: 0.16,
      nose,
      leftShoulder,
      rightShoulder,
      leftElbow,
      rightElbow,
      leftWrist,
      rightWrist,
    };

    const hands: HandState[] = [
      {
        id: 'demo-Left',
        personIndex: 0,
        anatomicalSide: 'Left',
        label: sideToLabel('Left', mappingMode, yearIsLeft),
        anchor: { x: leftWrist.x, y: Math.max(0.08, leftWrist.y - 0.015) },
        wrist: leftWrist,
        angle: (this.leftY - 0.45) * 0.85 - 0.1,
        raised: leftWrist.y < 0.72,
        confidence: 1,
        vy: vyLeft,
        timestamp: nowMs,
      },
      {
        id: 'demo-Right',
        personIndex: 0,
        anatomicalSide: 'Right',
        label: sideToLabel('Right', mappingMode, yearIsLeft),
        anchor: { x: rightWrist.x, y: Math.max(0.08, rightWrist.y - 0.015) },
        wrist: rightWrist,
        angle: -(this.rightY - 0.45) * 0.85 + 0.1,
        raised: rightWrist.y < 0.72,
        confidence: 1,
        vy: vyRight,
        timestamp: nowMs,
      },
    ];

    return {
      source: 'demo',
      persons: [person],
      hands,
      timestamp: nowMs,
      fps: 60,
      status: this.autoWave
        ? '演示模式（自动交替挥舞 · 拖动屏幕或按 Space 互动）'
        : '演示模式（点击/拖动左右侧或按 Space 交替挥舞）',
    };
  }
}
