import {
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision';
import type { HandLabel, HandState, MappingMode, PersonPose, Point2D, TrackingFrame } from '../types.ts';

const WASM_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm';
const POSE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';
const HAND_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

interface PrevHandRecord {
  wrist: Point2D;
  vy: number;
  lastSeenMs: number;
  raised: boolean;
  label: HandLabel;
  anatomicalSide: 'Left' | 'Right';
  personIndex: number;
}

export interface TrackerOptions {
  maxPeople: number;
  mirror: boolean;
  mappingMode: MappingMode;
  /** 两次视觉模型推理的最小间隔（毫秒），默认 ~32ms (≈30 FPS) */
  minDetectIntervalMs?: number;
}

function mapPoint(pt: NormalizedLandmark, mirror: boolean): Point2D {
  return {
    x: mirror ? 1 - pt.x : pt.x,
    y: pt.y,
  };
}

function dist(a: Point2D, b: Point2D): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.hypot(dx, dy);
}

export function sideToLabel(side: 'Left' | 'Right', mappingMode: MappingMode): HandLabel {
  if (mappingMode === 'left6-right7') {
    return side === 'Left' ? '6' : '7';
  }
  return side === 'Left' ? '7' : '6';
}

export interface VisionStatusLabels {
  loadingWasm: string;
  loadingPose: string;
  loadingHand: string;
  ready: string;
  failedPrefix: string;
}

const DEFAULT_VISION_LABELS: VisionStatusLabels = {
  loadingWasm: '正在加载视觉推理引擎 (WASM)...',
  loadingPose: '正在加载肢体骨架模型 (支持多人)...',
  loadingHand: '正在加载左右手精密模型...',
  ready: '视觉引擎就绪 · 举起双手试试 6 / 7',
  failedPrefix: '模型加载失败：',
};

export class VisionTracker {
  private poseLandmarker: PoseLandmarker | null = null;
  private handLandmarker: HandLandmarker | null = null;
  private ready = false;
  private loading = false;
  private statusText = '等待启动摄像头与视觉模型';
  private maxPeople = 2;
  private prevHands = new Map<string, PrevHandRecord>();
  private lastVideoTime = -1;
  private lastDetectMs = 0;
  private smoothFps = 0;

  // 缓存上次结果避免在相同视频帧重复推理
  private lastFrame: TrackingFrame | null = null;

  getStatus(): string {
    return this.statusText;
  }

  isReady(): boolean {
    return this.ready;
  }

  isLoading(): boolean {
    return this.loading;
  }

  async init(
    maxPeople = 2,
    onProgress?: (msg: string) => void,
    labels: VisionStatusLabels = DEFAULT_VISION_LABELS,
  ): Promise<void> {
    if (this.loading) return;
    if (this.ready && this.maxPeople === maxPeople) return;

    this.loading = true;
    this.maxPeople = Math.max(1, Math.min(3, Math.round(maxPeople)));
    const report = (msg: string) => {
      this.statusText = msg;
      onProgress?.(msg);
    };

    try {
      this.dispose();
      report(labels.loadingWasm);
      const vision = await FilesetResolver.forVisionTasks(WASM_CDN);

      // 优先尝试 GPU 加速，不支持或创建失败时自动回退到 CPU
      report(labels.loadingPose);
      this.poseLandmarker = await this.createPoseLandmarker(vision, this.maxPeople);

      report(labels.loadingHand);
      this.handLandmarker = await this.createHandLandmarker(vision, this.maxPeople * 2);

      this.ready = true;
      report(labels.ready);
    } catch (err) {
      this.ready = false;
      const msg = err instanceof Error ? err.message : String(err);
      report(`${labels.failedPrefix}${msg.slice(0, 80)}`);
      throw err;
    } finally {
      this.loading = false;
    }
  }

  private async createPoseLandmarker(
    vision: Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>>,
    numPoses: number,
  ): Promise<PoseLandmarker> {
    try {
      return await PoseLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: 'GPU' },
        runningMode: 'VIDEO',
        numPoses,
        minPoseDetectionConfidence: 0.45,
        minPosePresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
      });
    } catch {
      return await PoseLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: 'CPU' },
        runningMode: 'VIDEO',
        numPoses,
        minPoseDetectionConfidence: 0.45,
        minPosePresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
      });
    }
  }

  private async createHandLandmarker(
    vision: Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>>,
    numHands: number,
  ): Promise<HandLandmarker> {
    try {
      return await HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: 'GPU' },
        runningMode: 'VIDEO',
        numHands,
        minHandDetectionConfidence: 0.45,
        minHandPresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
      });
    } catch {
      return await HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: 'CPU' },
        runningMode: 'VIDEO',
        numHands,
        minHandDetectionConfidence: 0.45,
        minHandPresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
      });
    }
  }

  detect(video: HTMLVideoElement, nowMs: number, opts: TrackerOptions): TrackingFrame {
    if (!this.ready || !this.poseLandmarker || !this.handLandmarker || video.readyState < 2) {
      return {
        source: 'camera',
        persons: [],
        hands: [],
        timestamp: nowMs,
        fps: this.smoothFps,
        status: this.statusText,
      };
    }

    // 同一帧视频或未到达最小推理间隔时不重复推理，显著降低手机发烫与掉帧
    // 渲染层仍然保持 60 FPS，通过贴纸弹簧插值丝滑过渡
    const minInterval = opts.minDetectIntervalMs ?? 32;
    if (
      this.lastFrame &&
      (video.currentTime === this.lastVideoTime || nowMs - this.lastDetectMs < minInterval)
    ) {
      return this.lastFrame;
    }
    this.lastVideoTime = video.currentTime;

    const dtSec =
      this.lastDetectMs > 0
        ? Math.min(0.15, Math.max(0.008, (nowMs - this.lastDetectMs) / 1000))
        : 1 / 30;
    this.lastDetectMs = nowMs;
    const instantFps = 1 / dtSec;
    this.smoothFps = this.smoothFps > 0 ? this.smoothFps * 0.85 + instantFps * 0.15 : instantFps;

    let poseResult;
    let handResult;
    try {
      poseResult = this.poseLandmarker.detectForVideo(video, nowMs);
      handResult = this.handLandmarker.detectForVideo(video, nowMs);
    } catch {
      return this.lastFrame ?? {
        source: 'camera',
        persons: [],
        hands: [],
        timestamp: nowMs,
        fps: this.smoothFps,
        status: this.statusText,
      };
    }

    // 1) 解析人体姿态（PoseLandmarker 索引天然区分人体真实 Left / Right）
    const persons: PersonPose[] = (poseResult.landmarks ?? []).map((lmList, idx) => {
      const pts = lmList.map((lm) => mapPoint(lm, opts.mirror));
      const leftShoulder = pts[11];
      const rightShoulder = pts[12];
      const shoulderWidth =
        leftShoulder && rightShoulder ? Math.max(0.08, dist(leftShoulder, rightShoulder)) : 0.18;
      return {
        personIndex: idx,
        landmarks: pts,
        shoulderWidth,
        nose: pts[0],
        leftShoulder,
        rightShoulder,
        leftElbow: pts[13],
        rightElbow: pts[14],
        leftWrist: pts[15],
        rightWrist: pts[16],
      };
    });

    // 2) 建立空间匹配：优先把每只 HandLandmarker 手精确绑定到对应人体手腕
    const matchedPoseKeys = new Set<string>();
    const hands: HandState[] = [];

    const detectedHands = handResult.landmarks ?? [];
    const handednessArr = handResult.handedness ?? [];

    for (let i = 0; i < detectedHands.length; i++) {
      const lmRaw = detectedHands[i];
      if (!lmRaw || lmRaw.length < 18) continue;

      const pts = lmRaw.map((lm) => mapPoint(lm, opts.mirror));
      const wrist = pts[0];
      const indexMcp = pts[5];
      const middleMcp = pts[9];
      const pinkyMcp = pts[17];

      // 手掌中心偏移略向上，贴纸视觉更贴合「举在手上」
      const palmCenter: Point2D = {
        x: (wrist.x + indexMcp.x + middleMcp.x + pinkyMcp.x) / 4,
        y: (wrist.y + indexMcp.y + middleMcp.y + pinkyMcp.y) / 4,
      };
      const angle = Math.atan2(middleMcp.y - wrist.y, middleMcp.x - wrist.x) + Math.PI / 2;

      // 寻找距离最近的未绑定人体手腕
      let bestMatch: {
        personIndex: number;
        side: 'Left' | 'Right';
        distVal: number;
        person: PersonPose;
      } | null = null;

      for (const p of persons) {
        const candidates: Array<{ side: 'Left' | 'Right'; pt?: Point2D }> = [
          { side: 'Left', pt: p.leftWrist },
          { side: 'Right', pt: p.rightWrist },
        ];
        for (const c of candidates) {
          if (!c.pt) continue;
          const key = `p${p.personIndex}-${c.side}`;
          if (matchedPoseKeys.has(key)) continue;
          const d = dist(wrist, c.pt);
          const threshold = Math.max(0.14, p.shoulderWidth * 0.9);
          if (d <= threshold && (!bestMatch || d < bestMatch.distVal)) {
            bestMatch = { personIndex: p.personIndex, side: c.side, distVal: d, person: p };
          }
        }
      }

      let personIndex = 0;
      let side: 'Left' | 'Right';
      let raised = true;

      if (bestMatch) {
        personIndex = bestMatch.personIndex;
        side = bestMatch.side;
        matchedPoseKeys.add(`p${personIndex}-${side}`);
        raised = this.isWristRaised(bestMatch.person, side, wrist);
      } else {
        // 没有匹配到肩膀骨架（比如仅近景举手入镜）：回退到 HandLandmarker 自身左右手判断
        // MediaPipe 在原始未镜像自拍帧中返回的 categoryName 与真实解剖左右手相反
        const rawCat = handednessArr[i]?.[0]?.categoryName ?? 'Right';
        side = rawCat === 'Left' ? 'Right' : 'Left';
        // 尽量按横坐标分配给最近的人体索引（多人场景下）
        if (persons.length > 0) {
          let nearest = 0;
          let minDx = Infinity;
          for (const p of persons) {
            const centerX = p.nose?.x ?? p.leftShoulder?.x ?? 0.5;
            const dx = Math.abs(wrist.x - centerX);
            if (dx < minDx) {
              minDx = dx;
              nearest = p.personIndex;
            }
          }
          personIndex = nearest;
        }
        // 仅手掌出现且不在最底边缘时视为举起
        raised = wrist.y < 0.88;
      }

      const id = `p${personIndex}-${side}`;
      const label = sideToLabel(side, opts.mappingMode);
      const prev = this.prevHands.get(id);
      const rawVy = prev ? (wrist.y - prev.wrist.y) / dtSec : 0;
      const clampedVy = Math.max(-6, Math.min(6, rawVy));
      const vy = prev ? prev.vy * 0.45 + clampedVy * 0.55 : clampedVy;

      // 迟滞防抖：刚刚是举起状态时稍微放宽阈值，减少临界点闪烁
      const finalRaised = raised || (prev?.raised === true && nowMs - prev.lastSeenMs < 140 && wrist.y < 0.85);
      const confidence = handednessArr[i]?.[0]?.score ?? 0.85;

      const anchor: Point2D = {
        x: palmCenter.x,
        y: Math.max(0.08, palmCenter.y - 0.055),
      };

      hands.push({
        id,
        personIndex,
        anatomicalSide: side,
        label,
        anchor,
        wrist,
        angle: Math.max(-0.65, Math.min(0.65, angle * 0.55)),
        raised: finalRaised,
        confidence,
        vy,
        landmarks: pts,
        timestamp: nowMs,
      });

      this.prevHands.set(id, {
        wrist,
        vy,
        lastSeenMs: nowMs,
        raised: finalRaised,
        label,
        anatomicalSide: side,
        personIndex,
      });
    }

    // 3) 补充仅被 PoseLandmarker 捕捉到但 HandLandmarker 暂时漏检的举起手臂（高速挥舞时极其关键！）
    for (const p of persons) {
      const pairs: Array<{ side: 'Left' | 'Right'; wrist?: Point2D; elbow?: Point2D }> = [
        { side: 'Left', wrist: p.leftWrist, elbow: p.leftElbow },
        { side: 'Right', wrist: p.rightWrist, elbow: p.rightElbow },
      ];
      for (const pair of pairs) {
        const key = `p${p.personIndex}-${pair.side}`;
        if (matchedPoseKeys.has(key) || !pair.wrist) continue;

        const w = pair.wrist;
        if (w.x < 0.02 || w.x > 0.98 || w.y < 0.02 || w.y > 0.96) continue;

        const raised = this.isWristRaised(p, pair.side, w);
        const prev = this.prevHands.get(key);
        const rawVy = prev ? (w.y - prev.wrist.y) / dtSec : 0;
        const clampedVy = Math.max(-6, Math.min(6, rawVy));
        const vy = prev ? prev.vy * 0.45 + clampedVy * 0.55 : clampedVy;

        // 即使手部稍糊，若处于高速挥舞中或高于肩肘，仍持续渲染 6/7 贴纸与计算频率！
        const movingFast = Math.abs(vy) > 0.5;
        if (!raised && !movingFast) continue;

        let angle = 0;
        if (pair.elbow) {
          const dx = w.x - pair.elbow.x;
          const dy = w.y - pair.elbow.y;
          angle = Math.max(-0.55, Math.min(0.55, (Math.atan2(dy, dx) + Math.PI / 2) * 0.45));
        }

        const label = sideToLabel(pair.side, opts.mappingMode);
        hands.push({
          id: key,
          personIndex: p.personIndex,
          anatomicalSide: pair.side,
          label,
          anchor: { x: w.x, y: Math.max(0.08, w.y - 0.075) },
          wrist: w,
          angle,
          raised: raised || movingFast,
          confidence: 0.72,
          vy,
          timestamp: nowMs,
        });

        this.prevHands.set(key, {
          wrist: w,
          vy,
          lastSeenMs: nowMs,
          raised: raised || movingFast,
          label,
          anatomicalSide: pair.side,
          personIndex: p.personIndex,
        });
      }
    }

    // 清理过期手部记录
    for (const [k, rec] of this.prevHands.entries()) {
      if (nowMs - rec.lastSeenMs > 900) {
        this.prevHands.delete(k);
      }
    }

    this.statusText =
      persons.length > 0
        ? `识别中 · ${persons.length} 人 · ${hands.length} 只手`
        : hands.length > 0
          ? `识别中 · ${hands.length} 只手`
          : '请入镜并举起你的双手';

    const frame: TrackingFrame = {
      source: 'camera',
      persons,
      hands,
      timestamp: nowMs,
      fps: this.smoothFps,
      status: this.statusText,
    };
    this.lastFrame = frame;
    return frame;
  }

  private isWristRaised(person: PersonPose, side: 'Left' | 'Right', wrist: Point2D): boolean {
    const elbow = side === 'Left' ? person.leftElbow : person.rightElbow;
    const shoulder = side === 'Left' ? person.leftShoulder : person.rightShoulder;
    if (elbow && wrist.y < elbow.y + 0.015) return true;
    if (shoulder && wrist.y < shoulder.y + 0.14) return true;
    return wrist.y < 0.56;
  }

  dispose(): void {
    try {
      this.poseLandmarker?.close();
    } catch {
      // 忽略释放异常
    }
    try {
      this.handLandmarker?.close();
    } catch {
      // 忽略释放异常
    }
    this.poseLandmarker = null;
    this.handLandmarker = null;
    this.ready = false;
    this.prevHands.clear();
    this.lastFrame = null;
    this.lastVideoTime = -1;
  }
}
