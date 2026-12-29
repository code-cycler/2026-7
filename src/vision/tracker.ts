import {
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision';
import type {
  DetectedFraming,
  FramingMode,
  HandLabel,
  HandState,
  MappingMode,
  PersonPose,
  Point2D,
  TrackingFrame,
} from '../types.ts';
import { MotionTracker } from './motionTracker.ts';
import {
  OneEuroFilter1D,
  OneEuroFilter2D,
  SideVoter,
  assignStablePersonIds,
  associateHandsToCorridors,
  associateHandsWithoutPose,
  clampToVisibleEdge,
  computePersonCorridors,
  dedupeHandsSpatial,
  dedupeRawHandCandidates,
  detectFramingMode,
  isActiveForegroundPerson,
  isOutlierJump,
  isValidHandGeometry,
  isWristRaisedNormalized,
  pointDist,
  predictPointWithDamping,
  screenSideToLabel,
  synthesizeVirtualPersonsFromUnmatchedHands,
  type HandDetectionCandidate,
  type PersonCorridor,
  type SlotTrackSnapshot,
  type TrackedPersonCenter,
} from './trackingMath.ts';

const WASM_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm';
const POSE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';
const HAND_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

// 平衡拒识、低光照抗模糊、单人连贯性、三人 6 手零串联与流畅度
const MIN_POSE_VISIBILITY = 0.2;
const COASTING_MAX_MS = 320;
const EDGE_COASTING_MAX_MS = 420; // 手刚甩出画框边缘时给予更长平滑保持窗口，不突然消失
const MOTION_ASSIST_COASTING_MAX_MS = 560; // 单人暗光大动作持续命中前缘帧差时的最长无缝接力窗口
const UNLIMITED_MAX_POSES = 5;
const UNLIMITED_MAX_HANDS = 10;
const INFER_DIM_SINGLE = 384; // 实时摄像头单人/竖屏极速降采样

interface PrevHandRecord {
  wrist: Point2D;
  anchor: Point2D;
  angle: number;
  vx: number;
  vy: number;
  lastSeenMs: number;
  lastMotionHitMs: number;
  seenStreak: number;
  outlierStreak: number;
  raised: boolean;
  label: HandLabel;
  slotSide: 'Left' | 'Right';
  personIndex: number;
  wristFilter: OneEuroFilter2D;
  anchorFilter: OneEuroFilter2D;
  angleFilter: OneEuroFilter1D;
  sideVoter: SideVoter;
}

function isVisible(lm: NormalizedLandmark | undefined, minVis = MIN_POSE_VISIBILITY): boolean {
  if (!lm) return false;
  if (typeof lm.visibility === 'number' && lm.visibility < minVis) return false;
  return lm.x >= -0.05 && lm.x <= 1.05 && lm.y >= -0.05 && lm.y <= 1.05;
}

export interface TrackerOptions {
  maxPeople: number;
  mirror: boolean;
  mappingMode: MappingMode;
  /** 202 标牌是否在画面左侧（默认 true，near-202-6 模式下靠近 202 的手为 6） */
  yearIsLeft?: boolean;
  /** 拍摄模式：自动 / 坐姿 / 站姿 / 仅双手 */
  framingMode?: FramingMode;
  /** 两次视觉模型推理的最小间隔（毫秒），默认 ~32ms (≈30 FPS) */
  minDetectIntervalMs?: number;
  /** 策略模式：实时摄像头优先保 30+ FPS；实录视频优先最高识别质量 */
  priority?: 'fps' | 'quality';
  /** 离线逐帧预分析：跳过时间节流，强制每帧全精度推理 */
  forceInfer?: boolean;
  /** 离线分析固定步长（秒），避免 seek 耗时导致手速 vy 被拉扁 */
  forcedDtSec?: number;
}

function mapPoint(pt: NormalizedLandmark, mirror: boolean): Point2D {
  return {
    x: mirror ? 1 - pt.x : pt.x,
    y: pt.y,
  };
}

export function sideToLabel(side: 'Left' | 'Right', mappingMode: MappingMode, yearIsLeft = true): HandLabel {
  // side === 'Left' 在屏幕空间语义下代表屏幕左侧
  return screenSideToLabel(side === 'Left', mappingMode, yearIsLeft);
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
  private maxPeople = 0; // 0 代表不限（自适应多人）
  private prevHands = new Map<string, PrevHandRecord>();
  private trackedPersons: TrackedPersonCenter[] = [];
  private nextPersonIdRef = { value: 0 };
  private motion = new MotionTracker();
  private lastFraming: DetectedFraming = 'standing';
  private framingStableCount = 0;
  private pendingFraming: DetectedFraming = 'standing';
  private lastVideoTime = -1;
  private lastDetectMs = 0;
  private lastPoseDetectMs = 0;
  private lastInferTsMs = 0; // 单调递增推理时间戳（绝不归零直至 dispose，防 MediaPipe WASM 报 Packet timestamp mismatch）
  private cachedPoseResult: { landmarks?: NormalizedLandmark[][] } = { landmarks: [] };
  private inferCanvas: HTMLCanvasElement | null = null;
  private inferCtx: CanvasRenderingContext2D | null = null;
  private inferTick = 0;
  private adaptiveIntervalBoostMs = 0;
  private smoothFps = 0;

  // 复用临时集合，消除每帧 GC 分配开销
  private reusePrevTracks = new Map<string, SlotTrackSnapshot>();
  private reuseActiveHandIds = new Set<string>();
  private reuseUsedSlots = new Set<string>();
  private reuseCoastingKeys = new Set<string>();
  private reuseCoastingLabels = new Set<HandLabel>();
  private lastCorridors: PersonCorridor[] = [];
  private virtualCandidateStreaks: Array<{ x: number; count: number; lastMs: number }> = [];

  // 缓存上次结果避免在相同视频帧重复推理
  private lastFrame: TrackingFrame | null = null;

  /** 切换视频或循环重播时重置历史轨迹与人物护栏，避免跨视频串号 */
  resetTrackingState(): void {
    this.prevHands.clear();
    this.trackedPersons = [];
    this.nextPersonIdRef.value = 0;
    this.lastCorridors = [];
    this.virtualCandidateStreaks = [];
    this.cachedPoseResult = { landmarks: [] };
    this.lastPoseDetectMs = 0;
    this.lastVideoTime = -1;
    this.lastDetectMs = 0;
    this.lastFrame = null;
    this.motion.reset();
  }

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
    maxPeople = 0,
    onProgress?: (msg: string) => void,
    labels: VisionStatusLabels = DEFAULT_VISION_LABELS,
  ): Promise<void> {
    if (this.loading) return;
    if (this.ready && this.maxPeople === maxPeople) return;

    this.loading = true;
    // 0 表示「不限（自动多人）」：向 MediaPipe 申请高容量（8人/16手），由 Spatial NMS 精确控场防假手
    this.maxPeople = maxPeople <= 0 ? 0 : Math.max(1, Math.min(10, Math.round(maxPeople)));
    const modelMaxPoses = this.maxPeople === 0 ? UNLIMITED_MAX_POSES : this.maxPeople;
    const modelMaxHands = this.maxPeople === 0 ? UNLIMITED_MAX_HANDS : this.maxPeople * 2;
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
      this.poseLandmarker = await this.createPoseLandmarker(vision, modelMaxPoses);

      report(labels.loadingHand);
      this.handLandmarker = await this.createHandLandmarker(vision, modelMaxHands);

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
        minPoseDetectionConfidence: 0.42,
        minPosePresenceConfidence: 0.36,
        minTrackingConfidence: 0.26,
      });
    } catch {
      return await PoseLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: 'CPU' },
        runningMode: 'VIDEO',
        numPoses,
        minPoseDetectionConfidence: 0.42,
        minPosePresenceConfidence: 0.36,
        minTrackingConfidence: 0.26,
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
        // 搭配几何校验 + Spatial NMS 强拒识，适度降低阈值确保低光照/运动模糊/三人远景 6 只手全检出
        minHandDetectionConfidence: 0.34,
        minHandPresenceConfidence: 0.3,
        minTrackingConfidence: 0.24,
      });
    } catch {
      return await HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: 'CPU' },
        runningMode: 'VIDEO',
        numHands,
        minHandDetectionConfidence: 0.34,
        minHandPresenceConfidence: 0.3,
        minTrackingConfidence: 0.24,
      });
    }
  }

  private prepareInferInput(
    video: HTMLVideoElement,
    priority: 'fps' | 'quality' = 'fps',
  ): HTMLVideoElement | HTMLCanvasElement {
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (vw <= 0 || vh <= 0) return video;

    // 策略分离：实录视频（quality）使用 640px 清晰输入；实时摄像头（fps）优先保障 >=30 FPS 用 384px/448px
    const isMultiOrWide = vw > vh || this.trackedPersons.length >= 2;
    const targetMaxDim =
      priority === 'quality' ? 640 : isMultiOrWide ? 448 : INFER_DIM_SINGLE;
    const maxSide = Math.max(vw, vh);
    const avgLuma = this.motion.getAverageLuma();
    const needsLowLightBoost = avgLuma < 122;

    if (maxSide <= targetMaxDim && !needsLowLightBoost) return video;

    const scale = maxSide > targetMaxDim ? targetMaxDim / maxSide : 1;
    const tw = Math.max(128, Math.round(vw * scale));
    const th = Math.max(128, Math.round(vh * scale));
    if (!this.inferCanvas) {
      this.inferCanvas = document.createElement('canvas');
      this.inferCtx = this.inferCanvas.getContext('2d', { alpha: false, desynchronized: true });
    }
    if (!this.inferCtx) return video;
    if (this.inferCanvas.width !== tw || this.inferCanvas.height !== th) {
      this.inferCanvas.width = tw;
      this.inferCanvas.height = th;
    }

    // 暗光低快门增强：充分提亮并适度增对比与饱和（仅作用于喂给 AI 的离屏画布，原画质零改变！）
    if (needsLowLightBoost) {
      const darkness = Math.min(1, (122 - avgLuma) / 72);
      const bright = (1.16 + darkness * 0.58).toFixed(2);
      const contrast = (1.12 + darkness * 0.26).toFixed(2);
      const saturate = (1.04 + darkness * 0.1).toFixed(2);
      this.inferCtx.filter = `brightness(${bright}) contrast(${contrast}) saturate(${saturate})`;
    } else {
      this.inferCtx.filter = 'none';
    }
    this.inferCtx.drawImage(video, 0, 0, tw, th);
    return this.inferCanvas;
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

    // 视频循环跳回开头时重置历史轨迹与护栏，避免尾帧旧人物残影污染新循环
    if (this.lastVideoTime > 0 && video.currentTime < this.lastVideoTime - 0.15) {
      this.resetTrackingState();
    }

    // 每帧更新超轻量低分辨率帧差图（<0.3ms），供高速挥舞残影磁铁吸附
    this.motion.update(video, opts.mirror);

    // 渲染中间帧（两次模型推理之间）：
    // 先用帧差运动质心校正高速挥舞的手（严格限制在人物专属护栏内），否则用带阻尼前向预测（<=48ms）
    const baseInterval = opts.minDetectIntervalMs ?? 32;
    const minInterval = Math.min(85, baseInterval + this.adaptiveIntervalBoostMs);
    if (
      !opts.forceInfer &&
      this.lastFrame &&
      (video.currentTime === this.lastVideoTime || nowMs - this.lastDetectMs < minInterval)
    ) {
      const leadSec = Math.min(0.048, Math.max(0, (nowMs - this.lastDetectMs) / 1000));
      if (leadSec > 0.002 && this.lastFrame.hands.length > 0) {
        const isMulti = this.lastCorridors.length >= 2;
        const predictedHands = this.lastFrame.hands.map((h) => {
          const predAnchor = predictPointWithDamping(h.anchor, h.vx ?? 0, h.vy, leadSec, 10);
          const predWrist = predictPointWithDamping(h.wrist, h.vx ?? 0, h.vy, leadSec, 10);
          const corr = this.lastCorridors.find((c) => c.personIndex === h.personIndex);
          // 多人时夹紧在所属人物专属护栏内，杜绝中间帧越界串人
          if (isMulti && corr) {
            predAnchor.x = Math.max(corr.minX, Math.min(corr.maxX, predAnchor.x));
            predWrist.x = Math.max(corr.minX, Math.min(corr.maxX, predWrist.x));
          }
          // 大幅度/高速挥舞时优先吸向方向感知前缘帧差像素质心（暗光低快门下不滞后！）
          if (Math.abs(h.vy) > 0.42) {
            const ownerCx = corr?.cx ?? 0.5;
            const isLeftSlot = h.anatomicalSide === 'Left';
            const radiusX = isMulti ? 0.075 : 0.13;
            const radiusY = isMulti ? 0.28 : 0.46;
            const minX =
              isMulti && corr
                ? Math.max(corr.minX, predAnchor.x - radiusX)
                : isLeftSlot
                  ? 0
                  : Math.max(0, ownerCx - 0.04);
            const maxX =
              isMulti && corr
                ? Math.min(corr.maxX, predAnchor.x + radiusX)
                : isLeftSlot
                  ? Math.min(1, ownerCx + 0.04)
                  : 1;
            const mc = this.motion.findMotionCentroid(predAnchor, radiusX, radiusY, minX, maxX, true, h.vy);
            if (mc && mc.energy > 0.12) {
              const blendY = Math.min(0.92, 0.56 + mc.energy * 0.36);
              const blendX = Math.min(0.24, 0.1 + mc.energy * 0.14);
              const nx = predAnchor.x + (mc.point.x - predAnchor.x) * blendX;
              const ny = predAnchor.y + (mc.point.y - predAnchor.y) * blendY;
              const clampedX = isMulti && corr ? Math.max(corr.minX, Math.min(corr.maxX, nx)) : nx;
              return {
                ...h,
                anchor: { x: clampedX, y: ny },
                wrist: { x: clampedX, y: ny },
              };
            }
          }
          return { ...h, anchor: predAnchor, wrist: predWrist };
        });
        return {
          ...this.lastFrame,
          hands: predictedHands,
          timestamp: nowMs,
        };
      }
      return this.lastFrame;
    }
    this.lastVideoTime = video.currentTime;

    const dtSec = opts.forcedDtSec
      ? Math.min(0.15, Math.max(0.008, opts.forcedDtSec))
      : this.lastDetectMs > 0
        ? Math.min(0.15, Math.max(0.008, (nowMs - this.lastDetectMs) / 1000))
        : 1 / 30;
    this.lastDetectMs = nowMs;
    const instantFps = 1 / dtSec;
    this.smoothFps = this.smoothFps > 0 ? this.smoothFps * 0.85 + instantFps * 0.15 : instantFps;

    const priority = opts.forceInfer ? 'quality' : (opts.priority ?? 'fps');
    let poseResult = this.cachedPoseResult;
    let handResult;
    const inferStartMs = performance.now();
    try {
      const inferInput = this.prepareInferInput(video, priority);
      // 单调递增时间戳，彻底防止离线分析或循环重播时触发 WASM timestamp mismatch
      const inferTs = Math.max(this.lastInferTsMs + 1, Math.round(nowMs));
      this.lastInferTsMs = inferTs;

      // 策略分离：
      // - quality（实录视频/导出）：Pose 逐帧推理（poseStride=1），追求最高精度
      // - fps（实时摄像头）：Pose 隔帧调度，优先死守实时 >=30 FPS
      this.inferTick += 1;
      const poseStride =
        priority === 'quality'
          ? 1
          : opts.framingMode === 'hands-only'
            ? 6
            : this.lastFraming === 'hands-only'
              ? 5
              : this.adaptiveIntervalBoostMs >= 16
                ? 3
                : 2;
      const shouldRunPose =
        opts.forceInfer ||
        !this.cachedPoseResult.landmarks ||
        this.cachedPoseResult.landmarks.length === 0 ||
        this.inferTick % poseStride === 0 ||
        nowMs - this.lastPoseDetectMs >= (priority === 'quality' ? 40 : 140);

      if (shouldRunPose) {
        poseResult = this.poseLandmarker.detectForVideo(inferInput, inferTs);
        this.cachedPoseResult = poseResult;
        this.lastPoseDetectMs = nowMs;
      }

      handResult = this.handLandmarker.detectForVideo(inferInput, inferTs);

      // 仅在实时摄像头（fps）模式下激进自适应降频以保住 30+ FPS
      if (priority === 'fps') {
        const costMs = performance.now() - inferStartMs;
        if (costMs > 30) {
          this.adaptiveIntervalBoostMs = Math.min(48, this.adaptiveIntervalBoostMs + 8);
        } else if (costMs > 20) {
          this.adaptiveIntervalBoostMs = Math.min(28, this.adaptiveIntervalBoostMs + 3);
        } else if (costMs < 14 && this.adaptiveIntervalBoostMs > 0) {
          this.adaptiveIntervalBoostMs = Math.max(0, this.adaptiveIntervalBoostMs - 2);
        }
      } else {
        this.adaptiveIntervalBoostMs = 0;
      }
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

    // 1) 先解析并做几何拒识 + 同手双检重影预过滤（供前景人物过滤器判断是否靠近真手掌）
    const detectedHands = handResult.landmarks ?? [];
    const handednessArr = handResult.handedness ?? [];
    const yearIsLeft = opts.yearIsLeft ?? true;

    const rawCandidates: HandDetectionCandidate[] = [];
    const mappedHandPts: Array<Point2D[] | null> = new Array(detectedHands.length).fill(null);

    for (let i = 0; i < detectedHands.length; i++) {
      const lmRaw = detectedHands[i];
      if (!lmRaw || lmRaw.length < 18) continue;
      const pts = lmRaw.map((lm) => mapPoint(lm, opts.mirror));
      // 几何拒识：过滤羽绒服褶皱、脸颊反光、边框残影等假手
      if (!isValidHandGeometry(pts)) continue;

      const score = handednessArr[i]?.[0]?.score ?? 0.5;
      if (score < 0.34) continue;

      mappedHandPts[i] = pts;
      const screenSide: 'Left' | 'Right' = pts[0].x < 0.5 ? 'Left' : 'Right';
      rawCandidates.push({
        index: i,
        wrist: pts[0],
        hintSide: screenSide,
        hintScore: score,
      });
    }

    const rawDeduped = dedupeRawHandCandidates(rawCandidates, 0.068);
    const detectedHandWristsRaw = rawDeduped.map((c) => c.wrist);

    // 2) 解析人体姿态并过滤背景静态 / 背身路人（与检测到的真手掌在同一屏幕坐标系下比较）
    const rawPoseCandidates = (poseResult.landmarks ?? []).filter((lmList) => {
      const ls = lmList[11];
      const rs = lmList[12];
      if (!ls || !rs) return false;
      const sw = Math.hypot(ls.x - rs.x, ls.y - rs.y);
      return sw >= 0.06 && sw <= 0.95;
    });
    const maxRawSw = rawPoseCandidates.reduce(
      (mx, lmList) => Math.max(mx, Math.hypot(lmList[11].x - lmList[12].x, lmList[11].y - lmList[12].y)),
      0,
    );

    const activeRawPoses = rawPoseCandidates.filter((lmList) => {
      const ls = mapPoint(lmList[11], opts.mirror);
      const rs = mapPoint(lmList[12], opts.mirror);
      const lw = lmList[15] ? mapPoint(lmList[15], opts.mirror) : undefined;
      const rw = lmList[16] ? mapPoint(lmList[16], opts.mirror) : undefined;
      const visOf = (lm: NormalizedLandmark | undefined) =>
        lm ? (typeof lm.visibility === 'number' ? lm.visibility : 1) : 0;
      return isActiveForegroundPerson(
        {
          noseVis: visOf(lmList[0]),
          leftEyeVis: visOf(lmList[2]),
          rightEyeVis: visOf(lmList[5]),
          leftShoulder: ls,
          rightShoulder: rs,
          leftShoulderVis: visOf(lmList[11]),
          rightShoulderVis: visOf(lmList[12]),
          leftWrist: lw,
          rightWrist: rw,
          leftWristVis: visOf(lmList[15]),
          rightWristVis: visOf(lmList[16]),
        },
        maxRawSw,
        detectedHandWristsRaw,
      );
    });

    // 若用户显式限定 1 人模式，只保留肩宽最大（离镜头最近的主角）那 1 人
    const filteredPoses =
      opts.maxPeople === 1 && activeRawPoses.length > 1
        ? [
            [...activeRawPoses].sort((a, b) => {
              const swA = Math.hypot(a[11].x - a[12].x, a[11].y - a[12].y);
              const swB = Math.hypot(b[11].x - b[12].x, b[11].y - b[12].y);
              return swB - swA;
            })[0],
          ]
        : activeRawPoses;

    const poseCenters: Point2D[] = filteredPoses.map((lmList) => {
      const ls = lmList[11];
      const rs = lmList[12];
      const nose = lmList[0];
      if (ls && rs) {
        return mapPoint(
          { x: (ls.x + rs.x) * 0.5, y: (ls.y + rs.y) * 0.5, z: 0, visibility: 1 },
          opts.mirror,
        );
      }
      if (nose) return mapPoint(nose, opts.mirror);
      return { x: 0.5, y: 0.5 };
    });
    const poseShoulderWidths: number[] = filteredPoses.map((lmList) =>
      Math.max(0.08, Math.hypot(lmList[11].x - lmList[12].x, lmList[11].y - lmList[12].y)),
    );

    // 单人强保护：画面仅 1 名清晰近景主角时，剔除远离主角肩宽 1.45 倍的低分孤立背景假手
    const recentTrackedCount = this.trackedPersons.filter((tr) => nowMs - tr.lastSeenMs <= 750).length;
    const isSoloForeground =
      filteredPoses.length === 1 && poseShoulderWidths[0] >= 0.26 && recentTrackedCount <= 1;
    const candidates = isSoloForeground
      ? rawDeduped.filter(
          (c) =>
            Math.abs(c.wrist.x - poseCenters[0].x) <= poseShoulderWidths[0] * 1.45 ||
            c.hintScore >= 0.58,
        )
      : rawDeduped;

    // 仅允许高置信度真手（>= 0.56）参与虚拟人物派生，同时合并近期已跟踪人物避免重复替身
    const existingCentersForVirtual: Array<{ center: Point2D; shoulderWidth: number }> =
      poseCenters.map((c, idx) => ({ center: c, shoulderWidth: poseShoulderWidths[idx] }));
    for (const tr of this.trackedPersons) {
      if (nowMs - tr.lastSeenMs > 750) continue;
      const dup = existingCentersForVirtual.some((ex) => pointDist(ex.center, tr.center) < 0.16);
      if (!dup) {
        existingCentersForVirtual.push({ center: tr.center, shoulderWidth: tr.shoulderWidth ?? 0.22 });
      }
    }

    const highConfHandWrists = candidates.filter((c) => c.hintScore >= 0.56).map((c) => c.wrist);
    const requirePair = poseCenters.length === 1 && poseShoulderWidths[0] >= 0.28;
    const rawVirtuals =
      opts.maxPeople !== 1 && highConfHandWrists.length >= 3
        ? synthesizeVirtualPersonsFromUnmatchedHands(
            highConfHandWrists,
            existingCentersForVirtual,
            Math.max(0, (opts.maxPeople > 0 ? opts.maxPeople : UNLIMITED_MAX_POSES) - existingCentersForVirtual.length),
            requirePair,
          )
        : [];

    // 3 帧连续确认防抖：彻底消除单帧噪点触发的临时虚拟人物（如 04 的 3 手、05 的 4 人 7 手）
    const nextStreaks: Array<{ x: number; count: number; lastMs: number }> = [];
    const confirmedVirtuals = rawVirtuals.filter((v) => {
      const matched = this.virtualCandidateStreaks.find(
        (s) => Math.abs(v.center.x - s.x) <= 0.12 && nowMs - s.lastMs <= 260,
      );
      const count = matched ? Math.min(20, matched.count + 1) : 1;
      nextStreaks.push({ x: v.center.x, count, lastMs: nowMs });
      return count >= 3;
    });
    for (const s of this.virtualCandidateStreaks) {
      if (nowMs - s.lastMs <= 200 && !nextStreaks.some((ns) => Math.abs(ns.x - s.x) <= 0.12)) {
        nextStreaks.push(s);
      }
    }
    this.virtualCandidateStreaks = nextStreaks;

    const allCenters = [...poseCenters, ...confirmedVirtuals.map((v) => v.center)];
    const allShoulderWidths = [...poseShoulderWidths, ...confirmedVirtuals.map((v) => v.shoulderWidth)];

    const { assignedIds, updatedTracked } = assignStablePersonIds(
      allCenters,
      this.trackedPersons,
      nowMs,
      this.nextPersonIdRef,
      0.28,
      allShoulderWidths,
    );
    this.trackedPersons = updatedTracked;

    const persons: PersonPose[] = filteredPoses.map((lmList, idx) => {
      const pts = lmList.map((lm) => mapPoint(lm, opts.mirror));
      const leftShoulder = isVisible(lmList[11], 0.24) ? pts[11] : undefined;
      const rightShoulder = isVisible(lmList[12], 0.24) ? pts[12] : undefined;
      const shoulderWidth =
        leftShoulder && rightShoulder ? Math.max(0.08, pointDist(leftShoulder, rightShoulder)) : 0.22;
      return {
        personIndex: assignedIds[idx],
        landmarks: pts,
        shoulderWidth,
        nose: isVisible(lmList[0], 0.25) ? pts[0] : undefined,
        leftShoulder,
        rightShoulder,
        leftElbow: isVisible(lmList[13], 0.22) ? pts[13] : undefined,
        rightElbow: isVisible(lmList[14], 0.22) ? pts[14] : undefined,
        leftWrist: isVisible(lmList[15], MIN_POSE_VISIBILITY) ? pts[15] : undefined,
        rightWrist: isVisible(lmList[16], MIN_POSE_VISIBILITY) ? pts[16] : undefined,
      };
    });

    // 自动识别或锁定当前拍摄场景（坐姿 / 站姿 / 仅双手）
    let activeFraming: DetectedFraming;
    if (opts.framingMode && opts.framingMode !== 'auto') {
      activeFraming = opts.framingMode;
      this.lastFraming = activeFraming;
    } else {
      const firstRaw = filteredPoses[0];
      // PoseLandmarker 对裁出底边的髋部仍可能猜测中等 visibility，需同时校验 y <= 0.94 真的入镜
      const isHipInFrame = (lm: NormalizedLandmark | undefined) =>
        Boolean(lm && isVisible(lm, 0.55) && lm.y <= 0.94);
      const hasVisibleHips = Boolean(firstRaw && (isHipInFrame(firstRaw[23]) || isHipInFrame(firstRaw[24])));
      const hasVisibleElbows = Boolean(firstRaw && (isVisible(firstRaw[13], 0.32) || isVisible(firstRaw[14], 0.32)));
      const detected = detectFramingMode(persons, hasVisibleHips, hasVisibleElbows);
      if (detected === this.pendingFraming) {
        this.framingStableCount += 1;
        if (this.framingStableCount >= 4) {
          this.lastFraming = detected;
        }
      } else {
        this.pendingFraming = detected;
        this.framingStableCount = 1;
      }
      activeFraming = this.lastFraming;
    }

    // 2b) 计算人物专属水平护栏 + 构建近期持久轨迹快照（彻底消灭固定 6 桶与跨人重排！）
    const corridors = computePersonCorridors(this.trackedPersons, persons, nowMs, 750);
    this.lastCorridors = corridors;
    const corridorById = new Map(corridors.map((c) => [c.personIndex, c]));
    const isMultiScene = corridors.length >= 2;

    const prevTracks = this.reusePrevTracks;
    prevTracks.clear();
    for (const [k, rec] of this.prevHands.entries()) {
      const ageMs = nowMs - rec.lastSeenMs;
      if (ageMs <= 460) {
        const predSec = Math.min(0.12, Math.max(0.016, ageMs / 1000));
        prevTracks.set(k, {
          id: k,
          personIndex: rec.personIndex,
          side: rec.slotSide,
          wrist: rec.wrist,
          predictedWrist: predictPointWithDamping(rec.wrist, rec.vx, rec.vy, predSec, 8, true),
          ageMs,
          seenStreak: rec.seenStreak,
        });
      }
    }

    const candByIndex = new Map(candidates.map((c) => [c.index, c]));
    const assignments =
      activeFraming !== 'hands-only' && corridors.length > 0
        ? associateHandsToCorridors(candidates, corridors, prevTracks)
        : associateHandsWithoutPose(candidates, prevTracks, opts.maxPeople);

    const activeHandIds = this.reuseActiveHandIds;
    const usedScreenSlots = this.reuseUsedSlots;
    activeHandIds.clear();
    usedScreenSlots.clear();
    const hands: HandState[] = [];

    for (const assign of assignments) {
      const cand = candByIndex.get(assign.handIndex);
      if (!cand) continue;
      const pts = mappedHandPts[cand.index];
      if (!pts) continue;

      const rawWrist = pts[0];
      const indexMcp = pts[5];
      const middleMcp = pts[9];
      const pinkyMcp = pts[17];

      const palmCenter: Point2D = {
        x: (rawWrist.x + indexMcp.x + middleMcp.x + pinkyMcp.x) / 4,
        y: (rawWrist.y + indexMcp.y + middleMcp.y + pinkyMcp.y) / 4,
      };
      const rawAngle = Math.max(
        -0.85,
        Math.min(0.85, (Math.atan2(middleMcp.y - rawWrist.y, middleMcp.x - rawWrist.x) + Math.PI / 2) * 0.82),
      );
      const rawAnchor: Point2D = clampToVisibleEdge({
        x: palmCenter.x,
        y: palmCenter.y - 0.012,
      });

      const id = assign.slotId;
      if (usedScreenSlots.has(id)) continue;
      usedScreenSlots.add(id);

      const personIndex = assign.personIndex;
      const slotSide: 'Left' | 'Right' = assign.side;
      const corr = corridorById.get(personIndex);
      const person = corr?.pose;

      const existing = this.prevHands.get(id);
      const isNewHand = !existing || nowMs - existing.lastSeenMs > 460;
      const predWrist = prevTracks.get(id)?.predictedWrist;

      // 各向异性 + 预测轨迹校验门控：单人大振幅垂直甩手（8.5）畅通放行，水平瞬移乱飞仍严格拦截
      if (
        !isNewHand &&
        existing &&
        isOutlierJump(
          existing.wrist,
          rawWrist,
          dtSec,
          isMultiScene ? 2.8 : 3.4,
          predWrist,
          isMultiScene ? 6.8 : 8.5,
        )
      ) {
        existing.outlierStreak += 1;
        if (existing.outlierStreak < 2) {
          continue; // 拒识本帧毛刺，交由第 4 步短时平滑预测延续
        }
        // 连续 2 帧确认真实大跳：重置滤波器避免拉长拖尾
        existing.wristFilter.reset();
        existing.anchorFilter.reset();
        existing.outlierStreak = 0;
      } else if (existing) {
        existing.outlierStreak = 0;
      }

      const prev = this.getOrCreateRecord(
        id,
        personIndex,
        slotSide,
        rawWrist,
        rawAnchor,
        rawAngle,
        opts.mappingMode,
        yearIsLeft,
        nowMs,
      );
      prev.seenStreak = isNewHand ? 1 : Math.min(20, prev.seenStreak + 1);

      // One-Euro Filter 速度自适应平滑（静止稳、快挥紧咬手掌）
      const wrist = prev.wristFilter.filter(rawWrist, nowMs);
      const anchor = prev.anchorFilter.filter(rawAnchor, nowMs);
      const angle = prev.angleFilter.filter(rawAngle, nowMs);

      const rawVx = (wrist.x - prev.wrist.x) / dtSec;
      const rawVy = (wrist.y - prev.wrist.y) / dtSec;
      const safeRawVx = Number.isFinite(rawVx) ? rawVx : 0;
      const safeRawVy = Number.isFinite(rawVy) ? rawVy : 0;
      const clampedVx = Math.max(-4.5, Math.min(4.5, safeRawVx));
      const clampedVy = Math.max(-5.5, Math.min(5.5, safeRawVy));
      const prevVx = Number.isFinite(prev.vx) ? prev.vx : 0;
      const prevVy = Number.isFinite(prev.vy) ? prev.vy : 0;
      const vx = prev.lastSeenMs === nowMs ? clampedVx : prevVx * 0.35 + clampedVx * 0.65;
      const vy = prev.lastSeenMs === nowMs ? clampedVy : prevVy * 0.35 + clampedVy * 0.65;

      // 出生确认防抖（拒识单帧幽灵杂点）：新出现的低置信度候选手至少连续 2 帧才弹出贴纸
      const confirmed = prev.seenStreak >= 2 || cand.hintScore >= 0.62 || Boolean(prevTracks.get(id));

      const raised =
        confirmed &&
        (activeFraming === 'hands-only'
          ? wrist.y < (prev.raised ? 0.98 : 0.95)
          : person
            ? isWristRaisedNormalized(
                slotSide === 'Left' ? person.leftShoulder : person.rightShoulder,
                slotSide === 'Left' ? person.leftElbow : person.rightElbow,
                wrist,
                person.shoulderWidth,
                prev.raised,
                activeFraming,
                Math.abs(vy),
              )
            : wrist.y < (prev.raised ? 0.95 : 0.92));

      const label = sideToLabel(slotSide, opts.mappingMode, yearIsLeft);

      prev.wrist = wrist;
      prev.anchor = anchor;
      prev.angle = angle;
      prev.vx = vx;
      prev.vy = vy;
      prev.lastSeenMs = nowMs;
      prev.raised = raised;
      prev.label = label;
      prev.slotSide = slotSide;
      prev.personIndex = personIndex;
      activeHandIds.add(id);

      if (!confirmed) continue;

      hands.push({
        id,
        personIndex,
        anatomicalSide: slotSide,
        label,
        anchor,
        wrist,
        angle,
        raised,
        confidence: cand.hintScore,
        vx,
        vy,
        landmarks: pts,
        timestamp: nowMs,
      });
    }

    // 3) 护栏内 Pose 补齐：仅补充 HandLandmarker 暂时漏检且落在本人护栏内的举起手臂
    for (const p of persons) {
      const corr = corridorById.get(p.personIndex);
      const wristItems: Array<{ wrist?: Point2D; elbow?: Point2D; shoulder?: Point2D }> = [
        { wrist: p.leftWrist, elbow: p.leftElbow, shoulder: p.leftShoulder },
        { wrist: p.rightWrist, elbow: p.rightElbow, shoulder: p.rightShoulder },
      ];
      const cx =
        p.leftShoulder && p.rightShoulder
          ? (p.leftShoulder.x + p.rightShoulder.x) * 0.5
          : p.nose?.x ?? 0.5;

      for (const pair of wristItems) {
        if (!pair.wrist) continue;
        const rawW = pair.wrist;
        // 放宽边缘允许范围：手挥出半只到画面外时依然追踪并吸附在边缘
        if (rawW.x < -0.08 || rawW.x > 1.08 || rawW.y < -0.08 || rawW.y > 1.08) continue;
        // 多人硬护栏隔离：Pose 估出的手腕越过邻人边界时直接跳过，绝不跨人补手
        if (isMultiScene && corr && (rawW.x < corr.minX - 0.03 || rawW.x > corr.maxX + 0.03)) {
          continue;
        }

        const slotSide: 'Left' | 'Right' = rawW.x < cx ? 'Left' : 'Right';
        const key = `p${p.personIndex}-${slotSide}`;
        if (activeHandIds.has(key) || usedScreenSlots.has(key)) continue;

        const existing = this.prevHands.get(key);
        const isNewPose = !existing || nowMs - existing.lastSeenMs > 460;
        const predWrist = prevTracks.get(key)?.predictedWrist;
        if (
          !isNewPose &&
          existing &&
          isOutlierJump(
            existing.wrist,
            rawW,
            dtSec,
            isMultiScene ? 2.8 : 3.4,
            predWrist,
            isMultiScene ? 6.8 : 8.5,
          )
        ) {
          existing.outlierStreak += 1;
          if (existing.outlierStreak < 2) continue;
          existing.wristFilter.reset();
          existing.anchorFilter.reset();
          existing.outlierStreak = 0;
        } else if (existing) {
          existing.outlierStreak = 0;
        }

        const rawAnchor: Point2D = clampToVisibleEdge({
          x: rawW.x,
          y: rawW.y - Math.max(0.025, p.shoulderWidth * 0.14),
        });
        let rawAngle = 0;
        if (pair.elbow) {
          const dx = rawW.x - pair.elbow.x;
          const dy = rawW.y - pair.elbow.y;
          rawAngle = Math.max(-0.75, Math.min(0.75, (Math.atan2(dy, dx) + Math.PI / 2) * 0.72));
        }

        const prev = this.getOrCreateRecord(
          key,
          p.personIndex,
          slotSide,
          rawW,
          rawAnchor,
          rawAngle,
          opts.mappingMode,
          yearIsLeft,
          nowMs,
        );
        prev.seenStreak = isNewPose ? 1 : Math.min(20, prev.seenStreak + 1);
        const isConfirmedPerson = Boolean(pair.shoulder);
        if (!isConfirmedPerson && prev.seenStreak < 2) continue;

        const w = prev.wristFilter.filter(rawW, nowMs);
        const anchor = prev.anchorFilter.filter(rawAnchor, nowMs);
        const angle = prev.angleFilter.filter(rawAngle, nowMs);

        const rawVx = (w.x - prev.wrist.x) / dtSec;
        const rawVy = (w.y - prev.wrist.y) / dtSec;
        const safeRawVx = Number.isFinite(rawVx) ? rawVx : 0;
        const safeRawVy = Number.isFinite(rawVy) ? rawVy : 0;
        const prevVx = Number.isFinite(prev.vx) ? prev.vx : 0;
        const prevVy = Number.isFinite(prev.vy) ? prev.vy : 0;
        const vx = prevVx * 0.35 + Math.max(-4.5, Math.min(4.5, safeRawVx)) * 0.65;
        const vy = prevVy * 0.35 + Math.max(-5.5, Math.min(5.5, safeRawVy)) * 0.65;

        const raised =
          isWristRaisedNormalized(
            pair.shoulder,
            pair.elbow,
            w,
            p.shoulderWidth,
            prev.raised,
            activeFraming,
            Math.abs(vy),
          ) ||
          (isMultiScene && w.y < 0.88);
        const movingFast = Math.abs(vy) > 0.3;
        if (!raised && !movingFast) continue;

        const label = sideToLabel(slotSide, opts.mappingMode, yearIsLeft);
        prev.wrist = w;
        prev.anchor = anchor;
        prev.angle = angle;
        prev.vx = vx;
        prev.vy = vy;
        prev.lastSeenMs = nowMs;
        prev.raised = raised || movingFast;
        prev.label = label;
        prev.slotSide = slotSide;
        prev.personIndex = p.personIndex;
        activeHandIds.add(key);
        usedScreenSlots.add(key);

        hands.push({
          id: key,
          personIndex: p.personIndex,
          anatomicalSide: slotSide,
          label,
          anchor,
          wrist: w,
          angle,
          raised: prev.raised,
          confidence: 0.72,
          vx,
          vy,
          timestamp: nowMs,
        });
      }
    }

    // 4) 护栏内短时平滑惯性延续（普通 320ms / 边缘 420ms，严格锁定在所属人体同侧半区）
    const seenCoastingKeys = this.reuseCoastingKeys;
    const seenCoastingLabels = this.reuseCoastingLabels;
    seenCoastingKeys.clear();
    seenCoastingLabels.clear();
    for (let i = 0; i < hands.length; i++) {
      seenCoastingKeys.add(hands[i].id);
      seenCoastingLabels.add(hands[i].label);
    }

    const singleLockDuringCoast = opts.maxPeople === 1 || corridors.length === 1;
    for (const [k, rec] of this.prevHands.entries()) {
      if (activeHandIds.has(k) || seenCoastingKeys.has(k)) continue;
      // 若附近 0.075 范围内已有本帧新检测到的真实手掌，不再重复延续旧槽
      let coveredByActive = false;
      for (let i = 0; i < hands.length; i++) {
        if (pointDist(hands[i].anchor, rec.anchor) < 0.075 || pointDist(hands[i].wrist, rec.wrist) < 0.075) {
          coveredByActive = true;
          break;
        }
      }
      if (coveredByActive) continue;

      const ageMs = nowMs - rec.lastSeenMs;
      const isNearEdge =
        rec.anchor.x < 0.13 || rec.anchor.x > 0.87 || rec.anchor.y < 0.14 || rec.anchor.y > 0.84;
      const hasRecentMotion = !isMultiScene && nowMs - rec.lastMotionHitMs <= 160;
      const maxCoastMs = hasRecentMotion
        ? MOTION_ASSIST_COASTING_MAX_MS
        : isNearEdge
          ? EDGE_COASTING_MAX_MS
          : COASTING_MAX_MS;

      if (ageMs <= maxCoastMs && rec.raised && rec.seenStreak >= 2) {
        const lbl = sideToLabel(rec.slotSide, opts.mappingMode, yearIsLeft);
        if (singleLockDuringCoast && seenCoastingLabels.has(lbl)) continue;

        const corr = corridorById.get(rec.personIndex);
        // 多人场景下必须有有效人物护栏，避免已离场人物幽灵滞留
        if (isMultiScene && !corr) continue;

        // 修复：使用单帧 dtStep 做逐帧递增预测与测速，避免除累计 dtCoast 导致速度刹停
        const dtStep = Math.min(0.06, Math.max(0.016, dtSec));
        const decay = Math.max(0.26, 1 - ageMs / maxCoastMs);
        let predAnchor = predictPointWithDamping(rec.anchor, rec.vx, rec.vy, dtStep, 9, true);
        let predWrist = predictPointWithDamping(rec.wrist, rec.vx, rec.vy, dtStep, 9, true);
        let predVx = rec.vx * decay;
        let predVy = rec.vy * decay;

        const ownerCx = corr?.cx ?? 0.5;
        const ownerSw = corr?.shoulderWidth ?? 0.22;
        const isLeftSlot = rec.slotSide === 'Left';
        const minX =
          isMultiScene && corr
            ? isLeftSlot
              ? corr.minX
              : Math.max(corr.minX, corr.cx - 0.03)
            : isLeftSlot
              ? -0.06
              : Math.max(-0.06, ownerCx - 0.04);
        const maxX =
          isMultiScene && corr
            ? isLeftSlot
              ? Math.min(corr.maxX, corr.cx + 0.03)
              : corr.maxX
            : isLeftSlot
              ? Math.min(1.06, ownerCx + 0.04)
              : 1.06;

        predAnchor.x = Math.max(minX, Math.min(maxX, predAnchor.x));
        predWrist.x = Math.max(minX, Math.min(maxX, predWrist.x));

        const roiRx = isMultiScene ? Math.min(0.08, ownerSw * 0.4) : 0.14;
        const roiRy = isMultiScene ? 0.28 : 0.48;
        const mc = this.motion.findMotionCentroid(
          predAnchor,
          roiRx,
          roiRy,
          Math.max(0, minX),
          Math.min(1, maxX),
          true,
          rec.vy,
        );
        if (mc && mc.energy > 0.12 && Number.isFinite(mc.point.x) && Number.isFinite(mc.point.y)) {
          const prevY = rec.anchor.y;
          const prevX = rec.anchor.x;
          const pullY = Math.min(0.95, 0.62 + mc.energy * 0.35);
          const pullX = Math.min(0.24, 0.08 + mc.energy * 0.16);
          const nextX = Math.max(minX, Math.min(maxX, predAnchor.x + (mc.point.x - predAnchor.x) * pullX));
          const nextY = predAnchor.y + (mc.point.y - predAnchor.y) * pullY;
          predVx = Math.max(-4.5, Math.min(4.5, (nextX - prevX) / dtStep));
          predVy = Math.max(-7.5, Math.min(7.5, (nextY - prevY) / dtStep));
          if (!Number.isFinite(predVx)) predVx = 0;
          if (!Number.isFinite(predVy)) predVy = 0;
          predAnchor = { x: nextX, y: nextY };
          predWrist = { x: nextX, y: nextY };
          if (mc.energy > 0.14) {
            rec.lastMotionHitMs = nowMs;
          }
          // 同步推进 One-Euro 滤波器状态，确保模型恢复检出时不会把贴纸往回拉
          rec.anchorFilter.filter(predAnchor, nowMs);
          rec.wristFilter.filter(predWrist, nowMs);
          rec.anchor = predAnchor;
          rec.wrist = predWrist;
          rec.vx = predVx;
          rec.vy = predVy;
        } else {
          rec.anchor = predAnchor;
          rec.wrist = predWrist;
          rec.vx = predVx;
          rec.vy = predVy;
        }

        seenCoastingKeys.add(k);
        seenCoastingLabels.add(lbl);
        hands.push({
          id: k,
          personIndex: rec.personIndex,
          anatomicalSide: rec.slotSide,
          label: lbl,
          anchor: predAnchor,
          wrist: predWrist,
          angle: rec.angle,
          raised: true,
          confidence: mc && mc.energy > 0.16 ? 0.6 : 0.36 * decay,
          vx: predVx,
          vy: predVy,
          timestamp: nowMs,
        });
      } else if (ageMs > 900) {
        this.prevHands.delete(k);
      }
    }

    // 5) 轻量终极防重影去重（绝不调用强行重排重写 id 或 personIndex！）
    const enforceSinglePair = opts.maxPeople === 1 || (corridors.length === 1 && hands.length <= 3);
    const finalHands = dedupeHandsSpatial(hands, enforceSinglePair ? 0.12 : 0.085, enforceSinglePair);

    const uniqueHandPeople = new Set<number>();
    for (const h of finalHands) uniqueHandPeople.add(h.personIndex);
    const effectivePeople = Math.max(corridors.length, uniqueHandPeople.size);

    this.statusText =
      effectivePeople > 0
        ? `识别中 · ${effectivePeople} 人 · ${finalHands.length} 只手`
        : finalHands.length > 0
          ? `识别中 · ${finalHands.length} 只手`
          : '请入镜并举起你的双手';

    const frame: TrackingFrame = {
      source: 'camera',
      persons,
      hands: finalHands,
      timestamp: nowMs,
      fps: this.smoothFps,
      status: this.statusText,
      framing: activeFraming,
    };
    this.lastFrame = frame;
    return frame;
  }

  private getOrCreateRecord(
    id: string,
    personIndex: number,
    slotSide: 'Left' | 'Right',
    wrist: Point2D,
    anchor: Point2D,
    angle: number,
    mappingMode: MappingMode,
    yearIsLeft: boolean,
    nowMs: number,
  ): PrevHandRecord {
    let rec = this.prevHands.get(id);
    if (!rec) {
      rec = {
        wrist,
        anchor,
        angle,
        vx: 0,
        vy: 0,
        lastSeenMs: nowMs,
        lastMotionHitMs: 0,
        seenStreak: 0,
        outlierStreak: 0,
        raised: false,
        label: sideToLabel(slotSide, mappingMode, yearIsLeft),
        slotSide,
        personIndex,
        wristFilter: new OneEuroFilter2D(0.95, 0.08, 3.2, 0.85, 1.5),
        anchorFilter: new OneEuroFilter2D(0.85, 0.07, 3.0, 0.82, 1.5),
        angleFilter: new OneEuroFilter1D(2.2, 0.2, 1.2),
        sideVoter: new SideVoter(5),
      };
      this.prevHands.set(id, rec);
    }
    return rec;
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
    this.trackedPersons = [];
    this.nextPersonIdRef.value = 0;
    this.lastCorridors = [];
    this.virtualCandidateStreaks = [];
    this.cachedPoseResult = { landmarks: [] };
    this.lastPoseDetectMs = 0;
    this.lastInferTsMs = 0;
    this.inferTick = 0;
    this.adaptiveIntervalBoostMs = 0;
    this.motion.reset();
    this.lastFrame = null;
    this.lastVideoTime = -1;
  }
}
