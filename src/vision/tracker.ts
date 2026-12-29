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
  clampToVisibleEdge,
  dedupeHandsSpatial,
  detectFramingMode,
  groupHandsByHorizontalPairs,
  isOutlierJump,
  isValidHandGeometry,
  isWristRaisedNormalized,
  matchHandsToPoses,
  pointDist,
  predictPointWithDamping,
  screenSideToLabel,
  type HandDetectionCandidate,
  type TrackedPersonCenter,
} from './trackingMath.ts';

const WASM_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm';
const POSE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';
const HAND_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

// 平衡拒识、低光照抗模糊、三人 6 手检出率与流畅度
const MIN_POSE_VISIBILITY = 0.2;
const COASTING_MAX_MS = 280;
const EDGE_COASTING_MAX_MS = 400; // 手刚甩出画框边缘时给予更长平滑保持窗口，不突然消失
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
  private cachedPoseResult: { landmarks?: NormalizedLandmark[][] } = { landmarks: [] };
  private inferCanvas: HTMLCanvasElement | null = null;
  private inferCtx: CanvasRenderingContext2D | null = null;
  private inferTick = 0;
  private adaptiveIntervalBoostMs = 0;
  private smoothFps = 0;

  // 复用临时集合，消除每帧 GC 分配开销
  private reusePrevWristByKey = new Map<string, Point2D>();
  private reuseMatchedPoseKeys = new Set<string>();
  private reuseActiveHandIds = new Set<string>();
  private reuseUsedSlots = new Set<string>();
  private reuseCoastingKeys = new Set<string>();
  private reuseCoastingLabels = new Set<HandLabel>();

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
    const needsLowLightBoost = avgLuma < 105;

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

    // 低光照自动提亮增对比（仅作用于喂给模型的离屏小画布，屏幕原画质保持不变！）
    if (needsLowLightBoost) {
      const darkness = Math.min(1, (105 - avgLuma) / 65);
      const bright = (1.14 + darkness * 0.42).toFixed(2);
      const contrast = (1.1 + darkness * 0.2).toFixed(2);
      this.inferCtx.filter = `brightness(${bright}) contrast(${contrast})`;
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

    // 每帧更新超轻量低分辨率帧差图（<0.3ms），供高速挥舞残影磁铁吸附
    this.motion.update(video, opts.mirror);

    // 渲染中间帧（两次模型推理之间）：
    // 先用帧差运动质心校正高速挥舞的手（若能量强），否则用带阻尼前向预测（<=48ms）
    const baseInterval = opts.minDetectIntervalMs ?? 32;
    const minInterval = Math.min(85, baseInterval + this.adaptiveIntervalBoostMs);
    if (
      this.lastFrame &&
      (video.currentTime === this.lastVideoTime || nowMs - this.lastDetectMs < minInterval)
    ) {
      const leadSec = Math.min(0.048, Math.max(0, (nowMs - this.lastDetectMs) / 1000));
      if (leadSec > 0.002 && this.lastFrame.hands.length > 0) {
        const predictedHands = this.lastFrame.hands.map((h) => {
          const predAnchor = predictPointWithDamping(h.anchor, h.vx ?? 0, h.vy, leadSec, 10);
          const predWrist = predictPointWithDamping(h.wrist, h.vx ?? 0, h.vy, leadSec, 10);
          // 高速挥舞时优先吸向真实帧差运动像素质心（以该手所在人体的真实中心为准，支持左右横跳！）
          if (Math.abs(h.vy) > 0.65) {
            const owner = this.lastFrame?.persons.find((p) => p.personIndex === h.personIndex);
            const ownerCx =
              owner?.leftShoulder && owner?.rightShoulder
                ? (owner.leftShoulder.x + owner.rightShoulder.x) * 0.5
                : owner?.nose?.x ?? 0.5;
            const isMulti = (this.lastFrame?.persons.length ?? 0) >= 2;
            const isLeftSlot = h.anatomicalSide === 'Left';
            const radiusX = isMulti ? 0.08 : 0.12;
            const radiusY = isMulti ? 0.26 : 0.32;
            const minX = isMulti
              ? Math.max(0, predAnchor.x - radiusX)
              : isLeftSlot
                ? 0
                : Math.max(0, ownerCx - 0.04);
            const maxX = isMulti
              ? Math.min(1, predAnchor.x + radiusX)
              : isLeftSlot
                ? Math.min(1, ownerCx + 0.04)
                : 1;
            const mc = this.motion.findMotionCentroid(predAnchor, radiusX, radiusY, minX, maxX, true);
            if (mc && mc.energy > 0.14) {
              // 上下优先：垂直方向强磁铁紧跟，水平方向柔和防飘
              const blendY = Math.min(0.84, 0.45 + mc.energy * 0.4);
              const blendX = Math.min(0.28, 0.12 + mc.energy * 0.16);
              return {
                ...h,
                anchor: {
                  x: predAnchor.x + (mc.point.x - predAnchor.x) * blendX,
                  y: predAnchor.y + (mc.point.y - predAnchor.y) * blendY,
                },
                wrist: {
                  x: predWrist.x + (mc.point.x - predWrist.x) * blendX,
                  y: predWrist.y + (mc.point.y - predWrist.y) * blendY,
                },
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

    const dtSec =
      this.lastDetectMs > 0
        ? Math.min(0.15, Math.max(0.008, (nowMs - this.lastDetectMs) / 1000))
        : 1 / 30;
    this.lastDetectMs = nowMs;
    const instantFps = 1 / dtSec;
    this.smoothFps = this.smoothFps > 0 ? this.smoothFps * 0.85 + instantFps * 0.15 : instantFps;

    const priority = opts.priority ?? 'fps';
    let poseResult = this.cachedPoseResult;
    let handResult;
    const inferStartMs = performance.now();
    try {
      const inferInput = this.prepareInferInput(video, priority);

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
        !this.cachedPoseResult.landmarks ||
        this.cachedPoseResult.landmarks.length === 0 ||
        this.inferTick % poseStride === 0 ||
        nowMs - this.lastPoseDetectMs >= (priority === 'quality' ? 40 : 140);

      if (shouldRunPose) {
        poseResult = this.poseLandmarker.detectForVideo(inferInput, nowMs);
        this.cachedPoseResult = poseResult;
        this.lastPoseDetectMs = nowMs;
      }

      handResult = this.handLandmarker.detectForVideo(inferInput, nowMs);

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

    // 1) 解析人体姿态 + 过滤背景幽灵假人（必须有清晰双肩且肩宽合理）
    const rawPoses = (poseResult.landmarks ?? []).filter((lmList) => {
      const ls = lmList[11];
      const rs = lmList[12];
      if (!ls || !rs) return false;
      const lsVis = typeof ls.visibility === 'number' ? ls.visibility : 1;
      const rsVis = typeof rs.visibility === 'number' ? rs.visibility : 1;
      if (lsVis < 0.35 && rsVis < 0.35) return false;
      const sw = Math.hypot(ls.x - rs.x, ls.y - rs.y);
      return sw >= 0.06 && sw <= 0.95;
    });
    // 若用户显式限定 1 人模式，只保留肩宽最大（离镜头最近的主角）那 1 人
    const filteredPoses =
      opts.maxPeople === 1 && rawPoses.length > 1
        ? [
            [...rawPoses].sort((a, b) => {
              const swA = Math.hypot(a[11].x - a[12].x, a[11].y - a[12].y);
              const swB = Math.hypot(b[11].x - b[12].x, b[11].y - b[12].y);
              return swB - swA;
            })[0],
          ]
        : rawPoses;

    const centers: Point2D[] = filteredPoses.map((lmList) => {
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

    const { assignedIds, updatedTracked } = assignStablePersonIds(
      centers,
      this.trackedPersons,
      nowMs,
      this.nextPersonIdRef,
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

    // 2) 解析并做几何拒识过滤（剔除过小/过大/比例异常的背景误检假手）
    const detectedHands = handResult.landmarks ?? [];
    const handednessArr = handResult.handedness ?? [];
    const yearIsLeft = opts.yearIsLeft ?? true;

    const candidates: HandDetectionCandidate[] = [];
    const mappedHandPts: Array<Point2D[] | null> = new Array(detectedHands.length).fill(null);

    for (let i = 0; i < detectedHands.length; i++) {
      const lmRaw = detectedHands[i];
      if (!lmRaw || lmRaw.length < 18) continue;
      const pts = lmRaw.map((lm) => mapPoint(lm, opts.mirror));
      // 几何拒识：过滤羽绒服褶皱、脸颊反光、边框残影等假手
      if (!isValidHandGeometry(pts)) continue;

      const score = handednessArr[i]?.[0]?.score ?? 0.5;
      if (score < 0.36) continue;

      mappedHandPts[i] = pts;
      // 屏幕空间优先：画面左侧为 'Left'，画面右侧为 'Right'
      const bodyCenterX =
        persons[0]?.leftShoulder && persons[0]?.rightShoulder
          ? (persons[0].leftShoulder.x + persons[0].rightShoulder.x) * 0.5
          : persons[0]?.nose?.x ?? 0.5;
      const screenSide: 'Left' | 'Right' = pts[0].x < bodyCenterX ? 'Left' : 'Right';
      candidates.push({
        index: i,
        wrist: pts[0],
        hintSide: screenSide,
        hintScore: score,
      });
    }

    // 2b) 严格按「屏幕左右」分配 slot（复用临时 Set/Map 零每帧 GC）
    const prevWristByKey = this.reusePrevWristByKey;
    prevWristByKey.clear();
    for (const [k, rec] of this.prevHands.entries()) {
      if (nowMs - rec.lastSeenMs < 420) {
        prevWristByKey.set(k, rec.wrist);
      }
    }

    // 仅在非 hands-only 且有人体骨架时用二分匹配绑定人手，并按屏幕 X 决定 6/7 标签
    const poseForMatch: PersonPose[] =
      activeFraming === 'hands-only'
        ? []
        : persons.map((p) => {
            const lw = p.leftWrist;
            const rw = p.rightWrist;
            if (lw && rw && lw.x > rw.x) {
              return { ...p, leftWrist: rw, rightWrist: lw };
            }
            return p;
          });

    const matches = matchHandsToPoses(candidates, poseForMatch, prevWristByKey);
    const matchByHandIdx = new Map(matches.map((m) => [m.handIndex, m]));
    const matchedPoseKeys = this.reuseMatchedPoseKeys;
    const activeHandIds = this.reuseActiveHandIds;
    const usedScreenSlots = this.reuseUsedSlots;
    matchedPoseKeys.clear();
    activeHandIds.clear();
    usedScreenSlots.clear();
    const hands: HandState[] = [];

    for (const cand of candidates) {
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

      const match = matchByHandIdx.get(cand.index);
      let personIndex = 0;
      let slotSide: 'Left' | 'Right';
      let person: PersonPose | undefined;
      let id: string;

      if (match) {
        personIndex = match.personIndex;
        person = persons.find((p) => p.personIndex === personIndex);
        const cx =
          person?.leftShoulder && person?.rightShoulder
            ? (person.leftShoulder.x + person.rightShoulder.x) * 0.5
            : person?.nose?.x ?? 0.5;
        slotSide = rawWrist.x < cx ? 'Left' : 'Right';
        id = `p${personIndex}-${slotSide}`;
        matchedPoseKeys.add(id);
      } else if (opts.maxPeople === 1) {
        // 用户显式锁定 1 人：归入主人物的左右槽位，严禁多长 6/7
        person = persons[0];
        personIndex = person?.personIndex ?? 0;
        const cx =
          person?.leftShoulder && person?.rightShoulder
            ? (person.leftShoulder.x + person.rightShoulder.x) * 0.5
            : person?.nose?.x ?? 0.5;
        slotSide = rawWrist.x < cx ? 'Left' : 'Right';
        id = `p${personIndex}-${slotSide}`;
      } else {
        // 多人/不限模式：未被 Pose 匹配到的手掌绝不塞进 persons[0] 被误杀！
        // 按横向位置分桶（每 0.16 屏宽一个稳定槽），三人 6 只手各归各位互不误删！
        const bucket = Math.max(0, Math.min(5, Math.floor(rawWrist.x * 6)));
        personIndex = Math.floor(bucket / 2);
        slotSide = bucket % 2 === 0 ? 'Left' : 'Right';
        id = `b${bucket}-${slotSide}`;
      }

      if (usedScreenSlots.has(id)) continue;
      usedScreenSlots.add(id);

      const existing = this.prevHands.get(id);
      const isNewHand = !existing || nowMs - existing.lastSeenMs > 420;

      // 异常跳变拒识门控：非新出现的手单帧瞬移过大时，需连续 2 帧确认才接受（消灭乱飞）
      if (!isNewHand && existing && isOutlierJump(existing.wrist, rawWrist, dtSec, 3.2)) {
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

      const prev = this.getOrCreateRecord(id, personIndex, slotSide, rawWrist, rawAnchor, rawAngle, opts.mappingMode, yearIsLeft, nowMs);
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
      const confirmed = prev.seenStreak >= 2 || cand.hintScore >= 0.7;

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

    // 3) 补充仅被 PoseLandmarker 捕捉到但 HandLandmarker 暂时漏检的举起手臂（严格按屏幕左右归属）
    for (const p of persons) {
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

        const slotSide: 'Left' | 'Right' = rawW.x < cx ? 'Left' : 'Right';
        const key = `p${p.personIndex}-${slotSide}`;
        if (matchedPoseKeys.has(key) || activeHandIds.has(key) || usedScreenSlots.has(key)) continue;

        const existing = this.prevHands.get(key);
        const isNewPose = !existing || nowMs - existing.lastSeenMs > 420;
        if (!isNewPose && existing && isOutlierJump(existing.wrist, rawW, dtSec, 3.2)) {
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
        // 已确认真实人体的双手槽位立即接力补齐（三人 6 只手不再因 1 帧漏手而闪烁！）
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
          (persons.length >= 2 && w.y < 0.88); // 多人聚会场景下只要手臂处于中上半身活跃区即补齐 6 只手！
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

    // 仅当用户显式锁定「1 人」时才强制全局最多 1 对 6/7！
    // 绝不因 PoseLandmarker 暂时漏检 1 个人就把 HandLandmarker 检出的 6 只真手砍掉！
    const enforceSinglePair = opts.maxPeople === 1;
    const isMultiScene = persons.length >= 2;
    const seenCoastingKeys = this.reuseCoastingKeys;
    const seenCoastingLabels = this.reuseCoastingLabels;
    seenCoastingKeys.clear();
    seenCoastingLabels.clear();
    for (let i = 0; i < hands.length; i++) {
      seenCoastingKeys.add(hands[i].id);
      seenCoastingLabels.add(hands[i].label);
    }
    for (const [k, rec] of this.prevHands.entries()) {
      if (activeHandIds.has(k) || seenCoastingKeys.has(k)) continue;
      // 若附近 0.10 范围内已有本帧新检测到的真实手掌，不再重复延续旧桶避免出现第 4 个幽灵人
      let coveredByActive = false;
      for (let i = 0; i < hands.length; i++) {
        if (pointDist(hands[i].anchor, rec.anchor) < 0.1 || pointDist(hands[i].wrist, rec.wrist) < 0.1) {
          coveredByActive = true;
          break;
        }
      }
      if (coveredByActive) continue;
      const ageMs = nowMs - rec.lastSeenMs;
      // 手在画面边缘（刚甩出画外）时使用更长的保持窗口，避免 6/7 在边缘一闪一闪
      const isNearEdge =
        rec.anchor.x < 0.13 || rec.anchor.x > 0.87 || rec.anchor.y < 0.14 || rec.anchor.y > 0.84;
      const maxCoastMs = isNearEdge ? EDGE_COASTING_MAX_MS : COASTING_MAX_MS;
      if (ageMs <= maxCoastMs && rec.raised && rec.seenStreak >= 2) {
        const lbl = sideToLabel(rec.slotSide, opts.mappingMode, yearIsLeft);
        if (enforceSinglePair && seenCoastingLabels.has(lbl)) continue;

        const dtCoast = ageMs / 1000;
        const decay = Math.max(0.22, 1 - ageMs / maxCoastMs);
        let predAnchor = predictPointWithDamping(rec.anchor, rec.vx, rec.vy, dtCoast, 9, true);
        let predWrist = predictPointWithDamping(rec.wrist, rec.vx, rec.vy, dtCoast, 9, true);
        let predVx = rec.vx * decay;
        let predVy = rec.vy * decay;

        // 个人水平护栏：严格锁定在所属人体肩膀范围内，绝不跨人乱飘！
        const owner = persons.find((p) => p.personIndex === rec.personIndex);
        const ownerCx =
          owner?.leftShoulder && owner?.rightShoulder
            ? (owner.leftShoulder.x + owner.rightShoulder.x) * 0.5
            : owner?.nose?.x ?? 0.5;
        const ownerSw = owner?.shoulderWidth ?? 0.22;
        const isLeftSlot = rec.slotSide === 'Left';
        const roiRx = isMultiScene ? Math.min(0.085, ownerSw * 0.42) : 0.14;
        const roiRy = isMultiScene ? 0.28 : 0.34;
        const minX = enforceSinglePair
          ? isLeftSlot
            ? 0
            : Math.max(0, ownerCx - 0.04)
          : Math.max(0, ownerCx - ownerSw * 0.92);
        const maxX = enforceSinglePair
          ? isLeftSlot
            ? Math.min(1, ownerCx + 0.04)
            : 1
          : Math.min(1, ownerCx + ownerSw * 0.92);
        const mc = this.motion.findMotionCentroid(predAnchor, roiRx, roiRy, minX, maxX, true);
        if (mc && mc.energy > 0.12 && Number.isFinite(mc.point.x) && Number.isFinite(mc.point.y)) {
          const pullY = Math.min(0.9, 0.52 + mc.energy * 0.4);
          const pullX = Math.min(0.28, 0.1 + mc.energy * 0.18);
          const nextX = Math.max(minX, Math.min(maxX, predAnchor.x + (mc.point.x - predAnchor.x) * pullX));
          const nextY = predAnchor.y + (mc.point.y - predAnchor.y) * pullY;
          const denom = Math.max(0.016, Number.isFinite(dtCoast) ? dtCoast : 0.033);
          predVx = Math.max(-4.5, Math.min(4.5, (nextX - rec.anchor.x) / denom));
          predVy = Math.max(-5.5, Math.min(5.5, (nextY - rec.anchor.y) / denom));
          if (!Number.isFinite(predVx)) predVx = 0;
          if (!Number.isFinite(predVy)) predVy = 0;
          predAnchor = { x: nextX, y: nextY };
          predWrist = { x: nextX, y: nextY };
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
          confidence: mc && mc.energy > 0.18 ? 0.58 : 0.36 * decay,
          vx: predVx,
          vy: predVy,
          timestamp: nowMs,
        });
      } else if (ageMs > 900) {
        this.prevHands.delete(k);
      }
    }

    // 5) 最终全局去重：
    //    - 单人锁定：强 Spatial NMS + 严格最多 1 个 6 / 1 个 7
    //    - 多人/不限且检测到 >= 3 只手：按横向 X 坐标两两配对（稳稳呈现 [6][7] [6][7] [6][7]，绝不误杀！）
    const finalHands = enforceSinglePair
      ? dedupeHandsSpatial(hands, 0.13, true)
      : hands.length >= 3
        ? groupHandsByHorizontalPairs(hands, opts.mappingMode, yearIsLeft, 0.095)
        : dedupeHandsSpatial(hands, 0.1, false);

    const effectivePeople =
      persons.length > 0
        ? Math.max(persons.length, Math.ceil(finalHands.length / 2))
        : Math.ceil(finalHands.length / 2);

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
        seenStreak: 0,
        outlierStreak: 0,
        raised: false,
        label: sideToLabel(slotSide, mappingMode, yearIsLeft),
        slotSide,
        personIndex,
        wristFilter: new OneEuroFilter2D(0.95, 0.08, 2.8, 0.56, 1.5),
        anchorFilter: new OneEuroFilter2D(0.85, 0.07, 2.6, 0.52, 1.4),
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
    this.cachedPoseResult = { landmarks: [] };
    this.lastPoseDetectMs = 0;
    this.inferTick = 0;
    this.adaptiveIntervalBoostMs = 0;
    this.motion.reset();
    this.lastFrame = null;
    this.lastVideoTime = -1;
  }
}
