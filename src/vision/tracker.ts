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
  TrackingEngineMode,
  TrackingFrame,
} from '../types.ts';
import {
  applyRoiEdgeSharpenRGBA,
  computeRoiCropBox,
  mapRoiPointToNormalized,
} from './lowLightEnhance.ts';
import {
  associateByteTrack,
  buildYoloxPersonCorridors,
  type ByteTrackSnapshot,
  type YoloxPersonCorridor,
} from './byteTrack.ts';
import { MotionTracker } from './motionTracker.ts';
import {
  OnnxHandDetector,
  type OnnxBodyBox,
  type OnnxHandBox,
} from './onnxHandDetector.ts';
import { PatchTracker } from './patchTracker.ts';
import { SkinColorModel } from './skinModel.ts';
import {
  HandKalman2D,
  OneEuroFilter1D,
  OneEuroFilter2D,
  SideVoter,
  StaticClutterSuppressor,
  applyLowSpeedDeadzone,
  assignStablePersonIds,
  associateHandsToCorridors,
  associateHandsWithoutPose,
  canPassFaceGate,
  clampToVisibleEdge,
  computeHandLandmarkAnchor,
  computeOnnxBoxAnchor,
  computePersonCorridors,
  computePoseFaceBox,
  computePosePalmAnchor,
  dedupeHandsSpatial,
  dedupeRawHandCandidates,
  detectFramingMode,
  isActiveForegroundPerson,
  isOutlierJump,
  isPointInFaceExclusionZone,
  isValidHandGeometry,
  isValidOnnxHandBox,
  isWristRaisedNormalized,
  pointDist,
  predictPointWithDamping,
  screenSideToLabel,
  shouldAllowOnnxBoxWithoutPerson,
  synthesizeVirtualPersonsFromUnmatchedHands,
  type FaceExclusionBox,
  type HandDetectionCandidate,
  type PersonCorridor,
  type SlotTrackSnapshot,
  type TrackedPersonCenter,
} from './trackingMath.ts';

const WASM_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm';
const POSE_MODEL_FULL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task';
const POSE_MODEL_LITE_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';
const HAND_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

// 平衡拒识、暗光运动模糊、全向手、单人连贯性、三人 6 手零串联与流畅度
const MIN_POSE_VISIBILITY = 0.2;
const COASTING_MAX_MS = 180;
const EDGE_COASTING_MAX_MS = 240; // 手刚甩出画框边缘时短时平滑保持，不长时间悬空幽灵
const MOTION_ASSIST_COASTING_MAX_MS = 360; // 仅高速运动模糊时接力（speed >= 0.75）
const UNLIMITED_MAX_POSES = 5;
const UNLIMITED_MAX_HANDS = 10;
const INFER_DIM_SINGLE_FAST = 384; // 实时帧耗过高时回退尺寸
const INFER_DIM_SINGLE = 416; // 单人精追默认推理尺寸（平衡暗光侧手与 >=30 FPS）
const ROI_SIZE = 160; // 单人局部 ROI 放大精检小画布边长（较 192 像素量降 31%）

interface PrevHandRecord {
  wrist: Point2D;
  anchor: Point2D;
  angle: number;
  vx: number;
  vy: number;
  lastSeenMs: number;
  lastMotionHitMs: number;
  lastFlowHitMs: number;
  lastBox?: { x1: number; y1: number; x2: number; y2: number };
  seenStreak: number;
  outlierStreak: number;
  everLockedOutsideFace: boolean;
  faceDwellMs: number;
  raised: boolean;
  label: HandLabel;
  slotSide: 'Left' | 'Right';
  personIndex: number;
  lastSource: 'hand' | 'roi' | 'onnx' | 'pose' | 'coast';
  sourceOffsetX: number;
  sourceOffsetY: number;
  wristFilter: OneEuroFilter2D;
  anchorFilter: OneEuroFilter2D;
  yoloxEuroFilter: OneEuroFilter2D;
  angleFilter: OneEuroFilter1D;
  kalman: HandKalman2D;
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
  /** 设备自适应推理输入边长上限（桌面 416 / 手机 320） */
  inferMaxDim?: number;
  /** 是否启用后台 ONNX 全向手检测（手机省电模式可关闭） */
  enableOnnx?: boolean;
  /** ONNX 异步检测最小间隔（毫秒） */
  onnxIntervalMs?: number;
  /** 是否启用单人局部 ROI 放大补检（手机省电模式可关闭） */
  enableRoiRescue?: boolean;
  /** 识别引擎模式：yolox-primary（默认主干，快）或 mediapipe-hybrid */
  engineMode?: TrackingEngineMode;
  /** 是否开启荧光骨架显示（yolox-primary 模式下仅开启时才跑 PoseLandmarker Full） */
  showSkeleton?: boolean;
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
  private roiHandLandmarker: HandLandmarker | null = null;
  private ready = false;
  private loading = false;
  private statusText = '等待启动摄像头与视觉模型';
  private maxPeople = 1; // 默认单人精追；0 代表不限（自适应多人）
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
  private flushCanvas: HTMLCanvasElement | null = null;
  private roiCanvas: HTMLCanvasElement | null = null;
  private roiCtx: CanvasRenderingContext2D | null = null;
  private inferTick = 0;
  private lastInferCostMs = 12;
  private roiRescueHits = 0;
  private posePalmHits = 0;
  private onnxHandHits = 0;
  private faceRejectedCount = 0;
  private skinRejectedCount = 0;
  private clutterRejectedCount = 0;
  private roiTurnToggle = 0;
  private lastRoiRescueMs = 0;
  private adaptiveIntervalBoostMs = 0;
  private smoothFps = 0;
  private onnx = new OnnxHandDetector();
  private skinModel = new SkinColorModel();
  private clutterSuppressor = new StaticClutterSuppressor();
  private patchTracker = new PatchTracker();
  private lastConsumedOnnxSeq = -1;
  private opticalFlowHits = 0;
  private staticFlowGatedHits = 0;
  private byteTrackLowHits = 0;
  private lastYoloxBodyCount = 0;
  private lastYoloxDetectMs = 0;
  private cachedBodyBoxes: OnnxBodyBox[] = [];
  private cachedBodyBoxesMs = -1;
  private cachedFaceRegions: FaceExclusionBox[] = [];
  private cachedFaceRegionsMs = -1;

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

  /** 切换视频或循环重播时重置历史轨迹与人物护栏；循环重播时可保留累计诊断计数 */
  resetTrackingState(clearDiagnostics = true): void {
    this.prevHands.clear();
    this.trackedPersons = [];
    this.nextPersonIdRef.value = 0;
    this.lastCorridors = [];
    this.virtualCandidateStreaks = [];
    this.cachedPoseResult = { landmarks: [] };
    this.lastPoseDetectMs = 0;
    this.lastVideoTime = -1;
    this.lastDetectMs = 0;
    this.lastRoiRescueMs = 0;
    this.lastFrame = null;
    if (clearDiagnostics) {
      this.roiRescueHits = 0;
      this.posePalmHits = 0;
      this.onnxHandHits = 0;
      this.faceRejectedCount = 0;
      this.skinRejectedCount = 0;
      this.clutterRejectedCount = 0;
      this.opticalFlowHits = 0;
      this.staticFlowGatedHits = 0;
      this.byteTrackLowHits = 0;
      this.lastYoloxBodyCount = 0;
      this.lastFraming = 'standing';
      this.pendingFraming = 'standing';
      this.framingStableCount = 0;
      this.flushMediaPipeTrackers();
    }
    this.skinModel.reset();
    this.clutterSuppressor.reset();
    this.patchTracker.reset();
    this.lastConsumedOnnxSeq = -1;
    this.lastYoloxDetectMs = 0;
    this.cachedBodyBoxes = [];
    this.cachedBodyBoxesMs = -1;
    this.cachedFaceRegions = [];
    this.cachedFaceRegionsMs = -1;
    this.onnx.reset();
    this.motion.reset();
  }

  /**
   * 喂 1 帧 64×64 纯黑图强制 MediaPipe VIDEO 内部图丢弃旧视频的 ROI 跟踪框，
   * 根治同机位切换视频（如 11→07）时白椅背被延续识别为坐姿人的残留问题。
   */
  private flushMediaPipeTrackers(): void {
    if (!this.ready || !this.poseLandmarker || !this.handLandmarker) return;
    if (typeof document === 'undefined') return;
    if (!this.flushCanvas) {
      this.flushCanvas = document.createElement('canvas');
      this.flushCanvas.width = 64;
      this.flushCanvas.height = 64;
      const fCtx = this.flushCanvas.getContext('2d');
      if (fCtx) {
        fCtx.fillStyle = '#000000';
        fCtx.fillRect(0, 0, 64, 64);
      }
    }
    const ts = Math.max(this.lastInferTsMs + 1, Math.round(performance.now()));
    this.lastInferTsMs = ts;
    try {
      this.poseLandmarker.detectForVideo(this.flushCanvas, ts);
    } catch {
      // 忽略单帧 flush 异常
    }
    try {
      this.handLandmarker.detectForVideo(this.flushCanvas, ts);
    } catch {
      // 忽略单帧 flush 异常
    }
  }

  getDiagnostics(): {
    roiRescueHits: number;
    posePalmHits: number;
    onnxHandHits: number;
    faceRejectedCount: number;
    skinRejectedCount: number;
    clutterRejectedCount: number;
    opticalFlowHits: number;
    staticFlowGatedHits: number;
    byteTrackLowHits: number;
    yoloxBodyCount: number;
    faceCalibrated: boolean;
    onnxReady: boolean;
    onnxProvider: string;
    onnxAvgInferMs: number;
  } {
    const onnxStatus = this.onnx.getStatus();
    return {
      roiRescueHits: this.roiRescueHits,
      posePalmHits: this.posePalmHits,
      onnxHandHits: this.onnxHandHits,
      faceRejectedCount: this.faceRejectedCount,
      skinRejectedCount: this.skinRejectedCount,
      clutterRejectedCount: this.clutterRejectedCount,
      opticalFlowHits: this.opticalFlowHits,
      staticFlowGatedHits: this.staticFlowGatedHits,
      byteTrackLowHits: this.byteTrackLowHits,
      yoloxBodyCount: this.lastYoloxBodyCount,
      faceCalibrated: this.skinModel.isCalibrated(),
      onnxReady: onnxStatus.ready,
      onnxProvider: onnxStatus.provider,
      onnxAvgInferMs: onnxStatus.avgInferMs,
    };
  }

  /** 供离线二遍高清导出 Pass 1 同步获取当前帧 ONNX 全向手框 */
  async awaitOnnxForOffline(video: HTMLVideoElement, nowMs: number, mirror: boolean): Promise<void> {
    if (!this.onnx.isReady()) return;
    await this.onnx.detectSync(video, nowMs, mirror, this.motion.getAverageLuma());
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
    enableOnnx = true,
  ): Promise<void> {
    if (this.loading) return;
    if (this.ready && this.maxPeople === maxPeople) {
      if (enableOnnx && !this.onnx.isReady()) {
        void this.onnx.init();
      }
      return;
    }

    this.loading = true;
    // 0 表示「不限（自动多人）」；单人底层也预留 2 Pose / 4 Hand 候选冗余防重影挤占真手（最终输出仍严控 1 人 2 手）
    this.maxPeople = maxPeople <= 0 ? 0 : Math.max(1, Math.min(10, Math.round(maxPeople)));
    const modelMaxPoses = this.maxPeople === 0 ? UNLIMITED_MAX_POSES : Math.max(2, this.maxPeople);
    const modelMaxHands = this.maxPeople === 0 ? UNLIMITED_MAX_HANDS : Math.max(4, this.maxPeople * 2);
    const report = (msg: string) => {
      this.statusText = msg;
      onProgress?.(msg);
    };

    try {
      // 已就绪时优先使用 setOptions 零网络热更新人数容量，50ms 瞬切且绝不因公网抖动报废引擎
      if (this.ready && this.poseLandmarker && this.handLandmarker) {
        try {
          await this.poseLandmarker.setOptions({ numPoses: modelMaxPoses });
          await this.handLandmarker.setOptions({ numHands: modelMaxHands });
          this.resetTrackingState(true);
          if (enableOnnx && !this.onnx.isReady()) {
            void this.onnx.init();
          }
          report(labels.ready);
          return;
        } catch {
          // 热更新不支持或失败时回退到完整重建（先建新再替换旧）
        }
      }

      report(labels.loadingWasm);
      const vision = await FilesetResolver.forVisionTasks(WASM_CDN);

      // 先创建新实例，全部成功后再替换并关闭旧实例，避免网络抖动清空可用引擎
      report(labels.loadingPose);
      const nextPose = await this.createPoseLandmarker(vision, modelMaxPoses);

      report(labels.loadingHand);
      const nextHand = await this.createHandLandmarker(vision, modelMaxHands);
      // 专用于单人局部 ROI 放大二次精检的 IMAGE 模式检测器（复用浏览器已缓存的同一模型权重）
      const nextRoiHand = await this.createRoiHandLandmarker(vision);

      this.dispose();
      this.poseLandmarker = nextPose;
      this.handLandmarker = nextHand;
      this.roiHandLandmarker = nextRoiHand;
      this.ready = true;
      report(labels.ready);
      // 仅在启用 ONNX 的档位（桌面 / 视频模式）后台非阻塞预热
      if (enableOnnx) {
        void this.onnx.init();
      }
    } catch (err) {
      // 仅在没有旧可用实例时才置 ready=false
      if (!this.poseLandmarker || !this.handLandmarker) {
        this.ready = false;
      }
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
    const optsBase = {
      runningMode: 'VIDEO' as const,
      numPoses,
      minPoseDetectionConfidence: 0.38,
      minPosePresenceConfidence: 0.34,
      minTrackingConfidence: 0.24,
    };
    // 三级兜底：full+GPU → full+CPU → lite+CPU
    try {
      return await PoseLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: POSE_MODEL_FULL_URL, delegate: 'GPU' },
        ...optsBase,
      });
    } catch {
      try {
        return await PoseLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: POSE_MODEL_FULL_URL, delegate: 'CPU' },
          ...optsBase,
        });
      } catch {
        return await PoseLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: POSE_MODEL_LITE_URL, delegate: 'CPU' },
          ...optsBase,
        });
      }
    }
  }

  private async createHandLandmarker(
    vision: Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>>,
    numHands: number,
  ): Promise<HandLandmarker> {
    const optsBase = {
      runningMode: 'VIDEO' as const,
      numHands,
      // MediaPipe 21 点几何校验在空房间已实测 0 误检，适当放宽回调 01/02 高连贯率
      minHandDetectionConfidence: 0.3,
      minHandPresenceConfidence: 0.28,
      minTrackingConfidence: 0.22,
    };
    try {
      return await HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: 'GPU' },
        ...optsBase,
      });
    } catch {
      return await HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: 'CPU' },
        ...optsBase,
      });
    }
  }

  private async createRoiHandLandmarker(
    vision: Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>>,
  ): Promise<HandLandmarker | null> {
    const optsBase = {
      runningMode: 'IMAGE' as const,
      numHands: 1,
      minHandDetectionConfidence: 0.32,
      minHandPresenceConfidence: 0.3,
    };
    try {
      return await HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: 'GPU' },
        ...optsBase,
      });
    } catch {
      try {
        return await HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: 'CPU' },
          ...optsBase,
        });
      } catch {
        return null;
      }
    }
  }

  private prepareInferInput(
    video: HTMLVideoElement,
    priority: 'fps' | 'quality' = 'fps',
    forceInfer = false,
    inferMaxDim?: number,
  ): HTMLVideoElement | HTMLCanvasElement {
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (vw <= 0 || vh <= 0) return video;

    // 策略分离：
    // - 离线二遍导出（forceInfer）：640px 最高精度
    // - 实录视频预览（quality）：512px（提速 ~36% 像素，兼顾 6 手识别与流畅度）
    // - 实时摄像头（fps）：遵循设备档位（电脑 416px 过载回退 384px；手机 320px）
    const isMultiOrWide = vw > vh || this.trackedPersons.length >= 2;
    const desktopDim =
      this.adaptiveIntervalBoostMs >= 16 && !isMultiOrWide ? INFER_DIM_SINGLE_FAST : INFER_DIM_SINGLE;
    const targetMaxDim = forceInfer
      ? 640
      : priority === 'quality'
        ? 512
        : inferMaxDim !== undefined
          ? this.adaptiveIntervalBoostMs >= 16 && !isMultiOrWide
            ? Math.min(inferMaxDim, INFER_DIM_SINGLE_FAST)
            : inferMaxDim
          : desktopDim;
    const maxSide = Math.max(vw, vh);
    if (maxSide <= targetMaxDim) return video;

    const scale = targetMaxDim / maxSide;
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

    // 已彻底移除全图暗部提亮滤镜，仅做纯缩放绘制
    this.inferCtx.filter = 'none';
    this.inferCtx.drawImage(video, 0, 0, tw, th);
    return this.inferCanvas;
  }

  /** 在单人模式下对缺失槽位执行 192×192 轻度边缘锐化（不提亮、无 Gamma）ROI 局部放大二次精检 */
  private runRoiHandRescue(
    video: HTMLVideoElement,
    center: Point2D,
    mirror: boolean,
    boxNormRatio: number,
  ): { pts: Point2D[]; score: number } | null {
    if (!this.roiHandLandmarker || video.videoWidth <= 0 || video.videoHeight <= 0) return null;
    if (!this.roiCanvas) {
      this.roiCanvas = document.createElement('canvas');
      this.roiCanvas.width = ROI_SIZE;
      this.roiCanvas.height = ROI_SIZE;
      this.roiCtx = this.roiCanvas.getContext('2d', { willReadFrequently: true });
    }
    const rCtx = this.roiCtx;
    if (!rCtx || !this.roiCanvas) return null;

    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const crop = computeRoiCropBox(center, vw, vh, mirror, boxNormRatio);

    rCtx.filter = 'none';
    rCtx.drawImage(video, crop.sx, crop.sy, crop.sw, crop.sh, 0, 0, ROI_SIZE, ROI_SIZE);

    try {
      const imgData = rCtx.getImageData(0, 0, ROI_SIZE, ROI_SIZE);
      applyRoiEdgeSharpenRGBA(imgData.data, ROI_SIZE, ROI_SIZE, 0.24);
      rCtx.putImageData(imgData, 0, 0);
    } catch {
      return null;
    }

    let roiRes;
    try {
      roiRes = this.roiHandLandmarker.detect(this.roiCanvas);
    } catch {
      return null;
    }
    const lms = roiRes.landmarks?.[0];
    if (!lms || lms.length < 18) return null;
    const score = roiRes.handedness?.[0]?.[0]?.score ?? 0.55;
    if (score < 0.28) return null;

    const mappedPts = lms.map((lm) => mapRoiPointToNormalized(lm, crop, vw, vh, mirror));
    if (!isValidHandGeometry(mappedPts)) return null;
    return { pts: mappedPts, score };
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

    // 视频循环跳回开头时重置历史轨迹与护栏（保留累计诊断计数器）
    if (this.lastVideoTime > 0 && video.currentTime < this.lastVideoTime - 0.15) {
      this.resetTrackingState(false);
    }

    // 每帧更新超轻量低分辨率帧差图（<0.3ms），供高速挥舞残影磁铁吸附与 ZNCC 局部光流追踪
    this.motion.update(video, opts.mirror);

    // 方案 3 实验主干：YOLOX-Nano + ByteTrack + ZNCC 局部光流（未开骨架时跳过主线程 MediaPipe Pose/Hand）
    const engineMode = opts.engineMode ?? 'yolox-primary';
    if (engineMode === 'yolox-primary' && opts.enableOnnx !== false) {
      if (!this.onnx.isReady()) {
        void this.onnx.init();
      } else {
        return this.detectYoloxPrimary(video, nowMs, opts);
      }
    }

    // 渲染中间帧（两次模型推理之间）：
    // 彻底移除帧差质心暴力覆写（根治 60fps 高速来回抽动），仅在高速时沿平滑速度做微幅运动学预测
    const baseInterval = opts.minDetectIntervalMs ?? 32;
    const minInterval = Math.min(68, baseInterval + this.adaptiveIntervalBoostMs);
    if (
      !opts.forceInfer &&
      this.lastFrame &&
      (video.currentTime === this.lastVideoTime || nowMs - this.lastDetectMs < minInterval)
    ) {
      const leadSec = Math.min(0.022, Math.max(0, (nowMs - this.lastDetectMs) / 1000));
      if (leadSec > 0.002 && this.lastFrame.hands.length > 0) {
        const isMulti = this.lastCorridors.length >= 2;
        const predictedHands = this.lastFrame.hands.map((h) => {
          const handSpeed = Math.hypot(h.vx ?? 0, h.vy);
          if (handSpeed <= 0.45) {
            return h;
          }
          const rawPredAnchor = predictPointWithDamping(h.anchor, h.vx ?? 0, h.vy, leadSec, 14, true);
          const rawPredWrist = predictPointWithDamping(h.wrist, h.vx ?? 0, h.vy, leadSec, 14, true);
          const maxDyStep = 0.035;
          const dyA = Math.max(-maxDyStep, Math.min(maxDyStep, rawPredAnchor.y - h.anchor.y));
          const dyW = Math.max(-maxDyStep, Math.min(maxDyStep, rawPredWrist.y - h.wrist.y));
          const predAnchor = { x: rawPredAnchor.x, y: h.anchor.y + dyA };
          const predWrist = { x: rawPredWrist.x, y: h.wrist.y + dyW };
          const corr = this.lastCorridors.find((c) => c.personIndex === h.personIndex);
          if (isMulti && corr) {
            predAnchor.x = Math.max(corr.minX, Math.min(corr.maxX, predAnchor.x));
            predWrist.x = Math.max(corr.minX, Math.min(corr.maxX, predWrist.x));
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
      const inferInput = this.prepareInferInput(
        video,
        priority,
        Boolean(opts.forceInfer),
        opts.inferMaxDim,
      );
      // 单调递增时间戳，彻底防止离线分析或循环重播时触发 WASM timestamp mismatch
      const inferTs = Math.max(this.lastInferTsMs + 1, Math.round(nowMs));
      this.lastInferTsMs = inferTs;

      // 策略分离：
      // - 离线二遍导出（forceInfer）：Pose Full 逐帧推理（poseStride=1）
      // - 视频预览（quality）：15 Hz Pose Full（poseStride=2）+ 30 Hz HandLandmarker
      // - 实时摄像头（fps）：桌面优先放开 45–60Hz Hand 推理；Pose 隔帧调度稳住帧率
      this.inferTick += 1;
      const poseStride = opts.forceInfer
        ? 1
        : priority === 'quality'
          ? 2
          : opts.framingMode === 'hands-only'
            ? 6
            : this.trackedPersons.length === 0 && this.lastFraming === 'hands-only'
              ? 5
              : this.adaptiveIntervalBoostMs >= 16
                ? 4
                : 3;
      const shouldRunPose =
        opts.forceInfer ||
        !this.cachedPoseResult.landmarks ||
        this.cachedPoseResult.landmarks.length === 0 ||
        this.inferTick % poseStride === 0 ||
        nowMs - this.lastPoseDetectMs >= (priority === 'quality' ? 75 : 130);

      if (shouldRunPose) {
        poseResult = this.poseLandmarker.detectForVideo(inferInput, inferTs);
        this.cachedPoseResult = poseResult;
        this.lastPoseDetectMs = nowMs;
      }

      handResult = this.handLandmarker.detectForVideo(inferInput, inferTs);

      // 记录主推理耗时供自适应降频与单人 ROI 预算判断（桌面宽松阈值以保持 45–60Hz 真推理）
      const costMs = performance.now() - inferStartMs;
      this.lastInferCostMs = costMs;
      if (priority === 'fps') {
        if (costMs > 28) {
          this.adaptiveIntervalBoostMs = Math.min(32, this.adaptiveIntervalBoostMs + 6);
        } else if (costMs < 13 && this.adaptiveIntervalBoostMs > 0) {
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
      if (score < 0.28) continue;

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

    let assignedIds: number[];
    if (opts.maxPeople === 1) {
      // 单人精追模式死锁唯一稳定 ID = 0，杜绝大范围横跳或灯光闪烁丢帧后派生 p1 导致 idChurn
      assignedIds = poseCenters.length > 0 ? [0] : [];
      if (poseCenters.length > 0) {
        this.trackedPersons = [
          {
            stableId: 0,
            center: poseCenters[0],
            lastSeenMs: nowMs,
            shoulderWidth: poseShoulderWidths[0],
          },
        ];
      } else {
        this.trackedPersons = this.trackedPersons.filter(
          (tr) => tr.stableId === 0 && nowMs - tr.lastSeenMs <= 1500,
        );
      }
    } else {
      const idRes = assignStablePersonIds(
        allCenters,
        this.trackedPersons,
        nowMs,
        this.nextPersonIdRef,
        0.28,
        allShoulderWidths,
      );
      assignedIds = idRes.assignedIds;
      this.trackedPersons = idRes.updatedTracked;
    }

    const persons: PersonPose[] = filteredPoses.map((lmList, idx) => {
      const pts = lmList.map((lm) => mapPoint(lm, opts.mirror));
      const leftShoulder = isVisible(lmList[11], 0.24) ? pts[11] : undefined;
      const rightShoulder = isVisible(lmList[12], 0.24) ? pts[12] : undefined;
      const shoulderWidth =
        leftShoulder && rightShoulder ? Math.max(0.08, pointDist(leftShoulder, rightShoulder)) : 0.22;
      const leftElbow = isVisible(lmList[13], 0.22) ? pts[13] : undefined;
      const rightElbow = isVisible(lmList[14], 0.22) ? pts[14] : undefined;
      const leftWrist = isVisible(lmList[15], MIN_POSE_VISIBILITY) ? pts[15] : undefined;
      const rightWrist = isVisible(lmList[16], MIN_POSE_VISIBILITY) ? pts[16] : undefined;
      const leftPinky = isVisible(lmList[17], 0.16) ? pts[17] : undefined;
      const rightPinky = isVisible(lmList[18], 0.16) ? pts[18] : undefined;
      const leftIndex = isVisible(lmList[19], 0.16) ? pts[19] : undefined;
      const rightIndex = isVisible(lmList[20], 0.16) ? pts[20] : undefined;
      const leftThumb = isVisible(lmList[21], 0.16) ? pts[21] : undefined;
      const rightThumb = isVisible(lmList[22], 0.16) ? pts[22] : undefined;

      const leftPalmRes = leftWrist
        ? computePosePalmAnchor(leftWrist, leftPinky, leftIndex, leftThumb, leftElbow, shoulderWidth)
        : undefined;
      const rightPalmRes = rightWrist
        ? computePosePalmAnchor(rightWrist, rightPinky, rightIndex, rightThumb, rightElbow, shoulderWidth)
        : undefined;

      const leftWristVis = lmList[15] ? (typeof lmList[15].visibility === 'number' ? lmList[15].visibility : 1) : 0;
      const rightWristVis = lmList[16] ? (typeof lmList[16].visibility === 'number' ? lmList[16].visibility : 1) : 0;
      const nose = isVisible(lmList[0], 0.25) ? pts[0] : undefined;
      const facePoints: Point2D[] = [];
      for (let fi = 0; fi <= 10; fi++) {
        if (isVisible(lmList[fi], 0.25)) {
          facePoints.push(pts[fi]);
        }
      }
      const faceBox = computePoseFaceBox(facePoints, shoulderWidth, nose);

      return {
        personIndex: assignedIds[idx],
        landmarks: pts,
        shoulderWidth,
        nose,
        faceBox,
        leftShoulder,
        rightShoulder,
        leftElbow,
        rightElbow,
        leftWrist,
        rightWrist,
        leftWristVis,
        rightWristVis,
        leftPalm: leftPalmRes?.palm,
        rightPalm: rightPalmRes?.palm,
        leftHandAngle: leftPalmRes?.angle,
        rightHandAngle: rightPalmRes?.angle,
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

    // 2a.5) 异步预读 ONNX 头脸框与手框（同一帧内统一构建人脸排除区 + 刷新人脸肤色模型）
    const enableOnnx = opts.enableOnnx !== false;
    let onnxBoxes: OnnxHandBox[] = [];
    let onnxAgeMs = 0;
    let onnxHasPerson = false;
    let onnxHeadFaceBoxes: FaceExclusionBox[] = [];
    if (enableOnnx) {
      if (!this.onnx.isReady()) {
        void this.onnx.init();
      } else {
        if (!opts.forceInfer) {
          // 自适应调度：桌面单人已有 2 只手由 MediaPipe 稳追时放宽 ONNX 到 95ms，缺手立即切回 42ms 满血补位
          const hasFullMediaPipeHands =
            priority === 'fps' &&
            (opts.maxPeople === 1 || this.trackedPersons.length <= 1) &&
            rawCandidates.length >= 2;
          const baseOnnxInterval = opts.onnxIntervalMs ?? (priority === 'quality' ? 45 : 42);
          const onnxInterval = hasFullMediaPipeHands
            ? Math.max(baseOnnxInterval, 95)
            : baseOnnxInterval;
          this.onnx.scheduleIfIdle(
            video,
            nowMs,
            opts.mirror,
            this.motion.getAverageLuma(),
            onnxInterval,
          );
        }
        const onnxRes = this.onnx.getFreshResult(nowMs, video.currentTime, 120);
        // mediapipe-hybrid 旧路径保持 0.24 过滤口径，不吃 0.18 的 ByteTrack Stage 2 候选框
        onnxBoxes = onnxRes.boxes.filter((b) => b.score >= 0.24);
        onnxAgeMs = onnxRes.ageMs;
        onnxHasPerson = onnxRes.hasPerson;
        const recentHeadFaces = this.onnx.getRecentHeadFaceBoxes(nowMs, video.currentTime, 450);
        onnxHeadFaceBoxes = recentHeadFaces.map((b) => ({
          x1: b.x1,
          y1: b.y1,
          x2: b.x2,
          y2: b.y2,
          kind: b.kind,
        }));
      }
    }

    const freshFaceRegions: FaceExclusionBox[] = [];
    const skinCalibrationBoxes: Array<{ x1: number; y1: number; x2: number; y2: number }> = [];
    for (const p of persons) {
      if (p.faceBox) {
        freshFaceRegions.push({ ...p.faceBox, kind: 'pose' });
        skinCalibrationBoxes.push(p.faceBox);
      }
    }
    for (const hf of onnxHeadFaceBoxes) {
      freshFaceRegions.push(hf);
      if (hf.kind === 'face') {
        skinCalibrationBoxes.push(hf);
      }
    }

    if (freshFaceRegions.length > 0) {
      this.cachedFaceRegions = freshFaceRegions;
      this.cachedFaceRegionsMs = nowMs;
    }
    const frameFaceRegions =
      freshFaceRegions.length > 0
        ? freshFaceRegions
        : this.cachedFaceRegionsMs >= 0 && nowMs - this.cachedFaceRegionsMs <= 350
          ? this.cachedFaceRegions
          : [];

    const colorGrid = this.motion.getColorGrid();
    // 肤色模型每 5 帧刷新一次（未校准时立即校准），省下 80% 像素采样开销
    if (
      colorGrid &&
      skinCalibrationBoxes.length > 0 &&
      (!this.skinModel.isCalibrated(nowMs) || this.inferTick % 5 === 1)
    ) {
      this.skinModel.updateFromFaceBoxes(colorGrid, skinCalibrationBoxes, nowMs);
    }

    const dtMs = dtSec * 1000;

    // 2b) 计算人物专属水平护栏 + 构建近期持久轨迹快照（彻底消灭固定 6 桶与跨人重排！）
    const corridors = computePersonCorridors(this.trackedPersons, persons, nowMs, 750);
    const hasPersonContext = persons.length > 0 || corridors.length > 0;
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
    // 只要检测到人体走廊（含近景大特写），始终守住左右中轴护栏，防止左右手跨脸撞槽
    const assignments =
      corridors.length > 0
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
      const middleMcp = pts[9];
      const rawAngle = Math.max(
        -0.85,
        Math.min(0.85, (Math.atan2(middleMcp.y - rawWrist.y, middleMcp.x - rawWrist.x) + Math.PI / 2) * 0.82),
      );
      const rawAnchor: Point2D = clampToVisibleEdge(computeHandLandmarkAnchor(pts));

      const id = assign.slotId;
      if (usedScreenSlots.has(id)) continue;
      usedScreenSlots.add(id);

      const personIndex = assign.personIndex;
      const slotSide: 'Left' | 'Right' = assign.side;
      const corr = corridorById.get(personIndex);
      const person = corr?.pose;

      const existing = this.prevHands.get(id);
      const isNewHand = !existing || nowMs - existing.lastSeenMs > 460;
      const isLockedHand = Boolean(existing && !isNewHand && existing.seenStreak >= 2);
      const predWrist = prevTracks.get(id)?.predictedWrist;

      // 全通道强拒识（入场严、锁定后宽）+ 统一脸区排除（彻底取消高分绕过！）
      if (!isLockedHand && cand.hintScore < 0.32) {
        continue;
      }
      const candRect = this.computePointsBounds(pts);
      const inFace = isPointInFaceExclusionZone(rawAnchor, person, frameFaceRegions, candRect);
      const handSpeedNow = existing ? Math.hypot(existing.vx, existing.vy) : 0;
      const armLink = this.hasPoseArmLink(rawAnchor, person);
      const nextFaceDwellMs = inFace
        ? (isNewHand || !existing ? dtMs : existing.faceDwellMs + dtMs)
        : 0;
      if (
        !canPassFaceGate({
          inFace,
          everLockedOutsideFace: Boolean(!isNewHand && existing?.everLockedOutsideFace),
          handSpeed: handSpeedNow,
          hasArmLink: armLink,
          dwellInFaceMs: nextFaceDwellMs,
        })
      ) {
        this.faceRejectedCount += 1;
        continue;
      }

      if (!isLockedHand && !armLink) {
        const skin = this.skinModel.evaluateRegion(colorGrid, candRect, nowMs);
        if (
          skin.calibrated &&
          ((skin.skinRatio < 0.1 && cand.hintScore < 0.72) ||
            (skin.skinRatio < 0.06 && skin.achromaticRatio > 0.65))
        ) {
          this.skinRejectedCount += 1;
          continue;
        }
        const handMotion = this.motion.getRegionMotionEnergy(rawAnchor, 0.08, 0.12);
        const confirmedSkin = skin.calibrated && skin.skinRatio >= 0.22;
        if (
          this.clutterSuppressor.observeAndCheck(
            rawAnchor,
            dtMs,
            nowMs,
            handMotion,
            armLink,
            confirmedSkin,
          )
        ) {
          this.clutterRejectedCount += 1;
          continue;
        }
      }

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
      prev.faceDwellMs = nextFaceDwellMs;
      if (isNewHand) {
        prev.everLockedOutsideFace = false;
      } else if (prev.seenStreak >= 2 && !inFace) {
        prev.everLockedOutsideFace = true;
      }

      const stableAnchor = this.stabilizeAnchor(prev, rawAnchor, 'hand', dtSec, isNewHand);
      // 融合轻量卡尔曼滤波 + One-Euro Filter（全向手拐点极速跟手 + 低速稳如磐石）
      if (isNewHand || !prev.kalman.isInitialized()) {
        prev.kalman.reset(stableAnchor.x, stableAnchor.y, 0, 0);
      } else {
        prev.kalman.predict(dtSec, true);
      }
      const kf = prev.kalman.update(stableAnchor.x, stableAnchor.y, 0.6);

      const wrist = prev.wristFilter.filter(rawWrist, nowMs);
      const anchor = prev.anchorFilter.filter(stableAnchor, nowMs);
      const angle = prev.angleFilter.filter(rawAngle, nowMs);

      const { vx, vy } = this.computeSmoothedVelocity(prev, wrist, kf.vx, kf.vy, dtSec, isNewHand);

      // 分层出生确认：高置信度 21 点真手（非人脸区）首帧即刻跟手，低置信度走 2 帧确认
      const confirmed = prev.seenStreak >= 2 || (cand.hintScore >= 0.58 && !inFace);

      // 近景底边手腕出画但手掌在镜时，以掌心/手腕较高者判定举手，消除 HUD 报 2 只手却不画字的问题
      const raisedCheckPt: Point2D = { x: wrist.x, y: Math.min(anchor.y, wrist.y) };
      const raised =
        confirmed &&
        (activeFraming === 'hands-only'
          ? raisedCheckPt.y < (prev.raised ? 0.985 : 0.96)
          : person
            ? isWristRaisedNormalized(
                slotSide === 'Left' ? person.leftShoulder : person.rightShoulder,
                slotSide === 'Left' ? person.leftElbow : person.rightElbow,
                raisedCheckPt,
                person.shoulderWidth,
                prev.raised,
                activeFraming,
                Math.abs(vy),
              )
            : raisedCheckPt.y < (prev.raised ? 0.96 : 0.93));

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

    // 2c) 单人局部 ROI 放大二次精检（仅在启用 ROI 的档位运行，每帧最多 1 次轮转补检）
    const enableRoiRescue = opts.enableRoiRescue !== false;
    const isSingleRescueAllowed =
      enableRoiRescue &&
      (opts.maxPeople === 1 || corridors.length <= 1) &&
      this.roiHandLandmarker !== null &&
      (Boolean(opts.forceInfer) ||
        (this.lastInferCostMs < 26 && nowMs - this.lastRoiRescueMs >= 60));
    if (isSingleRescueAllowed) {
      const soloPerson = persons[0];
      const soloPid = soloPerson?.personIndex ?? 0;
      const soloCx =
        soloPerson?.leftShoulder && soloPerson?.rightShoulder
          ? (soloPerson.leftShoulder.x + soloPerson.rightShoulder.x) * 0.5
          : soloPerson?.nose?.x ?? 0.5;
      const soloSw = soloPerson?.shoulderWidth ?? 0.24;

      const missingSlots: Array<{
        slotSide: 'Left' | 'Right';
        key: string;
        center: Point2D;
      }> = [];

      const sideSpecs: Array<{
        side: 'Left' | 'Right';
        posePalm?: Point2D;
        poseWrist?: Point2D;
        wristVis: number;
      }> = [
        {
          side: 'Left',
          posePalm: soloPerson?.leftPalm,
          poseWrist: soloPerson?.leftWrist,
          wristVis: soloPerson?.leftWristVis ?? 0,
        },
        {
          side: 'Right',
          posePalm: soloPerson?.rightPalm,
          poseWrist: soloPerson?.rightWrist,
          wristVis: soloPerson?.rightWristVis ?? 0,
        },
      ];

      // 将 Pose 左右手按屏幕 X 与 soloCx 对齐（防止翻掌/镜像反向）
      const poseSideCandidates: Array<{ point: Point2D; wristVis: number }> = [];
      for (const sp of sideSpecs) {
        const pt = sp.posePalm ?? sp.poseWrist;
        if (pt && pt.x >= -0.06 && pt.x <= 1.06 && pt.y >= -0.06 && pt.y <= 1.06) {
          poseSideCandidates.push({ point: pt, wristVis: sp.wristVis });
        }
      }

      for (const slotSide of ['Left', 'Right'] as const) {
        const key = `p${soloPid}-${slotSide}`;
        if (activeHandIds.has(key) || usedScreenSlots.has(key)) continue;

        // 仅在有高置信 ONNX 框（且通过脸区、手臂连通/活跃运动、静态抑制与肤色校验）、高可见度 Pose 腕点或已锁定活跃轨迹时才发起 ROI 救手
        const onnxHint = onnxBoxes.find((b) => {
          if (b.score < 0.45 || !isValidOnnxHandBox(b)) return false;
          if (isPointInFaceExclusionZone({ x: b.cx, y: b.cy }, soloPerson, frameFaceRegions, b)) {
            this.faceRejectedCount += 1;
            return false;
          }
          const boxMotion = this.motion.getRegionMotionEnergy({ x: b.cx, y: b.cy }, 0.08, 0.12);
          const hintArmLink = this.hasPoseArmLink({ x: b.cx, y: b.cy }, soloPerson);
          if (!hasPersonContext) {
            const allowed = shouldAllowOnnxBoxWithoutPerson({
              isLockedTrack: false,
              hasActiveMediaPipeHand: hands.length > 0,
              boxScore: b.score,
              motionEnergy: boxMotion,
              boxCy: b.cy,
              hasOnnxPerson: onnxHasPerson,
            });
            if (!allowed) return false;
          } else if (!hintArmLink && boxMotion < 0.1) {
            this.clutterRejectedCount += 1;
            return false;
          }
          if (
            this.clutterSuppressor.observeAndCheck(
              { x: b.cx, y: b.cy },
              dtMs,
              nowMs,
              boxMotion,
              hintArmLink,
              false,
            )
          ) {
            this.clutterRejectedCount += 1;
            return false;
          }
          const hintSkin = this.skinModel.evaluateRegion(colorGrid, b, nowMs);
          if (hintSkin.calibrated) {
            const minHintSkin = boxMotion >= 0.16 ? 0.08 : 0.14;
            if (hintSkin.skinRatio < minHintSkin) {
              this.skinRejectedCount += 1;
              return false;
            }
          }
          const inSide = slotSide === 'Left' ? b.cx < soloCx : b.cx >= soloCx;
          if (!inSide) return false;
          if (Math.abs(b.cx - soloCx) > Math.max(0.32, soloSw * 1.65)) return false;
          return !hands.some(
            (h) => Math.hypot(h.anchor.x - b.cx, h.anchor.y - b.cy) < 0.085,
          );
        });
        const poseHint = poseSideCandidates.find((c) => {
          if (c.wristVis < 0.45) return false;
          return slotSide === 'Left' ? c.point.x < soloCx : c.point.x >= soloCx;
        });
        const rec = this.prevHands.get(key);
        const recentTrack =
          rec && nowMs - rec.lastSeenMs <= 460 && rec.seenStreak >= 2
            ? predictPointWithDamping(rec.anchor, rec.vx, rec.vy, Math.min(0.12, (nowMs - rec.lastSeenMs) / 1000), 8, true)
            : null;
        const center = onnxHint ? { x: onnxHint.cx, y: onnxHint.cy } : (poseHint?.point ?? recentTrack);
        if (center) {
          missingSlots.push({ slotSide, key, center });
        }
      }

      if (missingSlots.length > 0) {
        // 统一每帧最多执行 1 次 ROI 救手，左右缺失槽轮转，绝不拖垮帧率
        const ordered =
          missingSlots.length === 1
            ? missingSlots
            : [missingSlots[this.roiTurnToggle % missingSlots.length]];
        this.roiTurnToggle += 1;

        for (let ci = 0; ci < ordered.length; ci++) {
          const target = ordered[ci];
          const boxRatio = Math.max(0.38, Math.min(0.5, soloSw * 1.65));
          this.lastRoiRescueMs = nowMs;
          const rescued = this.runRoiHandRescue(video, target.center, opts.mirror, boxRatio);
          if (!rescued) continue;

          const pts = rescued.pts;
          const rawWrist = pts[0];
          const middleMcp = pts[9];

          // 确认补检手掌落在对应半侧，不重复压在已有手掌上
          const nearExisting = hands.some(
            (h) => pointDist(h.wrist, rawWrist) < 0.085 || pointDist(h.anchor, rawWrist) < 0.085,
          );
          if (nearExisting) continue;
          if (
            (target.slotSide === 'Left' && rawWrist.x > soloCx + 0.08) ||
            (target.slotSide === 'Right' && rawWrist.x < soloCx - 0.08)
          ) {
            continue;
          }

          const rawAngle = Math.max(
            -0.85,
            Math.min(0.85, (Math.atan2(middleMcp.y - rawWrist.y, middleMcp.x - rawWrist.x) + Math.PI / 2) * 0.82),
          );
          const rawAnchor = clampToVisibleEdge(computeHandLandmarkAnchor(pts));

          const existing = this.prevHands.get(target.key);
          const isNewRoi = !existing || nowMs - existing.lastSeenMs > 460;
          const roiRect = this.computePointsBounds(pts);
          const roiInFace = isPointInFaceExclusionZone(
            rawAnchor,
            soloPerson,
            frameFaceRegions,
            roiRect,
          );
          const roiArmLink = this.hasPoseArmLink(rawAnchor, soloPerson);
          const roiSpeed = existing ? Math.hypot(existing.vx, existing.vy) : 0;
          const roiFaceDwell = roiInFace
            ? (isNewRoi || !existing ? dtMs : existing.faceDwellMs + dtMs)
            : 0;
          // 统一分态脸区门控（取消高分绕过）
          if (
            !canPassFaceGate({
              inFace: roiInFace,
              everLockedOutsideFace: Boolean(!isNewRoi && existing?.everLockedOutsideFace),
              handSpeed: roiSpeed,
              hasArmLink: roiArmLink,
              dwellInFaceMs: roiFaceDwell,
            })
          ) {
            this.faceRejectedCount += 1;
            continue;
          }

          const prev = this.getOrCreateRecord(
            target.key,
            soloPid,
            target.slotSide,
            rawWrist,
            rawAnchor,
            rawAngle,
            opts.mappingMode,
            yearIsLeft,
            nowMs,
          );
          prev.seenStreak = isNewRoi ? 1 : Math.min(20, prev.seenStreak + 1);
          prev.faceDwellMs = roiFaceDwell;
          if (isNewRoi) {
            prev.everLockedOutsideFace = false;
          } else if (prev.seenStreak >= 2 && !roiInFace) {
            prev.everLockedOutsideFace = true;
          }
          const stableAnchor = this.stabilizeAnchor(prev, rawAnchor, 'roi', dtSec, isNewRoi);
          if (isNewRoi || !prev.kalman.isInitialized()) {
            prev.kalman.reset(stableAnchor.x, stableAnchor.y, 0, 0);
          } else {
            prev.kalman.predict(dtSec, true);
          }
          const kf = prev.kalman.update(stableAnchor.x, stableAnchor.y, 0.7);
          const wrist = prev.wristFilter.filter(rawWrist, nowMs);
          const anchor = prev.anchorFilter.filter(stableAnchor, nowMs);
          const angle = prev.angleFilter.filter(rawAngle, nowMs);

          const { vx, vy } = this.computeSmoothedVelocity(prev, wrist, kf.vx, kf.vy, dtSec, isNewRoi);

          const raisedCheckPt: Point2D = { x: wrist.x, y: Math.min(anchor.y, wrist.y) };
          const raised =
            activeFraming === 'hands-only'
              ? raisedCheckPt.y < (prev.raised ? 0.985 : 0.96)
              : soloPerson
                ? isWristRaisedNormalized(
                    target.slotSide === 'Left' ? soloPerson.leftShoulder : soloPerson.rightShoulder,
                    target.slotSide === 'Left' ? soloPerson.leftElbow : soloPerson.rightElbow,
                    raisedCheckPt,
                    soloPerson.shoulderWidth,
                    prev.raised,
                    activeFraming,
                    Math.abs(vy),
                  )
                : raisedCheckPt.y < (prev.raised ? 0.96 : 0.93);

          const label = sideToLabel(target.slotSide, opts.mappingMode, yearIsLeft);
          prev.wrist = wrist;
          prev.anchor = anchor;
          prev.angle = angle;
          prev.vx = vx;
          prev.vy = vy;
          prev.lastSeenMs = nowMs;
          prev.raised = raised;
          prev.label = label;
          prev.slotSide = target.slotSide;
          prev.personIndex = soloPid;
          activeHandIds.add(target.key);
          usedScreenSlots.add(target.key);
          if (prev.seenStreak < 2) continue;
          this.roiRescueHits += 1;

          hands.push({
            id: target.key,
            personIndex: soloPid,
            anatomicalSide: target.slotSide,
            label,
            anchor,
            wrist,
            angle,
            raised,
            confidence: Math.max(0.58, rescued.score),
            vx,
            vy,
            landmarks: pts,
            timestamp: nowMs,
          });
        }
      }
    }

    // 2d) ONNX 全向手框直接接力（专治重度暗光模糊、手背、侧手与厚衣遮挡）
    if (onnxBoxes.length > 0) {
      const soloPerson = persons[0];
      const soloPid = soloPerson?.personIndex ?? 0;
      const soloCx =
        soloPerson?.leftShoulder && soloPerson?.rightShoulder
          ? (soloPerson.leftShoulder.x + soloPerson.rightShoulder.x) * 0.5
          : soloPerson?.nose?.x ?? 0.5;
      const soloSw = soloPerson?.shoulderWidth ?? 0.24;
      const allowSoloGuard = opts.maxPeople === 1 || corridors.length <= 1;

      const sortedOnnx = [...onnxBoxes].sort((a, b) => b.score - a.score);
      for (const box of sortedOnnx) {
        if (!isValidOnnxHandBox(box)) continue;
        // 避免与 MediaPipe 精密手掌或 ROI 救回手重叠
        if (
          hands.some(
            (h) =>
              Math.hypot(h.anchor.x - box.cx, h.anchor.y - box.cy) < 0.085 ||
              Math.hypot(h.wrist.x - box.cx, h.wrist.y - box.cy) < 0.085,
          )
        ) {
          continue;
        }

        let ownerPid = soloPid;
        let ownerCx = soloCx;
        let ownerPerson: PersonPose | undefined = soloPerson;

        if (isMultiScene) {
          const matchedCorr = corridors.find(
            (c) => box.cx >= c.minX - 0.02 && box.cx <= c.maxX + 0.02,
          );
          if (!matchedCorr) continue;
          ownerPid = matchedCorr.personIndex;
          ownerCx = matchedCorr.cx;
          ownerPerson = matchedCorr.pose;
        } else if (allowSoloGuard && soloPerson) {
          // 单人防背景室友假手护栏（如 06 右侧背身室友）
          if (Math.abs(box.cx - soloCx) > Math.max(0.3, soloSw * 1.65)) {
            continue;
          }
        }

        const preferSide: 'Left' | 'Right' = box.cx < ownerCx ? 'Left' : 'Right';
        const altSide: 'Left' | 'Right' = preferSide === 'Left' ? 'Right' : 'Left';
        let slotSide: 'Left' | 'Right' = preferSide;
        let key = `p${ownerPid}-${slotSide}`;
        if (activeHandIds.has(key) || usedScreenSlots.has(key)) {
          // 仅单人模式下且确实靠近人物中线（<= 0.12）时才允许回退占用另一空槽，严禁跨侧撞脸
          if (!isMultiScene && Math.abs(box.cx - ownerCx) <= 0.12) {
            const altKey = `p${ownerPid}-${altSide}`;
            if (!activeHandIds.has(altKey) && !usedScreenSlots.has(altKey)) {
              slotSide = altSide;
              key = altKey;
            } else {
              continue;
            }
          } else {
            continue;
          }
        }

        const existing = this.prevHands.get(key);
        const hasRecentTrack = Boolean(existing && nowMs - existing.lastSeenMs <= 520);
        const isLockedOnnx = Boolean(hasRecentTrack && existing && existing.seenStreak >= 2);
        const nearPosePt =
          ownerPerson &&
          ((ownerPerson.leftPalm &&
            Math.hypot(ownerPerson.leftPalm.x - box.cx, ownerPerson.leftPalm.y - box.cy) < 0.22) ||
            (ownerPerson.rightPalm &&
              Math.hypot(ownerPerson.rightPalm.x - box.cx, ownerPerson.rightPalm.y - box.cy) < 0.22) ||
            (ownerPerson.leftWrist &&
              Math.hypot(ownerPerson.leftWrist.x - box.cx, ownerPerson.leftWrist.y - box.cy) < 0.22) ||
            (ownerPerson.rightWrist &&
              Math.hypot(ownerPerson.rightWrist.x - box.cx, ownerPerson.rightWrist.y - box.cy) < 0.22));

        const boxCenter = { x: box.cx, y: box.cy };
        let rawAnchor = clampToVisibleEdge(computeOnnxBoxAnchor(box));
        const boxArmLink = this.hasPoseArmLink(boxCenter, ownerPerson);
        const boxMotionEnergy = this.motion.getRegionMotionEnergy(boxCenter, 0.08, 0.12);
        const boxInFace = isPointInFaceExclusionZone(
          rawAnchor,
          ownerPerson,
          frameFaceRegions,
          box,
        );
        const isNewOnnx = !existing || nowMs - existing.lastSeenMs > 460;
        const boxSpeed = existing ? Math.hypot(existing.vx, existing.vy) : 0;
        const boxFaceDwell = boxInFace
          ? (isNewOnnx || !existing ? dtMs : existing.faceDwellMs + dtMs)
          : 0;
        // 统一分态脸区门控（彻底取消高分绕过！）
        if (
          !canPassFaceGate({
            inFace: boxInFace,
            everLockedOutsideFace: Boolean(!isNewOnnx && existing?.everLockedOutsideFace),
            handSpeed: boxSpeed,
            hasArmLink: boxArmLink,
            dwellInFaceMs: boxFaceDwell,
          })
        ) {
          this.faceRejectedCount += 1;
          continue;
        }

        const boxSkin = this.skinModel.evaluateRegion(colorGrid, box, nowMs);
        if (!hasPersonContext) {
          const allowed = shouldAllowOnnxBoxWithoutPerson({
            isLockedTrack: isLockedOnnx,
            hasActiveMediaPipeHand: hands.length > 0,
            boxScore: box.score,
            motionEnergy: boxMotionEnergy,
            boxCy: box.cy,
            hasOnnxPerson: onnxHasPerson,
          });
          if (!allowed) continue;
        }

        const isCloseupHeadOnly = Boolean(ownerPerson && activeFraming === 'hands-only');
        const isFastBlurWave = boxMotionEnergy >= 0.16;

        if (!isLockedOnnx) {
          // 静态背景杂物驻留抑制（挂壁塑料袋/椅背/挂件）
          if (
            this.clutterSuppressor.observeAndCheck(
              boxCenter,
              dtMs,
              nowMs,
              boxMotionEnergy,
              boxArmLink,
              false,
            )
          ) {
            this.clutterRejectedCount += 1;
            continue;
          }
          // 近景无肘腕（排除顶部塑料袋区 cy >= 0.26）允许运动中 ONNX 补位；普通场景无手臂连通仍须强运动 + 高分
          const allowCloseupMotionBox =
            isCloseupHeadOnly &&
            !boxArmLink &&
            box.cy >= 0.26 &&
            boxMotionEnergy >= 0.08 &&
            box.score >= 0.44;
          if (
            hasPersonContext &&
            !boxArmLink &&
            !allowCloseupMotionBox &&
            (boxMotionEnergy < 0.1 || box.score < 0.54)
          ) {
            this.clutterRejectedCount += 1;
            continue;
          }
          // 人脸自校准 YCbCr 肤色色度校验：高速模糊在白衣前混色时适度放宽，静止塑料袋仍 100% 死锁
          if (boxSkin.calibrated) {
            const minSkinRatio = isFastBlurWave ? 0.08 : 0.16;
            const blockAchromatic =
              !isFastBlurWave && boxSkin.skinRatio < 0.24 && boxSkin.achromaticRatio > 0.55;
            if (boxSkin.skinRatio < minSkinRatio || blockAchromatic) {
              this.skinRejectedCount += 1;
              continue;
            }
          }
        } else if (!boxArmLink && !isFastBlurWave && boxSkin.calibrated && boxSkin.skinRatio < 0.08) {
          // 释放误锁到静止非肤色杂物上的旧轨迹
          this.skinRejectedCount += 1;
          continue;
        }

        // 平衡阈值：真人在场且已锁定轨迹 0.26 无缝接力；靠近 Pose 的新槽位 0.38；近景运动补位 0.44；远离 Pose 的新框需 >=0.54
        const minScore = isLockedOnnx
          ? 0.26
          : nearPosePt
            ? 0.38
            : isCloseupHeadOnly && box.cy >= 0.26 && boxMotionEnergy >= 0.08
              ? 0.44
              : 0.54;
        if (box.score < minScore) continue;
        if (hasPersonContext && !isLockedOnnx && !nearPosePt && boxMotionEnergy < 0.07 && box.cy < 0.18) {
          continue;
        }
        // 已锁定轨迹的 ONNX 异步滞后补偿（仅顺向补偿且限幅 <= 0.035）
        if (isLockedOnnx && existing && onnxAgeMs > 4) {
          const ageSec = Math.min(0.06, onnxAgeMs / 1000);
          const compDx = existing.vx * ageSec * 0.35;
          const compDy = existing.vy * ageSec;
          const sameDirY = Math.sign(compDy) === Math.sign(rawAnchor.y - existing.anchor.y);
          if (sameDirY) {
            rawAnchor = clampToVisibleEdge({
              x: rawAnchor.x + Math.max(-0.02, Math.min(0.02, compDx)),
              y: rawAnchor.y + Math.max(-0.035, Math.min(0.035, compDy)),
            });
          }
        }
        const elbow = slotSide === 'Left' ? ownerPerson?.leftElbow : ownerPerson?.rightElbow;
        let rawAngle = existing?.angle ?? 0;
        if (elbow) {
          const dx = rawAnchor.x - elbow.x;
          const dy = rawAnchor.y - elbow.y;
          rawAngle = Math.max(-0.78, Math.min(0.78, (Math.atan2(dy, dx) + Math.PI / 2) * 0.72));
        }

        const prev = this.getOrCreateRecord(
          key,
          ownerPid,
          slotSide,
          rawAnchor,
          rawAnchor,
          rawAngle,
          opts.mappingMode,
          yearIsLeft,
          nowMs,
        );
        prev.seenStreak = isNewOnnx ? 1 : Math.min(20, prev.seenStreak + 1);
        prev.faceDwellMs = boxFaceDwell;
        if (isNewOnnx) {
          prev.everLockedOutsideFace = false;
        } else if (prev.seenStreak >= 2 && !boxInFace) {
          prev.everLockedOutsideFace = true;
        }
        const stableAnchor = this.stabilizeAnchor(prev, rawAnchor, 'onnx', dtSec, isNewOnnx);
        if (isNewOnnx || !prev.kalman.isInitialized()) {
          prev.kalman.reset(stableAnchor.x, stableAnchor.y, 0, 0);
        } else {
          prev.kalman.predict(dtSec, true);
        }
        const kf = prev.kalman.update(stableAnchor.x, stableAnchor.y, 0.85);
        const wrist = prev.wristFilter.filter(stableAnchor, nowMs);
        const anchor = prev.anchorFilter.filter(stableAnchor, nowMs);
        const angle = prev.angleFilter.filter(rawAngle, nowMs);

        const { vx, vy } = this.computeSmoothedVelocity(prev, wrist, kf.vx, kf.vy, dtSec, isNewOnnx);

        const raisedCheckPt: Point2D = { x: wrist.x, y: Math.min(anchor.y, wrist.y) };
        const raised =
          activeFraming === 'hands-only'
            ? raisedCheckPt.y < (prev.raised ? 0.985 : 0.96)
            : ownerPerson
              ? isWristRaisedNormalized(
                  slotSide === 'Left' ? ownerPerson.leftShoulder : ownerPerson.rightShoulder,
                  elbow,
                  raisedCheckPt,
                  ownerPerson.shoulderWidth,
                  prev.raised,
                  activeFraming,
                  Math.abs(vy),
                )
              : raisedCheckPt.y < (prev.raised ? 0.96 : 0.93);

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
        prev.personIndex = ownerPid;
        activeHandIds.add(key);
        usedScreenSlots.add(key);
        // 新槽位第 1 帧只蓄力不弹 6/7，消除单帧 ONNX 误检闪烁
        if (prev.seenStreak < 2) continue;
        this.onnxHandHits += 1;

        hands.push({
          id: key,
          personIndex: ownerPid,
          anatomicalSide: slotSide,
          label,
          anchor,
          wrist,
          angle,
          raised,
          confidence: Math.max(0.64, box.score),
          vx,
          vy,
          timestamp: nowMs,
        });
      }
    }

    // 3) 护栏内 Pose 全向手掌补齐：直接利用手掌解剖点 (15–22) 的中心与倾角（正面/背面/侧边/模糊皆可用）
    for (const p of persons) {
      const corr = corridorById.get(p.personIndex);
      const wristItems: Array<{
        wrist?: Point2D;
        wristVis: number;
        palm?: Point2D;
        handAngle?: number;
        elbow?: Point2D;
        shoulder?: Point2D;
      }> = [
        {
          wrist: p.leftWrist,
          wristVis: p.leftWristVis ?? 0,
          palm: p.leftPalm,
          handAngle: p.leftHandAngle,
          elbow: p.leftElbow,
          shoulder: p.leftShoulder,
        },
        {
          wrist: p.rightWrist,
          wristVis: p.rightWristVis ?? 0,
          palm: p.rightPalm,
          handAngle: p.rightHandAngle,
          elbow: p.rightElbow,
          shoulder: p.rightShoulder,
        },
      ];
      const cx =
        p.leftShoulder && p.rightShoulder
          ? (p.leftShoulder.x + p.rightShoulder.x) * 0.5
          : p.nose?.x ?? 0.5;

      // 先过滤有效手腕；若双腕同时存在则按屏幕 X 严格分派左/右槽，避免靠胸前中线挥舞时撞槽漏手
      const validItems = wristItems.filter((pair): pair is {
        wrist: Point2D;
        wristVis: number;
        palm?: Point2D;
        handAngle?: number;
        elbow?: Point2D;
        shoulder?: Point2D;
      } => {
        if (!pair.wrist) return false;
        const rawW = pair.wrist;
        if (rawW.x < -0.08 || rawW.x > 1.08 || rawW.y < -0.08 || rawW.y > 1.08) return false;
        if (isMultiScene && corr && (rawW.x < corr.minX - 0.03 || rawW.x > corr.maxX + 0.03)) {
          return false;
        }
        return true;
      });
      validItems.sort((a, b) => a.wrist.x - b.wrist.x);

      for (let wi = 0; wi < validItems.length; wi++) {
        const pair = validItems[wi];
        const rawW = pair.wrist;
        const slotSide: 'Left' | 'Right' =
          validItems.length === 2 ? (wi === 0 ? 'Left' : 'Right') : rawW.x < cx ? 'Left' : 'Right';
        const key = `p${p.personIndex}-${slotSide}`;
        if (activeHandIds.has(key) || usedScreenSlots.has(key)) continue;

        const existing = this.prevHands.get(key);
        const isNewPose = !existing || nowMs - existing.lastSeenMs > 460;
        const isLockedPose = Boolean(existing && !isNewPose && existing.seenStreak >= 2 && nowMs - existing.lastSeenMs <= 420);
        // 杜绝桌面/隐手低可见度脑补出 6/7：新槽位要求 wristVis >= 0.46，已锁定放宽至 0.28
        const minVis = isLockedPose ? 0.28 : 0.46;
        if (pair.wristVis < minVis) continue;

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

        const rawAnchor: Point2D = clampToVisibleEdge(
          pair.palm ?? {
            x: rawW.x,
            y: rawW.y - Math.max(0.025, p.shoulderWidth * 0.14),
          },
        );
        const poseInFace = isPointInFaceExclusionZone(rawAnchor, p, frameFaceRegions);
        const poseSpeed = existing ? Math.hypot(existing.vx, existing.vy) : 0;
        const poseFaceDwell = poseInFace
          ? (isNewPose || !existing ? dtMs : existing.faceDwellMs + dtMs)
          : 0;
        if (
          !canPassFaceGate({
            inFace: poseInFace,
            everLockedOutsideFace: Boolean(!isNewPose && existing?.everLockedOutsideFace),
            handSpeed: poseSpeed,
            hasArmLink: true,
            dwellInFaceMs: poseFaceDwell,
          })
        ) {
          this.faceRejectedCount += 1;
          continue;
        }

        let rawAngle = pair.handAngle ?? 0;
        if (pair.handAngle === undefined && pair.elbow) {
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
        prev.faceDwellMs = poseFaceDwell;
        if (isNewPose) {
          prev.everLockedOutsideFace = false;
        } else if (prev.seenStreak >= 2 && !poseInFace) {
          prev.everLockedOutsideFace = true;
        }
        const isConfirmedPerson = Boolean(pair.shoulder);
        if (!isConfirmedPerson && prev.seenStreak < 2) continue;

        const stableAnchor = this.stabilizeAnchor(prev, rawAnchor, 'pose', dtSec, isNewPose);
        if (isNewPose || !prev.kalman.isInitialized()) {
          prev.kalman.reset(stableAnchor.x, stableAnchor.y, 0, 0);
        } else {
          prev.kalman.predict(dtSec, true);
        }
        const kf = prev.kalman.update(stableAnchor.x, stableAnchor.y, 1.05);

        const w = prev.wristFilter.filter(rawW, nowMs);
        const anchor = prev.anchorFilter.filter(stableAnchor, nowMs);
        const angle = prev.angleFilter.filter(rawAngle, nowMs);

        const { vx, vy } = this.computeSmoothedVelocity(prev, w, kf.vx, kf.vy, dtSec, isNewPose);

        // 取消「高速直接绕过举手判定」后门：新槽位必须真举手，仅已举起态允许延续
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
          (isMultiScene && w.y < 0.88 && isLockedPose);
        if (!raised) continue;

        const label = sideToLabel(slotSide, opts.mappingMode, yearIsLeft);
        prev.wrist = w;
        prev.anchor = anchor;
        prev.angle = angle;
        prev.vx = vx;
        prev.vy = vy;
        prev.lastSeenMs = nowMs;
        prev.raised = raised;
        prev.label = label;
        prev.slotSide = slotSide;
        prev.personIndex = p.personIndex;
        activeHandIds.add(key);
        usedScreenSlots.add(key);
        // 新 Pose 槽位必须连续 2 帧确认才弹出 6/7
        if (prev.seenStreak < 2) continue;
        if (pair.palm) this.posePalmHits += 1;

        hands.push({
          id: key,
          personIndex: p.personIndex,
          anatomicalSide: slotSide,
          label,
          anchor,
          wrist: w,
          angle,
          raised: prev.raised,
          confidence: pair.palm ? 0.78 : 0.72,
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
      const isExitingBottom = rec.anchor.y > 0.78 && rec.vy > 0.35;
      const recSpeed = Math.hypot(rec.vx, rec.vy);
      const hasRecentMotion =
        !isMultiScene && nowMs - rec.lastMotionHitMs <= 160 && recSpeed >= 0.75;
      const maxCoastMs = isExitingBottom
        ? 110
        : hasRecentMotion
          ? MOTION_ASSIST_COASTING_MAX_MS
          : isNearEdge
            ? EDGE_COASTING_MAX_MS
            : COASTING_MAX_MS;

        // 仅允许高置信且已连续稳定 >= 3 帧（或单人 >= 2 帧）的轨迹短时滑行，消除闪现幽灵
        const canCoast =
          ageMs <= maxCoastMs &&
          rec.raised &&
          rec.seenStreak >= (isMultiScene ? 3 : 2);
        if (canCoast) {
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

        // 严格人脸排除区拦截：绝不允许掉手惯性幽灵停在用户鼻口/人脸正中央！
        const coastInFace = isPointInFaceExclusionZone(predAnchor, corr?.pose, frameFaceRegions);
        if (coastInFace) {
          rec.faceDwellMs += dtMs;
          if (!rec.everLockedOutsideFace || rec.faceDwellMs > 140) {
            this.faceRejectedCount += 1;
            continue;
          }
        }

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

        const useVerticalPriority = Math.abs(rec.vx) <= 0.55;
        const roiRx = isMultiScene ? Math.min(0.08, ownerSw * 0.4) : 0.14;
        const roiRy = isMultiScene ? 0.28 : 0.3;
        const rawMc = this.motion.findMotionCentroid(
          predAnchor,
          roiRx,
          roiRy,
          Math.max(0, minX),
          Math.min(1, maxX),
          useVerticalPriority,
          rec.vy,
        );
        // 丢弃落在脸部排除区内的运动质心（阻断点头/张嘴把旧贴纸吸到脸上）
        const mc =
          rawMc &&
          !isPointInFaceExclusionZone(rawMc.point, corr?.pose, frameFaceRegions)
            ? rawMc
            : null;
        if (mc && mc.energy > 0.12 && Number.isFinite(mc.point.x) && Number.isFinite(mc.point.y)) {
          const prevY = rec.anchor.y;
          const prevX = rec.anchor.x;
          const pullY = Math.min(0.65, 0.38 + mc.energy * 0.28);
          const pullX = useVerticalPriority
            ? Math.min(0.22, 0.08 + mc.energy * 0.14)
            : Math.min(0.48, 0.24 + mc.energy * 0.25);
          const nextX = Math.max(minX, Math.min(maxX, predAnchor.x + (mc.point.x - predAnchor.x) * pullX));
          const deltaY = Math.max(-0.075, Math.min(0.075, (mc.point.y - predAnchor.y) * pullY));
          const nextY = predAnchor.y + deltaY;
          predVx = Math.max(-4.5, Math.min(4.5, (nextX - prevX) / dtStep));
          predVy = Math.max(-7.5, Math.min(7.5, (nextY - prevY) / dtStep));
          if (!Number.isFinite(predVx)) predVx = 0;
          if (!Number.isFinite(predVy)) predVy = 0;
          predAnchor = { x: nextX, y: nextY };
          predWrist = { x: nextX, y: nextY };
          if (mc.energy > 0.14) {
            rec.lastMotionHitMs = nowMs;
          }
          // 同步推进卡尔曼与 One-Euro 滤波器状态，确保模型恢复检出时不会把贴纸往回拉
          if (rec.kalman.isInitialized()) {
            rec.kalman.predict(dtStep, true);
            const kfM = rec.kalman.update(predAnchor.x, predAnchor.y, 1.75);
            predVx = predVx * 0.65 + kfM.vx * 0.35;
            predVy = predVy * 0.6 + kfM.vy * 0.4;
          }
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

  /**
   * 时间无关平滑速度估计（消除 60fps 小 dtSec 差分尖峰）：
   * 先对瞬时差分做指数低通，再与卡尔曼速度融合并限幅。
   */
  private computeSmoothedVelocity(
    prev: PrevHandRecord,
    nextWrist: Point2D,
    kfVx: number,
    kfVy: number,
    dtSec: number,
    isNew: boolean,
  ): { vx: number; vy: number } {
    if (isNew) {
      return { vx: 0, vy: 0 };
    }
    const safeDt = Math.max(0.008, Math.min(0.15, dtSec));
    const rawVx = (nextWrist.x - prev.wrist.x) / safeDt;
    const rawVy = (nextWrist.y - prev.wrist.y) / safeDt;
    const clampedVx = Math.max(-4.5, Math.min(4.5, Number.isFinite(rawVx) ? rawVx : 0));
    const clampedVy = Math.max(-5.5, Math.min(5.5, Number.isFinite(rawVy) ? rawVy : 0));
    const alphaV = 1 - Math.exp(-16 * safeDt);
    const prevVx = Number.isFinite(prev.vx) ? prev.vx : 0;
    const prevVy = Number.isFinite(prev.vy) ? prev.vy : 0;
    const emaVx = prevVx + (clampedVx - prevVx) * alphaV;
    const emaVy = prevVy + (clampedVy - prevVy) * alphaV;
    const vx = Math.max(-4.5, Math.min(4.5, emaVx * 0.45 + kfVx * 0.55));
    const vy = Math.max(-5.5, Math.min(5.5, emaVy * 0.45 + kfVy * 0.55));
    return { vx, vy };
  }

  /**
   * 跨源切换平滑偏置吸收 + 低速微颤死区：
   * - 在 Hand / ROI / ONNX / Pose 之间切换时，全速区间都吸收瞬时静态差，杜绝阶跃抽动；
   * - 低速衰减率 9/s（~220ms），高速衰减率 18/s（~90ms），既不跳也不滞后；
   * - 再经 applyLowSpeedDeadzone 锁死低速像素微抖，高速挥舞 100% 零延迟直通。
   */
  private stabilizeAnchor(
    rec: PrevHandRecord,
    rawAnchor: Point2D,
    source: PrevHandRecord['lastSource'],
    dtSec: number,
    isNew: boolean,
  ): Point2D {
    if (isNew) {
      rec.sourceOffsetX = 0;
      rec.sourceOffsetY = 0;
      rec.lastSource = source;
      return rawAnchor;
    }

    const speedNorm = Math.hypot(rec.vx, rec.vy);
    const decayRate = speedNorm >= 1.1 ? 30 : 16;
    const decay = Math.exp(-decayRate * Math.max(0.004, Math.min(0.15, dtSec)));
    rec.sourceOffsetX *= decay;
    rec.sourceOffsetY *= decay;

    if (source !== rec.lastSource) {
      const dx = rec.anchor.x - rawAnchor.x;
      const dy = rec.anchor.y - rawAnchor.y;
      if (Math.hypot(dx, dy) <= 0.12) {
        rec.sourceOffsetX += dx;
        rec.sourceOffsetY += dy;
        const mag = Math.hypot(rec.sourceOffsetX, rec.sourceOffsetY);
        if (mag > 0.055) {
          const s = 0.055 / mag;
          rec.sourceOffsetX *= s;
          rec.sourceOffsetY *= s;
        }
      }
    }
    rec.lastSource = source;

    const aligned = clampToVisibleEdge({
      x: rawAnchor.x + rec.sourceOffsetX,
      y: rawAnchor.y + rec.sourceOffsetY,
    });
    return applyLowSpeedDeadzone(rec.anchor, aligned, speedNorm, 0.006, 0.014);
  }

  private computePointsBounds(pts: Point2D[]): { x1: number; y1: number; x2: number; y2: number } {
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    if (!Number.isFinite(minX)) return { x1: 0, y1: 0, x2: 0, y2: 0 };
    return {
      x1: Math.max(0, minX),
      y1: Math.max(0, minY),
      x2: Math.min(1, maxX),
      y2: Math.min(1, maxY),
    };
  }

  /**
   * 判断候选点是否与 Pose 手臂链（手腕/手掌或肘->腕前臂外延）连通，
   * 用于区分真人手部与身旁无连通的静止塑料袋/背景杂物。
   */
  private hasPoseArmLink(pt: Point2D, person: PersonPose | undefined): boolean {
    if (!person) return false;
    const radius = Math.max(0.18, person.shoulderWidth * 0.85);
    const sides: Array<{ wrist?: Point2D; palm?: Point2D; elbow?: Point2D; vis: number }> = [
      {
        wrist: person.leftWrist,
        palm: person.leftPalm,
        elbow: person.leftElbow,
        vis: person.leftWristVis ?? 0,
      },
      {
        wrist: person.rightWrist,
        palm: person.rightPalm,
        elbow: person.rightElbow,
        vis: person.rightWristVis ?? 0,
      },
    ];
    for (let i = 0; i < sides.length; i++) {
      const s = sides[i];
      if (s.vis < 0.3) continue;
      if (s.wrist && pointDist(pt, s.wrist) <= radius) return true;
      if (s.palm && pointDist(pt, s.palm) <= radius) return true;
      if (s.elbow && s.wrist) {
        const vx = s.wrist.x - s.elbow.x;
        const vy = s.wrist.y - s.elbow.y;
        const len2 = vx * vx + vy * vy;
        if (len2 > 1e-4) {
          // 沿前臂外延至 1.45 倍长度，覆盖高速甩手或手掌前探
          const t = Math.max(0.2, Math.min(1.45, ((pt.x - s.elbow.x) * vx + (pt.y - s.elbow.y) * vy) / len2));
          const projX = s.elbow.x + vx * t;
          const projY = s.elbow.y + vy * t;
          if (Math.hypot(pt.x - projX, pt.y - projY) <= Math.max(0.1, person.shoulderWidth * 0.45)) {
            return true;
          }
        }
      }
    }
    return false;
  }

  /**
   * 方案 3 主干路径：YOLOX-Nano（Web Worker / WebGPU-or-WASM）+ ByteTrack 两阶段关联 + ZNCC 局部光流补帧。
   * - 默认隐藏骨架（showSkeleton=false）时完全跳过主线程 MediaPipe Pose/Hand，彻底解放主线程至 50–60 FPS。
   * - 仅当用户手动开启荧光骨架时，才按隔帧节奏调用 PoseLandmarker 生成骨架叠加层。
   */
  private detectYoloxPrimary(
    video: HTMLVideoElement,
    nowMs: number,
    opts: TrackerOptions,
  ): TrackingFrame {
    const dtSec = opts.forcedDtSec
      ? Math.min(0.15, Math.max(0.008, opts.forcedDtSec))
      : this.lastYoloxDetectMs > 0
        ? Math.min(0.15, Math.max(0.008, (nowMs - this.lastYoloxDetectMs) / 1000))
        : 1 / 60;
    this.lastYoloxDetectMs = nowMs;
    this.lastVideoTime = video.currentTime;
    const dtMs = dtSec * 1000;
    const instFps = 1 / dtSec;
    this.smoothFps = this.smoothFps > 0 ? this.smoothFps * 0.85 + instFps * 0.15 : instFps;
    this.inferTick += 1;

    const yearIsLeft = opts.yearIsLeft ?? true;
    const priority = opts.forceInfer ? 'quality' : (opts.priority ?? 'fps');

    // 1) 按需骨架：仅 showSkeleton === true 时才跑主线程 PoseLandmarker
    let persons: PersonPose[] = [];
    if (opts.showSkeleton && this.poseLandmarker) {
      const shouldRunPose =
        opts.forceInfer ||
        !this.cachedPoseResult.landmarks ||
        this.cachedPoseResult.landmarks.length === 0 ||
        this.inferTick % 2 === 0 ||
        nowMs - this.lastPoseDetectMs >= 90;
      if (shouldRunPose) {
        try {
          const inferInput = this.prepareInferInput(video, priority, Boolean(opts.forceInfer), opts.inferMaxDim);
          const inferTs = Math.max(this.lastInferTsMs + 1, Math.round(nowMs));
          this.lastInferTsMs = inferTs;
          this.cachedPoseResult = this.poseLandmarker.detectForVideo(inferInput, inferTs);
          this.lastPoseDetectMs = nowMs;
        } catch {
          // 骨架可选，异常不影响主干手部追踪
        }
      }
      const rawPoses = this.cachedPoseResult.landmarks ?? [];
      persons = rawPoses
        .filter((lmList) => lmList[11] && lmList[12])
        .slice(0, opts.maxPeople > 0 ? opts.maxPeople : UNLIMITED_MAX_POSES)
        .map((lmList, idx) => {
          const pts = lmList.map((lm) => mapPoint(lm, opts.mirror));
          const leftShoulder = isVisible(lmList[11], 0.24) ? pts[11] : undefined;
          const rightShoulder = isVisible(lmList[12], 0.24) ? pts[12] : undefined;
          const shoulderWidth =
            leftShoulder && rightShoulder ? Math.max(0.08, pointDist(leftShoulder, rightShoulder)) : 0.22;
          const nose = isVisible(lmList[0], 0.25) ? pts[0] : undefined;
          const facePts: Point2D[] = [];
          for (let fi = 0; fi <= 10; fi++) {
            if (isVisible(lmList[fi], 0.25)) facePts.push(pts[fi]);
          }
          return {
            personIndex: idx,
            landmarks: pts,
            shoulderWidth,
            nose,
            faceBox: computePoseFaceBox(facePts, shoulderWidth, nose),
            leftShoulder,
            rightShoulder,
            leftElbow: isVisible(lmList[13], 0.22) ? pts[13] : undefined,
            rightElbow: isVisible(lmList[14], 0.22) ? pts[14] : undefined,
            leftWrist: isVisible(lmList[15], MIN_POSE_VISIBILITY) ? pts[15] : undefined,
            rightWrist: isVisible(lmList[16], MIN_POSE_VISIBILITY) ? pts[16] : undefined,
          };
        });
    }

    // 2) 非阻塞调度后台 ONNX Worker 全频率运行（WebGPU 可达 3–6ms，WASM 约 18–25ms）
    if (!opts.forceInfer) {
      const targetInterval = opts.onnxIntervalMs ? Math.min(opts.onnxIntervalMs, 18) : 16;
      this.onnx.scheduleIfIdle(
        video,
        nowMs,
        opts.mirror,
        this.motion.getAverageLuma(),
        targetInterval,
      );
    }

    const onnxRes = this.onnx.getFreshResult(nowMs, video.currentTime, 240);
    const recentHeadFaces = this.onnx.getRecentHeadFaceBoxes(nowMs, video.currentTime, 450);
    const recentBodies = this.onnx.getRecentBodyBoxes(nowMs, video.currentTime, 450);

    if (recentBodies.length > 0) {
      this.cachedBodyBoxes = recentBodies;
      this.cachedBodyBoxesMs = nowMs;
    }
    const activeBodies =
      recentBodies.length > 0
        ? recentBodies
        : this.cachedBodyBoxesMs >= 0 && nowMs - this.cachedBodyBoxesMs <= 450
          ? this.cachedBodyBoxes
          : [];
    this.lastYoloxBodyCount = activeBodies.length;

    // 3) 构建脸区排除框与刷新 2×2 全协方差马氏肤色模型
    const freshFaceRegions: FaceExclusionBox[] = [];
    const skinCalBoxes: Array<{ x1: number; y1: number; x2: number; y2: number }> = [];
    for (const hf of recentHeadFaces) {
      freshFaceRegions.push({ x1: hf.x1, y1: hf.y1, x2: hf.x2, y2: hf.y2, kind: hf.kind });
      if (hf.kind === 'face') skinCalBoxes.push(hf);
    }
    for (const p of persons) {
      if (p.faceBox) {
        freshFaceRegions.push({ ...p.faceBox, kind: 'pose' });
        skinCalBoxes.push(p.faceBox);
      }
    }
    if (freshFaceRegions.length > 0) {
      this.cachedFaceRegions = freshFaceRegions;
      this.cachedFaceRegionsMs = nowMs;
    }
    const frameFaceRegions =
      freshFaceRegions.length > 0
        ? freshFaceRegions
        : this.cachedFaceRegionsMs >= 0 && nowMs - this.cachedFaceRegionsMs <= 450
          ? this.cachedFaceRegions
          : [];

    const hasNewOnnx = onnxRes.seqId > 0 && onnxRes.seqId !== this.lastConsumedOnnxSeq;
    const colorGrid = this.motion.getColorGrid();
    const lumaGrid = this.motion.getLumaGrid();
    if (
      colorGrid &&
      skinCalBoxes.length > 0 &&
      (!this.skinModel.isCalibrated(nowMs) || (hasNewOnnx && this.inferTick % 5 === 1))
    ) {
      this.skinModel.updateFromFaceBoxes(colorGrid, skinCalBoxes, nowMs);
    }

    // 4) 由 YOLOX Body/Head/Face 构建人物专属水平护栏
    const { corridors, updatedTracked } = buildYoloxPersonCorridors(
      activeBodies,
      recentHeadFaces,
      this.trackedPersons,
      nowMs,
      this.nextPersonIdRef,
      opts.maxPeople,
    );
    this.trackedPersons = updatedTracked;
    this.lastCorridors = corridors;
    const corridorById = new Map<number, YoloxPersonCorridor>(
      corridors.map((c) => [c.personIndex, c]),
    );
    const isMultiScene = corridors.length >= 2;
    const hasPersonContext = corridors.length > 0 || onnxRes.hasPerson;

    // 推断拍摄构图（无 Body 且仅头/无头视为近景 hands-only 或 seated）
    let activeFraming: DetectedFraming;
    if (opts.framingMode && opts.framingMode !== 'auto') {
      activeFraming = opts.framingMode;
      this.lastFraming = activeFraming;
    } else if (activeBodies.length > 0) {
      const topBody = activeBodies[0];
      const bh = topBody.y2 - topBody.y1;
      activeFraming = bh >= 0.72 ? 'standing' : 'seated';
      this.lastFraming = activeFraming;
    } else if (recentHeadFaces.length > 0) {
      activeFraming = 'seated';
      this.lastFraming = activeFraming;
    } else {
      activeFraming = 'hands-only';
      this.lastFraming = activeFraming;
    }

    const activeHandIds = this.reuseActiveHandIds;
    const usedScreenSlots = this.reuseUsedSlots;
    activeHandIds.clear();
    usedScreenSlots.clear();
    const hands: HandState[] = [];

    const isNearBodyOrTorso = (pt: Point2D, corr: YoloxPersonCorridor | undefined): boolean => {
      if (!corr) return false;
      if (corr.bodyBox) {
        const b = corr.bodyBox;
        const bw = b.x2 - b.x1;
        const bh = b.y2 - b.y1;
        const padX = Math.max(0.14, bw * 0.42);
        const padY = Math.max(0.1, bh * 0.2);
        return (
          pt.x >= b.x1 - padX &&
          pt.x <= b.x2 + padX &&
          pt.y >= b.y1 - padY &&
          pt.y <= b.y2 + padY
        );
      }
      return (
        Math.abs(pt.x - corr.cx) <= Math.max(0.32, corr.shoulderWidth * 1.45) &&
        pt.y >= Math.max(0.16, corr.cy - 0.35)
      );
    };

    const getEstAngle = (anchor: Point2D, corr: YoloxPersonCorridor | undefined, side: 'Left' | 'Right'): number => {
      const shoulderX = corr
        ? side === 'Left'
          ? corr.cx - corr.shoulderWidth * 0.42
          : corr.cx + corr.shoulderWidth * 0.42
        : anchor.x;
      const shoulderY = corr ? corr.cy + 0.04 : anchor.y + 0.18;
      const dx = anchor.x - shoulderX;
      const dy = anchor.y - shoulderY;
      return Math.max(-0.72, Math.min(0.72, (Math.atan2(dy, dx) + Math.PI / 2) * 0.65));
    };

    // 5) 消费新 ONNX 推理结果 → ByteTrack 两阶段关联（高分出生 / 低分仅续命）
    if (hasNewOnnx) {
      this.lastConsumedOnnxSeq = onnxRes.seqId;
      const soloCorr = corridors[0];
      const validBoxes = onnxRes.boxes.filter((box) => {
        if (!isValidOnnxHandBox(box)) return false;
        if (!isMultiScene && soloCorr && Math.abs(box.cx - soloCorr.cx) > Math.max(0.36, soloCorr.shoulderWidth * 1.75)) {
          return false;
        }
        return true;
      });

      const snapshots: ByteTrackSnapshot[] = [];
      for (const [k, rec] of this.prevHands.entries()) {
        const ageMs = nowMs - rec.lastSeenMs;
        if (ageMs > 460) continue;
        const predSec = Math.min(0.12, Math.max(0.008, ageMs / 1000));
        snapshots.push({
          id: k,
          personIndex: rec.personIndex,
          side: rec.slotSide,
          anchor: rec.anchor,
          predictedAnchor: predictPointWithDamping(rec.anchor, rec.vx, rec.vy, predSec, 8, true),
          lastBox: rec.lastBox,
          seenStreak: rec.seenStreak,
          ageMs,
          everLockedOutsideFace: rec.everLockedOutsideFace,
        });
      }

      const recentTrackedAge = 380;
      const bt = associateByteTrack(validBoxes, snapshots, corridors, {
        highThresh: 0.34,
        lowThresh: 0.18,
        maxAgeLowMs: recentTrackedAge,
      });

      const applyMatchedBox = (box: OnnxHandBox, trackId: string, isLowStage: boolean) => {
        const existing = this.prevHands.get(trackId);
        if (!existing) return;
        const corr = corridorById.get(existing.personIndex);
        let rawAnchor = clampToVisibleEdge(computeOnnxBoxAnchor(box));
        const inFace = isPointInFaceExclusionZone(rawAnchor, undefined, frameFaceRegions, box);
        const handSpeed = Math.hypot(existing.vx, existing.vy);
        const faceDwell = inFace ? existing.faceDwellMs + dtMs : 0;
        const nearBody = isNearBodyOrTorso(rawAnchor, corr);

        if (
          !canPassFaceGate({
            inFace,
            everLockedOutsideFace: existing.everLockedOutsideFace,
            handSpeed,
            hasArmLink: nearBody,
            dwellInFaceMs: faceDwell,
          })
        ) {
          this.faceRejectedCount += 1;
          return;
        }

        const boxMotion = this.motion.getRegionMotionEnergy({ x: box.cx, y: box.cy }, 0.08, 0.12);
        const isFastBlur = boxMotion >= 0.16;
        if (!nearBody && !isFastBlur) {
          const skin = this.skinModel.evaluateRegion(colorGrid, box, nowMs);
          if (skin.calibrated && skin.skinRatio < 0.08) {
            this.skinRejectedCount += 1;
            return;
          }
        }

        // ONNX 异步滞后顺向微幅补偿（限幅 <= 0.03）
        if (onnxRes.ageMs > 4 && existing.seenStreak >= 2) {
          const ageSec = Math.min(0.055, onnxRes.ageMs / 1000);
          const compDy = existing.vy * ageSec;
          if (Math.sign(compDy) === Math.sign(rawAnchor.y - existing.anchor.y)) {
            rawAnchor = clampToVisibleEdge({
              x: rawAnchor.x + Math.max(-0.018, Math.min(0.018, existing.vx * ageSec * 0.3)),
              y: rawAnchor.y + Math.max(-0.03, Math.min(0.03, compDy)),
            });
          }
        }

        existing.seenStreak = Math.min(20, existing.seenStreak + 1);
        existing.faceDwellMs = faceDwell;
        if (!inFace && existing.seenStreak >= 2) {
          existing.everLockedOutsideFace = true;
        }
        existing.lastBox = { x1: box.x1, y1: box.y1, x2: box.x2, y2: box.y2 };
        existing.lastSource = 'onnx';

        // 固化实测胜出的低速防抖方案：温和死区 + 卡尔曼 + 速度自适应 One-Euro
        const deadzoned = applyLowSpeedDeadzone(
          existing.anchor,
          rawAnchor,
          handSpeed,
          0.007,
          0.015,
        );
        if (!existing.kalman.isInitialized()) {
          existing.kalman.reset(deadzoned.x, deadzoned.y, 0, 0);
        } else {
          existing.kalman.predict(dtSec, true);
        }
        const kf = existing.kalman.update(deadzoned.x, deadzoned.y, isLowStage ? 1.1 : 0.62);
        const anchor: Point2D = existing.yoloxEuroFilter.filter({ x: kf.x, y: kf.y }, nowMs);
        const angle = existing.angleFilter.filter(getEstAngle(anchor, corr, existing.slotSide), nowMs);
        const { vx, vy } = this.computeSmoothedVelocity(existing, anchor, kf.vx, kf.vy, dtSec, false);

        existing.anchor = anchor;
        existing.wrist = anchor;
        existing.angle = angle;
        existing.vx = vx;
        existing.vy = vy;
        existing.lastSeenMs = nowMs;
        existing.raised = anchor.y < 0.96;
        existing.label = sideToLabel(existing.slotSide, opts.mappingMode, yearIsLeft);
        if (boxMotion >= 0.14) existing.lastMotionHitMs = nowMs;

        // 非脸区且较清晰框刷新 ZNCC 光流模板
        if (lumaGrid && !inFace && box.score >= 0.34) {
          this.patchTracker.updateTemplate(
            trackId,
            anchor,
            lumaGrid.curr,
            lumaGrid.width,
            lumaGrid.height,
            nowMs,
          );
        }

        activeHandIds.add(trackId);
        usedScreenSlots.add(trackId);
        if (existing.seenStreak < 2) return;

        if (isLowStage) this.byteTrackLowHits += 1;
        this.onnxHandHits += 1;
        hands.push({
          id: trackId,
          personIndex: existing.personIndex,
          anatomicalSide: existing.slotSide,
          label: existing.label,
          anchor,
          wrist: anchor,
          angle,
          raised: true,
          confidence: Math.max(0.56, box.score),
          vx,
          vy,
          timestamp: nowMs,
        });
      };

      for (const m of bt.matchedHigh) {
        applyMatchedBox(validBoxes[m.detIndex], m.trackId, false);
      }
      for (const m of bt.matchedLow) {
        applyMatchedBox(validBoxes[m.detIndex], m.trackId, true);
      }

      // Stage 1 未匹配的高分框 → 四重拒识门控后允许新建轨迹（低分框绝不出生！）
      const highBirths = bt.unmatchedHigh
        .map((idx) => validBoxes[idx])
        .sort((a, b) => b.score - a.score);

      for (const box of highBirths) {
        if (
          hands.some(
            (h) => Math.hypot(h.anchor.x - box.cx, h.anchor.y - box.cy) < 0.085,
          )
        ) {
          continue;
        }

        let ownerPid = 0;
        let ownerCx = 0.5;
        let ownerCorr: YoloxPersonCorridor | undefined;
        if (isMultiScene) {
          const matchedCorr = corridors.find(
            (c) => box.cx >= c.minX - 0.025 && box.cx <= c.maxX + 0.025,
          );
          if (!matchedCorr) continue;
          ownerPid = matchedCorr.personIndex;
          ownerCx = matchedCorr.cx;
          ownerCorr = matchedCorr;
        } else if (corridors.length === 1) {
          ownerPid = corridors[0].personIndex;
          ownerCx = corridors[0].cx;
          ownerCorr = corridors[0];
        } else if (opts.maxPeople > 0 && opts.maxPeople !== 1) {
          ownerPid = box.cx < 0.5 ? 0 : Math.min(opts.maxPeople - 1, 0);
        }

        const preferSide: 'Left' | 'Right' = box.cx < ownerCx ? 'Left' : 'Right';
        const altSide: 'Left' | 'Right' = preferSide === 'Left' ? 'Right' : 'Left';
        let slotSide: 'Left' | 'Right' = preferSide;
        let key = `p${ownerPid}-${slotSide}`;
        if (activeHandIds.has(key) || usedScreenSlots.has(key)) {
          if (!isMultiScene && Math.abs(box.cx - ownerCx) <= 0.12) {
            const altKey = `p${ownerPid}-${altSide}`;
            if (!activeHandIds.has(altKey) && !usedScreenSlots.has(altKey)) {
              slotSide = altSide;
              key = altKey;
            } else {
              continue;
            }
          } else {
            continue;
          }
        }

        const rawAnchor = clampToVisibleEdge(computeOnnxBoxAnchor(box));
        const boxCenter = { x: box.cx, y: box.cy };
        const inFace = isPointInFaceExclusionZone(rawAnchor, undefined, frameFaceRegions, box);
        if (
          !canPassFaceGate({
            inFace,
            everLockedOutsideFace: false,
            handSpeed: 0,
            hasArmLink: false,
            dwellInFaceMs: dtMs,
          })
        ) {
          this.faceRejectedCount += 1;
          continue;
        }

        const boxMotion = this.motion.getRegionMotionEnergy(boxCenter, 0.08, 0.12);
        const nearBody = isNearBodyOrTorso(boxCenter, ownerCorr);
        const isFastBlur = boxMotion >= 0.16;

        if (!hasPersonContext) {
          const allowed = shouldAllowOnnxBoxWithoutPerson({
            isLockedTrack: false,
            hasActiveMediaPipeHand: hands.length > 0,
            boxScore: box.score,
            motionEnergy: boxMotion,
            boxCy: box.cy,
            hasOnnxPerson: onnxRes.hasPerson,
          });
          if (!allowed) continue;
        }

        // 静态背景杂物驻留抑制（挂壁塑料袋/椅背/挂件）
        if (
          this.clutterSuppressor.observeAndCheck(
            boxCenter,
            dtMs,
            nowMs,
            boxMotion,
            nearBody && box.cy >= 0.28,
            false,
          )
        ) {
          this.clutterRejectedCount += 1;
          continue;
        }

        // 远离人体躯干且静止的高分框（如画面右上角挂着的白塑料袋）直接拒识
        if (hasPersonContext && !nearBody && boxMotion < 0.12) {
          this.clutterRejectedCount += 1;
          continue;
        }

        // 2×2 全协方差马氏距离肤色校验
        const skin = this.skinModel.evaluateRegion(colorGrid, box, nowMs);
        if (skin.calibrated) {
          const minSkinRatio = isFastBlur ? 0.08 : 0.16;
          const blockAchromatic =
            !isFastBlur && skin.skinRatio < 0.24 && skin.achromaticRatio > 0.55;
          if (skin.skinRatio < minSkinRatio || blockAchromatic) {
            this.skinRejectedCount += 1;
            continue;
          }
        }

        const existing = this.prevHands.get(key);
        const isNew = !existing || nowMs - existing.lastSeenMs > 460;
        const rawAngle = getEstAngle(rawAnchor, ownerCorr, slotSide);
        const prev = this.getOrCreateRecord(
          key,
          ownerPid,
          slotSide,
          rawAnchor,
          rawAnchor,
          rawAngle,
          opts.mappingMode,
          yearIsLeft,
          nowMs,
        );
        prev.seenStreak = isNew ? 1 : Math.min(20, prev.seenStreak + 1);
        prev.faceDwellMs = 0;
        prev.lastBox = { x1: box.x1, y1: box.y1, x2: box.x2, y2: box.y2 };
        prev.lastSource = 'onnx';
        if (isNew) {
          prev.everLockedOutsideFace = false;
          prev.kalman.reset(rawAnchor.x, rawAnchor.y, 0, 0);
          prev.yoloxEuroFilter.reset();
          prev.yoloxEuroFilter.filter(rawAnchor, nowMs);
          prev.vx = 0;
          prev.vy = 0;
        } else {
          prev.everLockedOutsideFace = !inFace && prev.seenStreak >= 2;
          prev.kalman.predict(dtSec, true);
          const kf = prev.kalman.update(rawAnchor.x, rawAnchor.y, 0.72);
          prev.anchor = { x: kf.x, y: kf.y };
          prev.wrist = prev.anchor;
          prev.vx = kf.vx;
          prev.vy = kf.vy;
        }
        prev.anchor = isNew ? rawAnchor : prev.anchor;
        prev.wrist = prev.anchor;
        prev.angle = prev.angleFilter.filter(rawAngle, nowMs);
        prev.lastSeenMs = nowMs;
        prev.raised = true;
        prev.label = sideToLabel(slotSide, opts.mappingMode, yearIsLeft);
        prev.slotSide = slotSide;
        prev.personIndex = ownerPid;
        if (boxMotion >= 0.14) prev.lastMotionHitMs = nowMs;

        if (lumaGrid && !inFace) {
          this.patchTracker.updateTemplate(
            key,
            prev.anchor,
            lumaGrid.curr,
            lumaGrid.width,
            lumaGrid.height,
            nowMs,
          );
        }

        activeHandIds.add(key);
        usedScreenSlots.add(key);
        // 新轨迹连续 3 帧确认才弹出 6/7（单人高分 >= 0.56 允许 2 帧快出），大幅压制 06/05 短命幽灵闪现
        const minBirthStreak = !isMultiScene && box.score >= 0.56 ? 2 : 3;
        if (prev.seenStreak < minBirthStreak) continue;

        this.onnxHandHits += 1;
        hands.push({
          id: key,
          personIndex: ownerPid,
          anatomicalSide: slotSide,
          label: prev.label,
          anchor: prev.anchor,
          wrist: prev.wrist,
          angle: prev.angle,
          raised: true,
          confidence: Math.max(0.6, box.score),
          vx: prev.vx,
          vy: prev.vy,
          timestamp: nowMs,
        });
      }
    }

    // 6) 帧间 60Hz ZNCC 局部光流补帧 + 短时卡尔曼惯性接力（未拿到新 ONNX 推理或本帧短暂漏检的轨迹）
    const seenLabelsNow = new Set<HandLabel>();
    for (const h of hands) seenLabelsNow.add(h.label);
    const singleLock = opts.maxPeople === 1 || corridors.length === 1;

    for (const [k, rec] of this.prevHands.entries()) {
      if (activeHandIds.has(k)) continue;
      let covered = false;
      for (let i = 0; i < hands.length; i++) {
        if (pointDist(hands[i].anchor, rec.anchor) < 0.07) {
          covered = true;
          break;
        }
      }
      if (covered) continue;

      const ageMs = nowMs - rec.lastSeenMs;
      const isNearEdge =
        rec.anchor.x < 0.13 || rec.anchor.x > 0.87 || rec.anchor.y < 0.14 || rec.anchor.y > 0.84;
      const isExitingBottom = rec.anchor.y > 0.78 && rec.vy > 0.35;
      const recSpeed = Math.hypot(rec.vx, rec.vy);
      const hasRecentFlow = nowMs - rec.lastFlowHitMs <= 160;
      const hasRecentMotion =
        !isMultiScene && nowMs - rec.lastMotionHitMs <= 160 && recSpeed >= 0.65;
      const maxCoastMs = isExitingBottom
        ? 110
        : hasRecentFlow || hasRecentMotion
          ? 340
          : isNearEdge
            ? 260
            : 200;

        // 仅允许高置信且已连续稳定 >= 3 帧（或单人 >= 2 帧）的轨迹短时滑行，消除闪现幽灵
        const canCoast =
          ageMs <= maxCoastMs &&
          rec.raised &&
          rec.seenStreak >= (isMultiScene ? 3 : 2);
        if (canCoast) {
        const lbl = sideToLabel(rec.slotSide, opts.mappingMode, yearIsLeft);
        if (singleLock && seenLabelsNow.has(lbl)) continue;

        const corr = corridorById.get(rec.personIndex);
        if (isMultiScene && !corr) continue;

        const dtStep = Math.min(0.05, Math.max(0.008, dtSec));
        const localMotion = this.motion.getRegionMotionEnergy(rec.anchor, 0.06, 0.09);
        const isStaticHold = recSpeed < 0.25 && localMotion < 0.045;

        const ownerCx = corr?.cx ?? 0.5;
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

        let predAnchor: Point2D;
        let usedFlow = false;
        let coastInFace = false;

        if (isStaticHold) {
          // 静止光流门控：手几乎未动时跳过 predict 漂移与 80×96 光流反推卡尔曼，根治像素级微颤
          predAnchor = {
            x: Math.max(minX, Math.min(maxX, rec.anchor.x)),
            y: Math.max(-0.05, Math.min(1.05, rec.anchor.y)),
          };
          rec.vx *= 0.7;
          rec.vy *= 0.7;
          this.staticFlowGatedHits += 1;
          coastInFace = isPointInFaceExclusionZone(predAnchor, undefined, frameFaceRegions);
          if (coastInFace) {
            rec.faceDwellMs += dtMs;
            if (!rec.everLockedOutsideFace || rec.faceDwellMs > 140) {
              this.faceRejectedCount += 1;
              continue;
            }
          }
        } else {
          const pred = rec.kalman.isInitialized()
            ? rec.kalman.predict(dtStep, true)
            : { ...predictPointWithDamping(rec.anchor, rec.vx, rec.vy, dtStep, 9, true), vx: rec.vx * 0.9, vy: rec.vy * 0.9 };

          predAnchor = {
            x: Math.max(-0.06, Math.min(1.06, pred.x)),
            y: Math.max(-0.05, Math.min(1.05, pred.y)),
          };
          predAnchor.x = Math.max(minX, Math.min(maxX, predAnchor.x));

          coastInFace = isPointInFaceExclusionZone(predAnchor, undefined, frameFaceRegions);
          if (coastInFace) {
            rec.faceDwellMs += dtMs;
            if (!rec.everLockedOutsideFace || rec.faceDwellMs > 140) {
              this.faceRejectedCount += 1;
              continue;
            }
          }

          if (lumaGrid && !coastInFace) {
            const searchRx = isMultiScene ? 0.07 : 0.11;
            const searchRy = 0.18;
            const flow = this.patchTracker.track(
              k,
              lumaGrid.curr,
              lumaGrid.width,
              lumaGrid.height,
              predAnchor,
              searchRx,
              searchRy,
              Math.max(0, minX),
              Math.min(1, maxX),
            );
            if (flow && flow.corr >= 0.5 && !isPointInFaceExclusionZone(flow.point, undefined, frameFaceRegions)) {
              const kfF = rec.kalman.update(flow.point.x, flow.point.y, 1.3);
              predAnchor = {
                x: Math.max(minX, Math.min(maxX, kfF.x)),
                y: Math.max(-0.05, Math.min(1.05, kfF.y)),
              };
              rec.vx = kfF.vx;
              rec.vy = kfF.vy;
              rec.lastFlowHitMs = nowMs;
              this.opticalFlowHits += 1;
              usedFlow = true;
            }
          }

          // 高速模糊时若光流纹理失锁，回退前缘帧差质心（严禁落入脸区）
          if (!usedFlow && recSpeed >= 0.65) {
            const roiRx = isMultiScene ? 0.08 : 0.13;
            const rawMc = this.motion.findMotionCentroid(
              predAnchor,
              roiRx,
              0.26,
              Math.max(0, minX),
              Math.min(1, maxX),
              Math.abs(rec.vx) <= 0.55,
              rec.vy,
            );
            if (rawMc && rawMc.energy > 0.14 && !isPointInFaceExclusionZone(rawMc.point, undefined, frameFaceRegions)) {
              const kfM = rec.kalman.update(rawMc.point.x, rawMc.point.y, 1.7);
              predAnchor = {
                x: Math.max(minX, Math.min(maxX, kfM.x)),
                y: Math.max(-0.05, Math.min(1.05, kfM.y)),
              };
              rec.vx = kfM.vx;
              rec.vy = kfM.vy;
              rec.lastMotionHitMs = nowMs;
            }
          }
        }

        predAnchor = rec.yoloxEuroFilter.filter(predAnchor, nowMs);
        predAnchor = {
          x: Math.max(minX, Math.min(maxX, predAnchor.x)),
          y: Math.max(-0.05, Math.min(1.05, predAnchor.y)),
        };

        const decay = Math.max(0.28, 1 - ageMs / maxCoastMs);
        rec.anchor = predAnchor;
        rec.wrist = predAnchor;
        seenLabelsNow.add(lbl);

        hands.push({
          id: k,
          personIndex: rec.personIndex,
          anatomicalSide: rec.slotSide,
          label: lbl,
          anchor: predAnchor,
          wrist: predAnchor,
          angle: rec.angle,
          raised: true,
          confidence: usedFlow ? 0.72 : 0.42 * decay,
          vx: rec.vx,
          vy: rec.vy,
          timestamp: nowMs,
        });
      } else if (ageMs > 700) {
        this.prevHands.delete(k);
        this.patchTracker.remove(k);
      }
    }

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
        lastFlowHitMs: 0,
        seenStreak: 0,
        outlierStreak: 0,
        everLockedOutsideFace: false,
        faceDwellMs: 0,
        raised: false,
        label: sideToLabel(slotSide, mappingMode, yearIsLeft),
        slotSide,
        personIndex,
        lastSource: 'hand',
        sourceOffsetX: 0,
        sourceOffsetY: 0,
        wristFilter: new OneEuroFilter2D(1.5, 1.8, 2.0, 2.8, 2.0),
        anchorFilter: new OneEuroFilter2D(1.4, 1.8, 1.8, 2.8, 2.0),
        yoloxEuroFilter: new OneEuroFilter2D(0.75, 2.6, 1.0, 3.6, 1.6),
        angleFilter: new OneEuroFilter1D(1.0, 0.25, 1.0),
        kalman: new HandKalman2D(1.8, 8.5, 0.0012, 0.0009),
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
    try {
      this.roiHandLandmarker?.close();
    } catch {
      // 忽略释放异常
    }
    this.onnx.dispose();
    this.poseLandmarker = null;
    this.handLandmarker = null;
    this.roiHandLandmarker = null;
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
