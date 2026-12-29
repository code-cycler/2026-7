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
import {
  OneEuroFilter1D,
  OneEuroFilter2D,
  SideVoter,
  assignStablePersonIds,
  detectFramingMode,
  inferSideWithSpatialFallback,
  isWristRaisedNormalized,
  matchHandsToPoses,
  pointDist,
  type HandDetectionCandidate,
  type TrackedPersonCenter,
} from './trackingMath.ts';

const WASM_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm';
const POSE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';
const HAND_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

// 放宽可见度与延续窗口：专治厚羽绒服遮挡 + 快速甩手运动模糊
const MIN_POSE_VISIBILITY = 0.24;
const COASTING_MAX_MS = 260;

interface PrevHandRecord {
  wrist: Point2D;
  anchor: Point2D;
  angle: number;
  vy: number;
  lastSeenMs: number;
  raised: boolean;
  label: HandLabel;
  anatomicalSide: 'Left' | 'Right';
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
  /** 拍摄模式：自动 / 坐姿 / 站姿 / 仅双手 */
  framingMode?: FramingMode;
  /** 两次视觉模型推理的最小间隔（毫秒），默认 ~32ms (≈30 FPS) */
  minDetectIntervalMs?: number;
}

function mapPoint(pt: NormalizedLandmark, mirror: boolean): Point2D {
  return {
    x: mirror ? 1 - pt.x : pt.x,
    y: pt.y,
  };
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
  private trackedPersons: TrackedPersonCenter[] = [];
  private nextPersonIdRef = { value: 0 };
  private lastFraming: DetectedFraming = 'standing';
  private framingStableCount = 0;
  private pendingFraming: DetectedFraming = 'standing';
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
        minPoseDetectionConfidence: 0.38,
        minPosePresenceConfidence: 0.35,
        minTrackingConfidence: 0.32,
      });
    } catch {
      return await PoseLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: 'CPU' },
        runningMode: 'VIDEO',
        numPoses,
        minPoseDetectionConfidence: 0.38,
        minPosePresenceConfidence: 0.35,
        minTrackingConfidence: 0.32,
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
        // 降低手部检测/追踪门槛，大幅提升高速上下挥舞产生运动模糊时的检出率
        minHandDetectionConfidence: 0.3,
        minHandPresenceConfidence: 0.28,
        minTrackingConfidence: 0.25,
      });
    } catch {
      return await HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: 'CPU' },
        runningMode: 'VIDEO',
        numHands,
        minHandDetectionConfidence: 0.3,
        minHandPresenceConfidence: 0.28,
        minTrackingConfidence: 0.25,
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

    // 1) 解析人体姿态并过滤低 visibility 幽灵手腕 + 分配稳定多人 ID（避免 P1/P2 互换串人）
    const rawPoses = poseResult.landmarks ?? [];
    const centers: Point2D[] = rawPoses.map((lmList) => {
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

    const persons: PersonPose[] = rawPoses.map((lmList, idx) => {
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
      const firstRaw = rawPoses[0];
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

    // 2) 全局最小代价二分匹配：同时融合空间距离、历史上一帧粘性与高置信度 HandLandmarker 左右提示
    const detectedHands = handResult.landmarks ?? [];
    const handednessArr = handResult.handedness ?? [];

    const candidates: HandDetectionCandidate[] = [];
    const mappedHandPts: Array<Point2D[] | null> = new Array(detectedHands.length).fill(null);

    for (let i = 0; i < detectedHands.length; i++) {
      const lmRaw = detectedHands[i];
      if (!lmRaw || lmRaw.length < 18) continue;
      const pts = lmRaw.map((lm) => mapPoint(lm, opts.mirror));
      mappedHandPts[i] = pts;
      // MediaPipe 在原始未镜像自拍帧中返回的 categoryName 与真实解剖左右手相反
      const rawCat = handednessArr[i]?.[0]?.categoryName ?? 'Right';
      const rawHintSide: 'Left' | 'Right' = rawCat === 'Left' ? 'Right' : 'Left';
      const hintScore = handednessArr[i]?.[0]?.score ?? 0.5;
      // 计算当前人体或屏幕中线，对低置信度模糊帧用空间左右兜底防翻掌反转
      const primaryCenterX =
        persons[0]?.leftShoulder && persons[0]?.rightShoulder
          ? (persons[0].leftShoulder.x + persons[0].rightShoulder.x) * 0.5
          : persons[0]?.nose?.x ?? 0.5;
      const hintSide = inferSideWithSpatialFallback(
        pts[0].x,
        primaryCenterX,
        opts.mirror,
        rawHintSide,
        hintScore,
        activeFraming,
      );
      candidates.push({
        index: i,
        wrist: pts[0],
        hintSide,
        hintScore,
      });
    }

    const prevWristByKey = new Map<string, Point2D>();
    for (const [k, rec] of this.prevHands.entries()) {
      if (nowMs - rec.lastSeenMs < 400) {
        prevWristByKey.set(k, rec.wrist);
      }
    }

    const matches = matchHandsToPoses(candidates, persons, prevWristByKey);
    const matchByHandIdx = new Map(matches.map((m) => [m.handIndex, m]));
    const matchedPoseKeys = new Set<string>();
    const activeHandIds = new Set<string>();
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
      const rawAnchor: Point2D = {
        x: palmCenter.x,
        y: Math.max(0.06, palmCenter.y - 0.012),
      };

      const match = activeFraming === 'hands-only' ? undefined : matchByHandIdx.get(cand.index);
      let personIndex = 0;
      let side: 'Left' | 'Right' = cand.hintSide;
      let person: PersonPose | undefined;

      if (match) {
        personIndex = match.personIndex;
        side = match.side;
        person = persons.find((p) => p.personIndex === personIndex);
        matchedPoseKeys.add(`p${personIndex}-${side}`);
      } else {
        // 无骨架匹配（仅近景举手入镜）：按横坐标归属最近人体
        if (persons.length > 0) {
          let nearest = persons[0].personIndex;
          let minDx = Infinity;
          for (const p of persons) {
            const cx = p.nose?.x ?? p.leftShoulder?.x ?? p.rightShoulder?.x ?? 0.5;
            const dx = Math.abs(rawWrist.x - cx);
            if (dx < minDx) {
              minDx = dx;
              nearest = p.personIndex;
            }
          }
          personIndex = nearest;
        }
      }

      let id = `p${personIndex}-${side}`;
      // 无骨架近景模式下使用 SideVoter 防翻掌瞬跳 6 ↔ 7
      if (!match) {
        const voterHolder = this.prevHands.get(id);
        if (voterHolder) {
          side = voterHolder.sideVoter.vote(cand.hintSide, cand.hintScore);
          id = `p${personIndex}-${side}`;
        }
      }

      const prev = this.getOrCreateRecord(id, personIndex, side, rawWrist, rawAnchor, rawAngle, opts.mappingMode, nowMs);
      if (!match) {
        prev.sideVoter.vote(side, cand.hintScore);
      }

      // One-Euro Filter 速度自适应平滑（静止稳、快挥零拖滞）
      const wrist = prev.wristFilter.filter(rawWrist, nowMs);
      const anchor = prev.anchorFilter.filter(rawAnchor, nowMs);
      const angle = prev.angleFilter.filter(rawAngle, nowMs);

      const rawVy = (wrist.y - prev.wrist.y) / dtSec;
      const clampedVy = Math.max(-5.5, Math.min(5.5, rawVy));
      const vy = prev.lastSeenMs === nowMs ? clampedVy : prev.vy * 0.42 + clampedVy * 0.58;

      const raised =
        activeFraming === 'hands-only'
          ? wrist.y < (prev.raised ? 0.985 : 0.96)
          : person
            ? isWristRaisedNormalized(
                side === 'Left' ? person.leftShoulder : person.rightShoulder,
                side === 'Left' ? person.leftElbow : person.rightElbow,
                wrist,
                person.shoulderWidth,
                prev.raised,
                activeFraming,
                Math.abs(vy),
              )
            : wrist.y < (prev.raised ? 0.96 : 0.93);

      const label = sideToLabel(side, opts.mappingMode);

      prev.wrist = wrist;
      prev.anchor = anchor;
      prev.angle = angle;
      prev.vy = vy;
      prev.lastSeenMs = nowMs;
      prev.raised = raised;
      prev.label = label;
      prev.anatomicalSide = side;
      prev.personIndex = personIndex;
      activeHandIds.add(id);

      hands.push({
        id,
        personIndex,
        anatomicalSide: side,
        label,
        anchor,
        wrist,
        angle,
        raised,
        confidence: cand.hintScore,
        vy,
        landmarks: pts,
        timestamp: nowMs,
      });
    }

    // 3) 补充仅被 PoseLandmarker 捕捉到但 HandLandmarker 暂时漏检的举起手臂（高速挥舞关键兜底！）
    for (const p of persons) {
      const pairs: Array<{
        side: 'Left' | 'Right';
        wrist?: Point2D;
        elbow?: Point2D;
        shoulder?: Point2D;
      }> = [
        { side: 'Left', wrist: p.leftWrist, elbow: p.leftElbow, shoulder: p.leftShoulder },
        { side: 'Right', wrist: p.rightWrist, elbow: p.rightElbow, shoulder: p.rightShoulder },
      ];
      for (const pair of pairs) {
        const key = `p${p.personIndex}-${pair.side}`;
        if (matchedPoseKeys.has(key) || activeHandIds.has(key) || !pair.wrist) continue;

        const rawW = pair.wrist;
        if (rawW.x < 0.02 || rawW.x > 0.98 || rawW.y < 0.02 || rawW.y > 0.96) continue;

        const rawAnchor: Point2D = {
          x: rawW.x,
          y: Math.max(0.06, rawW.y - Math.max(0.025, p.shoulderWidth * 0.14)),
        };
        let rawAngle = 0;
        if (pair.elbow) {
          const dx = rawW.x - pair.elbow.x;
          const dy = rawW.y - pair.elbow.y;
          rawAngle = Math.max(-0.75, Math.min(0.75, (Math.atan2(dy, dx) + Math.PI / 2) * 0.72));
        }

        const prev = this.getOrCreateRecord(
          key,
          p.personIndex,
          pair.side,
          rawW,
          rawAnchor,
          rawAngle,
          opts.mappingMode,
          nowMs,
        );
        const w = prev.wristFilter.filter(rawW, nowMs);
        const anchor = prev.anchorFilter.filter(rawAnchor, nowMs);
        const angle = prev.angleFilter.filter(rawAngle, nowMs);

        const rawVy = (w.y - prev.wrist.y) / dtSec;
        const clampedVy = Math.max(-5.5, Math.min(5.5, rawVy));
        const vy = prev.vy * 0.42 + clampedVy * 0.58;

        const raised = isWristRaisedNormalized(
          pair.shoulder,
          pair.elbow,
          w,
          p.shoulderWidth,
          prev.raised,
          activeFraming,
          Math.abs(vy),
        );
        const movingFast = Math.abs(vy) > 0.34;
        if (!raised && !movingFast) continue;

        const label = sideToLabel(pair.side, opts.mappingMode);
        prev.wrist = w;
        prev.anchor = anchor;
        prev.angle = angle;
        prev.vy = vy;
        prev.lastSeenMs = nowMs;
        prev.raised = raised || movingFast;
        prev.label = label;
        activeHandIds.add(key);

        hands.push({
          id: key,
          personIndex: p.personIndex,
          anatomicalSide: pair.side,
          label,
          anchor,
          wrist: w,
          angle,
          raised: prev.raised,
          confidence: 0.72,
          vy,
          timestamp: nowMs,
        });
      }
    }

    // 4) 短暂失联惯性延续（Occlusion Coasting <= 150ms）：
    //    高速挥舞产生运动模糊漏检 1–3 帧时，平滑延续位置与衰减速度，不断贴纸、不断挥舞频率！
    for (const [k, rec] of this.prevHands.entries()) {
      if (activeHandIds.has(k)) continue;
      const ageMs = nowMs - rec.lastSeenMs;
      if (ageMs <= COASTING_MAX_MS && rec.raised) {
        const dtCoast = ageMs / 1000;
        const decay = Math.max(0.2, 1 - ageMs / COASTING_MAX_MS);
        const predY = Math.max(0.06, Math.min(0.92, rec.anchor.y + rec.vy * dtCoast * 0.42));
        hands.push({
          id: k,
          personIndex: rec.personIndex,
          anatomicalSide: rec.anatomicalSide,
          label: sideToLabel(rec.anatomicalSide, opts.mappingMode),
          anchor: { x: rec.anchor.x, y: predY },
          wrist: { x: rec.wrist.x, y: Math.max(0.06, Math.min(0.94, rec.wrist.y + rec.vy * dtCoast * 0.42)) },
          angle: rec.angle,
          raised: true,
          confidence: 0.35 * decay,
          vy: rec.vy * decay,
          timestamp: nowMs,
        });
      } else if (ageMs > 1200) {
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
      framing: activeFraming,
    };
    this.lastFrame = frame;
    return frame;
  }

  private getOrCreateRecord(
    id: string,
    personIndex: number,
    side: 'Left' | 'Right',
    wrist: Point2D,
    anchor: Point2D,
    angle: number,
    mappingMode: MappingMode,
    nowMs: number,
  ): PrevHandRecord {
    let rec = this.prevHands.get(id);
    if (!rec) {
      rec = {
        wrist,
        anchor,
        angle,
        vy: 0,
        lastSeenMs: nowMs,
        raised: false,
        label: sideToLabel(side, mappingMode),
        anatomicalSide: side,
        personIndex,
        wristFilter: new OneEuroFilter2D(2.4, 0.42, 1.4),
        anchorFilter: new OneEuroFilter2D(2.2, 0.38, 1.3),
        angleFilter: new OneEuroFilter1D(2.0, 0.18, 1.2),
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
    this.lastFrame = null;
    this.lastVideoTime = -1;
  }
}
