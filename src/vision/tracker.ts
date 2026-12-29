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

// 平衡拒识与抗模糊：提高姿态/初次检测门槛减少假手，保持追踪门槛与合理延续窗口跟住快挥
const MIN_POSE_VISIBILITY = 0.28;
const COASTING_MAX_MS = 165;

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
        minPoseDetectionConfidence: 0.48,
        minPosePresenceConfidence: 0.42,
        minTrackingConfidence: 0.36,
      });
    } catch {
      return await PoseLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: 'CPU' },
        runningMode: 'VIDEO',
        numPoses,
        minPoseDetectionConfidence: 0.48,
        minPosePresenceConfidence: 0.42,
        minTrackingConfidence: 0.36,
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
        // 拒识强化：初次检测门槛提高防误检背景/衣服，追踪门槛保持灵敏防甩手丢手
        minHandDetectionConfidence: 0.45,
        minHandPresenceConfidence: 0.4,
        minTrackingConfidence: 0.3,
      });
    } catch {
      return await HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: 'CPU' },
        runningMode: 'VIDEO',
        numHands,
        minHandDetectionConfidence: 0.45,
        minHandPresenceConfidence: 0.4,
        minTrackingConfidence: 0.3,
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

    // 渲染中间帧（两次模型推理之间）：用带阻尼恒速前向预测（<=32ms），让 6/7 提前紧咬手部动作！
    const minInterval = opts.minDetectIntervalMs ?? 32;
    if (
      this.lastFrame &&
      (video.currentTime === this.lastVideoTime || nowMs - this.lastDetectMs < minInterval)
    ) {
      const leadSec = Math.min(0.032, Math.max(0, (nowMs - this.lastDetectMs) / 1000));
      if (leadSec > 0.002 && this.lastFrame.hands.length > 0) {
        const predictedHands = this.lastFrame.hands.map((h) => ({
          ...h,
          anchor: predictPointWithDamping(h.anchor, h.vx ?? 0, h.vy, leadSec, 12),
          wrist: predictPointWithDamping(h.wrist, h.vx ?? 0, h.vy, leadSec, 12),
        }));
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

    // 2b) 严格按「屏幕左右」分配 slot：先将候选按横坐标归入对应人体的 Left / Right 槽位，
    //     彻底消灭「两个 6」「两个 7」以及左右手瞬移互窜！
    const prevWristByKey = new Map<string, Point2D>();
    for (const [k, rec] of this.prevHands.entries()) {
      if (nowMs - rec.lastSeenMs < 400) {
        prevWristByKey.set(k, rec.wrist);
      }
    }

    // 仅在非 hands-only 且有人体骨架时用二分匹配绑定人手，并按屏幕 X 决定 6/7 标签
    const poseForMatch: PersonPose[] =
      activeFraming === 'hands-only'
        ? []
        : persons.map((p) => {
            // 将骨架的左/右腕也按屏幕横坐标规范成「屏幕左腕 / 屏幕右腕」，避免翻面混淆
            const lw = p.leftWrist;
            const rw = p.rightWrist;
            if (lw && rw && lw.x > rw.x) {
              return { ...p, leftWrist: rw, rightWrist: lw };
            }
            return p;
          });

    const matches = matchHandsToPoses(candidates, poseForMatch, prevWristByKey);
    const matchByHandIdx = new Map(matches.map((m) => [m.handIndex, m]));
    const matchedPoseKeys = new Set<string>();
    const activeHandIds = new Set<string>();
    const hands: HandState[] = [];

    // 无骨架时直接按横坐标排序分配唯一屏左/屏右槽位
    const usedScreenSlots = new Set<string>();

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

      const match = matchByHandIdx.get(cand.index);
      let personIndex = 0;
      let slotSide: 'Left' | 'Right';
      let person: PersonPose | undefined;

      if (match) {
        personIndex = match.personIndex;
        person = persons.find((p) => p.personIndex === personIndex);
        // 严格以屏幕左右为准：远离中线时强制归属屏左 / 屏右，消除乱飞窜边
        const cx =
          person?.leftShoulder && person?.rightShoulder
            ? (person.leftShoulder.x + person.rightShoulder.x) * 0.5
            : person?.nose?.x ?? 0.5;
        slotSide = rawWrist.x < cx ? 'Left' : 'Right';
        matchedPoseKeys.add(`p${personIndex}-${slotSide}`);
      } else {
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
          person = persons.find((p) => p.personIndex === personIndex);
        }
        const cx =
          person?.leftShoulder && person?.rightShoulder
            ? (person.leftShoulder.x + person.rightShoulder.x) * 0.5
            : person?.nose?.x ?? 0.5;
        slotSide = rawWrist.x < cx ? 'Left' : 'Right';
      }

      const id = `p${personIndex}-${slotSide}`;
      // 每人每侧严格只保留 1 只置信度最高的手，彻底杜绝「两个 6 / 两个 7」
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
      const clampedVx = Math.max(-4.5, Math.min(4.5, rawVx));
      const clampedVy = Math.max(-5.5, Math.min(5.5, rawVy));
      const vx = prev.lastSeenMs === nowMs ? clampedVx : prev.vx * 0.35 + clampedVx * 0.65;
      const vy = prev.lastSeenMs === nowMs ? clampedVy : prev.vy * 0.35 + clampedVy * 0.65;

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
        if (rawW.x < 0.03 || rawW.x > 0.97 || rawW.y < 0.03 || rawW.y > 0.95) continue;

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
          slotSide,
          rawW,
          rawAnchor,
          rawAngle,
          opts.mappingMode,
          yearIsLeft,
          nowMs,
        );
        prev.seenStreak = isNewPose ? 1 : Math.min(20, prev.seenStreak + 1);
        if (prev.seenStreak < 2) continue;

        const w = prev.wristFilter.filter(rawW, nowMs);
        const anchor = prev.anchorFilter.filter(rawAnchor, nowMs);
        const angle = prev.angleFilter.filter(rawAngle, nowMs);

        const rawVx = (w.x - prev.wrist.x) / dtSec;
        const rawVy = (w.y - prev.wrist.y) / dtSec;
        const vx = prev.vx * 0.35 + Math.max(-4.5, Math.min(4.5, rawVx)) * 0.65;
        const vy = prev.vy * 0.35 + Math.max(-5.5, Math.min(5.5, rawVy)) * 0.65;

        const raised = isWristRaisedNormalized(
          pair.shoulder,
          pair.elbow,
          w,
          p.shoulderWidth,
          prev.raised,
          activeFraming,
          Math.abs(vy),
        );
        const movingFast = Math.abs(vy) > 0.38;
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

    // 4) 短暂失联阻尼预测延续（Occlusion Coasting <= 165ms）：
    //    高速挥舞模糊漏检 1–4 帧时，按阻尼恒速平滑外推，绝不飞出屏幕或闪烁
    for (const [k, rec] of this.prevHands.entries()) {
      if (activeHandIds.has(k)) continue;
      const ageMs = nowMs - rec.lastSeenMs;
      if (ageMs <= COASTING_MAX_MS && rec.raised && rec.seenStreak >= 2) {
        const dtCoast = ageMs / 1000;
        const decay = Math.max(0.18, 1 - ageMs / COASTING_MAX_MS);
        const predAnchor = predictPointWithDamping(rec.anchor, rec.vx, rec.vy, dtCoast, 11);
        const predWrist = predictPointWithDamping(rec.wrist, rec.vx, rec.vy, dtCoast, 11);
        hands.push({
          id: k,
          personIndex: rec.personIndex,
          anatomicalSide: rec.slotSide,
          label: sideToLabel(rec.slotSide, opts.mappingMode, yearIsLeft),
          anchor: predAnchor,
          wrist: predWrist,
          angle: rec.angle,
          raised: true,
          confidence: 0.35 * decay,
          vx: rec.vx * decay,
          vy: rec.vy * decay,
          timestamp: nowMs,
        });
      } else if (ageMs > 1000) {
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
        wristFilter: new OneEuroFilter2D(2.6, 0.45, 1.5),
        anchorFilter: new OneEuroFilter2D(2.4, 0.42, 1.4),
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
    this.lastFrame = null;
    this.lastVideoTime = -1;
  }
}
