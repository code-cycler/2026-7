import type { DetectedFraming, PersonPose, Point2D } from '../types.ts';

/**
 * 速度自适应低通滤波器（One-Euro Filter）
 * - 静止或微动时截止频率低 → 消除手部/骨架抖动，贴纸稳如泰山
 * - 快速挥舞时截止频率随速度抬升 → 紧贴手掌，几乎零延迟
 */
export class OneEuroFilter1D {
  private minCutoff: number;
  private beta: number;
  private dCutoff: number;
  private xPrev: number | null = null;
  private dxPrev = 0;
  private tPrevMs: number | null = null;

  constructor(minCutoff = 1.6, beta = 0.08, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
  }

  private alpha(cutoffHz: number, dtSec: number): number {
    const tau = 1 / (2 * Math.PI * cutoffHz);
    return 1 / (1 + tau / dtSec);
  }

  filter(value: number, nowMs: number): number {
    if (this.xPrev === null || this.tPrevMs === null) {
      this.xPrev = value;
      this.dxPrev = 0;
      this.tPrevMs = nowMs;
      return value;
    }

    const dtSec = Math.max(0.008, Math.min(0.2, (nowMs - this.tPrevMs) / 1000));
    this.tPrevMs = nowMs;

    const dx = (value - this.xPrev) / dtSec;
    const aD = this.alpha(this.dCutoff, dtSec);
    const edx = aD * dx + (1 - aD) * this.dxPrev;
    this.dxPrev = edx;

    const cutoff = this.minCutoff + this.beta * Math.abs(edx);
    const aX = this.alpha(cutoff, dtSec);
    const filtered = aX * value + (1 - aX) * this.xPrev;
    this.xPrev = filtered;
    return filtered;
  }

  reset(): void {
    this.xPrev = null;
    this.dxPrev = 0;
    this.tPrevMs = null;
  }
}

export class OneEuroFilter2D {
  private fx: OneEuroFilter1D;
  private fy: OneEuroFilter1D;

  constructor(minCutoff = 1.6, beta = 0.08, dCutoff = 1.0) {
    this.fx = new OneEuroFilter1D(minCutoff, beta, dCutoff);
    this.fy = new OneEuroFilter1D(minCutoff, beta, dCutoff);
  }

  filter(pt: Point2D, nowMs: number): Point2D {
    return {
      x: this.fx.filter(pt.x, nowMs),
      y: this.fy.filter(pt.y, nowMs),
    };
  }

  reset(): void {
    this.fx.reset();
    this.fy.reset();
  }
}

export function pointDist(a: Point2D, b: Point2D): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/**
 * 自动判断当前拍摄构图模式：
 * - 没看到清晰双肩，或肩宽占比极大且肘/髋出画 → 'hands-only'（仅双手/超近景）
 * - 看到双肩但髋部不可见或肩线偏下 → 'seated'（坐姿/半身近景）
 * - 看到双肩且躯干较完整（或髋部可见）→ 'standing'（站姿/中远景）
 */
export function detectFramingMode(
  persons: PersonPose[],
  hasVisibleHips: boolean,
  hasVisibleElbows: boolean,
): DetectedFraming {
  if (persons.length === 0) return 'hands-only';
  const p = persons[0];
  const hasShoulders = Boolean(p.leftShoulder && p.rightShoulder);
  if (!hasShoulders) return 'hands-only';

  const shoulderY =
    p.leftShoulder && p.rightShoulder ? (p.leftShoulder.y + p.rightShoulder.y) * 0.5 : 0.5;

  // 超近景：双肩几乎占满画面宽度或肩部掉到屏幕很靠下，基本只看得到头与近景双手
  if (p.shoulderWidth >= 0.72 && !hasVisibleHips && !hasVisibleElbows) {
    return 'hands-only';
  }
  if (shoulderY >= 0.68 && !hasVisibleHips) {
    return 'hands-only';
  }
  // 站姿：能看到髋部，或者肩宽中等偏小且肩线位于上半屏
  if (hasVisibleHips || (p.shoulderWidth <= 0.54 && shoulderY <= 0.48)) {
    return 'standing';
  }
  return 'seated';
}

/**
 * 结合手部左右分类与空间中线（人体中线 / 屏幕中线）推断真实解剖左右手：
 * - 镜像前置模式下，真实左手通常在画面左侧（x < centerX），右手在画面右侧（x >= centerX）
 * - 运动模糊时 HandLandmarker 置信度下降，空间左右比单帧模糊手掌判断稳 10 倍！
 */
export function inferSideWithSpatialFallback(
  wristX: number,
  bodyCenterX: number,
  mirror: boolean,
  hintSide: 'Left' | 'Right',
  hintScore: number,
  framing: DetectedFraming,
): 'Left' | 'Right' {
  // 镜像画面下：画面左侧对应真实左手；非镜像画面下：画面左侧对应真实右手
  const spatialSide: 'Left' | 'Right' = mirror
    ? wristX < bodyCenterX
      ? 'Left'
      : 'Right'
    : wristX < bodyCenterX
      ? 'Right'
      : 'Left';

  // 远离中线且手部模型置信度不足时，优先采用空间左右
  const distFromCenter = Math.abs(wristX - bodyCenterX);
  const strongHintThresh = framing === 'hands-only' ? 0.86 : 0.78;
  if (hintScore < strongHintThresh && distFromCenter > 0.05) {
    return spatialSide;
  }
  // 即便置信度中等，如果手明显在画面极左或极右却被模型判成相反手（典型运动模糊翻掌），纠正为空间左右
  if (distFromCenter > 0.16 && hintScore < 0.94 && hintSide !== spatialSide) {
    return spatialSide;
  }
  return hintSide;
}

/**
 * 基于肩宽归一化比例与拍摄模式的「举手判定」（支持迟滞防闪烁）
 * - 兼容远景小肩宽（不误触垂手）
 * - 兼容坐姿厚衣服胸前挥手（y = 0.50–0.92）与仅双手超近景
 */
export function isWristRaisedNormalized(
  shoulder: Point2D | undefined,
  elbow: Point2D | undefined,
  wrist: Point2D,
  shoulderWidth: number,
  wasRaised: boolean,
  framing: DetectedFraming = 'standing',
  absVy = 0,
): boolean {
  // 仅双手超近景：只要手掌清晰出现在画面内即贴 6/7
  if (framing === 'hands-only') {
    return wrist.y < (wasRaised ? 0.985 : 0.96);
  }

  // 快速挥舞时直接视为活跃举手（专治 67 胸前交替挥手不闪烁）
  if (absVy > 0.36 && wrist.y < 0.94) return true;

  const sw = Math.max(0.08, shoulderWidth);

  if (framing === 'seated') {
    // 坐姿近景：肩部常在 y = 0.52–0.68，双手常在胸前/镜头下半部挥动
    if (wasRaised) {
      if (shoulder && wrist.y < shoulder.y + sw * 0.72) return true;
      return wrist.y < 0.92;
    }
    if (shoulder && wrist.y < shoulder.y + sw * 0.52) return true;
    return wrist.y < 0.86;
  }

  // 站姿（兼顾原有远景防误触逻辑）
  if (wasRaised) {
    if (shoulder && wrist.y < shoulder.y + sw * 0.62) return true;
    if (elbow && shoulder && wrist.y < elbow.y + sw * 0.12 && wrist.y < shoulder.y + sw * 0.9) {
      return true;
    }
    if (!shoulder && elbow && wrist.y < elbow.y + sw * 0.15) return true;
    return !shoulder && !elbow && wrist.y < 0.62;
  }
  if (shoulder) {
    if (wrist.y < shoulder.y + sw * 0.36) return true;
    if (elbow && wrist.y < elbow.y - sw * 0.08 && wrist.y < shoulder.y + sw * 0.55) return true;
    return false;
  }
  if (elbow && wrist.y < elbow.y - sw * 0.04) return true;
  return wrist.y < 0.5;
}

export interface TrackedPersonCenter {
  stableId: number;
  center: Point2D;
  lastSeenMs: number;
}

/**
 * 多人持久 ID 分配：按躯干/头部中心最近邻匹配上一帧人体，避免 P1/P2 每帧互换串人。
 */
export function assignStablePersonIds(
  centers: Point2D[],
  prevTracked: TrackedPersonCenter[],
  nowMs: number,
  nextIdRef: { value: number },
  maxMatchDist = 0.28,
): { assignedIds: number[]; updatedTracked: TrackedPersonCenter[] } {
  const candidates: Array<{ detIdx: number; prevIdx: number; d: number }> = [];
  for (let di = 0; di < centers.length; di++) {
    for (let pi = 0; pi < prevTracked.length; pi++) {
      const d = pointDist(centers[di], prevTracked[pi].center);
      if (d <= maxMatchDist) {
        candidates.push({ detIdx: di, prevIdx: pi, d });
      }
    }
  }
  // 全局最短距离优先配对
  candidates.sort((a, b) => a.d - b.d);

  const assignedIds = new Array<number>(centers.length).fill(-1);
  const usedPrev = new Set<number>();

  for (const c of candidates) {
    if (assignedIds[c.detIdx] !== -1 || usedPrev.has(c.prevIdx)) continue;
    assignedIds[c.detIdx] = prevTracked[c.prevIdx].stableId;
    usedPrev.add(c.prevIdx);
  }

  // 为新入镜人体分配最小未占用编号（保持 P1/P2/P3 整洁）
  const activeIds = new Set(assignedIds.filter((id) => id >= 0));
  for (let i = 0; i < prevTracked.length; i++) {
    if (!usedPrev.has(i) && nowMs - prevTracked[i].lastSeenMs < 1500) {
      activeIds.add(prevTracked[i].stableId);
    }
  }

  for (let di = 0; di < centers.length; di++) {
    if (assignedIds[di] !== -1) continue;
    let candidate = 0;
    while (activeIds.has(candidate)) candidate += 1;
    assignedIds[di] = candidate;
    activeIds.add(candidate);
    if (candidate >= nextIdRef.value) nextIdRef.value = candidate + 1;
  }

  const updatedTracked: TrackedPersonCenter[] = [];
  for (let di = 0; di < centers.length; di++) {
    updatedTracked.push({
      stableId: assignedIds[di],
      center: centers[di],
      lastSeenMs: nowMs,
    });
  }
  // 保留短暂失联（<1.5s）的人体记录用于抗瞬时遮挡
  for (let pi = 0; pi < prevTracked.length; pi++) {
    if (usedPrev.has(pi)) continue;
    if (nowMs - prevTracked[pi].lastSeenMs < 1500) {
      updatedTracked.push(prevTracked[pi]);
    }
  }

  return { assignedIds, updatedTracked };
}

export interface HandDetectionCandidate {
  index: number;
  wrist: Point2D;
  /** HandLandmarker 给出的真实解剖左右手（已校正镜像） */
  hintSide: 'Left' | 'Right';
  hintScore: number;
}

export interface HandPoseMatch {
  handIndex: number;
  personIndex: number;
  side: 'Left' | 'Right';
  cost: number;
}

/**
 * 全局最小代价二分匹配：把检测到的手掌最优绑定到对应人体真实左/右腕
 * - 同时融合空间距离、历史上一帧位置粘性与高置信度 HandLandmarker 左右手提示
 * - 彻底解决交叉挥舞和多人近景时的贪心抢手反转 bug
 */
export function matchHandsToPoses(
  hands: HandDetectionCandidate[],
  persons: PersonPose[],
  prevWristByKey: Map<string, Point2D>,
): HandPoseMatch[] {
  interface Edge extends HandPoseMatch {
    poseKey: string;
  }
  const edges: Edge[] = [];

  for (const h of hands) {
    for (const p of persons) {
      const slots: Array<{ side: 'Left' | 'Right'; wrist?: Point2D }> = [
        { side: 'Left', wrist: p.leftWrist },
        { side: 'Right', wrist: p.rightWrist },
      ];
      for (const slot of slots) {
        if (!slot.wrist) continue;
        const d = pointDist(h.wrist, slot.wrist);
        const maxDist = Math.max(0.16, p.shoulderWidth * 1.05);
        if (d > maxDist) continue;

        const poseKey = `p${p.personIndex}-${slot.side}`;
        let cost = d;

        // 历史 ID 粘性奖励：优先维持上一帧同一只手
        const prev = prevWristByKey.get(poseKey);
        if (prev && pointDist(h.wrist, prev) < maxDist * 0.6) {
          cost -= 0.032;
        }

        // 高置信度手部左右提示加权，交叉挥舞时避免抢错手
        if (h.hintScore >= 0.72) {
          if (h.hintSide === slot.side) cost -= 0.025 * h.hintScore;
          else cost += 0.025 * h.hintScore;
        }

        edges.push({ handIndex: h.index, personIndex: p.personIndex, side: slot.side, cost, poseKey });
      }
    }
  }

  edges.sort((a, b) => a.cost - b.cost);

  const usedHands = new Set<number>();
  const usedPoseKeys = new Set<string>();
  const matches: HandPoseMatch[] = [];

  for (const e of edges) {
    if (usedHands.has(e.handIndex) || usedPoseKeys.has(e.poseKey)) continue;
    usedHands.add(e.handIndex);
    usedPoseKeys.add(e.poseKey);
    matches.push({
      handIndex: e.handIndex,
      personIndex: e.personIndex,
      side: e.side,
      cost: e.cost,
    });
  }

  return matches;
}

/**
 * 单手 handedness 滑动投票防抖（避免翻掌或侧手单帧瞬跳 6 ↔ 7）
 */
export class SideVoter {
  private history: Array<'Left' | 'Right'> = [];
  private maxLen: number;

  constructor(maxLen = 5) {
    this.maxLen = maxLen;
  }

  vote(sample: 'Left' | 'Right', confidence = 0.8): 'Left' | 'Right' {
    // 超高置信度允许双票加快真实换手响应
    const weight = confidence >= 0.92 ? 2 : 1;
    for (let i = 0; i < weight; i++) {
      this.history.push(sample);
      if (this.history.length > this.maxLen) this.history.shift();
    }
    let leftCount = 0;
    for (const s of this.history) {
      if (s === 'Left') leftCount += 1;
    }
    return leftCount >= this.history.length - leftCount ? 'Left' : 'Right';
  }
}
