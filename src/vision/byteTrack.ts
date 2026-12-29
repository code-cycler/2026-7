import type { Point2D } from '../types.ts';
import type { OnnxBodyBox, OnnxHandBox, OnnxRegionBox } from './onnxHandDetector.ts';
import {
  assignStablePersonIds,
  computePersonCorridors,
  pointDist,
  type PersonCorridor,
  type TrackedPersonCenter,
} from './trackingMath.ts';

export interface YoloxPersonCorridor extends PersonCorridor {
  bodyBox?: OnnxBodyBox;
  headBox?: OnnxRegionBox;
}

export interface ByteTrackSnapshot {
  id: string;
  personIndex: number;
  side: 'Left' | 'Right';
  anchor: Point2D;
  predictedAnchor: Point2D;
  lastBox?: { x1: number; y1: number; x2: number; y2: number };
  seenStreak: number;
  ageMs: number;
  everLockedOutsideFace: boolean;
}

export interface ByteTrackMatch {
  detIndex: number;
  trackId: string;
  cost: number;
}

export interface ByteTrackOptions {
  highThresh?: number;
  lowThresh?: number;
  maxCostHigh?: number;
  maxCostLow?: number;
  maxAgeLowMs?: number;
}

export interface ByteTrackResult {
  matchedHigh: ByteTrackMatch[];
  matchedLow: ByteTrackMatch[];
  unmatchedHigh: number[];
  unmatchedTrackIds: string[];
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function boxIou(
  a: { x1: number; y1: number; x2: number; y2: number },
  b: { x1: number; y1: number; x2: number; y2: number },
): number {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  return inter / Math.max(1e-6, areaA + areaB - inter);
}

/**
 * 利用 YOLOX 的 Body(0) + Head(1)/Face(2) 构建人物水平护栏（替代主线程重型 PoseLandmarker）：
 * - 单人模式死锁 ID = 0 并选取面积最大前景主角；
 * - 超近景只见头肩无 Body 框时，用 Head/Face 自动推算躯干中心与肩宽；
 * - 多人并排时以躯干中点切分隔离护栏 [minX, maxX]，从几何上阻断跨人串手。
 */
export function buildYoloxPersonCorridors(
  bodies: OnnxBodyBox[],
  headFaces: OnnxRegionBox[],
  prevTracked: TrackedPersonCenter[],
  nowMs: number,
  nextIdRef: { value: number },
  maxPeople: number,
): { corridors: YoloxPersonCorridor[]; updatedTracked: TrackedPersonCenter[] } {
  const validBodies = bodies.filter(
    (b) => b.x2 - b.x1 >= 0.08 && b.y2 - b.y1 >= 0.14,
  );
  const heads = headFaces.filter((h) => h.kind === 'head');
  const fallbackHeads = heads.length > 0 ? heads : headFaces;

  interface SeedPerson {
    center: Point2D;
    shoulderWidth: number;
    bodyBox?: OnnxBodyBox;
    headBox?: OnnxRegionBox;
    area: number;
  }
  const seeds: SeedPerson[] = [];

  for (const b of validBodies) {
    const bw = b.x2 - b.x1;
    const bh = b.y2 - b.y1;
    const head = fallbackHeads.find(
      (h) => h.cx >= b.x1 - 0.04 && h.cx <= b.x2 + 0.04 && h.cy >= b.y1 - 0.08 && h.cy <= b.y1 + bh * 0.52,
    );
    seeds.push({
      center: { x: b.cx, y: clamp(b.y1 + bh * 0.34, 0.12, 0.86) },
      shoulderWidth: clamp(bw * 0.72, 0.12, 0.65),
      bodyBox: b,
      headBox: head,
      area: bw * bh,
    });
  }

  // 补齐未被 Body 框覆盖的头/脸框（如超近景特写仅露出头肩）
  // 严控中心距离与高分阈值，防止多人场景同一人被重复派生为 P2+P3（如 05 的 4 人 7 手）
  for (const h of fallbackHeads) {
    if (h.score < 0.48) continue;
    const covered = seeds.some((s) => {
      if (s.bodyBox) {
        const bw = s.bodyBox.x2 - s.bodyBox.x1;
        const pad = Math.max(0.06, bw * 0.25);
        return h.cx >= s.bodyBox.x1 - pad && h.cx <= s.bodyBox.x2 + pad && h.cy <= s.bodyBox.y2;
      }
      return Math.abs(h.cx - s.center.x) < 0.18;
    });
    if (covered) continue;
    const hw = h.x2 - h.x1;
    const hh = h.y2 - h.y1;
    const estSw = clamp(hw * 2.35, 0.22, 0.55);
    seeds.push({
      center: { x: h.cx, y: clamp(h.y2 + hh * 0.6, 0.18, 0.85) },
      shoulderWidth: estSw,
      headBox: h,
      area: estSw * hh * 2.5,
    });
  }

  // 同水平位置重叠 Body 去重（避免 YOLOX 对同一人的半身/全身输出双框产生幽灵槽位）
  seeds.sort((a, b) => b.area - a.area);
  const dedupedSeeds: SeedPerson[] = [];
  for (const s of seeds) {
    const dup = dedupedSeeds.some((k) => {
      const minSw = Math.min(s.shoulderWidth, k.shoulderWidth);
      return Math.abs(s.center.x - k.center.x) < Math.max(0.11, minSw * 0.55);
    });
    if (!dup) dedupedSeeds.push(s);
  }
  seeds.length = 0;
  seeds.push(...dedupedSeeds);

  if (maxPeople === 1 && seeds.length > 1) {
    seeds.sort((a, b) => b.area - a.area);
    seeds.length = 1;
  } else if (maxPeople > 0 && seeds.length > maxPeople) {
    seeds.sort((a, b) => b.area - a.area);
    seeds.length = maxPeople;
  }

  const centers = seeds.map((s) => s.center);
  const sws = seeds.map((s) => s.shoulderWidth);

  let assignedIds: number[];
  let updatedTracked: TrackedPersonCenter[];
  if (maxPeople === 1) {
    assignedIds = seeds.length > 0 ? [0] : [];
    if (seeds.length > 0) {
      updatedTracked = [
        {
          stableId: 0,
          center: seeds[0].center,
          lastSeenMs: nowMs,
          shoulderWidth: seeds[0].shoulderWidth,
        },
      ];
    } else {
      updatedTracked = prevTracked.filter(
        (tr) => tr.stableId === 0 && nowMs - tr.lastSeenMs <= 1500,
      );
    }
  } else {
    const res = assignStablePersonIds(centers, prevTracked, nowMs, nextIdRef, 0.28, sws);
    assignedIds = res.assignedIds;
    updatedTracked = res.updatedTracked;
  }

  const baseCorridors = computePersonCorridors(updatedTracked, [], nowMs, 380);
  const seedById = new Map<number, SeedPerson>();
  for (let i = 0; i < seeds.length; i++) {
    seedById.set(assignedIds[i], seeds[i]);
  }

  const corridors: YoloxPersonCorridor[] = baseCorridors.map((c) => {
    const s = seedById.get(c.personIndex);
    return {
      ...c,
      bodyBox: s?.bodyBox,
      headBox: s?.headBox,
    };
  });

  return { corridors, updatedTracked };
}

/**
 * ByteTrack 两阶段数据关联（纯函数）：
 * - Stage 1（高分框 >= highThresh）：与所有活跃轨迹全局最小代价匹配（0.55×归一化距离 + 0.45×(1-IoU)）
 * - Stage 2（低分模糊框 lowThresh..highThresh）：仅与 Stage 1 漏配的「已锁定轨迹」匹配，绝不新建杂物轨迹！
 */
export function associateByteTrack(
  detections: OnnxHandBox[],
  tracks: ByteTrackSnapshot[],
  corridors: PersonCorridor[],
  opts: ByteTrackOptions = {},
): ByteTrackResult {
  const highThresh = opts.highThresh ?? 0.4;
  const lowThresh = opts.lowThresh ?? 0.18;
  const maxCostHigh = opts.maxCostHigh ?? 0.86;
  const maxCostLow = opts.maxCostLow ?? 0.92;
  const maxAgeLowMs = opts.maxAgeLowMs ?? 380;

  const highIndices: number[] = [];
  const lowIndices: number[] = [];
  for (let i = 0; i < detections.length; i++) {
    const s = detections[i].score;
    if (s >= highThresh) highIndices.push(i);
    else if (s >= lowThresh) lowIndices.push(i);
  }

  const isMulti = corridors.length >= 2;
  const corrByPid = new Map(corridors.map((c) => [c.personIndex, c]));

  const runStage = (
    detIdxList: number[],
    trackList: ByteTrackSnapshot[],
    isLowStage: boolean,
  ): ByteTrackMatch[] => {
    if (detIdxList.length === 0 || trackList.length === 0) return [];
    const maxCost = isLowStage ? maxCostLow : maxCostHigh;
    const edges: ByteTrackMatch[] = [];

    for (const di of detIdxList) {
      const det = detections[di];
      const detCenter = { x: det.cx, y: det.cy };
      for (const tr of trackList) {
        const corr = corrByPid.get(tr.personIndex);
        if (isMulti && corr) {
          if (det.cx < corr.minX - 0.025 || det.cx > corr.maxX + 0.025) {
            continue;
          }
        }
        const dist = pointDist(detCenter, tr.predictedAnchor);
        // 垂直挥舞幅度大：放宽垂直方向归一化上限
        const dy = Math.abs(det.cy - tr.predictedAnchor.y);
        const dx = Math.abs(det.cx - tr.predictedAnchor.x);
        const maxDx = isMulti ? 0.2 : 0.34;
        const maxDy = isLowStage ? 0.42 : 0.38;
        if (dx > maxDx || dy > maxDy) continue;

        const normDist = clamp(dist / (isLowStage ? 0.36 : 0.32), 0, 1.5);
        const iou = tr.lastBox ? boxIou(det, tr.lastBox) : 0;
        let cost = 0.55 * normDist + 0.45 * (1 - iou);

        // 同侧槽位约束：在 ByteTrack Stage 1/2 中，右半侧的新高分框严禁强抢左侧轨迹（反之亦然）
        if (corr) {
          const isLeftOfOwner = det.cx < corr.cx;
          const matchesSide = (tr.side === 'Left') === isLeftOfOwner;
          if (matchesSide) {
            cost -= 0.06;
          } else {
            // 超过人物中线 0.06 即视为明显异侧手，拒绝跨侧抢槽
            if (Math.abs(det.cx - corr.cx) > 0.06) continue;
            cost += 0.2;
          }
        }
        if (tr.seenStreak >= 2 && dist < 0.22) {
          cost -= 0.05;
        }
        if (cost <= maxCost) {
          edges.push({ detIndex: di, trackId: tr.id, cost });
        }
      }
    }

    edges.sort((a, b) => a.cost - b.cost);
    const usedDet = new Set<number>();
    const usedTrack = new Set<string>();
    const matched: ByteTrackMatch[] = [];
    for (const e of edges) {
      if (usedDet.has(e.detIndex) || usedTrack.has(e.trackId)) continue;
      usedDet.add(e.detIndex);
      usedTrack.add(e.trackId);
      matched.push(e);
    }
    return matched;
  };

  // Stage 1：高分检测与全部活跃轨迹匹配
  const matchedHigh = runStage(highIndices, tracks, false);
  const usedHighDet = new Set(matchedHigh.map((m) => m.detIndex));
  const usedTrackIds = new Set(matchedHigh.map((m) => m.trackId));

  // Stage 2：低分检测仅与未匹配的「已锁定轨迹」匹配，绝不允许新建轨迹
  const remainingLockedTracks = tracks.filter(
    (tr) => !usedTrackIds.has(tr.id) && tr.seenStreak >= 2 && tr.ageMs <= maxAgeLowMs,
  );
  const matchedLow = runStage(lowIndices, remainingLockedTracks, true);
  for (const m of matchedLow) {
    usedTrackIds.add(m.trackId);
  }

  const unmatchedHigh = highIndices.filter((di) => !usedHighDet.has(di));
  const unmatchedTrackIds = tracks.filter((tr) => !usedTrackIds.has(tr.id)).map((tr) => tr.id);

  return { matchedHigh, matchedLow, unmatchedHigh, unmatchedTrackIds };
}
