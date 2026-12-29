import type { DetectedFraming, HandLabel, HandState, MappingMode, PersonPose, Point2D } from '../types.ts';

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

  /**
   * 支持各向异性滤波（67 动作默认上下优先）：
   * - X 轴（水平）默认低截止频率稳住，防止左右乱飘
   * - Y 轴（垂直）默认高截止频率+高速度增益，上下挥舞极致跟手
   */
  constructor(
    minCutoffX = 0.9,
    betaX = 0.08,
    minCutoffY = 2.8,
    betaY = 0.55,
    dCutoff = 1.4,
  ) {
    this.fx = new OneEuroFilter1D(minCutoffX, betaX, dCutoff);
    this.fy = new OneEuroFilter1D(minCutoffY, betaY, dCutoff);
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
 * 统一 MediaPipe 21 点手掌中心锚点（以 middleMcp 9 为视觉核心对齐掌心与指根）：
 * 相比旧版掌根四点上移，与 ONNX 边界框视觉中心天然贴近，大幅降低跨源切换阶跃。
 */
export function computeHandLandmarkAnchor(landmarks: Point2D[]): Point2D {
  const weights: Array<[number, number]> = [
    [9, 0.35],
    [5, 0.2],
    [17, 0.2],
    [0, 0.15],
    [10, 0.1],
  ];
  let wSum = 0;
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < weights.length; i++) {
    const [idx, w] = weights[i];
    const pt = landmarks[idx];
    if (!pt || !Number.isFinite(pt.x) || !Number.isFinite(pt.y)) continue;
    wSum += w;
    sx += pt.x * w;
    sy += pt.y * w;
  }
  if (wSum <= 0) {
    const w0 = landmarks[0] ?? { x: 0.5, y: 0.5 };
    return { x: w0.x, y: w0.y };
  }
  return { x: sx / wSum, y: sy / wSum };
}

/**
 * 将含指尖的 ONNX 手框中心轻微下移向掌心（+6% 框高），与 MediaPipe / Pose 手掌中心对齐。
 */
export function computeOnnxBoxAnchor(box: {
  cx: number;
  cy: number;
  y1: number;
  y2: number;
}): Point2D {
  const boxH = Math.max(0, box.y2 - box.y1);
  return {
    x: box.cx,
    y: box.cy + boxH * 0.06,
  };
}

/**
 * 低速平滑迟滞死区（专治低速/静止时 6/7 像素级微颤与抽动）：
 * - 中高速挥舞（speedNorm >= 0.75）100% 零延迟直通
 * - 低速区间对死区内微颤仅跟随 8%，过渡带采用三次 smoothstep 连续放大，零台阶感
 */
export function applyLowSpeedDeadzone(
  prev: Point2D,
  next: Point2D,
  speedNorm: number,
  deadzoneRadius = 0.0085,
  softBand = 0.018,
): Point2D {
  if (!Number.isFinite(prev.x) || !Number.isFinite(prev.y)) return next;
  if (!Number.isFinite(next.x) || !Number.isFinite(next.y)) return prev;
  if (speedNorm >= 0.48) return next;
  const d = pointDist(prev, next);
  if (d >= deadzoneRadius + softBand) return next;
  let gain = 0.08;
  if (d > deadzoneRadius && softBand > 0) {
    const t = (d - deadzoneRadius) / softBand;
    const smooth = t * t * (3 - 2 * t);
    gain = 0.08 + 0.92 * smooth;
  }
  return {
    x: prev.x + (next.x - prev.x) * gain,
    y: prev.y + (next.y - prev.y) * gain,
  };
}

export interface FaceExclusionBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  kind?: 'face' | 'head' | 'pose';
}

export interface HandLandmarkPcaMetrics {
  sigma1: number;
  sigma2: number;
  elongation: number;
  validBoneTopology: boolean;
}

/**
 * 计算 21 点手掌关键点的 2D 主成分分析（PCA）标准差与指骨拓扑校验：
 * - 用闭合公式直接求 2x2 协方差矩阵特征值 λ1 >= λ2 >= 0（零矩阵库依赖）
 * - 校验 4 条手指骨链长度比例：剔除炸裂假骨架与坍缩在塑料袋/脸颊上的 1D 点团
 */
export function computeHandLandmarkPcaMetrics(landmarks: Point2D[]): HandLandmarkPcaMetrics {
  const n = landmarks.length;
  if (n < 18) {
    return { sigma1: 0, sigma2: 0, elongation: Infinity, validBoneTopology: false };
  }

  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    mx += landmarks[i].x;
    my += landmarks[i].y;
  }
  mx /= n;
  my /= n;

  let cxx = 0;
  let cxy = 0;
  let cyy = 0;
  for (let i = 0; i < n; i++) {
    const dx = landmarks[i].x - mx;
    const dy = landmarks[i].y - my;
    cxx += dx * dx;
    cxy += dx * dy;
    cyy += dy * dy;
  }
  cxx /= n;
  cxy /= n;
  cyy /= n;

  const trace = cxx + cyy;
  const disc = Math.sqrt(Math.max(0, (cxx - cyy) * (cxx - cyy) + 4 * cxy * cxy));
  const lambda1 = Math.max(0, 0.5 * (trace + disc));
  const lambda2 = Math.max(0, 0.5 * (trace - disc));
  const sigma1 = Math.sqrt(lambda1);
  const sigma2 = Math.sqrt(lambda2);
  const elongation = sigma2 > 1e-6 ? sigma1 / sigma2 : Infinity;

  const palmLen = Math.max(1e-4, pointDist(landmarks[0], landmarks[9]));
  const chains: number[][] = [
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16],
    [17, 18, 19, 20],
  ];
  let validChains = 0;
  let brokenBone = false;
  for (let c = 0; c < chains.length; c++) {
    const ch = chains[c];
    if (ch[ch.length - 1] >= n) continue;
    let totalLen = 0;
    for (let j = 0; j < ch.length - 1; j++) {
      const seg = pointDist(landmarks[ch[j]], landmarks[ch[j + 1]]);
      if (seg > palmLen * 1.95) {
        brokenBone = true;
        break;
      }
      totalLen += seg;
    }
    if (brokenBone) break;
    if (totalLen >= palmLen * 0.52) validChains += 1;
  }

  return {
    sigma1,
    sigma2,
    elongation,
    validBoneTopology: !brokenBone && validChains >= 2,
  };
}

/**
 * 几何拒识门控（全向手 + 2D PCA + 指骨拓扑版）：支持手心、手背、手侧边/刀手与半握拳，
 * 剔除过小噪点、过大伪影、炸裂假骨架或坍缩成 1D 的塑料袋/脸颊误检点团。
 */
export function isValidHandGeometry(landmarks: Point2D[]): boolean {
  if (landmarks.length < 18) return false;
  const wrist = landmarks[0];
  const indexMcp = landmarks[5];
  const middleMcp = landmarks[9];
  const pinkyMcp = landmarks[17];

  // 手腕到中指掌指关节的掌长
  const palmLen = pointDist(wrist, middleMcp);
  if (palmLen < 0.02 || palmLen > 0.42) return false;

  // 计算整体包围盒跨度，识别极小噪点与 1D 退化伪影
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < landmarks.length; i++) {
    const pt = landmarks[i];
    if (pt.x < minX) minX = pt.x;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.y > maxY) maxY = pt.y;
  }
  const bboxW = maxX - minX;
  const bboxH = maxY - minY;
  const maxSpan = Math.max(bboxW, bboxH);
  const minSpan = Math.min(bboxW, bboxH);
  if (maxSpan < 0.032 || maxSpan > 0.56 || minSpan < 0.008) return false;

  // 掌宽（食指根到小指根）与掌长比例合理性校验
  const palmWidth = pointDist(indexMcp, pinkyMcp);
  const ratio = palmWidth / Math.max(0.001, palmLen);
  if (palmWidth > 0.36 || ratio > 2.4) return false;

  // 侧手 / 刀手 / 竖掌投影坍缩场景：校验指端/指节延伸度，有真实指节则放行！
  if (palmWidth < 0.014 || ratio < 0.22) {
    const fingerIndices = [6, 8, 10, 12, 14, 16, 18, 20];
    let maxFingerDist = 0;
    for (let i = 0; i < fingerIndices.length; i++) {
      const idx = fingerIndices[i];
      if (idx < landmarks.length) {
        const d = pointDist(wrist, landmarks[idx]);
        if (d > maxFingerDist) maxFingerDist = d;
      }
    }
    if (maxFingerDist < palmLen * 1.08) return false;
  }

  // 2D PCA 主成分形状与指骨拓扑校验（elongation 放宽至 18，避免误杀极端竖向侧手/刀手；1D 直线由 sigma2 >= 0.0022 拦截）
  const pca = computeHandLandmarkPcaMetrics(landmarks);
  if (!pca.validBoneTopology) return false;
  if (pca.sigma1 < 0.011 || pca.sigma1 > 0.24) return false;
  if (pca.sigma2 < 0.0022 || pca.elongation > 18.0) return false;

  // 放宽边缘容忍：手甩到画面外半只（-0.14..1.14）仍视为有效手，交由渲染层边缘吸附保持 6/7 跟随
  if (wrist.x < -0.14 || wrist.x > 1.14 || wrist.y < -0.14 || wrist.y > 1.14) return false;
  return true;
}

/**
 * 利用 Pose 11 个面部关键点（0..10）计算头脸排除框：
 * - 水平各扩 0.26 * w，向上扩 0.80 * h 盖住额头头发，向下扩 0.45 * h 盖住下巴；
 * - 仅见鼻尖时按肩宽回退估算椭圆包围盒。
 */
export function computePoseFaceBox(
  faceLandmarks: Point2D[],
  shoulderWidth: number,
  nose?: Point2D,
): FaceExclusionBox | undefined {
  const valid = faceLandmarks.filter(
    (pt) => pt && Number.isFinite(pt.x) && Number.isFinite(pt.y),
  );
  if (valid.length >= 3) {
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < valid.length; i++) {
      const p = valid[i];
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    const w = Math.max(0.03, maxX - minX);
    const h = Math.max(0.035, maxY - minY);
    return {
      x1: Math.max(0, minX - w * 0.26),
      x2: Math.min(1, maxX + w * 0.26),
      y1: Math.max(0, minY - h * 0.8),
      y2: Math.min(1, maxY + h * 0.45),
      kind: 'pose',
    };
  }
  if (nose) {
    const rx = Math.max(0.045, shoulderWidth * 0.34);
    const ry = Math.max(0.06, shoulderWidth * 0.42);
    return {
      x1: Math.max(0, nose.x - rx),
      x2: Math.min(1, nose.x + rx),
      y1: Math.max(0, nose.y - ry),
      y2: Math.min(1, nose.y + ry),
      kind: 'pose',
    };
  }
  return undefined;
}

/** 计算候选框与脸部排除框的交集占候选框自身面积的比例 */
export function computeBoxOverlapRatio(
  candBox: { x1: number; y1: number; x2: number; y2: number },
  faceBox: { x1: number; y1: number; x2: number; y2: number },
): number {
  const ix1 = Math.max(candBox.x1, faceBox.x1);
  const iy1 = Math.max(candBox.y1, faceBox.y1);
  const ix2 = Math.min(candBox.x2, faceBox.x2);
  const iy2 = Math.min(candBox.y2, faceBox.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const candArea = Math.max(1e-6, (candBox.x2 - candBox.x1) * (candBox.y2 - candBox.y1));
  return inter / candArea;
}

function adjustFaceBox(box: FaceExclusionBox): { x1: number; y1: number; x2: number; y2: number } {
  const bw = Math.max(0.02, box.x2 - box.x1);
  const bh = Math.max(0.02, box.y2 - box.y1);
  if (box.kind === 'face') {
    return {
      x1: Math.max(0, box.x1 - bw * 0.12),
      x2: Math.min(1, box.x2 + bw * 0.12),
      y1: Math.max(0, box.y1 - bh * 0.18),
      y2: Math.min(1, box.y2 + bh * 0.18),
    };
  }
  if (box.kind === 'head') {
    // Head 框略宽，水平收窄 4% 避免误伤贴近耳侧的正常举手
    return {
      x1: box.x1 + bw * 0.04,
      x2: box.x2 - bw * 0.04,
      y1: box.y1,
      y2: box.y2,
    };
  }
  return box;
}

/**
 * 人脸排除区判定（兼容旧 2 参数椭圆调用 + 扩展支持 Pose faceBox、YOLOX head/face 框与候选框重叠率）。
 */
export function isPointInFaceExclusionZone(
  pt: Point2D,
  person: PersonPose | undefined,
  extraFaceBoxes?: FaceExclusionBox[],
  candBox?: { x1: number; y1: number; x2: number; y2: number },
): boolean {
  if (person?.nose) {
    const rx = Math.max(0.045, person.shoulderWidth * 0.34);
    const ry = Math.max(0.06, person.shoulderWidth * 0.42);
    const nx = (pt.x - person.nose.x) / rx;
    const ny = (pt.y - person.nose.y) / ry;
    if (nx * nx + ny * ny <= 1.0) return true;
  }

  const boxes: FaceExclusionBox[] = [];
  if (person?.faceBox) {
    boxes.push({ ...person.faceBox, kind: 'pose' });
  }
  if (extraFaceBoxes && extraFaceBoxes.length > 0) {
    for (let i = 0; i < extraFaceBoxes.length; i++) {
      boxes.push(extraFaceBoxes[i]);
    }
  }

  for (let i = 0; i < boxes.length; i++) {
    const adj = adjustFaceBox(boxes[i]);
    if (pt.x >= adj.x1 && pt.x <= adj.x2 && pt.y >= adj.y1 && pt.y <= adj.y2) {
      return true;
    }
    if (candBox && computeBoxOverlapRatio(candBox, adj) >= 0.3) {
      return true;
    }
  }
  return false;
}

/**
 * 分态脸区门控：
 * - 不在脸区：直接放行
 * - 在脸区且从未在脸外锁定：一律拦截（彻底取消高分绕过！）
 * - 已在脸外锁定且正在挥动或有手臂连通：允许在 450ms 内平滑穿过脸前
 */
export function canPassFaceGate(params: {
  inFace: boolean;
  everLockedOutsideFace: boolean;
  handSpeed: number;
  hasArmLink: boolean;
  dwellInFaceMs?: number;
}): boolean {
  if (!params.inFace) return true;
  if (!params.everLockedOutsideFace) return false;
  if ((params.dwellInFaceMs ?? 0) > 450) return false;
  return params.handSpeed >= 0.32 || params.hasArmLink;
}

interface ClutterCell {
  x: number;
  y: number;
  staticMs: number;
  lastSeenMs: number;
  suppressed: boolean;
}

/**
 * 静态背景杂物驻留抑制器（专治挂壁塑料袋、椅背、挂件被重复误检）：
 * - 无手臂连通且无运动超过 260ms 即标记为抑制区；
 * - 命中已抑制区且运动能量仍 < 0.14 时持续拒识；
 * - 真手（有手臂连通或已确认肤色真手）或出现明显运动（>= 0.14）立即解除抑制。
 */
export class StaticClutterSuppressor {
  private cells: ClutterCell[] = [];
  private readonly maxCells = 12;
  private readonly matchRadius = 0.055;
  private readonly ttlMs = 6500;

  observeAndCheck(
    pt: Point2D,
    dtMs: number,
    nowMs: number,
    motionEnergy: number,
    hasArmLink: boolean,
    isConfirmedSkinHand = false,
  ): boolean {
    // 清理过期记录
    for (let i = this.cells.length - 1; i >= 0; i--) {
      if (nowMs - this.cells[i].lastSeenMs > this.ttlMs) {
        this.cells.splice(i, 1);
      }
    }

    let idx = -1;
    let bestDist = this.matchRadius;
    for (let i = 0; i < this.cells.length; i++) {
      const d = pointDist(pt, this.cells[i]);
      if (d <= bestDist) {
        bestDist = d;
        idx = i;
      }
    }

    if (hasArmLink || isConfirmedSkinHand) {
      if (idx >= 0) this.cells.splice(idx, 1);
      return false;
    }

    const safeDt = Math.max(0, Math.min(180, Number.isFinite(dtMs) ? dtMs : 33));
    if (idx < 0) {
      if (this.cells.length >= this.maxCells) {
        let oldestIdx = 0;
        for (let i = 1; i < this.cells.length; i++) {
          if (this.cells[i].lastSeenMs < this.cells[oldestIdx].lastSeenMs) oldestIdx = i;
        }
        this.cells.splice(oldestIdx, 1);
      }
      const cell: ClutterCell = {
        x: pt.x,
        y: pt.y,
        staticMs: motionEnergy < 0.06 ? safeDt : 0,
        lastSeenMs: nowMs,
        suppressed: false,
      };
      if (cell.staticMs >= 260) cell.suppressed = true;
      this.cells.push(cell);
      return cell.suppressed;
    }

    const cell = this.cells[idx];
    cell.lastSeenMs = nowMs;
    cell.x = cell.x * 0.7 + pt.x * 0.3;
    cell.y = cell.y * 0.7 + pt.y * 0.3;

    if (motionEnergy >= 0.14) {
      cell.staticMs = 0;
      cell.suppressed = false;
      return false;
    }

    if (motionEnergy < 0.06) {
      cell.staticMs += safeDt;
      if (cell.staticMs >= 260) {
        cell.suppressed = true;
      }
    }
    return cell.suppressed;
  }

  reset(): void {
    this.cells = [];
  }
}

/**
 * ONNX 手部候选框几何合理性过滤：剔除极小噪点、占满半屏的误检以及极端长条畸形框。
 */
export function isValidOnnxHandBox(box: {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  cx: number;
  cy: number;
}): boolean {
  const bw = box.x2 - box.x1;
  const bh = box.y2 - box.y1;
  if (!Number.isFinite(bw) || !Number.isFinite(bh)) return false;
  if (bw < 0.032 || bh < 0.032) return false;
  if (bw > 0.52 || bh > 0.52) return false;
  const aspect = bw / Math.max(1e-4, bh);
  if (aspect < 0.32 || aspect > 3.1) return false;
  return true;
}

/**
 * 无人背景护栏（专治空房间静止塑料袋/椅背/挂件被 ONNX 误判为手）：
 * 当 MediaPipe 未检测到任何人体时：
 * - 已锁定轨迹继续延续（防闪烁）
 * - MediaPipe 和 ONNX 都没看到人体/头/脸时，仅放行「已有另一只 MediaPipe 真手支撑的近景手」或「明显运动中的手」
 * - ONNX 看到了人体但 Pose 暂漏检时，放宽至轻微运动或高置信框
 */
export function shouldAllowOnnxBoxWithoutPerson(params: {
  isLockedTrack: boolean;
  hasActiveMediaPipeHand: boolean;
  boxScore: number;
  motionEnergy: number;
  boxCy: number;
  hasOnnxPerson: boolean;
}): boolean {
  if (params.isLockedTrack) return true;
  if (!params.hasOnnxPerson) {
    if (params.hasActiveMediaPipeHand && params.boxScore >= 0.38) {
      return true;
    }
    return params.motionEnergy >= 0.09 && params.boxScore >= 0.48 && params.boxCy >= 0.14;
  }
  return params.motionEnergy >= 0.07 || params.boxScore >= 0.52;
}

export interface PosePalmResult {
  palm: Point2D;
  angle: number;
}

/**
 * 利用 PoseLandmarker 的腕点 (15/16) 与手掌辅助点 (17/18 小指、19/20 食指、21/22 拇指)
 * 估算全向手掌中心与自然倾角（正手、手背、侧边、重度运动模糊皆可用）。
 */
export function computePosePalmAnchor(
  wrist: Point2D,
  pinky: Point2D | undefined,
  index: Point2D | undefined,
  thumb: Point2D | undefined,
  elbow: Point2D | undefined,
  shoulderWidth: number,
): PosePalmResult {
  let palm: Point2D;
  if (pinky || index || thumb) {
    let wSum = 0.3;
    let sx = wrist.x * 0.3;
    let sy = wrist.y * 0.3;
    if (index) {
      wSum += 0.3;
      sx += index.x * 0.3;
      sy += index.y * 0.3;
    }
    if (pinky) {
      wSum += 0.25;
      sx += pinky.x * 0.25;
      sy += pinky.y * 0.25;
    }
    if (thumb) {
      wSum += 0.15;
      sx += thumb.x * 0.15;
      sy += thumb.y * 0.15;
    }
    palm = { x: sx / wSum, y: sy / wSum };
  } else if (elbow) {
    const dx = wrist.x - elbow.x;
    const dy = wrist.y - elbow.y;
    const len = Math.hypot(dx, dy);
    const ext = Math.max(0.026, shoulderWidth * 0.15);
    if (len > 0.001) {
      palm = {
        x: wrist.x + (dx / len) * ext,
        y: wrist.y + (dy / len) * ext,
      };
    } else {
      palm = { x: wrist.x, y: wrist.y - ext };
    }
  } else {
    palm = { x: wrist.x, y: wrist.y - Math.max(0.025, shoulderWidth * 0.14) };
  }

  let dx = 0;
  let dy = -1;
  if (index && pinky) {
    dx = (index.x + pinky.x) * 0.5 - wrist.x;
    dy = (index.y + pinky.y) * 0.5 - wrist.y;
  } else if (index) {
    dx = index.x - wrist.x;
    dy = index.y - wrist.y;
  } else if (pinky) {
    dx = pinky.x - wrist.x;
    dy = pinky.y - wrist.y;
  } else if (elbow) {
    dx = wrist.x - elbow.x;
    dy = wrist.y - elbow.y;
  }
  const angle = Math.max(-0.85, Math.min(0.85, (Math.atan2(dy, dx) + Math.PI / 2) * 0.78));
  return { palm, angle };
}

/**
 * 轻量 2D 各向异性恒速卡尔曼滤波器（零数组分配，专治暗光模糊与高速往复拐点）：
 * - X 轴过程噪声低，抑住横向抖动
 * - Y 轴过程噪声高，67 上下高速挥舞换向极速跟上
 */
export class HandKalman2D {
  private initDone = false;
  private x = 0.5;
  private vx = 0;
  private y = 0.5;
  private vy = 0;

  // X 轴 2x2 协方差矩阵 (p00, p01, p11，对称)
  private px00 = 0.02;
  private px01 = 0;
  private px11 = 1.0;

  // Y 轴 2x2 协方差矩阵
  private py00 = 0.02;
  private py01 = 0;
  private py11 = 1.0;

  private readonly qX: number;
  private readonly qY: number;
  private readonly rX: number;
  private readonly rY: number;

  constructor(
    processNoiseX = 1.8,
    processNoiseY = 8.5,
    baseMeasNoiseX = 0.0012,
    baseMeasNoiseY = 0.0009,
  ) {
    this.qX = processNoiseX;
    this.qY = processNoiseY;
    this.rX = baseMeasNoiseX;
    this.rY = baseMeasNoiseY;
  }

  isInitialized(): boolean {
    return this.initDone;
  }

  reset(x: number, y: number, vx = 0, vy = 0): void {
    this.x = Number.isFinite(x) ? x : 0.5;
    this.y = Number.isFinite(y) ? y : 0.5;
    this.vx = Number.isFinite(vx) ? Math.max(-4.8, Math.min(4.8, vx)) : 0;
    this.vy = Number.isFinite(vy) ? Math.max(-8.0, Math.min(8.0, vy)) : 0;
    this.px00 = 0.015;
    this.px01 = 0;
    this.px11 = 0.8;
    this.py00 = 0.015;
    this.py01 = 0;
    this.py11 = 0.8;
    this.initDone = true;
  }

  predict(
    dtSec: number,
    verticalPriority = true,
  ): { x: number; y: number; vx: number; vy: number } {
    if (!this.initDone) {
      return { x: this.x, y: this.y, vx: 0, vy: 0 };
    }
    const dt = Math.max(0.004, Math.min(0.16, Number.isFinite(dtSec) ? dtSec : 0.033));
    const dt2 = dt * dt;
    const dt3 = dt2 * dt;
    const dt4 = dt3 * dt;

    // 轻量速度阻尼，避免丢失观测时无限飘出屏幕
    const dampX = Math.exp(-(verticalPriority ? 7.5 : 3.0) * dt);
    const dampY = Math.exp(-3.2 * dt);
    this.x += this.vx * dt * (verticalPriority ? 0.65 : 1.0);
    this.y += this.vy * dt;
    this.vx = Math.max(-4.8, Math.min(4.8, this.vx * dampX));
    this.vy = Math.max(-8.0, Math.min(8.0, this.vy * dampY));

    // P = F * P * F^T + Q (白噪声加速度模型)
    const nx00 = this.px00 + 2 * dt * this.px01 + dt2 * this.px11 + 0.25 * dt4 * this.qX;
    const nx01 = this.px01 + dt * this.px11 + 0.5 * dt3 * this.qX;
    const nx11 = this.px11 + dt2 * this.qX;
    this.px00 = nx00;
    this.px01 = nx01;
    this.px11 = nx11;

    const ny00 = this.py00 + 2 * dt * this.py01 + dt2 * this.py11 + 0.25 * dt4 * this.qY;
    const ny01 = this.py01 + dt * this.py11 + 0.5 * dt3 * this.qY;
    const ny11 = this.py11 + dt2 * this.qY;
    this.py00 = ny00;
    this.py01 = ny01;
    this.py11 = ny11;

    return { x: this.x, y: this.y, vx: this.vx, vy: this.vy };
  }

  update(
    measX: number,
    measY: number,
    measNoiseScale = 1.0,
  ): { x: number; y: number; vx: number; vy: number } {
    if (!Number.isFinite(measX) || !Number.isFinite(measY)) {
      return { x: this.x, y: this.y, vx: this.vx, vy: this.vy };
    }
    if (!this.initDone) {
      this.reset(measX, measY, 0, 0);
      return { x: this.x, y: this.y, vx: 0, vy: 0 };
    }

    const scale = Math.max(0.25, Number.isFinite(measNoiseScale) ? measNoiseScale : 1.0);
    const rx = this.rX * scale;
    const ry = this.rY * scale;

    // X 轴标量卡尔曼更新
    const sx = this.px00 + rx;
    const kx0 = this.px00 / sx;
    const kx1 = this.px01 / sx;
    const innovX = measX - this.x;
    this.x += kx0 * innovX;
    this.vx = Math.max(-4.8, Math.min(4.8, this.vx + kx1 * innovX));
    const oldPx00 = this.px00;
    const oldPx01 = this.px01;
    this.px00 = Math.max(1e-6, (1 - kx0) * oldPx00);
    this.px01 = (1 - kx0) * oldPx01;
    this.px11 = Math.max(1e-5, this.px11 - kx1 * oldPx01);

    // Y 轴标量卡尔曼更新（带拐点新息自适应：收敛触发阈值与增益上限，压低单帧毛刺冲击）
    const innovY = measY - this.y;
    const absInnovY = Math.abs(innovY);
    if (absInnovY > 0.055) {
      const boost = Math.min(4.5, (absInnovY - 0.055) / 0.035 + 1.0);
      this.py00 += 0.002 * boost;
      this.py11 += 1.2 * boost;
    }
    const sy = this.py00 + ry;
    const ky0 = this.py00 / sy;
    const ky1 = this.py01 / sy;
    this.y += ky0 * innovY;
    this.vy = Math.max(-8.0, Math.min(8.0, this.vy + ky1 * innovY));
    const oldPy00 = this.py00;
    const oldPy01 = this.py01;
    this.py00 = Math.max(1e-6, (1 - ky0) * oldPy00);
    this.py01 = (1 - ky0) * oldPy01;
    this.py11 = Math.max(1e-5, this.py11 - ky1 * oldPy01);

    return { x: this.x, y: this.y, vx: this.vx, vy: this.vy };
  }
}

/**
 * 异常跳变拒识（各向异性 + 预测校验门控）：
 * - 67 挥舞动作垂直速度极高，允许更大的垂直位移（防高速挥舞误杀真手）
 * - 水平方向收紧阈值，防止跨人乱飞或背景跳变
 * - 若新位置与前向预测点足够接近，说明手在高速顺势移动，直接放行
 */
export function isOutlierJump(
  prev: Point2D,
  next: Point2D,
  dtSec: number,
  maxSpeedX = 3.2,
  predicted?: Point2D,
  maxSpeedY = 6.2,
): boolean {
  const safeDt = Math.max(0.016, Math.min(0.18, dtSec));
  if (predicted) {
    const dxPred = Math.abs(next.x - predicted.x);
    const dyPred = Math.abs(next.y - predicted.y);
    // 紧贴恒速预测轨迹时直接信任（专治高速挥舞不断连）
    if (dxPred <= 0.12 && dyPred <= 0.2) return false;
  }
  const maxDx = Math.max(0.16, Math.min(0.36, maxSpeedX * safeDt + 0.08));
  const maxDy = Math.max(0.24, Math.min(0.58, maxSpeedY * safeDt + 0.16));
  const nx = Math.abs(next.x - prev.x) / maxDx;
  const ny = Math.abs(next.y - prev.y) / maxDy;
  return nx * nx + ny * ny > 1.0;
}

export interface RawPoseVisibility {
  noseVis: number;
  leftEyeVis: number;
  rightEyeVis: number;
  leftShoulder: Point2D;
  rightShoulder: Point2D;
  leftShoulderVis: number;
  rightShoulderVis: number;
  leftWrist?: Point2D;
  rightWrist?: Point2D;
  leftWristVis: number;
  rightWristVis: number;
}

/**
 * 背景静态 / 背身路人过滤器（专治宿舍/聚会后排背身路人干扰）：
 * - 面向镜头的人（鼻/眼至少一处清晰可见）直接保留
 * - 背对镜头（脸部不可见）且没有活跃举手 / 未靠近任何检测到的真手掌 → 判定为背景路人剔除
 * - 相对画面最大主角肩宽过小（< 0.44x）且既背身又无明显手掌关联 → 判定为远处路人剔除
 */
export function isActiveForegroundPerson(
  pose: RawPoseVisibility,
  maxShoulderWidth: number,
  detectedHandWrists: Point2D[],
): boolean {
  const sw = Math.hypot(
    pose.leftShoulder.x - pose.rightShoulder.x,
    pose.leftShoulder.y - pose.rightShoulder.y,
  );
  if (sw < 0.06 || sw > 0.95) return false;
  if (pose.leftShoulderVis < 0.35 && pose.rightShoulderVis < 0.35) return false;

  const cx = (pose.leftShoulder.x + pose.rightShoulder.x) * 0.5;
  const cy = (pose.leftShoulder.y + pose.rightShoulder.y) * 0.5;
  const faceScore = Math.max(pose.noseVis, pose.leftEyeVis, pose.rightEyeVis);
  const isFacingCamera = faceScore >= 0.32;

  // 检查该人物附近是否有真实检出的手掌（即便低头或侧身，只要在挥手就保留）
  const hasNearbyHand = detectedHandWrists.some(
    (hw) => Math.abs(hw.x - cx) <= Math.max(0.14, sw * 1.05) && Math.abs(hw.y - cy) <= Math.max(0.28, sw * 1.6),
  );
  const hasActiveWrist =
    (pose.leftWrist !== undefined && pose.leftWristVis >= 0.42 && pose.leftWrist.y < cy + sw * 0.65) ||
    (pose.rightWrist !== undefined && pose.rightWristVis >= 0.42 && pose.rightWrist.y < cy + sw * 0.65);

  // 明显背对镜头（鼻眼都不可见）且没有检出真手掌：直接过滤掉背景背身路人
  if (!isFacingCamera && !hasNearbyHand) {
    return false;
  }

  // 远景小背景人物：肩宽远小于主角（< 44%）且周围没有活跃手掌/举手动作 → 过滤
  if (maxShoulderWidth > 0.25 && sw < maxShoulderWidth * 0.44 && !hasNearbyHand && !hasActiveWrist) {
    return false;
  }

  // 处于画面极边缘且肩宽极小、无脸无手的杂影 → 过滤
  if ((cx < 0.06 || cx > 0.94) && sw < 0.14 && !hasNearbyHand && !isFacingCamera) {
    return false;
  }

  return true;
}

/**
 * HandLandmarker 原始候选层重影预过滤（Spatial NMS）：
 * 在分配到左右槽位前先合并距离 < minDist 的双检重影，避免一只真手同时占掉左/右两个槽。
 */
export function dedupeRawHandCandidates(
  candidates: HandDetectionCandidate[],
  minDist = 0.058,
): HandDetectionCandidate[] {
  if (candidates.length <= 1) return candidates;
  const sorted = [...candidates].sort((a, b) => b.hintScore - a.hintScore);
  const kept: HandDetectionCandidate[] = [];
  for (const c of sorted) {
    const dup = kept.some((k) => pointDist(c.wrist, k.wrist) < minDist);
    if (!dup) kept.push(c);
  }
  return kept;
}

export interface PersonCorridor {
  personIndex: number;
  cx: number;
  cy: number;
  shoulderWidth: number;
  minX: number;
  maxX: number;
  pose?: PersonPose;
}

/**
 * 为每个已确认的人物计算「专属水平护栏（Corridor）」：
 * - 单人（1 个护栏）时放宽至全屏 [-0.14, 1.14]，支持大范围左右横跳不断连
 * - 多人（>=2 个护栏）时相邻两人以躯干中点严格切分边界，从几何上 100% 阻断跨人串手！
 */
export function computePersonCorridors(
  tracked: TrackedPersonCenter[],
  activePoses: PersonPose[],
  nowMs: number,
  maxAgeMs = 700,
): PersonCorridor[] {
  const poseById = new Map(activePoses.map((p) => [p.personIndex, p]));
  const items: Array<{
    personIndex: number;
    cx: number;
    cy: number;
    shoulderWidth: number;
    pose?: PersonPose;
  }> = [];

  for (const tr of tracked) {
    const pose = poseById.get(tr.stableId);
    if (!pose && nowMs - tr.lastSeenMs > maxAgeMs) continue;
    const cx =
      pose?.leftShoulder && pose?.rightShoulder
        ? (pose.leftShoulder.x + pose.rightShoulder.x) * 0.5
        : tr.center.x;
    const cy =
      pose?.leftShoulder && pose?.rightShoulder
        ? (pose.leftShoulder.y + pose.rightShoulder.y) * 0.5
        : tr.center.y;
    const sw = pose?.shoulderWidth ?? tr.shoulderWidth ?? 0.22;
    items.push({ personIndex: tr.stableId, cx, cy, shoulderWidth: sw, pose });
  }

  // 兜底：若存在未写入 tracked 的活跃人体也补入
  for (const p of activePoses) {
    if (items.some((it) => it.personIndex === p.personIndex)) continue;
    const cx =
      p.leftShoulder && p.rightShoulder
        ? (p.leftShoulder.x + p.rightShoulder.x) * 0.5
        : p.nose?.x ?? 0.5;
    const cy =
      p.leftShoulder && p.rightShoulder
        ? (p.leftShoulder.y + p.rightShoulder.y) * 0.5
        : p.nose?.y ?? 0.5;
    items.push({ personIndex: p.personIndex, cx, cy, shoulderWidth: p.shoulderWidth, pose: p });
  }

  if (items.length === 0) return [];
  items.sort((a, b) => a.cx - b.cx);

  if (items.length === 1) {
    const only = items[0];
    return [
      {
        ...only,
        minX: -0.14,
        maxX: 1.14,
      },
    ];
  }

  return items.map((it, idx) => {
    const leftNeighbor = idx > 0 ? items[idx - 1] : null;
    const rightNeighbor = idx < items.length - 1 ? items[idx + 1] : null;
    const naturalHalf = Math.max(0.11, it.shoulderWidth * 0.92);
    const minX = leftNeighbor
      ? (leftNeighbor.cx + it.cx) * 0.5
      : Math.max(-0.14, it.cx - naturalHalf);
    const maxX = rightNeighbor
      ? (it.cx + rightNeighbor.cx) * 0.5
      : Math.min(1.14, it.cx + naturalHalf);
    return {
      ...it,
      minX,
      maxX,
    };
  });
}

export interface VirtualPersonCandidate {
  center: Point2D;
  shoulderWidth: number;
}

/**
 * 无护栏离群真手 → 派生虚拟人物中心（专治多人并排时 PoseLandmarker 漏检某人导致其双手被拒或串到邻居）：
 * - 仅在多人/不限模式且检测到的真手总数 >= 3 时生效（单人双手的横跳绝不误触发）
 * - 找出距离所有已有人物中心过远（|dx| > max(0.15, sw * 0.92)）的离群手掌
 * - 按水平距离 <= 0.22 聚合成虚拟人物中心（左/右手合并为 1 人），再由 assignStablePersonIds 保持跨帧稳定编号
 */
export function synthesizeVirtualPersonsFromUnmatchedHands(
  handWrists: Point2D[],
  existingCenters: Array<{ center: Point2D; shoulderWidth: number }>,
  maxAdditional = 4,
  requirePairIfSoloForeground = false,
): VirtualPersonCandidate[] {
  if (handWrists.length < 3 || maxAdditional <= 0) return [];

  const orphanWrists = handWrists.filter((hw) => {
    for (const ex of existingCenters) {
      const coverHalf = Math.max(0.15, ex.shoulderWidth * 0.92);
      if (Math.abs(hw.x - ex.center.x) <= coverHalf) {
        return false;
      }
    }
    return true;
  });

  if (orphanWrists.length === 0) return [];

  const sorted = [...orphanWrists].sort((a, b) => a.x - b.x);
  const clusters: Point2D[][] = [];
  for (const w of sorted) {
    const last = clusters[clusters.length - 1];
    if (last && last.length < 2 && Math.abs(w.x - last[last.length - 1].x) <= 0.22) {
      last.push(w);
    } else {
      clusters.push([w]);
    }
  }

  // 单人前景画面严防背景反光单手误检派生第 2 人：要求必须成对（>=2 只手）才派生虚拟人
  const validClusters = requirePairIfSoloForeground
    ? clusters.filter((cl) => cl.length >= 2)
    : clusters;
  if (validClusters.length === 0) return [];

  const refSw =
    existingCenters.length > 0
      ? Math.max(
          0.14,
          Math.min(
            0.26,
            existingCenters.reduce((s, e) => s + e.shoulderWidth, 0) / existingCenters.length,
          ),
        )
      : 0.18;

  return validClusters.slice(0, maxAdditional).map((cl) => {
    const cx = cl.reduce((s, p) => s + p.x, 0) / cl.length;
    const cy = Math.max(0.18, cl.reduce((s, p) => s + p.y, 0) / cl.length - 0.08);
    const span = cl.length >= 2 ? Math.abs(cl[cl.length - 1].x - cl[0].x) : refSw;
    return {
      center: { x: cx, y: cy },
      shoulderWidth: Math.max(0.14, Math.min(0.28, Math.max(refSw, span * 0.95))),
    };
  });
}

export interface SlotTrackSnapshot {
  id: string;
  personIndex: number;
  side: 'Left' | 'Right';
  wrist: Point2D;
  predictedWrist: Point2D;
  ageMs: number;
  seenStreak: number;
}

export interface SlotAssignment {
  handIndex: number;
  slotId: string;
  personIndex: number;
  side: 'Left' | 'Right';
  cost: number;
}

/**
 * 人物护栏 + 持久轨迹全局最小代价关联：
 * - 多人场景下严格遵守人物水平护栏 [minX, maxX]，绝不跨人抢槽/串联
 * - 优先贴合「轨迹前向预测位置」，高速挥舞脱离 Pose 手腕时依然死咬原槽位不断连
 * - 单人场景支持全屏大幅度移动与高速甩手，始终锁在唯一 p{id}-Left / p{id}-Right 上
 */
export function associateHandsToCorridors(
  candidates: HandDetectionCandidate[],
  corridors: PersonCorridor[],
  prevTracks: Map<string, SlotTrackSnapshot>,
): SlotAssignment[] {
  if (candidates.length === 0 || corridors.length === 0) return [];
  const isMulti = corridors.length >= 2;

  interface Edge extends SlotAssignment {}
  const edges: Edge[] = [];

  for (const cand of candidates) {
    for (const corr of corridors) {
      // 多人硬隔离护栏：手腕横坐标落在别人领地直接拒绝匹配（允许极小 0.022 边缘缓冲防贴线抖动）
      const margin = isMulti ? 0.022 : 0.14;
      if (cand.wrist.x < corr.minX - margin || cand.wrist.x > corr.maxX + margin) {
        continue;
      }

      // 将该人当前帧 Pose 腕部按屏幕左右对齐
      let poseLeft = corr.pose?.leftWrist;
      let poseRight = corr.pose?.rightWrist;
      if (poseLeft && poseRight && poseLeft.x > poseRight.x) {
        const tmp = poseLeft;
        poseLeft = poseRight;
        poseRight = tmp;
      }

      const sides: Array<{ side: 'Left' | 'Right'; poseWrist?: Point2D; idealX: number }> = [
        {
          side: 'Left',
          poseWrist: poseLeft,
          idealX: corr.cx - Math.max(0.06, corr.shoulderWidth * 0.45),
        },
        {
          side: 'Right',
          poseWrist: poseRight,
          idealX: corr.cx + Math.max(0.06, corr.shoulderWidth * 0.45),
        },
      ];

      for (const s of sides) {
        const slotId = `p${corr.personIndex}-${s.side}`;
        const prev = prevTracks.get(slotId);
        const hasRecentTrack = prev !== undefined && prev.ageMs <= 460;

        // 计算距离代价：轨迹预测（高速连贯） + Pose 手腕 + 人物躯干先验
        const dTrack = hasRecentTrack ? pointDist(cand.wrist, prev.predictedWrist) : null;
        const dPose = s.poseWrist ? pointDist(cand.wrist, s.poseWrist) : null;
        const dxIdeal = Math.abs(cand.wrist.x - s.idealX);
        const dyIdeal = Math.abs(cand.wrist.y - (corr.cy + 0.08));
        const dIdeal = Math.hypot(dxIdeal, dyIdeal * 0.55);

        let baseCost: number;
        if (dTrack !== null && dPose !== null) {
          baseCost = Math.min(dTrack, dPose) * 0.55 + (dTrack * 0.65 + dPose * 0.35) * 0.45;
        } else if (dTrack !== null) {
          baseCost = dTrack;
        } else if (dPose !== null) {
          baseCost = dPose;
        } else {
          baseCost = dIdeal;
        }

        // 多人时放宽垂直搜索，收紧跨人水平容忍
        const maxAllowed = isMulti
          ? Math.max(0.24, corr.shoulderWidth * 1.45)
          : Math.max(0.55, corr.shoulderWidth * 2.2);
        if (baseCost > maxAllowed) continue;

        let cost = baseCost;

        // 严格偏好「相对该人物自己中线 cx 的屏幕左右」：左边归 Left (6)，右边归 Right (7)
        const isLeftOfPerson = cand.wrist.x < corr.cx;
        const matchesSide = (s.side === 'Left') === isLeftOfPerson;
        const distFromMid = Math.abs(cand.wrist.x - corr.cx);
        if (matchesSide) {
          cost -= Math.min(0.14, 0.05 + distFromMid * 0.35);
        } else {
          // 手明显在人的一侧却想匹配到另一侧槽位：施加惩罚（单人时中线附近仍允许平滑过渡防互换）
          cost += Math.min(0.26, 0.07 + distFromMid * 0.6);
        }

        // 连续轨迹粘性奖励：优先续接已经在稳定追踪的槽位，消灭单帧跳号与闪烁
        if (hasRecentTrack && prev.seenStreak >= 2 && dTrack !== null && dTrack < 0.24) {
          cost -= 0.045;
        }

        // 轻微惩罚落在护栏缓冲边缘外侧的匹配，确保处于正中领地的人物优先拿到自己的手
        if (cand.wrist.x < corr.minX || cand.wrist.x > corr.maxX) {
          cost += 0.12;
        }

        edges.push({
          handIndex: cand.index,
          slotId,
          personIndex: corr.personIndex,
          side: s.side,
          cost,
        });
      }
    }
  }

  edges.sort((a, b) => a.cost - b.cost);

  const usedHands = new Set<number>();
  const usedSlots = new Set<string>();
  const result: SlotAssignment[] = [];

  for (const e of edges) {
    if (usedHands.has(e.handIndex) || usedSlots.has(e.slotId)) continue;
    usedHands.add(e.handIndex);
    usedSlots.add(e.slotId);
    result.push(e);
  }

  return result;
}

/**
 * 无人体骨架场景（如「仅双手超近景」特写）的持久轨迹关联：
 * - 先把检出的手掌按前向预测距离最优续接到已有活跃轨迹（保持 ID 连续绝不互换）
 * - 新手按屏幕左右分配到空闲槽位（单人/仅双手场景默认最多 1 左 1 右，多手则自动扩展新对）
 */
export function associateHandsWithoutPose(
  candidates: HandDetectionCandidate[],
  prevTracks: Map<string, SlotTrackSnapshot>,
  maxPeople: number,
): SlotAssignment[] {
  if (candidates.length === 0) return [];

  const activePrev: SlotTrackSnapshot[] = [];
  for (const tr of prevTracks.values()) {
    if (tr.ageMs <= 460) activePrev.push(tr);
  }

  const edges: Array<SlotAssignment> = [];
  for (const c of candidates) {
    for (const tr of activePrev) {
      const d = pointDist(c.wrist, tr.predictedWrist);
      if (d > 0.34) continue;
      let cost = d;
      if (tr.seenStreak >= 2) cost -= 0.03;
      edges.push({
        handIndex: c.index,
        slotId: tr.id,
        personIndex: tr.personIndex,
        side: tr.side,
        cost,
      });
    }
  }
  edges.sort((a, b) => a.cost - b.cost);

  const usedHands = new Set<number>();
  const usedSlots = new Set<string>();
  const result: SlotAssignment[] = [];

  for (const e of edges) {
    if (usedHands.has(e.handIndex) || usedSlots.has(e.slotId)) continue;
    usedHands.add(e.handIndex);
    usedSlots.add(e.slotId);
    result.push(e);
  }

  // 未续接的新手：按屏幕横坐标从左到右分配空闲槽位
  const unmatched = candidates
    .filter((c) => !usedHands.has(c.index))
    .sort((a, b) => a.wrist.x - b.wrist.x);

  const maxSlots = maxPeople === 1 ? 2 : maxPeople > 0 ? maxPeople * 2 : 10;
  for (const c of unmatched) {
    if (result.length >= maxSlots) break;
    // 优先分配给 p0-Left / p0-Right（与有骨架时槽位命名统一，切回有骨架零断连！）
    const preferSide: 'Left' | 'Right' = c.wrist.x < 0.5 ? 'Left' : 'Right';
    let chosenSlot: { slotId: string; personIndex: number; side: 'Left' | 'Right' } | null = null;

    if (maxPeople === 1 || candidates.length <= 2) {
      const primaryId = `p0-${preferSide}`;
      const altSide: 'Left' | 'Right' = preferSide === 'Left' ? 'Right' : 'Left';
      const altId = `p0-${altSide}`;
      if (!usedSlots.has(primaryId)) {
        chosenSlot = { slotId: primaryId, personIndex: 0, side: preferSide };
      } else if (!usedSlots.has(altId)) {
        chosenSlot = { slotId: altId, personIndex: 0, side: altSide };
      }
    }

    if (!chosenSlot && maxPeople !== 1) {
      for (let pi = 0; pi < 5; pi++) {
        const s1 = `p${pi}-${preferSide}`;
        if (!usedSlots.has(s1)) {
          chosenSlot = { slotId: s1, personIndex: pi, side: preferSide };
          break;
        }
        const altSide: 'Left' | 'Right' = preferSide === 'Left' ? 'Right' : 'Left';
        const s2 = `p${pi}-${altSide}`;
        if (!usedSlots.has(s2)) {
          chosenSlot = { slotId: s2, personIndex: pi, side: altSide };
          break;
        }
      }
    }

    if (chosenSlot) {
      usedSlots.add(chosenSlot.slotId);
      usedHands.add(c.index);
      result.push({
        handIndex: c.index,
        slotId: chosenSlot.slotId,
        personIndex: chosenSlot.personIndex,
        side: chosenSlot.side,
        cost: 0.2,
      });
    }
  }

  return result;
}

/**
 * 多人「按横坐标配对」兜底分配（专治多人场景下 PoseLandmarker 漏检人导致 HandLandmarker 检出的 6 只真手被误砍）：
 * - 先对同位置重叠副本做 NMS 去重（距离 < minOverlap）
 * - 再按屏幕 X 坐标从左到右排序，每相邻两只手配成一对（左=6, 右=7，标号 P1, P2, P3...）
 */
export function groupHandsByHorizontalPairs(
  hands: HandState[],
  mappingMode: MappingMode,
  yearIsLeft: boolean,
  minOverlap = 0.055,
): HandState[] {
  if (hands.length === 0) return [];
  // 先按置信度降序剔除真正重叠在同一只手上的副本
  const deduped = dedupeHandsSpatial(hands, minOverlap, false);
  // 再按横坐标从左到右排列
  deduped.sort((a, b) => a.anchor.x - b.anchor.x);

  return deduped.map((h, idx) => {
    const pairIdx = Math.floor(idx / 2);
    const isLeftInPair = idx % 2 === 0;
    const slotSide: 'Left' | 'Right' = isLeftInPair ? 'Left' : 'Right';
    const label = screenSideToLabel(isLeftInPair, mappingMode, yearIsLeft);
    return {
      ...h,
      id: `g${pairIdx}-${slotSide}`,
      personIndex: pairIdx,
      anatomicalSide: slotSide,
      label,
    };
  });
}

/**
 * 空间非极大值抑制（Spatial NMS）+ 单人上限锁定：
 * - 按置信度从高到低保留，剔除距离过近的重复副本（防止同一只手叠出多个 6/7）
 * - 当 enforceSinglePair === true（单人模式或画面仅 1 个真实人体）时，
 *   严格保证全局最多 1 个 '6' 和 1 个 '7'！
 */
export function dedupeHandsSpatial(
  hands: HandState[],
  minDist = 0.14,
  enforceSinglePair = false,
): HandState[] {
  if (hands.length <= 1) return hands;
  const sorted = [...hands].sort((a, b) => {
    // 优先保留置信度高、且有精密 21 点手掌关键点的检测
    const scoreA = a.confidence + (a.landmarks ? 0.25 : 0) + (a.raised ? 0.1 : 0);
    const scoreB = b.confidence + (b.landmarks ? 0.25 : 0) + (b.raised ? 0.1 : 0);
    return scoreB - scoreA;
  });

  const kept: HandState[] = [];
  const usedLabelsSingle = new Set<HandLabel>();

  for (const h of sorted) {
    if (enforceSinglePair && usedLabelsSingle.has(h.label)) {
      continue;
    }
    let tooClose = false;
    for (const k of kept) {
      // 多人肩并肩时，不同人的异侧手可能靠得比较近；仅对同人重复或极近重叠执行强去重
      const effectiveMinDist =
        !enforceSinglePair && h.personIndex !== k.personIndex ? minDist * 0.42 : minDist;
      if (
        pointDist(h.anchor, k.anchor) < effectiveMinDist ||
        pointDist(h.wrist, k.wrist) < effectiveMinDist * 0.8
      ) {
        tooClose = true;
        break;
      }
    }
    if (tooClose) continue;
    kept.push(h);
    if (enforceSinglePair) usedLabelsSingle.add(h.label);
  }
  return kept;
}

function finiteOr(v: number, fallback = 0): number {
  return Number.isFinite(v) ? v : fallback;
}

/**
 * 带阻尼的恒速前向预测（默认「上下优先」抑制水平漂移）：
 * - X 轴施加更强阻尼与单步限幅（<=0.025），避免左右乱飘
 * - Y 轴保持饱满预测（<=0.095），上下交替挥舞极度跟手
 */
export function predictPointWithDamping(
  pt: Point2D,
  vx: number,
  vy: number,
  dtSec: number,
  damping = 10,
  verticalPriority = true,
): Point2D {
  const sx = finiteOr(pt.x, 0.5);
  const sy = finiteOr(pt.y, 0.5);
  const svx = finiteOr(vx, 0) * (verticalPriority ? 0.3 : 1);
  const svy = finiteOr(vy, 0);
  const safeDt = Math.max(0, Math.min(0.16, finiteOr(dtSec, 0)));
  const effectiveDt = damping > 0 ? (1 - Math.exp(-damping * safeDt)) / damping : safeDt;
  const maxDx = verticalPriority ? 0.025 : 0.09;
  const dx = Math.max(-maxDx, Math.min(maxDx, svx * effectiveDt));
  const dy = Math.max(-0.16, Math.min(0.16, svy * effectiveDt));
  // 配合视频居中缩小留出的暗场缓冲带：允许 6/7 略微超出视频边缘 (-0.06..1.06) 继续追踪预测！
  return {
    x: Math.max(-0.06, Math.min(1.06, sx + dx)),
    y: Math.max(-0.05, Math.min(1.05, sy + dy)),
  };
}

/** 贴纸边缘吸附：配合居中缩小视频的外框缓冲带，让挥出视频的手依然在外框边缘平滑可见 */
export function clampToVisibleEdge(pt: Point2D): Point2D {
  return {
    x: Math.max(-0.06, Math.min(1.06, finiteOr(pt.x, 0.5))),
    y: Math.max(-0.05, Math.min(1.05, finiteOr(pt.y, 0.5))),
  };
}

/**
 * 按「屏幕位置 / 靠近 202」分配 6 和 7：
 * - 当 near-202-6 模式且 202 在左侧（默认）：屏幕左边手 = 6，右边手 = 7
 * - 当 near-202-6 模式且 202 在右侧：靠近 202 的右边手 = 6，左边手 = 7
 * - 只有 1 只手入镜时，按其与中线 centerX 的左右位置决定 6 或 7
 * 相比区分人体解剖左右手，彻底消灭翻掌/镜像/模糊导致 6 与 7 互换的问题！
 */
export function screenSideToLabel(
  isLeftOnScreen: boolean,
  mappingMode: MappingMode,
  yearIsLeft: boolean,
): HandLabel {
  if (mappingMode === 'near-202-6') {
    if (yearIsLeft) {
      return isLeftOnScreen ? '6' : '7';
    }
    return isLeftOnScreen ? '7' : '6';
  }
  if (mappingMode === 'left6-right7') {
    return isLeftOnScreen ? '6' : '7';
  }
  return isLeftOnScreen ? '7' : '6';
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
    // 坐姿近景：优先严格按肩线比例判定，杜绝桌面/下垂手误触 6/7
    if (shoulder) {
      return wrist.y < shoulder.y + sw * (wasRaised ? 0.68 : 0.48);
    }
    return wrist.y < (wasRaised ? 0.9 : 0.82);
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
  shoulderWidth?: number;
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
  shoulderWidths?: number[],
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
      shoulderWidth: shoulderWidths?.[di],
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
