export const ORT_WASM_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
export const DEFAULT_ONNX_MODEL_URL = './models/yolox_n_hand_320.onnx';
export const DEFAULT_ONNX_INPUT_W = 320;
export const DEFAULT_ONNX_INPUT_H = 320;

export interface OnnxHandBox {
  /** 归一化屏幕坐标中心（已按 mirror 翻转） */
  cx: number;
  cy: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
  /** -1: 通用 Hand(3)，0: Left-Hand(4)，1: Right-Hand(5) */
  handedness: -1 | 0 | 1;
}

export interface OnnxRegionBox {
  cx: number;
  cy: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
  kind: 'head' | 'face';
}

export interface OnnxDetectorStatus {
  ready: boolean;
  loading: boolean;
  provider: 'webgpu' | 'wasm' | 'none';
  avgInferMs: number;
  error: string | null;
}

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/**
 * 将 Canvas ImageData 的 RGBA 像素转换为 YOLOX-PINTO 所需的 BGR Float32 NCHW 张量：
 * - 通道顺序：B (0..hw), G (hw..2*hw), R (2*hw..3*hw)
 * - 数值范围：原始 0..255（不除 255、不减均值），与官方 demo_yolox_onnx_handLR.py 完全一致
 */
export function rgbaToYoloxBgrFloat32(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  out?: Float32Array,
): Float32Array {
  const hw = width * height;
  const needed = hw * 3;
  const dst = out && out.length >= needed ? out : new Float32Array(needed);
  for (let i = 0; i < hw; i++) {
    const p = i * 4;
    dst[i] = rgba[p + 2]; // B
    dst[hw + i] = rgba[p + 1]; // G
    dst[hw * 2 + i] = rgba[p]; // R
  }
  return dst;
}

function calcRectIou(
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

function calcIou(a: OnnxHandBox, b: OnnxHandBox): number {
  return calcRectIou(a, b);
}

/** 标准贪心 IoU 非极大值抑制，按置信度降序保留最高分框 */
export function nmsHandBoxes(boxes: OnnxHandBox[], iouThresh = 0.45): OnnxHandBox[] {
  if (boxes.length <= 1) return boxes;
  const sorted = [...boxes].sort((a, b) => b.score - a.score);
  const kept: OnnxHandBox[] = [];
  for (const box of sorted) {
    let suppress = false;
    for (const k of kept) {
      if (calcIou(box, k) > iouThresh) {
        suppress = true;
        break;
      }
    }
    if (!suppress) kept.push(box);
  }
  return kept;
}

/**
 * 检测 YOLOX 输出中是否存在人体/头/脸（classId 0=Body, 1=Head, 2=Face）。
 * 用于区分「真人在场 / 纯双手近景」与「空房间静止背景杂物（如塑料袋、椅背）」。
 */
export function detectYoloxPersonPresence(
  raw: Float32Array | number[],
  scoreThresh = 0.35,
): boolean {
  const rowCount = Math.floor(raw.length / 7);
  for (let i = 0; i < rowCount; i++) {
    const off = i * 7;
    const classId = Math.round(raw[off + 1]);
    if (classId !== 0 && classId !== 1 && classId !== 2) continue;
    const score = raw[off + 2];
    if (Number.isFinite(score) && score >= scoreThresh) return true;
  }
  return false;
}

function nmsRegionBoxes(boxes: OnnxRegionBox[], iouThresh = 0.5): OnnxRegionBox[] {
  if (boxes.length <= 1) return boxes;
  const sorted = [...boxes].sort((a, b) => b.score - a.score);
  const kept: OnnxRegionBox[] = [];
  for (const box of sorted) {
    let suppress = false;
    for (const k of kept) {
      if (k.kind === box.kind && calcRectIou(box, k) > iouThresh) {
        suppress = true;
        break;
      }
    }
    if (!suppress) kept.push(box);
  }
  return kept;
}

/**
 * 解析 PINTO 442 YOLOX 输出中的 Head(1) 与 Face(2) 精确框，按 mirror 翻转 X。
 */
export function parseYoloxHeadFaceBoxes(
  raw: Float32Array | number[],
  inputW: number,
  inputH: number,
  mirror: boolean,
  scoreThresh = 0.3,
): OnnxRegionBox[] {
  const safeW = Math.max(1, inputW);
  const safeH = Math.max(1, inputH);
  const rowCount = Math.floor(raw.length / 7);
  if (rowCount <= 0) return [];

  const regions: OnnxRegionBox[] = [];
  for (let i = 0; i < rowCount; i++) {
    const off = i * 7;
    const classId = Math.round(raw[off + 1]);
    if (classId !== 1 && classId !== 2) continue;

    const score = raw[off + 2];
    if (!Number.isFinite(score) || score < scoreThresh) continue;

    const nx1 = clamp01(raw[off + 3] / safeW);
    const ny1 = clamp01(raw[off + 4] / safeH);
    const nx2 = clamp01(raw[off + 5] / safeW);
    const ny2 = clamp01(raw[off + 6] / safeH);
    const bw = nx2 - nx1;
    const bh = ny2 - ny1;
    if (bw < 0.03 || bw > 0.85 || bh < 0.03 || bh > 0.85) continue;

    const sx1 = mirror ? 1 - nx2 : nx1;
    const sx2 = mirror ? 1 - nx1 : nx2;
    regions.push({
      cx: (sx1 + sx2) * 0.5,
      cy: (ny1 + ny2) * 0.5,
      x1: sx1,
      y1: ny1,
      x2: sx2,
      y2: ny2,
      score,
      kind: classId === 1 ? 'head' : 'face',
    });
  }

  return nmsRegionBoxes(regions, 0.5);
}

/**
 * 解析 PINTO 442 YOLOX 内置后处理输出 float32[N, 7]：
 * 行格式：[batchno, classid, score, x1, y1, x2, y2]
 * classid: 3 = Hand（超类，全向最高精度）, 4 = Left-Hand, 5 = Right-Hand
 */
export function parseYoloxPostOutput(
  raw: Float32Array | number[],
  inputW: number,
  inputH: number,
  mirror: boolean,
  scoreThresh = 0.24,
): OnnxHandBox[] {
  const safeW = Math.max(1, inputW);
  const safeH = Math.max(1, inputH);
  const rowCount = Math.floor(raw.length / 7);
  if (rowCount <= 0) return [];

  const handBoxes: OnnxHandBox[] = [];
  const lrBoxes: Array<OnnxHandBox & { used: boolean }> = [];

  for (let i = 0; i < rowCount; i++) {
    const off = i * 7;
    const classId = Math.round(raw[off + 1]);
    if (classId !== 3 && classId !== 4 && classId !== 5) continue;

    const score = raw[off + 2];
    if (!Number.isFinite(score) || score < scoreThresh) continue;

    const nx1 = clamp01(raw[off + 3] / safeW);
    const ny1 = clamp01(raw[off + 4] / safeH);
    const nx2 = clamp01(raw[off + 5] / safeW);
    const ny2 = clamp01(raw[off + 6] / safeH);
    const bw = nx2 - nx1;
    const bh = ny2 - ny1;
    if (bw < 0.02 || bw > 0.85 || bh < 0.02 || bh > 0.85) continue;

    const sx1 = mirror ? 1 - nx2 : nx1;
    const sx2 = mirror ? 1 - nx1 : nx2;
    const cx = (sx1 + sx2) * 0.5;
    const cy = (ny1 + ny2) * 0.5;

    if (classId === 3) {
      handBoxes.push({
        cx,
        cy,
        x1: sx1,
        y1: ny1,
        x2: sx2,
        y2: ny2,
        score,
        handedness: -1,
      });
    } else {
      lrBoxes.push({
        cx,
        cy,
        x1: sx1,
        y1: ny1,
        x2: sx2,
        y2: ny2,
        score,
        handedness: classId === 4 ? 0 : 1,
        used: false,
      });
    }
  }

  // 对齐官方 _find_most_relevant_hand：将 Left-Hand(4)/Right-Hand(5) 按最高 IoU 关联到 Hand(3)
  for (const h of handBoxes) {
    let bestIdx = -1;
    let bestScore = 0;
    let bestIou = 0;
    let bestDist = Infinity;
    for (let li = 0; li < lrBoxes.length; li++) {
      const lr = lrBoxes[li];
      if (lr.used) continue;
      if (lr.score < bestScore) continue;
      const iou = calcIou(h, lr);
      if (iou <= 0) continue;
      const dist = Math.hypot(h.cx - lr.cx, h.cy - lr.cy);
      if (iou > bestIou || (iou === bestIou && dist < bestDist)) {
        bestIdx = li;
        bestIou = iou;
        bestDist = dist;
        bestScore = lr.score;
      }
    }
    if (bestIdx >= 0) {
      h.handedness = lrBoxes[bestIdx].handedness;
      lrBoxes[bestIdx].used = true;
    }
  }

  // 补充未被任何 Hand(3) 框覆盖的高分 Left/Right 手框（IoU < 0.2 且 score >= 0.36）
  const merged: OnnxHandBox[] = [...handBoxes];
  for (const lr of lrBoxes) {
    if (lr.used || lr.score < 0.36) continue;
    const overlapsAny = handBoxes.some((h) => calcIou(h, lr) >= 0.2);
    if (!overlapsAny) {
      merged.push({
        cx: lr.cx,
        cy: lr.cy,
        x1: lr.x1,
        y1: lr.y1,
        x2: lr.x2,
        y2: lr.y2,
        score: lr.score,
        handedness: lr.handedness,
      });
    }
  }

  return nmsHandBoxes(merged, 0.45);
}

type OrtModule = typeof import('onnxruntime-web/wasm');
type OrtSession = import('onnxruntime-web/wasm').InferenceSession;

/**
 * 异步非阻塞轻量 ONNX 全向手部检测器（YOLOX-Nano-Body-Head-Face-HandLR-Dist，Apache-2.0）：
 * - 后台静默加载，绝不卡首屏或阻塞 MediaPipe
 * - 直接采用纯 WASM-SIMD（因内嵌 GatherND 在 WebGPU JSEP 下不兼容；实测纯 WASM 仅 17–23ms 且 0 控制台报错）
 * - 主循环通过 scheduleIfIdle 异步触发 + getFreshBoxes 无等待读取，主线程零阻塞
 */
export class OnnxHandDetector {
  private ort: OrtModule | null = null;
  private session: OrtSession | null = null;
  private inputName = '';
  private outputName = '';
  private inputW = DEFAULT_ONNX_INPUT_W;
  private inputH = DEFAULT_ONNX_INPUT_H;
  private provider: 'webgpu' | 'wasm' | 'none' = 'none';
  private ready = false;
  private loading = false;
  private error: string | null = null;

  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  private inputBuf: Float32Array | null = null;

  private inFlight = false;
  private lastRunStartMs = 0;
  private latestBoxes: OnnxHandBox[] = [];
  private latestHeadFaceBoxes: OnnxRegionBox[] = [];
  private latestHasPerson = false;
  private latestTimestampMs = -1;
  private latestCaptureMs = -1;
  private latestVideoTime = -1;
  private smoothInferMs = 0;
  private disposed = false;

  private readonly modelUrl: string;

  constructor(modelUrl = DEFAULT_ONNX_MODEL_URL) {
    this.modelUrl = modelUrl;
  }

  isReady(): boolean {
    return this.ready;
  }

  getInputSize(): { w: number; h: number } {
    return { w: this.inputW, h: this.inputH };
  }

  getStatus(): OnnxDetectorStatus {
    return {
      ready: this.ready,
      loading: this.loading,
      provider: this.provider,
      avgInferMs: Number(this.smoothInferMs.toFixed(1)),
      error: this.error,
    };
  }

  async init(): Promise<boolean> {
    if (this.ready) return true;
    if (this.loading) return false;
    this.loading = true;
    this.disposed = false;
    this.error = null;

    try {
      const ort = await import('onnxruntime-web/wasm');
      this.ort = ort;
      ort.env.wasm.wasmPaths = ORT_WASM_CDN;
      // 兼容 GitHub Pages 等无 COOP/COEP 静态托管环境
      ort.env.wasm.numThreads = 1;
      ort.env.logLevel = 'error';

      const sess = await ort.InferenceSession.create(this.modelUrl, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      const inName = sess.inputNames[0];
      const outName = sess.outputNames[0];
      // 动态读取模型真实输入高宽
      const meta = sess.inputMetadata?.[0];
      const shape = meta && 'shape' in meta ? (meta.shape as Array<number | string>) : null;
      const hDim = shape && typeof shape[2] === 'number' && shape[2] > 0 ? shape[2] : DEFAULT_ONNX_INPUT_H;
      const wDim = shape && typeof shape[3] === 'number' && shape[3] > 0 ? shape[3] : DEFAULT_ONNX_INPUT_W;

      // Warmup 推理提前编译算子，确保首帧检测零抖动
      const warmupBuf = new Float32Array(3 * hDim * wDim);
      const warmupTensor = new ort.Tensor('float32', warmupBuf, [1, 3, hDim, wDim]);
      const warmRes = await sess.run({ [inName]: warmupTensor });
      void warmRes[outName]?.data;

      if (this.disposed) {
        await sess.release().catch(() => {});
        return false;
      }

      this.session = sess;
      this.provider = 'wasm';
      this.inputName = inName;
      this.outputName = outName;
      this.inputH = hDim;
      this.inputW = wDim;
      this.inputBuf = warmupBuf;
      this.ready = true;
      return true;
    } catch (err) {
      this.ready = false;
      this.provider = 'none';
      this.error = err instanceof Error ? err.message : String(err);
      return false;
    } finally {
      this.loading = false;
    }
  }

  private fillInputBuffer(video: HTMLVideoElement, _avgLuma: number): Float32Array | null {
    if (video.readyState < 2 || video.videoWidth <= 0 || video.videoHeight <= 0) return null;
    if (!this.canvas) {
      this.canvas = document.createElement('canvas');
      this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    }
    if (!this.ctx) return null;
    if (this.canvas.width !== this.inputW || this.canvas.height !== this.inputH) {
      this.canvas.width = this.inputW;
      this.canvas.height = this.inputH;
    }

    this.ctx.filter = 'none';
    this.ctx.drawImage(video, 0, 0, this.inputW, this.inputH);

    let rgba: Uint8ClampedArray;
    try {
      rgba = this.ctx.getImageData(0, 0, this.inputW, this.inputH).data;
    } catch {
      return null;
    }

    this.inputBuf = rgbaToYoloxBgrFloat32(rgba, this.inputW, this.inputH, this.inputBuf ?? undefined);
    return this.inputBuf;
  }

  /** 异步非阻塞触发一次推理（主线程零等待） */
  scheduleIfIdle(
    video: HTMLVideoElement,
    nowMs: number,
    mirror: boolean,
    avgLuma: number,
    minIntervalMs = 50,
  ): void {
    if (!this.ready || !this.session || !this.ort || this.inFlight) return;
    if (nowMs - this.lastRunStartMs < minIntervalMs) return;

    const buf = this.fillInputBuffer(video, avgLuma);
    if (!buf) return;

    this.inFlight = true;
    this.lastRunStartMs = nowMs;
    const captureMs = nowMs;
    const captureVideoTime = video.currentTime;
    const t0 = performance.now();
    const tensor = new this.ort.Tensor('float32', buf.slice(), [1, 3, this.inputH, this.inputW]);

    this.session
      .run({ [this.inputName]: tensor })
      .then((results) => {
        if (this.disposed) return;
        const out = results[this.outputName];
        const data = out?.data;
        if (data instanceof Float32Array) {
          this.latestBoxes = parseYoloxPostOutput(data, this.inputW, this.inputH, mirror, 0.24);
          this.latestHeadFaceBoxes = parseYoloxHeadFaceBoxes(
            data,
            this.inputW,
            this.inputH,
            mirror,
            0.3,
          );
          this.latestHasPerson = detectYoloxPersonPresence(data, 0.35);
          this.latestTimestampMs = nowMs;
          this.latestCaptureMs = captureMs;
          this.latestVideoTime = captureVideoTime;
        }
        const cost = performance.now() - t0;
        this.smoothInferMs = this.smoothInferMs > 0 ? this.smoothInferMs * 0.8 + cost * 0.2 : cost;
      })
      .catch(() => {
        // 静默忽略单帧推理异常，保持 MediaPipe 主链路稳定运行
      })
      .finally(() => {
        this.inFlight = false;
      });
  }

  /** 供离线二遍高清导出逐帧同步等待 ONNX 结果 */
  async detectSync(
    video: HTMLVideoElement,
    nowMs: number,
    mirror: boolean,
    avgLuma: number,
  ): Promise<OnnxHandBox[]> {
    if (!this.ready || !this.session || !this.ort) return [];
    const buf = this.fillInputBuffer(video, avgLuma);
    if (!buf) return [];
    const t0 = performance.now();
    try {
      const tensor = new this.ort.Tensor('float32', buf, [1, 3, this.inputH, this.inputW]);
      const results = await this.session.run({ [this.inputName]: tensor });
      const data = results[this.outputName]?.data;
      const boxes =
        data instanceof Float32Array
          ? parseYoloxPostOutput(data, this.inputW, this.inputH, mirror, 0.24)
          : [];
      const headFaceBoxes =
        data instanceof Float32Array
          ? parseYoloxHeadFaceBoxes(data, this.inputW, this.inputH, mirror, 0.3)
          : [];
      const hasPerson =
        data instanceof Float32Array ? detectYoloxPersonPresence(data, 0.35) : false;
      this.latestBoxes = boxes;
      this.latestHeadFaceBoxes = headFaceBoxes;
      this.latestHasPerson = hasPerson;
      this.latestTimestampMs = nowMs;
      this.latestCaptureMs = nowMs;
      this.latestVideoTime = video.currentTime;
      const cost = performance.now() - t0;
      this.smoothInferMs = this.smoothInferMs > 0 ? this.smoothInferMs * 0.8 + cost * 0.2 : cost;
      return boxes;
    } catch {
      return [];
    }
  }

  /** 获取仍新鲜可用的 ONNX 全向手框、精确推理延迟、人体在场标志及头脸框 */
  getFreshResult(
    nowMs: number,
    videoCurrentTime: number,
    maxAgeMs = 120,
  ): {
    boxes: OnnxHandBox[];
    ageMs: number;
    hasPerson: boolean;
    headFaceBoxes: OnnxRegionBox[];
  } {
    if (!this.ready || this.latestTimestampMs < 0) {
      return { boxes: [], ageMs: 0, hasPerson: false, headFaceBoxes: [] };
    }
    const refMs = this.latestCaptureMs >= 0 ? this.latestCaptureMs : this.latestTimestampMs;
    const ageMs = Math.max(0, nowMs - refMs);
    if (ageMs > maxAgeMs) {
      return { boxes: [], ageMs: 0, hasPerson: false, headFaceBoxes: [] };
    }
    if (Math.abs(videoCurrentTime - this.latestVideoTime) > 0.2) {
      return { boxes: [], ageMs: 0, hasPerson: false, headFaceBoxes: [] };
    }
    return {
      boxes: this.latestBoxes,
      ageMs,
      hasPerson: this.latestHasPerson,
      headFaceBoxes: this.latestHeadFaceBoxes,
    };
  }

  /** 获取近期有效的 Head/Face 排除框（较手框允许更长窗口，避免异步间隙脸区闪烁消失） */
  getRecentHeadFaceBoxes(
    nowMs: number,
    videoCurrentTime: number,
    maxAgeMs = 450,
  ): OnnxRegionBox[] {
    if (!this.ready || this.latestTimestampMs < 0) return [];
    const refMs = this.latestCaptureMs >= 0 ? this.latestCaptureMs : this.latestTimestampMs;
    if (Math.max(0, nowMs - refMs) > maxAgeMs) return [];
    if (Math.abs(videoCurrentTime - this.latestVideoTime) > 0.35) return [];
    return this.latestHeadFaceBoxes;
  }

  /** 获取仍新鲜可用的 ONNX 全向手框（超时或视频时间跳变则返回空） */
  getFreshBoxes(nowMs: number, videoCurrentTime: number, maxAgeMs = 120): OnnxHandBox[] {
    return this.getFreshResult(nowMs, videoCurrentTime, maxAgeMs).boxes;
  }

  reset(): void {
    this.latestBoxes = [];
    this.latestHeadFaceBoxes = [];
    this.latestHasPerson = false;
    this.latestTimestampMs = -1;
    this.latestCaptureMs = -1;
    this.latestVideoTime = -1;
    this.lastRunStartMs = 0;
  }

  dispose(): void {
    this.disposed = true;
    this.ready = false;
    this.reset();
    if (this.session) {
      void this.session.release().catch(() => {});
      this.session = null;
    }
    this.ort = null;
    this.provider = 'none';
  }
}
