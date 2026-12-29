import {
  DEFAULT_ONNX_INPUT_H,
  DEFAULT_ONNX_INPUT_W,
  ORT_WASM_CDN,
  detectYoloxPersonPresence,
  parseYoloxBodyBoxes,
  parseYoloxHeadFaceBoxes,
  parseYoloxPostOutput,
  type OnnxBodyBox,
  type OnnxHandBox,
  type OnnxRegionBox,
} from './onnxHandDetector.ts';

type OrtModule = typeof import('onnxruntime-web/webgpu');
type OrtSession = import('onnxruntime-web/webgpu').InferenceSession;

export type OnnxWorkerRequest =
  | { type: 'init'; modelUrl: string }
  | {
      type: 'run';
      reqId: number;
      buffer: ArrayBuffer;
      width: number;
      height: number;
      mirror: boolean;
    }
  | { type: 'dispose' };

export type OnnxWorkerResponse =
  | { type: 'ready'; inputW: number; inputH: number; provider: 'webgpu' | 'wasm' }
  | { type: 'error'; reqId?: number; message: string }
  | {
      type: 'result';
      reqId: number;
      boxes: OnnxHandBox[];
      bodyBoxes: OnnxBodyBox[];
      headFaceBoxes: OnnxRegionBox[];
      hasPerson: boolean;
      costMs: number;
    };

let ort: OrtModule | null = null;
let session: OrtSession | null = null;
let inputName = '';
let outputName = '';
let inputW = DEFAULT_ONNX_INPUT_W;
let inputH = DEFAULT_ONNX_INPUT_H;

function post(msg: OnnxWorkerResponse): void {
  (self as unknown as Worker).postMessage(msg);
}

async function createAndWarmup(
  mod: OrtModule,
  modelUrl: string,
  ep: 'webgpu' | 'wasm',
): Promise<{
  sess: OrtSession;
  inName: string;
  outName: string;
  wDim: number;
  hDim: number;
}> {
  const sess = await mod.InferenceSession.create(modelUrl, {
    executionProviders: [ep],
    graphOptimizationLevel: 'all',
  });
  const inName = sess.inputNames[0];
  const outName = sess.outputNames[0];
  const meta = sess.inputMetadata?.[0];
  const shape = meta && 'shape' in meta ? (meta.shape as Array<number | string>) : null;
  const hDim =
    shape && typeof shape[2] === 'number' && shape[2] > 0 ? shape[2] : DEFAULT_ONNX_INPUT_H;
  const wDim =
    shape && typeof shape[3] === 'number' && shape[3] > 0 ? shape[3] : DEFAULT_ONNX_INPUT_W;

  const warmupBuf = new Float32Array(3 * hDim * wDim);
  const warmupTensor = new mod.Tensor('float32', warmupBuf, [1, 3, hDim, wDim]);
  const warmRes = await sess.run({ [inName]: warmupTensor });
  void warmRes[outName]?.data;

  return { sess, inName, outName, wDim, hDim };
}

self.onmessage = async (evt: MessageEvent<OnnxWorkerRequest>) => {
  const msg = evt.data;
  if (!msg) return;

  if (msg.type === 'init') {
    try {
      const mod = await import('onnxruntime-web/webgpu');
      ort = mod;
      mod.env.wasm.wasmPaths = ORT_WASM_CDN;
      mod.env.wasm.numThreads = 1;
      mod.env.logLevel = 'error';

      let chosen: Awaited<ReturnType<typeof createAndWarmup>> | null = null;
      let provider: 'webgpu' | 'wasm' = 'wasm';

      const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator && Boolean((navigator as Navigator & { gpu?: unknown }).gpu);
      if (hasWebGpu) {
        try {
          chosen = await createAndWarmup(mod, msg.modelUrl, 'webgpu');
          provider = 'webgpu';
        } catch {
          chosen = null;
        }
      }

      if (!chosen) {
        chosen = await createAndWarmup(mod, msg.modelUrl, 'wasm');
        provider = 'wasm';
      }

      session = chosen.sess;
      inputName = chosen.inName;
      outputName = chosen.outName;
      inputW = chosen.wDim;
      inputH = chosen.hDim;
      post({ type: 'ready', inputW, inputH, provider });
    } catch (err) {
      post({
        type: 'error',
        message: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === 'run') {
    if (!session || !ort) {
      post({ type: 'error', reqId: msg.reqId, message: 'worker session not ready' });
      return;
    }
    const t0 = performance.now();
    try {
      const tensorData = new Float32Array(msg.buffer);
      const tensor = new ort.Tensor('float32', tensorData, [1, 3, msg.height, msg.width]);
      const results = await session.run({ [inputName]: tensor });
      const data = results[outputName]?.data;
      // 保留 0.18 低分候选框供 ByteTrack Stage 2 救回高速模糊帧，严禁低分框新建轨迹
      const boxes =
        data instanceof Float32Array
          ? parseYoloxPostOutput(data, msg.width, msg.height, msg.mirror, 0.18)
          : [];
      const bodyBoxes =
        data instanceof Float32Array
          ? parseYoloxBodyBoxes(data, msg.width, msg.height, msg.mirror, 0.35)
          : [];
      const headFaceBoxes =
        data instanceof Float32Array
          ? parseYoloxHeadFaceBoxes(data, msg.width, msg.height, msg.mirror, 0.3)
          : [];
      const hasPerson =
        data instanceof Float32Array ? detectYoloxPersonPresence(data, 0.35) : false;
      post({
        type: 'result',
        reqId: msg.reqId,
        boxes,
        bodyBoxes,
        headFaceBoxes,
        hasPerson,
        costMs: performance.now() - t0,
      });
    } catch (err) {
      post({
        type: 'error',
        reqId: msg.reqId,
        message: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === 'dispose') {
    if (session) {
      void session.release().catch(() => {});
      session = null;
    }
    ort = null;
  }
};
