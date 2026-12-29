import type { HandState, TrackingFrame } from '../types.ts';

/**
 * 一键抓拍照片 PNG 与高清 Canvas 视频录制（优先原生分辨率偶数对齐 + 60 FPS + 12–22 Mbps 硬件编码）。
 */
export function captureCanvasPhoto(canvas: HTMLCanvasElement, filenamePrefix = '67-2027'): boolean {
  try {
    const dataUrl = canvas.toDataURL('image/png');
    const a = document.createElement('a');
    const ts = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
    a.href = dataUrl;
    a.download = `${filenamePrefix}-${ts}.png`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    return true;
  } catch {
    return false;
  }
}

export interface ExportCanvasSize {
  width: number;
  height: number;
  videoBitsPerSecond: number;
}

/**
 * 计算高清导出画布尺寸与自适应码率：
 * - 源长边 1280–1920 之间完全保留原生分辨率（如 1080×1920 零降采样输出）
 * - 超过 1920 等比限幅到长边 1920；小于 1280 适度拉到长边 1280 保证字体与粒子锐利
 * - 宽高强制向下对齐偶数（兼容 H.264/MP4 硬件编码器）
 */
export function computeExportCanvasSize(videoW: number, videoH: number): ExportCanvasSize {
  if (!Number.isFinite(videoW) || !Number.isFinite(videoH) || videoW <= 0 || videoH <= 0) {
    return { width: 1280, height: 720, videoBitsPerSecond: 16_000_000 };
  }
  const maxSide = Math.max(videoW, videoH);
  let scale = 1;
  if (maxSide > 1920) {
    scale = 1920 / maxSide;
  } else if (maxSide < 1280) {
    scale = 1280 / maxSide;
  }
  const width = Math.max(2, Math.floor((videoW * scale) / 2) * 2);
  const height = Math.max(2, Math.floor((videoH * scale) / 2) * 2);
  const pixels = width * height;
  const videoBitsPerSecond =
    pixels >= 1920 * 1080 * 0.9
      ? 22_000_000
      : pixels >= 1280 * 720 * 0.9
        ? 16_000_000
        : 12_000_000;
  return { width, height, videoBitsPerSecond };
}

export interface CachedTrackSample {
  timeSec: number;
  frame: TrackingFrame;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function lerpHand(a: HandState, b: HandState, alpha: number): HandState {
  const vx = lerp(a.vx ?? 0, b.vx ?? 0, alpha);
  const vy = lerp(a.vy, b.vy, alpha);
  return {
    ...b,
    anchor: {
      x: lerp(a.anchor.x, b.anchor.x, alpha),
      y: lerp(a.anchor.y, b.anchor.y, alpha),
    },
    wrist: {
      x: lerp(a.wrist.x, b.wrist.x, alpha),
      y: lerp(a.wrist.y, b.wrist.y, alpha),
    },
    angle: lerp(a.angle, b.angle, alpha),
    vx,
    vy,
    raised: alpha < 0.5 ? a.raised : b.raised,
    confidence: lerp(a.confidence, b.confidence, alpha),
    landmarks: alpha < 0.5 ? a.landmarks : b.landmarks,
  };
}

/**
 * 在离线 30fps 预分析缓存帧之间做平滑线性插值，让 60fps 导出成片丝滑跟手。
 */
export function interpolateTrackingFrames(samples: CachedTrackSample[], timeSec: number): TrackingFrame {
  if (samples.length === 0) {
    return { source: 'camera', persons: [], hands: [], timestamp: 0, fps: 60, status: '' };
  }
  if (samples.length === 1 || timeSec <= samples[0].timeSec) {
    return samples[0].frame;
  }
  const lastIdx = samples.length - 1;
  if (timeSec >= samples[lastIdx].timeSec) {
    return samples[lastIdx].frame;
  }

  // 二分查找满足 samples[lo].timeSec <= timeSec < samples[lo + 1].timeSec
  let lo = 0;
  let hi = lastIdx - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (samples[mid].timeSec <= timeSec && timeSec < samples[mid + 1].timeSec) {
      lo = mid;
      break;
    }
    if (samples[mid].timeSec < timeSec) {
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  const idx = Math.max(0, Math.min(lastIdx - 1, lo));
  const sA = samples[idx];
  const sB = samples[idx + 1];
  const span = sB.timeSec - sA.timeSec;
  if (!Number.isFinite(span) || span <= 1e-4 || span > 0.12) {
    return Math.abs(timeSec - sA.timeSec) <= Math.abs(sB.timeSec - timeSec) ? sA.frame : sB.frame;
  }

  const alpha = Math.max(0, Math.min(1, (timeSec - sA.timeSec) / span));
  const aById = new Map<string, HandState>();
  for (const h of sA.frame.hands) aById.set(h.id, h);

  const hands: HandState[] = sB.frame.hands.map((hb) => {
    const ha = aById.get(hb.id);
    if (!ha) return hb;
    return lerpHand(ha, hb, alpha);
  });

  // 若前半帧存在某只手但后半帧刚丢失，前半段保留不闪烁
  if (alpha < 0.45) {
    const bIds = new Set(sB.frame.hands.map((h) => h.id));
    for (const ha of sA.frame.hands) {
      if (!bIds.has(ha.id)) hands.push(ha);
    }
  }

  return {
    ...sB.frame,
    hands,
    timestamp: lerp(sA.frame.timestamp, sB.frame.timestamp, alpha),
  };
}

export interface RecorderStartOptions {
  fps?: number;
  videoBitsPerSecond?: number;
  audioBitsPerSecond?: number;
  extraAudioTracks?: MediaStreamTrack[];
}

export interface RecordingResultInfo {
  blobUrl: string;
  ext: string;
  mimeType: string;
  sizeBytes: number;
  width: number;
  height: number;
  videoBitsPerSecond: number;
  fps: number;
  hasAudio: boolean;
  audioTrackCount: number;
}

export class CanvasRecorder {
  private recorder: MediaRecorder | null = null;
  private captureStreamRef: MediaStream | null = null;
  private chunks: BlobPart[] = [];
  private mimeType = 'video/webm';

  isRecording(): boolean {
    return this.recorder !== null && this.recorder.state === 'recording';
  }

  static isSupported(): boolean {
    return typeof MediaRecorder !== 'undefined' && typeof HTMLCanvasElement.prototype.captureStream === 'function';
  }

  start(
    canvas: HTMLCanvasElement,
    onStopped?: (blobUrl: string, ext: string, info: RecordingResultInfo) => void,
    audioSourceVideo?: HTMLVideoElement | null,
    filenamePrefix = '67-2027',
    opts?: RecorderStartOptions,
  ): boolean {
    if (!CanvasRecorder.isSupported() || this.isRecording()) return false;

    const candidates = [
      'video/mp4;codecs=avc1.640028,mp4a.40.2',
      'video/mp4;codecs=avc1.4d4028,mp4a.40.2',
      'video/webm;codecs=h264,opus',
      'video/webm;codecs=vp9,opus',
      'video/mp4;codecs=avc1',
      'video/mp4',
      'video/webm;codecs=vp9',
      'video/webm;codecs=vp8,opus',
      'video/webm',
    ];
    this.mimeType = candidates.find((t) => MediaRecorder.isTypeSupported(t)) ?? '';
    this.chunks = [];

    const fps = opts?.fps ?? 60;
    const autoSize = computeExportCanvasSize(canvas.width, canvas.height);
    const videoBitsPerSecond = opts?.videoBitsPerSecond ?? autoSize.videoBitsPerSecond;
    const audioBitsPerSecond = opts?.audioBitsPerSecond ?? 192_000;

    const stream = canvas.captureStream(fps);
    this.captureStreamRef = stream;

    // 优先使用外部提取的高保真音轨（如 Web Audio 复用管线），其次回退 video.captureStream()
    let audioAdded = false;
    if (opts?.extraAudioTracks && opts.extraAudioTracks.length > 0) {
      for (const track of opts.extraAudioTracks) {
        if (track.readyState === 'live') {
          stream.addTrack(track);
          audioAdded = true;
        }
      }
    }
    if (!audioAdded && audioSourceVideo) {
      try {
        const vWithCapture = audioSourceVideo as HTMLVideoElement & {
          captureStream?: () => MediaStream;
          mozCaptureStream?: () => MediaStream;
        };
        const vStream = vWithCapture.captureStream?.() ?? vWithCapture.mozCaptureStream?.();
        if (vStream) {
          for (const track of vStream.getAudioTracks()) {
            stream.addTrack(track);
          }
        }
      } catch {
        // 跨域或特定浏览器不支持音轨提取时自动回退纯画面导出
      }
    }

    const recOptions: MediaRecorderOptions = this.mimeType
      ? { mimeType: this.mimeType, videoBitsPerSecond, audioBitsPerSecond }
      : { videoBitsPerSecond, audioBitsPerSecond };
    let rec: MediaRecorder;
    try {
      rec = new MediaRecorder(stream, recOptions);
    } catch {
      rec = new MediaRecorder(stream, this.mimeType ? { mimeType: this.mimeType } : undefined);
    }

    rec.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) {
        this.chunks.push(ev.data);
      }
    };

    rec.onstop = () => {
      const type = this.mimeType || rec.mimeType || 'video/webm';
      const ext = type.includes('mp4') ? 'mp4' : 'webm';
      const blob = new Blob(this.chunks, { type });
      const sizeBytes = blob.size;
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      const ts = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
      a.href = url;
      a.download = `${filenamePrefix}-${ts}.${ext}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 10_000);

      const audioTrackCount = this.captureStreamRef
        ? this.captureStreamRef.getAudioTracks().length
        : stream.getAudioTracks().length;

      // 释放采集流 video track，避免多次导出泄漏内存
      if (this.captureStreamRef) {
        for (const t of this.captureStreamRef.getVideoTracks()) {
          t.stop();
        }
        this.captureStreamRef = null;
      }

      const info: RecordingResultInfo = {
        blobUrl: url,
        ext,
        mimeType: type,
        sizeBytes,
        width: canvas.width,
        height: canvas.height,
        videoBitsPerSecond,
        fps,
        hasAudio: audioTrackCount > 0,
        audioTrackCount,
      };
      this.recorder = null;
      this.chunks = [];
      onStopped?.(url, ext, info);
    };

    rec.start(1000);
    this.recorder = rec;
    return true;
  }

  stop(): void {
    if (this.recorder && this.recorder.state === 'recording') {
      this.recorder.stop();
    }
  }
}
