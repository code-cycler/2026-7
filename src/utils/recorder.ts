/**
 * 一键抓拍照片 PNG 与 Canvas 短视频录制（WebM / MP4 视浏览器支持自动降级）。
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

export class CanvasRecorder {
  private recorder: MediaRecorder | null = null;
  private chunks: BlobPart[] = [];
  private mimeType = 'video/webm';

  isRecording(): boolean {
    return this.recorder !== null && this.recorder.state === 'recording';
  }

  static isSupported(): boolean {
    return typeof MediaRecorder !== 'undefined' && typeof HTMLCanvasElement.prototype.captureStream === 'function';
  }

  start(canvas: HTMLCanvasElement, onStopped?: (blobUrl: string, ext: string) => void): boolean {
    if (!CanvasRecorder.isSupported() || this.isRecording()) return false;

    const candidates = [
      'video/webm;codecs=vp9',
      'video/webm;codecs=vp8',
      'video/webm',
      'video/mp4',
    ];
    this.mimeType = candidates.find((t) => MediaRecorder.isTypeSupported(t)) ?? '';
    this.chunks = [];

    const stream = canvas.captureStream(30);
    const options = this.mimeType ? { mimeType: this.mimeType } : undefined;
    const rec = new MediaRecorder(stream, options);

    rec.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) {
        this.chunks.push(ev.data);
      }
    };

    rec.onstop = () => {
      const type = this.mimeType || 'video/webm';
      const ext = type.includes('mp4') ? 'mp4' : 'webm';
      const blob = new Blob(this.chunks, { type });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      const ts = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
      a.href = url;
      a.download = `67-2027-${ts}.${ext}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 10_000);
      this.recorder = null;
      this.chunks = [];
      onStopped?.(url, ext);
    };

    rec.start(200);
    this.recorder = rec;
    return true;
  }

  stop(): void {
    if (this.recorder && this.recorder.state === 'recording') {
      this.recorder.stop();
    }
  }
}
