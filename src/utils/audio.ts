/**
 * 纯 Web Audio API 合成器：零外链音频文件，支持倒计时、挥舞呼啸、连击升调与跨年烟花爆发。
 */
export class SoundEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private enabled = false;
  private lastWaveSoundMs = 0;
  private lastBeatMs = 0;

  setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    if (enabled) {
      this.ensureContext();
    }
  }

  isEnabled(): boolean {
    return this.enabled;
  }

  private ensureContext(): AudioContext | null {
    if (typeof window === 'undefined') return null;
    if (!this.ctx) {
      const AudioCtor =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtor) return null;
      this.ctx = new AudioCtor();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 1;
      this.masterGain.connect(this.ctx.destination);
    } else if (!this.masterGain) {
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 1;
      this.masterGain.connect(this.ctx.destination);
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  private getOutputNode(ctx: AudioContext): AudioNode {
    return this.masterGain ?? ctx.destination;
  }

  /**
   * 创建录屏专用混音管线：
   * - 将本引擎所有合成音效（masterGain）分路混入 recordDest；
   * - 可选传入外部音轨流（摄像头麦克风 / 视频原声），仅接入 recordDest 不回放到扬声器（防啸叫）；
   * - 附加零电平静音时钟节点，确保无声音期间 MediaRecorder 也能连续输出稳定音轨帧。
   */
  createRecordingAudioMix(extraStreams: MediaStream[] = []): {
    tracks: MediaStreamTrack[];
    cleanup: () => void;
  } {
    const ctx = this.ensureContext();
    if (!ctx || typeof ctx.createMediaStreamDestination !== 'function') {
      return { tracks: [], cleanup: () => {} };
    }
    if (ctx.state === 'suspended') {
      ctx.resume().catch(() => {});
    }

    const recordDest = ctx.createMediaStreamDestination();
    const outNode = this.masterGain;
    if (outNode) {
      try {
        outNode.connect(recordDest);
      } catch {
        // 忽略个别浏览器重复连接异常
      }
    }

    // 静音时钟保持音轨连续，避免全程静音时某些浏览器 MediaRecorder 停帧或丢音轨
    let keepaliveOsc: OscillatorNode | null = null;
    let keepaliveGain: GainNode | null = null;
    try {
      keepaliveOsc = ctx.createOscillator();
      keepaliveGain = ctx.createGain();
      keepaliveGain.gain.value = 0;
      keepaliveOsc.connect(keepaliveGain);
      keepaliveGain.connect(recordDest);
      keepaliveOsc.start();
    } catch {
      keepaliveOsc = null;
      keepaliveGain = null;
    }

    const tempSources: MediaStreamAudioSourceNode[] = [];
    for (const stream of extraStreams) {
      if (!stream || stream.getAudioTracks().some((t) => t.readyState === 'live') === false) {
        continue;
      }
      try {
        const src = ctx.createMediaStreamSource(stream);
        src.connect(recordDest);
        tempSources.push(src);
      } catch {
        // 忽略不支持的外部流
      }
    }

    let cleaned = false;
    const cleanup = () => {
      if (cleaned) return;
      cleaned = true;
      for (const src of tempSources) {
        try {
          src.disconnect();
        } catch {
          // 忽略释放异常
        }
      }
      if (keepaliveOsc) {
        try {
          keepaliveOsc.stop();
          keepaliveOsc.disconnect();
        } catch {
          // 忽略释放异常
        }
      }
      if (keepaliveGain) {
        try {
          keepaliveGain.disconnect();
        } catch {
          // 忽略释放异常
        }
      }
      if (outNode) {
        try {
          outNode.disconnect(recordDest);
        } catch {
          // 忽略释放异常
        }
      }
    };

    return { tracks: recordDest.stream.getAudioTracks(), cleanup };
  }

  /** 解锁音频上下文（在首次用户点击时调用） */
  unlock(): void {
    if (this.enabled) {
      this.ensureContext();
    }
  }

  /** 倒计时滴答声（最后 3 秒音调升高） */
  playCountdownTick(remainingSec: number): void {
    if (!this.enabled) return;
    const ctx = this.ensureContext();
    if (!ctx) return;

    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    const isFinal = remainingSec <= 3;

    osc.type = isFinal ? 'sawtooth' : 'triangle';
    const baseFreq = isFinal ? 680 + (4 - remainingSec) * 140 : 420;
    osc.frequency.setValueAtTime(baseFreq, now);
    osc.frequency.exponentialRampToValueAtTime(baseFreq * 0.55, now + 0.14);

    gain.gain.setValueAtTime(isFinal ? 0.13 : 0.08, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.18);

    osc.connect(gain);
    gain.connect(this.getOutputNode(ctx));
    osc.start(now);
    osc.stop(now + 0.2);
  }

  /** 举起 6 或 7 时的清脆合成音 */
  playHandPop(label: '6' | '7'): void {
    if (!this.enabled) return;
    const ctx = this.ensureContext();
    if (!ctx) return;

    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();

    const startFreq = label === '6' ? 392 : 523.25; // G4 / C5
    osc.type = 'sine';
    osc.frequency.setValueAtTime(startFreq * 0.85, now);
    osc.frequency.exponentialRampToValueAtTime(startFreq * 1.15, now + 0.09);

    gain.gain.setValueAtTime(0.075, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.16);

    osc.connect(gain);
    gain.connect(this.getOutputNode(ctx));
    osc.start(now);
    osc.stop(now + 0.18);
  }

  /** 上下交替挥舞时的动感音符（随 combo 升调） */
  playWavePulse(combo: number, intensity: number): void {
    if (!this.enabled) return;
    const nowMs = performance.now();
    if (nowMs - this.lastWaveSoundMs < 130) return;
    this.lastWaveSoundMs = nowMs;

    const ctx = this.ensureContext();
    if (!ctx) return;

    const now = ctx.currentTime;
    const pentatonic = [261.63, 293.66, 329.63, 392.0, 440.0, 523.25, 587.33, 659.25, 783.99];
    const freq = pentatonic[combo % pentatonic.length];

    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(freq, now);
    osc.frequency.exponentialRampToValueAtTime(freq * 1.06, now + 0.08);

    const vol = Math.min(0.11, 0.04 + intensity * 0.06);
    gain.gain.setValueAtTime(vol, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.13);

    osc.connect(gain);
    gain.connect(this.getOutputNode(ctx));
    osc.start(now);
    osc.stop(now + 0.15);
  }

  /** 节奏挑战模式节拍器鼓点（128 BPM） */
  playBeat(isDownbeat: boolean): void {
    if (!this.enabled) return;
    const nowMs = performance.now();
    if (nowMs - this.lastBeatMs < 180) return;
    this.lastBeatMs = nowMs;

    const ctx = this.ensureContext();
    if (!ctx) return;

    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();

    osc.type = 'sine';
    osc.frequency.setValueAtTime(isDownbeat ? 150 : 105, now);
    osc.frequency.exponentialRampToValueAtTime(42, now + 0.11);

    gain.gain.setValueAtTime(isDownbeat ? 0.12 : 0.06, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.13);

    osc.connect(gain);
    gain.connect(this.getOutputNode(ctx));
    osc.start(now);
    osc.stop(now + 0.14);
  }

  /** 跨年零点 / 能量槽爆裂烟花音效 */
  playSupernova(): void {
    if (!this.enabled) return;
    const ctx = this.ensureContext();
    if (!ctx) return;

    const now = ctx.currentTime;

    // 低频冲击 Boom
    const sub = ctx.createOscillator();
    const subGain = ctx.createGain();
    sub.type = 'sine';
    sub.frequency.setValueAtTime(160, now);
    sub.frequency.exponentialRampToValueAtTime(34, now + 0.45);
    subGain.gain.setValueAtTime(0.24, now);
    subGain.gain.exponentialRampToValueAtTime(0.001, now + 0.52);
    sub.connect(subGain);
    subGain.connect(this.getOutputNode(ctx));
    sub.start(now);
    sub.stop(now + 0.55);

    // 噪声烟花爆裂
    const bufferSize = Math.floor(ctx.sampleRate * 0.45);
    const noiseBuffer = ctx.createBuffer(1, bufferSize, ctx.sampleRate);
    const data = noiseBuffer.getChannelData(0);
    for (let i = 0; i < bufferSize; i++) {
      data[i] = (Math.random() * 2 - 1) * Math.exp(-i / (bufferSize * 0.3));
    }

    const noise = ctx.createBufferSource();
    noise.buffer = noiseBuffer;
    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.setValueAtTime(1800, now);
    filter.Q.value = 0.7;

    const nGain = ctx.createGain();
    nGain.gain.setValueAtTime(0.18, now);
    nGain.gain.exponentialRampToValueAtTime(0.001, now + 0.42);

    noise.connect(filter);
    filter.connect(nGain);
    nGain.connect(this.getOutputNode(ctx));
    noise.start(now);

    // 明亮和弦 Arpeggio
    const chord = [523.25, 659.25, 783.99, 1046.5];
    chord.forEach((f, idx) => {
      const o = ctx.createOscillator();
      const g = ctx.createGain();
      const t = now + idx * 0.055;
      o.type = 'triangle';
      o.frequency.setValueAtTime(f, t);
      g.gain.setValueAtTime(0.08, t);
      g.gain.exponentialRampToValueAtTime(0.001, t + 0.5);
      o.connect(g);
      g.connect(this.getOutputNode(ctx));
      o.start(t);
      o.stop(t + 0.52);
    });
  }
}
