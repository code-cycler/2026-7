import './style.css';
import { ParticleSystem } from './render/particles.ts';
import { SceneRenderer } from './render/renderer.ts';
import { COLOR_THEMES, FILTER_PRESETS, FONT_PRESETS, getFontById, resolvePalette } from './themes.ts';
import type { AppSettings, NewYearPhase, TrackingFrame } from './types.ts';
import { SoundEngine } from './utils/audio.ts';
import { CanvasRecorder, captureCanvasPhoto } from './utils/recorder.ts';
import { computeClockSnapshot, type SimulationState } from './utils/time.ts';
import { WaveDetector } from './utils/waveDetector.ts';
import { DemoTracker } from './vision/demoTracker.ts';
import { VisionTracker } from './vision/tracker.ts';

const SETTINGS_KEY = 'six-seven-settings-v1';

const DEFAULT_SETTINGS: AppSettings = {
  themeId: 'cyber-lime',
  fontId: 'bungee',
  customPrimary: '#c8ff00',
  customSecondary: '#ff2e97',
  useCustomColors: false,
  filterMode: 'dark-neon',
  mappingMode: 'left6-right7',
  mirror: true,
  stickerScale: 1.05,
  showSkeleton: true,
  showTrails: true,
  showRhythmHud: true,
  maxPeople: 2,
  soundEnabled: false,
  hideUi: false,
  simulateMode: 'auto',
  yearPlacement: 'left',
};

function loadSettings(): AppSettings {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    if (!raw) return { ...DEFAULT_SETTINGS };
    const parsed = JSON.parse(raw) as Partial<AppSettings>;
    return { ...DEFAULT_SETTINGS, ...parsed, hideUi: false, simulateMode: 'auto' };
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

function saveSettings(s: AppSettings): void {
  try {
    const toStore: Partial<AppSettings> = { ...s };
    delete toStore.hideUi;
    delete toStore.simulateMode;
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(toStore));
  } catch {
    // 忽略无痕模式或受限存储
  }
}

function createAppMarkup(): string {
  const themeCards = COLOR_THEMES.map(
    (t) => `
      <button class="theme-card" data-theme="${t.id}" type="button">
        <div class="swatch-row">
          <span class="swatch" style="background:${t.swatches[0]}"></span>
          <span class="swatch" style="background:${t.swatches[1]}"></span>
          <span class="swatch" style="background:${t.swatches[2]}"></span>
        </div>
        <div class="theme-name">${t.name}</div>
      </button>
    `,
  ).join('');

  const fontChips = FONT_PRESETS.map(
    (f) =>
      `<button class="chip-btn" data-font="${f.id}" type="button" style="font-family:${f.family.replace(/"/g, "'")}">${f.name}</button>`,
  ).join('');

  const filterChips = FILTER_PRESETS.map(
    (f) =>
      `<button class="chip-btn" data-filter="${f.id}" type="button" title="${f.desc}">${f.name}</button>`,
  ).join('');

  return `
    <div class="stage" id="stage">
      <canvas id="scene-canvas"></canvas>
      <video id="camera-video" playsinline muted autoplay></video>

      <div class="status-chip" id="status-chip">
        <span class="status-dot" id="status-dot"></span>
        <span id="status-text">准备就绪</span>
      </div>
      <div class="fps-badge" id="fps-badge">-- FPS</div>

      <div class="toast" id="toast"></div>

      <!-- 启动欢迎层 -->
      <section class="start-overlay" id="start-overlay">
        <div class="hero-kicker">2026 → 2027 INTERACTIVE AR</div>
        <div class="hero-logo">
          <span class="hero-202">202</span>
          <span class="hero-6">6</span>
          <span class="hero-7">7</span>
        </div>
        <p class="hero-subtitle">
          前置摄像头实时分开识别左右手，举手贴上大大的 <strong>6 / 7</strong>；<br />
          跨年时刻上下交替挥舞双手，速度越快，满屏 <strong>67 雪花</strong> 炸得越猛！
        </p>
        <div class="start-actions">
          <button class="btn btn-primary" id="btn-start-camera" type="button">开启前置摄像头</button>
          <button class="btn btn-ghost" id="btn-start-demo" type="button">先玩演示模式</button>
        </div>
        <div class="privacy-note">
          🔒 全部图像识别与粒子渲染均在你的设备本地完成，不上传任何画面。
        </div>
        <div class="start-error" id="start-error"></div>
      </section>

      <!-- 演示模式快捷挥舞按钮 -->
      <div class="demo-pad" id="demo-pad">
        <button class="demo-wave-btn" id="btn-demo-toggle-auto" type="button">自动挥舞：开</button>
        <button class="demo-wave-btn" id="btn-demo-alt" type="button">交替挥舞 (Space)</button>
        <button class="demo-wave-btn" id="btn-demo-cam" type="button">切摄像头</button>
      </div>

      <!-- 底部快捷 Dock -->
      <nav class="dock" id="dock" aria-label="主控制栏">
        <button class="dock-btn highlight" id="btn-sim-ny" type="button">模拟跨年</button>
        <button class="dock-btn" id="btn-open-drawer" type="button">配色与艺术字</button>
        <button class="dock-btn" id="btn-snap" type="button">抓拍</button>
        <button class="dock-btn" id="btn-record" type="button">录屏</button>
        <button class="dock-btn" id="btn-sound" type="button">音效:关</button>
        <button class="dock-btn" id="btn-hide-ui" type="button">隐藏UI</button>
      </nav>

      <!-- 纯净模式恢复按钮 -->
      <button class="restore-ui-btn" id="btn-restore-ui" type="button">显示 UI</button>

      <!-- 潮流样式抽屉 -->
      <aside class="drawer" id="drawer" aria-label="样式与设置面板">
        <div class="drawer-header">
          <div class="drawer-title">潮酷工坊 · 67 SETTINGS</div>
          <button class="icon-close" id="btn-close-drawer" type="button" aria-label="关闭">×</button>
        </div>
        <div class="drawer-body">
          <div>
            <div class="section-label">跨年模式</div>
            <div class="chip-grid">
              <button class="chip-btn" data-sim="auto" type="button">实时时间</button>
              <button class="chip-btn" data-sim="countdown" type="button">10秒倒计时</button>
              <button class="chip-btn" data-sim="celebration" type="button">直达 2027 狂欢</button>
            </div>
          </div>

          <div>
            <div class="section-label">潮流配色（可自定义）</div>
            <div class="theme-grid">${themeCards}</div>
            <div class="color-custom-row">
              <label><input type="checkbox" id="chk-custom-colors" /> 自定义</label>
              <label>6 <input type="color" id="input-primary-color" value="#c8ff00" /></label>
              <label>7 <input type="color" id="input-secondary-color" value="#ff2e97" /></label>
            </div>
          </div>

          <div>
            <div class="section-label">艺术字体</div>
            <div class="chip-grid">${fontChips}</div>
          </div>

          <div>
            <div class="section-label">暗场与胶片滤镜</div>
            <div class="chip-grid">${filterChips}</div>
          </div>

          <div>
            <div class="section-label">识别与贴纸</div>
            <div class="control-row">
              <span>贴纸大小</span>
              <input type="range" id="range-scale" min="0.7" max="1.6" step="0.05" value="1.05" />
            </div>
            <div class="control-row">
              <span>左右映射</span>
              <button class="chip-btn" id="btn-mapping" type="button">左 6 / 右 7</button>
            </div>
            <div class="control-row">
              <span>202 位置</span>
              <button class="chip-btn" id="btn-year-pos" type="button">左侧</button>
            </div>
            <div class="control-row">
              <span>多人同框人数</span>
              <div class="chip-grid">
                <button class="chip-btn" data-people="1" type="button">1人</button>
                <button class="chip-btn" data-people="2" type="button">2人</button>
                <button class="chip-btn" data-people="3" type="button">3人</button>
              </div>
            </div>
            <div class="control-row">
              <span>画面镜像翻转</span>
              <button class="toggle" id="tog-mirror" type="button"></button>
            </div>
            <div class="control-row">
              <span>荧光骨架与手部线框</span>
              <button class="toggle" id="tog-skeleton" type="button"></button>
            </div>
            <div class="control-row">
              <span>手部霓虹拖尾</span>
              <button class="toggle" id="tog-trails" type="button"></button>
            </div>
            <div class="control-row">
              <span>节奏得分与能量槽</span>
              <button class="toggle" id="tog-rhythm" type="button"></button>
            </div>
            <div class="control-row">
              <span>重置本局得分</span>
              <button class="chip-btn" id="btn-reset-score" type="button">清零</button>
            </div>
          </div>

          <div class="kbd-hint">
            快捷键：<kbd>H</kbd> 隐藏/显示 UI · <kbd>C</kbd> 模拟跨年倒数 · <kbd>N</kbd> 直达狂欢 · <kbd>S</kbd> 抓拍 · <kbd>M</kbd> 音效<br />
            双击画面任意处也可快速切换纯净模式。
          </div>
        </div>
      </aside>
    </div>
  `;
}

class SixSevenApp {
  private settings: AppSettings = loadSettings();
  private vision = new VisionTracker();
  private demo = new DemoTracker();
  private waveDetector = new WaveDetector();
  private particles = new ParticleSystem();
  private renderer = new SceneRenderer();
  private sound = new SoundEngine();
  private recorder = new CanvasRecorder();

  private sim: SimulationState = {
    mode: 'auto',
    startedAtMs: 0,
    countdownDurationSec: 10,
  };

  private mode: 'idle' | 'camera' | 'demo' = 'idle';
  private mediaStream: MediaStream | null = null;
  private rafId = 0;
  private lastFrameMs = 0;
  private lastPhase: NewYearPhase = 'standby';
  private lastCountdownSec = 0;
  private lastBeatIdx = -1;
  private prevRaisedIds = new Set<string>();
  private flashAlpha = 0;
  private shakeAmount = 0;
  private beatPulse = 0;
  private bannerAlpha = 0;
  private toastTimer = 0;
  private lastTapMs = 0;

  // DOM 缓存
  private stage!: HTMLElement;
  private canvas!: HTMLCanvasElement;
  private ctx!: CanvasRenderingContext2D;
  private video!: HTMLVideoElement;
  private startOverlay!: HTMLElement;
  private startError!: HTMLElement;
  private statusDot!: HTMLElement;
  private statusText!: HTMLElement;
  private fpsBadge!: HTMLElement;
  private drawer!: HTMLElement;
  private toast!: HTMLElement;
  private demoPad!: HTMLElement;

  mount(): void {
    const root = document.getElementById('app');
    if (!root) return;
    root.innerHTML = createAppMarkup();

    this.stage = document.getElementById('stage')!;
    this.canvas = document.getElementById('scene-canvas') as HTMLCanvasElement;
    this.ctx = this.canvas.getContext('2d')!;
    this.video = document.getElementById('camera-video') as HTMLVideoElement;
    this.startOverlay = document.getElementById('start-overlay')!;
    this.startError = document.getElementById('start-error')!;
    this.statusDot = document.getElementById('status-dot')!;
    this.statusText = document.getElementById('status-text')!;
    this.fpsBadge = document.getElementById('fps-badge')!;
    this.drawer = document.getElementById('drawer')!;
    this.toast = document.getElementById('toast')!;
    this.demoPad = document.getElementById('demo-pad')!;

    this.bindEvents();
    this.handleResize();
    this.syncUiFromSettings();
    this.registerServiceWorker();

    this.lastFrameMs = performance.now();
    this.loop(this.lastFrameMs);
  }

  private registerServiceWorker(): void {
    if ('serviceWorker' in navigator && window.isSecureContext) {
      navigator.serviceWorker.register('./sw.js').catch(() => {});
    }
  }

  private bindEvents(): void {
    window.addEventListener('resize', () => this.handleResize());

    document.getElementById('btn-start-camera')?.addEventListener('click', () => {
      this.sound.unlock();
      void this.startCameraMode();
    });

    document.getElementById('btn-start-demo')?.addEventListener('click', () => {
      this.sound.unlock();
      this.startDemoMode();
    });

    document.getElementById('btn-demo-cam')?.addEventListener('click', () => {
      void this.startCameraMode();
    });

    document.getElementById('btn-demo-toggle-auto')?.addEventListener('click', () => {
      const next = !this.demo.isAutoWave();
      this.demo.setAutoWave(next);
      this.updateDemoToggleLabel();
    });

    document.getElementById('btn-demo-alt')?.addEventListener('click', () => {
      this.demo.setAutoWave(false);
      this.demo.nudge('alternate');
      this.updateDemoToggleLabel();
    });

    document.getElementById('btn-sim-ny')?.addEventListener('click', () => {
      this.sound.unlock();
      if (this.sim.mode === 'auto') {
        this.setSimulationMode('countdown');
        this.showToast('模拟跨年倒计时 10 → 0 开始！');
      } else if (this.sim.mode === 'countdown') {
        this.setSimulationMode('celebration');
        this.showToast('已直达 2027 跨年狂欢！交替挥舞吧');
      } else {
        this.setSimulationMode('auto');
        this.showToast('已恢复真实时间');
      }
    });

    document.getElementById('btn-open-drawer')?.addEventListener('click', () => {
      this.drawer.classList.toggle('open');
    });

    document.getElementById('btn-close-drawer')?.addEventListener('click', () => {
      this.drawer.classList.remove('open');
    });

    document.getElementById('btn-snap')?.addEventListener('click', () => {
      const ok = captureCanvasPhoto(this.canvas, '67-2027');
      this.flashAlpha = Math.max(this.flashAlpha, 0.72);
      this.showToast(ok ? '已抓拍高清 PNG！' : '抓拍失败，请检查浏览器权限');
    });

    document.getElementById('btn-record')?.addEventListener('click', (ev) => {
      const btn = ev.currentTarget as HTMLButtonElement;
      if (!CanvasRecorder.isSupported()) {
        this.showToast('当前浏览器不支持 Canvas 录屏，请使用抓拍');
        return;
      }
      if (this.recorder.isRecording()) {
        this.recorder.stop();
        btn.classList.remove('recording');
        btn.textContent = '录屏';
        this.showToast('视频已保存下载！');
      } else {
        const started = this.recorder.start(this.canvas, () => {
          btn.classList.remove('recording');
          btn.textContent = '录屏';
        });
        if (started) {
          btn.classList.add('recording');
          btn.textContent = '停止录制';
          this.showToast('开始录制短视频...');
        }
      }
    });

    document.getElementById('btn-sound')?.addEventListener('click', () => {
      this.settings.soundEnabled = !this.settings.soundEnabled;
      this.sound.setEnabled(this.settings.soundEnabled);
      if (this.settings.soundEnabled) this.sound.playHandPop('7');
      saveSettings(this.settings);
      this.syncUiFromSettings();
    });

    document.getElementById('btn-hide-ui')?.addEventListener('click', () => this.toggleHideUi(true));
    document.getElementById('btn-restore-ui')?.addEventListener('click', () => this.toggleHideUi(false));

    // 双击画面快速隐藏/恢复 UI；演示模式下拖动可控制左右手
    this.canvas.addEventListener('pointerdown', (ev) => {
      const now = performance.now();
      if (now - this.lastTapMs < 280) {
        this.toggleHideUi(!this.settings.hideUi);
      }
      this.lastTapMs = now;
      if (this.mode === 'demo') {
        const rect = this.canvas.getBoundingClientRect();
        this.demo.setPointer((ev.clientX - rect.left) / rect.width, (ev.clientY - rect.top) / rect.height);
        this.updateDemoToggleLabel();
      }
    });

    this.canvas.addEventListener('pointermove', (ev) => {
      if (this.mode === 'demo' && ev.buttons === 1) {
        const rect = this.canvas.getBoundingClientRect();
        this.demo.setPointer((ev.clientX - rect.left) / rect.width, (ev.clientY - rect.top) / rect.height);
      }
    });

    // 抽屉内控件
    this.drawer.querySelectorAll<HTMLButtonElement>('[data-sim]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = btn.dataset.sim as SimulationState['mode'];
        this.setSimulationMode(mode);
      });
    });

    this.drawer.querySelectorAll<HTMLButtonElement>('[data-theme]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = btn.dataset.theme;
        if (!id) return;
        this.settings.themeId = id;
        this.settings.useCustomColors = false;
        saveSettings(this.settings);
        this.syncUiFromSettings();
      });
    });

    this.drawer.querySelectorAll<HTMLButtonElement>('[data-font]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = btn.dataset.font;
        if (!id) return;
        this.settings.fontId = id;
        saveSettings(this.settings);
        this.syncUiFromSettings();
      });
    });

    this.drawer.querySelectorAll<HTMLButtonElement>('[data-filter]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = btn.dataset.filter as AppSettings['filterMode'];
        this.settings.filterMode = id;
        saveSettings(this.settings);
        this.syncUiFromSettings();
      });
    });

    this.drawer.querySelectorAll<HTMLButtonElement>('[data-people]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const count = Number.parseInt(btn.dataset.people ?? '2', 10);
        if (this.settings.maxPeople === count) return;
        this.settings.maxPeople = count;
        saveSettings(this.settings);
        this.syncUiFromSettings();
        if (this.mode === 'camera') {
          this.showToast(`正在切换识别人数上限为 ${count} 人...`);
          void this.vision.init(count, (msg) => {
            this.statusText.textContent = msg;
          });
        }
      });
    });

    document.getElementById('chk-custom-colors')?.addEventListener('change', (ev) => {
      this.settings.useCustomColors = (ev.target as HTMLInputElement).checked;
      saveSettings(this.settings);
      this.syncUiFromSettings();
    });

    document.getElementById('input-primary-color')?.addEventListener('input', (ev) => {
      this.settings.customPrimary = (ev.target as HTMLInputElement).value;
      this.settings.useCustomColors = true;
      saveSettings(this.settings);
      this.syncUiFromSettings();
    });

    document.getElementById('input-secondary-color')?.addEventListener('input', (ev) => {
      this.settings.customSecondary = (ev.target as HTMLInputElement).value;
      this.settings.useCustomColors = true;
      saveSettings(this.settings);
      this.syncUiFromSettings();
    });

    document.getElementById('range-scale')?.addEventListener('input', (ev) => {
      this.settings.stickerScale = Number.parseFloat((ev.target as HTMLInputElement).value);
      saveSettings(this.settings);
    });

    document.getElementById('btn-mapping')?.addEventListener('click', () => {
      this.settings.mappingMode =
        this.settings.mappingMode === 'left6-right7' ? 'left7-right6' : 'left6-right7';
      saveSettings(this.settings);
      this.syncUiFromSettings();
      this.showToast(
        this.settings.mappingMode === 'left6-right7' ? '已切换：左手 6 / 右手 7' : '已切换：左手 7 / 右手 6',
      );
    });

    document.getElementById('btn-year-pos')?.addEventListener('click', () => {
      this.settings.yearPlacement = this.settings.yearPlacement === 'left' ? 'right' : 'left';
      saveSettings(this.settings);
      this.syncUiFromSettings();
    });

    document.getElementById('tog-mirror')?.addEventListener('click', () => {
      this.settings.mirror = !this.settings.mirror;
      saveSettings(this.settings);
      this.syncUiFromSettings();
    });

    document.getElementById('tog-skeleton')?.addEventListener('click', () => {
      this.settings.showSkeleton = !this.settings.showSkeleton;
      saveSettings(this.settings);
      this.syncUiFromSettings();
    });

    document.getElementById('tog-trails')?.addEventListener('click', () => {
      this.settings.showTrails = !this.settings.showTrails;
      saveSettings(this.settings);
      this.syncUiFromSettings();
    });

    document.getElementById('tog-rhythm')?.addEventListener('click', () => {
      this.settings.showRhythmHud = !this.settings.showRhythmHud;
      saveSettings(this.settings);
      this.syncUiFromSettings();
    });

    document.getElementById('btn-reset-score')?.addEventListener('click', () => {
      this.waveDetector.resetScore();
      this.showToast('本局得分已清零');
    });

    // 键盘快捷键
    window.addEventListener('keydown', (ev) => {
      if (ev.target instanceof HTMLInputElement || ev.target instanceof HTMLTextAreaElement) return;
      const key = ev.key.toLowerCase();
      if (key === 'h') {
        this.toggleHideUi(!this.settings.hideUi);
      } else if (key === 'c') {
        this.setSimulationMode('countdown');
        this.showToast('模拟跨年倒计时 10 → 0 开始！');
      } else if (key === 'n') {
        this.setSimulationMode('celebration');
        this.showToast('直达 2027 跨年狂欢！');
      } else if (key === 's') {
        captureCanvasPhoto(this.canvas, '67-2027');
        this.flashAlpha = 0.72;
        this.showToast('已抓拍 PNG！');
      } else if (key === 'm') {
        this.settings.soundEnabled = !this.settings.soundEnabled;
        this.sound.setEnabled(this.settings.soundEnabled);
        saveSettings(this.settings);
        this.syncUiFromSettings();
      } else if (ev.code === 'Space' && this.mode === 'demo') {
        ev.preventDefault();
        this.demo.setAutoWave(false);
        this.demo.nudge('alternate');
        this.updateDemoToggleLabel();
      } else if ((key === '6' || key === 'q') && this.mode === 'demo') {
        this.demo.setAutoWave(false);
        this.demo.nudge('Left');
        this.updateDemoToggleLabel();
      } else if ((key === '7' || key === 'e') && this.mode === 'demo') {
        this.demo.setAutoWave(false);
        this.demo.nudge('Right');
        this.updateDemoToggleLabel();
      }
    });
  }

  private async startCameraMode(): Promise<void> {
    this.startError.classList.remove('visible');
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      this.startError.textContent =
        '当前浏览器环境不支持摄像头接口（手机请通过 HTTPS 链接打开），你可以先体验演示模式。';
      this.startError.classList.add('visible');
      return;
    }

    try {
      this.stopCameraStream();
      this.statusText.textContent = '正在请求前置摄像头...';
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: 'user',
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
      });
      this.mediaStream = stream;
      this.video.srcObject = stream;
      await this.video.play();

      this.mode = 'camera';
      this.startOverlay.classList.add('hidden');
      this.demoPad.classList.remove('visible');
      this.statusDot.className = 'status-dot live';

      await this.vision.init(this.settings.maxPeople, (msg) => {
        this.statusText.textContent = msg;
      });
      this.showToast('识别引擎就绪 · 举起双手贴上 6 / 7！');
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.startError.textContent = `无法开启摄像头：${msg}。已支持点击「先玩演示模式」体验全部功能。`;
      this.startError.classList.add('visible');
      this.statusText.textContent = '摄像头未启动';
    }
  }

  private startDemoMode(): void {
    this.stopCameraStream();
    this.mode = 'demo';
    this.demo.setAutoWave(true);
    this.startOverlay.classList.add('hidden');
    this.demoPad.classList.add('visible');
    this.statusDot.className = 'status-dot demo';
    this.updateDemoToggleLabel();
    this.showToast('已进入演示模式 · 拖动画面或按 Space 挥舞');
  }

  private stopCameraStream(): void {
    if (this.mediaStream) {
      for (const track of this.mediaStream.getTracks()) track.stop();
      this.mediaStream = null;
    }
  }

  private setSimulationMode(mode: SimulationState['mode']): void {
    this.sim = {
      mode,
      startedAtMs: Date.now(),
      countdownDurationSec: 10,
    };
    this.settings.simulateMode = mode;
    this.lastCountdownSec = 0;
    if (mode === 'celebration') {
      this.triggerSupernovaCelebration();
    }
    this.syncUiFromSettings();
  }

  private triggerSupernovaCelebration(): void {
    const palette = resolvePalette(
      this.settings.themeId,
      this.settings.useCustomColors,
      this.settings.customPrimary,
      this.settings.customSecondary,
    );
    this.particles.burstSupernova(this.canvas.clientWidth, this.canvas.clientHeight, palette);
    this.flashAlpha = 0.92;
    this.shakeAmount = 1.0;
    this.bannerAlpha = 1.0;
    this.sound.playSupernova();
  }

  private toggleHideUi(hide: boolean): void {
    this.settings.hideUi = hide;
    this.stage.classList.toggle('ui-hidden', hide);
    if (hide) {
      this.drawer.classList.remove('open');
      this.showToast('已进入纯净模式 · 双击屏幕或按 H 恢复');
    }
  }

  private updateDemoToggleLabel(): void {
    const btn = document.getElementById('btn-demo-toggle-auto');
    if (btn) btn.textContent = `自动挥舞：${this.demo.isAutoWave() ? '开' : '关'}`;
  }

  private showToast(msg: string): void {
    this.toast.textContent = msg;
    this.toast.classList.add('visible');
    window.clearTimeout(this.toastTimer);
    this.toastTimer = window.setTimeout(() => {
      this.toast.classList.remove('visible');
    }, 2400);
  }

  private syncUiFromSettings(): void {
    const palette = resolvePalette(
      this.settings.themeId,
      this.settings.useCustomColors,
      this.settings.customPrimary,
      this.settings.customSecondary,
    );
    document.documentElement.style.setProperty('--primary', palette.primary);
    document.documentElement.style.setProperty('--secondary', palette.secondary);
    document.documentElement.style.setProperty('--accent', palette.accent);

    this.drawer.querySelectorAll<HTMLButtonElement>('[data-theme]').forEach((b) => {
      b.classList.toggle('active', !this.settings.useCustomColors && b.dataset.theme === this.settings.themeId);
    });
    this.drawer.querySelectorAll<HTMLButtonElement>('[data-font]').forEach((b) => {
      b.classList.toggle('active', b.dataset.font === this.settings.fontId);
    });
    this.drawer.querySelectorAll<HTMLButtonElement>('[data-filter]').forEach((b) => {
      b.classList.toggle('active', b.dataset.filter === this.settings.filterMode);
    });
    this.drawer.querySelectorAll<HTMLButtonElement>('[data-people]').forEach((b) => {
      b.classList.toggle('active', Number.parseInt(b.dataset.people ?? '0', 10) === this.settings.maxPeople);
    });
    this.drawer.querySelectorAll<HTMLButtonElement>('[data-sim]').forEach((b) => {
      b.classList.toggle('active', b.dataset.sim === this.sim.mode);
    });

    const chkCustom = document.getElementById('chk-custom-colors') as HTMLInputElement | null;
    const inpP = document.getElementById('input-primary-color') as HTMLInputElement | null;
    const inpS = document.getElementById('input-secondary-color') as HTMLInputElement | null;
    const rangeScale = document.getElementById('range-scale') as HTMLInputElement | null;
    if (chkCustom) chkCustom.checked = this.settings.useCustomColors;
    if (inpP) inpP.value = palette.primary;
    if (inpS) inpS.value = palette.secondary;
    if (rangeScale) rangeScale.value = String(this.settings.stickerScale);

    const mapBtn = document.getElementById('btn-mapping');
    if (mapBtn) mapBtn.textContent = this.settings.mappingMode === 'left6-right7' ? '左 6 / 右 7' : '左 7 / 右 6';

    const yearPosBtn = document.getElementById('btn-year-pos');
    if (yearPosBtn) yearPosBtn.textContent = this.settings.yearPlacement === 'left' ? '左侧' : '右侧';

    document.getElementById('tog-mirror')?.classList.toggle('on', this.settings.mirror);
    document.getElementById('tog-skeleton')?.classList.toggle('on', this.settings.showSkeleton);
    document.getElementById('tog-trails')?.classList.toggle('on', this.settings.showTrails);
    document.getElementById('tog-rhythm')?.classList.toggle('on', this.settings.showRhythmHud);

    const soundBtn = document.getElementById('btn-sound');
    if (soundBtn) {
      soundBtn.textContent = this.settings.soundEnabled ? '音效:开' : '音效:关';
      soundBtn.classList.toggle('active', this.settings.soundEnabled);
    }

    const simBtn = document.getElementById('btn-sim-ny');
    if (simBtn) {
      simBtn.textContent =
        this.sim.mode === 'countdown' ? '直达 2027' : this.sim.mode === 'celebration' ? '恢复实时' : '模拟跨年';
    }
  }

  private handleResize(): void {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = window.innerWidth;
    const h = window.innerHeight;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    this.canvas.style.width = `${w}px`;
    this.canvas.style.height = `${h}px`;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  private loop = (nowMs: number): void => {
    this.rafId = requestAnimationFrame(this.loop);
    const dt = Math.min(0.05, Math.max(0.004, (nowMs - this.lastFrameMs) / 1000));
    this.lastFrameMs = nowMs;

    const width = window.innerWidth;
    const height = window.innerHeight;

    const palette = resolvePalette(
      this.settings.themeId,
      this.settings.useCustomColors,
      this.settings.customPrimary,
      this.settings.customSecondary,
    );
    const font = getFontById(this.settings.fontId);

    // 1. 计算实时时钟与跨年阶段（统一使用真实墙钟 Date.now()，确保倒计时期间顶部时间不跳变）
    const clock = computeClockSnapshot(Date.now(), this.sim);

    // 阶段转换触发特效
    if (clock.phase === 'countdown' && clock.countdownSeconds !== this.lastCountdownSec) {
      this.lastCountdownSec = clock.countdownSeconds;
      this.sound.playCountdownTick(clock.countdownSeconds);
      this.particles.spawnShockwave(
        width / 2,
        height / 2,
        Math.min(width, height) * 0.55,
        clock.countdownSeconds <= 3 ? palette.secondary : palette.primary,
        7,
      );
      this.beatPulse = 1.0;
    }

    if (clock.phase === 'celebration' && this.lastPhase !== 'celebration') {
      this.triggerSupernovaCelebration();
      this.syncUiFromSettings();
    }
    this.lastPhase = clock.phase;

    // 2. 获取追踪帧（摄像头实时推理 / 演示模式 / 待机背景）
    let frame: TrackingFrame;
    if (this.mode === 'camera') {
      frame = this.vision.detect(this.video, nowMs, {
        maxPeople: this.settings.maxPeople,
        mirror: this.settings.mirror,
        mappingMode: this.settings.mappingMode,
      });
    } else if (this.mode === 'demo') {
      frame = this.demo.step(nowMs, this.settings.mappingMode, clock.phase === 'celebration');
    } else {
      frame = {
        source: 'demo',
        persons: [],
        hands: [],
        timestamp: nowMs,
        fps: 60,
        status: '点击开启摄像头或演示模式',
      };
    }

    // 举手首次弹出时播放清脆反馈音
    const nextRaised = new Set<string>();
    for (const h of frame.hands) {
      if (!h.raised) continue;
      nextRaised.add(h.id);
      if (!this.prevRaisedIds.has(h.id) && this.mode !== 'idle') {
        this.sound.playHandPop(h.label);
      }
    }
    this.prevRaisedIds = nextRaised;

    // 3. 挥舞频率检测 & 粒子发射
    const wave = this.waveDetector.update(frame.hands, nowMs, clock.phase === 'celebration');
    if (wave.emitLeft > 0) {
      this.particles.emitSideSnow(
        'left',
        wave.emitLeft,
        width,
        height,
        wave.intensity,
        palette,
        clock.phase === 'celebration',
      );
    }
    if (wave.emitRight > 0) {
      this.particles.emitSideSnow(
        'right',
        wave.emitRight,
        width,
        height,
        wave.intensity,
        palette,
        clock.phase === 'celebration',
      );
    }
    if (wave.intensity > 0.35 && Math.random() < wave.intensity * 0.22) {
      this.sound.playWavePulse(wave.combo, wave.intensity);
    }
    if (wave.hypeBurst) {
      this.triggerSupernovaCelebration();
      this.showToast('能量满格！2027 超新星爆发！');
    }

    // 跨年 128 BPM 节奏脉冲
    if (clock.phase === 'celebration' && this.settings.showRhythmHud) {
      const beatPeriodMs = 60000 / 128;
      const beatIdx = Math.floor(nowMs / beatPeriodMs);
      if (beatIdx !== this.lastBeatIdx) {
        this.lastBeatIdx = beatIdx;
        this.beatPulse = Math.max(this.beatPulse, 0.72);
        this.sound.playBeat(beatIdx % 4 === 0);
      }
    }

    // 4. 更新拖尾与粒子物理
    this.particles.updateTrails(frame.hands, width, height, nowMs, this.settings.showTrails);
    this.particles.step(dt, width, height, nowMs / 1000);

    // 衰减视觉冲击参数
    this.flashAlpha = Math.max(0, this.flashAlpha - dt * 2.4);
    this.shakeAmount = Math.max(0, this.shakeAmount - dt * 3.0);
    this.beatPulse = Math.max(0, this.beatPulse - dt * 3.6);
    this.bannerAlpha = Math.max(0, this.bannerAlpha - dt * 0.32);

    // 5. 渲染主画布
    this.renderer.render({
      ctx: this.ctx,
      width,
      height,
      video: this.mode === 'camera' ? this.video : null,
      frame,
      wave,
      clock,
      settings: this.settings,
      palette,
      font,
      particles: this.particles,
      nowMs,
      dt,
      flashAlpha: this.flashAlpha,
      shakeAmount: this.shakeAmount,
      beatPulse: this.beatPulse,
      bannerAlpha: this.bannerAlpha,
    });

    // 更新状态栏
    if (this.mode !== 'idle') {
      this.statusText.textContent = frame.status;
      this.fpsBadge.textContent = `${Math.round(frame.fps || 0)} FPS`;
    }
  };

  dispose(): void {
    cancelAnimationFrame(this.rafId);
    this.stopCameraStream();
    this.vision.dispose();
  }
}

const app = new SixSevenApp();
app.mount();
window.addEventListener('beforeunload', () => app.dispose());
