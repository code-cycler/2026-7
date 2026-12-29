import './style.css';
import {
  detectInitialLocale,
  getTranslations,
  saveLocale,
  type Locale,
  type Translations,
} from './i18n.ts';
import { ParticleSystem } from './render/particles.ts';
import { SceneRenderer, computeVideoRect } from './render/renderer.ts';
import { COLOR_THEMES, FILTER_PRESETS, FONT_PRESETS, getFontById, resolvePalette } from './themes.ts';
import type {
  AppSettings,
  NewYearPhase,
  TrackingEngineMode,
  TrackingFrame,
} from './types.ts';
import { SoundEngine } from './utils/audio.ts';
import {
  CanvasRecorder,
  captureCanvasPhoto,
  computeExportCanvasSize,
  interpolateTrackingFrames,
  type CachedTrackSample,
} from './utils/recorder.ts';
import {
  detectDeviceProfile,
  getDevicePreset,
  resolveDeviceProfile,
  type DevicePreset,
} from './utils/deviceProfile.ts';
import { computeClockSnapshot, type SimulationState } from './utils/time.ts';
import { WaveDetector } from './utils/waveDetector.ts';
import { DemoTracker } from './vision/demoTracker.ts';
import { VisionTracker } from './vision/tracker.ts';

const SETTINGS_KEY = 'six-seven-settings-v5';
const PREV_SETTINGS_KEY = 'six-seven-settings-v4';

const DEFAULT_SETTINGS: AppSettings = {
  themeId: 'cyber-lime',
  fontId: 'bungee',
  customPrimary: '#c8ff00',
  customSecondary: '#ff2e97',
  useCustomColors: false,
  filterMode: 'dark-neon',
  mappingMode: 'near-202-6', // 默认：靠近 202（屏左）的手表示 6
  mirror: true, // 默认电脑场景开启镜像
  stickerScale: 1.05,
  showSkeleton: false, // 默认隐藏肢体框架，画面更干净突出 6/7 贴纸
  showTrails: true,
  showRhythmHud: true,
  maxPeople: 1, // 默认：单人精追模式（菜单可一键切 2人 / 3人 / 6人 / 不限）
  soundEnabled: false,
  hideUi: false,
  simulateMode: 'auto',
  yearPlacement: 'left-mid',
  perfMode: 'auto',
  framingMode: 'auto',
  deviceProfile: 'auto', // 自动分端：默认电脑高帧，手机自动降画质省电
  engineMode: 'yolox-primary', // 默认 YOLOX 主干 + ByteTrack + 光流；可在设置切回 mediapipe-hybrid 做 A/B 对比
};

function loadSettings(): AppSettings {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<AppSettings>;
      return { ...DEFAULT_SETTINGS, ...parsed, hideUi: false, simulateMode: 'auto' };
    }
    // 平滑迁移旧版样式偏好，默认启用镜像与自动设备档位（电脑默认高帧 / 手机自动降画质）
    const prevRaw = localStorage.getItem(PREV_SETTINGS_KEY);
    if (prevRaw) {
      const prev = JSON.parse(prevRaw) as Partial<AppSettings>;
      return {
        ...DEFAULT_SETTINGS,
        ...prev,
        mirror: true,
        deviceProfile: 'auto',
        hideUi: false,
        simulateMode: 'auto',
      };
    }
    return { ...DEFAULT_SETTINGS };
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

function createAppMarkup(t: Translations): string {
  const themeCards = COLOR_THEMES.map(
    (th) => `
      <button class="theme-card" data-theme="${th.id}" type="button">
        <div class="swatch-row">
          <span class="swatch" style="background:${th.swatches[0]}"></span>
          <span class="swatch" style="background:${th.swatches[1]}"></span>
          <span class="swatch" style="background:${th.swatches[2]}"></span>
        </div>
        <div class="theme-name" data-theme-name="${th.id}">${t.themes[th.id] ?? th.name}</div>
      </button>
    `,
  ).join('');

  const fontChips = FONT_PRESETS.map(
    (f) =>
      `<button class="chip-btn" data-font="${f.id}" type="button" style="font-family:${f.family.replace(/"/g, "'")}">${t.fonts[f.id] ?? f.name}</button>`,
  ).join('');

  const filterChips = FILTER_PRESETS.map(
    (f) =>
      `<button class="chip-btn" data-filter="${f.id}" type="button" title="${t.filters[f.id]?.desc ?? f.desc}">${t.filters[f.id]?.name ?? f.name}</button>`,
  ).join('');

  return `
    <div class="stage" id="stage">
      <canvas id="scene-canvas"></canvas>
      <video id="camera-video" playsinline muted autoplay></video>

      <div class="status-chip" id="status-chip">
        <span class="status-dot" id="status-dot"></span>
        <span id="status-text">${t.statusReady}</span>
      </div>
      <div class="fps-badge" id="fps-badge">-- FPS</div>

      <div class="toast" id="toast"></div>

      <!-- 启动欢迎层 -->
      <section class="start-overlay" id="start-overlay">
        <div class="hero-kicker" id="hero-kicker">${t.heroKicker}</div>
        <div class="hero-logo">
          <span class="hero-202">202</span>
          <span class="hero-6">6</span>
          <span class="hero-7">7</span>
        </div>
        <p class="hero-subtitle" id="hero-subtitle">${t.heroSubtitleHtml}</p>
        <div class="start-actions">
          <button class="btn btn-primary" id="btn-start-camera" type="button">${t.btnStartCamera}</button>
          <button class="btn btn-ghost" id="btn-start-video" type="button">${t.btnImportVideo}</button>
          <button class="btn btn-ghost" id="btn-start-demo" type="button">${t.btnStartDemo}</button>
        </div>
        <input type="file" id="video-file-input" accept="video/*" hidden />
        <div class="privacy-note" id="privacy-note">${t.privacyNote}</div>
        <button class="mobile-launch-link" id="btn-mobile-overlay" type="button">📱 ${t.btnMobileOpen}</button>
        <div class="start-error" id="start-error"></div>
      </section>

      <!-- 启动页右上角语言切换 -->
      <button class="lang-pill" id="btn-lang-overlay" type="button" aria-label="${t.langSwitchAria}">${t.langSwitchShort}</button>

      <!-- 演示模式快捷挥舞按钮 -->
      <div class="demo-pad" id="demo-pad">
        <button class="demo-wave-btn" id="btn-demo-toggle-auto" type="button">${t.demoAutoOn}</button>
        <button class="demo-wave-btn" id="btn-demo-alt" type="button">${t.demoAltBtn}</button>
        <button class="demo-wave-btn" id="btn-demo-cam" type="button">${t.demoCamBtn}</button>
      </div>

      <!-- 视频模式轻量控制条 -->
      <div class="video-pad" id="video-pad">
        <button class="demo-wave-btn" id="btn-video-play" type="button">${t.videoPause}</button>
        <button class="demo-wave-btn" id="btn-video-mute" type="button">${t.videoMute}</button>
        <button class="demo-wave-btn" id="btn-video-export" type="button">${t.videoExportBtn}</button>
        <button class="demo-wave-btn" id="btn-video-reimport" type="button">${t.btnImportShort}</button>
        <button class="demo-wave-btn" id="btn-video-cam" type="button">${t.demoCamBtn}</button>
      </div>

      <!-- 底部快捷 Dock -->
      <nav class="dock" id="dock" aria-label="Controls">
        <button class="dock-btn highlight" id="btn-sim-ny" type="button">${t.dockSimCountdown}</button>
        <button class="dock-btn" id="btn-open-drawer" type="button">${t.dockStyle}</button>
        <button class="dock-btn" id="btn-import-dock" type="button">${t.btnImportShort}</button>
        <button class="dock-btn" id="btn-snap" type="button">${t.dockSnap}</button>
        <button class="dock-btn" id="btn-record" type="button">${t.dockRecord}</button>
        <button class="dock-btn" id="btn-sound" type="button">${t.dockSoundOff}</button>
        <button class="dock-btn" id="btn-lang-dock" type="button" aria-label="${t.langSwitchAria}">${t.langSwitchShort}</button>
        <button class="dock-btn" id="btn-hide-ui" type="button">${t.dockHideUi}</button>
      </nav>

      <!-- 纯净模式恢复按钮 -->
      <button class="restore-ui-btn" id="btn-restore-ui" type="button">${t.restoreUi}</button>

      <!-- 潮流样式抽屉 -->
      <aside class="drawer" id="drawer" aria-label="Settings">
        <div class="drawer-header">
          <div class="drawer-title" id="drawer-title">${t.drawerTitle}</div>
          <div class="drawer-header-actions">
            <button class="icon-lang" id="btn-lang-drawer" type="button" aria-label="${t.langSwitchAria}">${t.langSwitchShort}</button>
            <button class="icon-close" id="btn-close-drawer" type="button" aria-label="Close">×</button>
          </div>
        </div>
        <div class="drawer-body">
          <div>
            <div class="section-label" id="lbl-sec-ny">${t.secNewYearMode}</div>
            <div class="chip-grid">
              <button class="chip-btn" data-sim="auto" type="button">${t.simAuto}</button>
              <button class="chip-btn" data-sim="countdown" type="button">${t.simCountdown}</button>
              <button class="chip-btn" data-sim="celebration" type="button">${t.simCelebration}</button>
            </div>
          </div>

          <div>
            <div class="section-label" id="lbl-sec-colors">${t.secColors}</div>
            <div class="theme-grid">${themeCards}</div>
            <div class="color-custom-row">
              <label><input type="checkbox" id="chk-custom-colors" /> <span id="lbl-custom-color">${t.customColor}</span></label>
              <label>6 <input type="color" id="input-primary-color" value="#c8ff00" /></label>
              <label>7 <input type="color" id="input-secondary-color" value="#ff2e97" /></label>
            </div>
          </div>

          <div>
            <div class="section-label" id="lbl-sec-fonts">${t.secFonts}</div>
            <div class="chip-grid">${fontChips}</div>
          </div>

          <div>
            <div class="section-label" id="lbl-sec-filters">${t.secFilters}</div>
            <div class="chip-grid">${filterChips}</div>
          </div>

          <div>
            <div class="section-label" id="lbl-sec-tracking">${t.secTracking}</div>
            <div class="control-row">
              <span id="lbl-sticker-size">${t.stickerSize} <strong id="val-sticker-size" style="color:var(--primary)">105%</strong></span>
              <input type="range" id="range-scale" min="0.45" max="2.4" step="0.05" value="1.05" />
            </div>
            <div class="control-row">
              <span id="lbl-hand-mapping">${t.handMapping}</span>
              <button class="chip-btn" id="btn-mapping" type="button">${t.mapLeft6Right7}</button>
            </div>
            <div class="control-row">
              <span id="lbl-year-pos">${t.yearPos}</span>
              <button class="chip-btn" id="btn-year-pos" type="button">${t.posLeft}</button>
            </div>
            <div class="control-row">
              <span id="lbl-max-people">${t.maxPeople}</span>
              <div class="chip-grid">
                <button class="chip-btn" data-people="1" type="button">1${t.peopleUnit}</button>
                <button class="chip-btn" data-people="2" type="button">2${t.peopleUnit}</button>
                <button class="chip-btn" data-people="3" type="button">3${t.peopleUnit}</button>
                <button class="chip-btn" data-people="6" type="button">6${t.peopleUnit}</button>
                <button class="chip-btn" data-people="0" type="button">${t.peopleUnlimited}</button>
              </div>
            </div>
            <div class="control-row">
              <span id="lbl-opt-mirror">${t.optMirror}</span>
              <button class="toggle" id="tog-mirror" type="button"></button>
            </div>
            <div class="control-row">
              <span id="lbl-opt-skeleton">${t.optSkeleton}</span>
              <button class="toggle" id="tog-skeleton" type="button"></button>
            </div>
            <div class="control-row">
              <span id="lbl-opt-trails">${t.optTrails}</span>
              <button class="toggle" id="tog-trails" type="button"></button>
            </div>
            <div class="control-row">
              <span id="lbl-opt-rhythm">${t.optRhythm}</span>
              <button class="toggle" id="tog-rhythm" type="button"></button>
            </div>
            <div class="control-row">
              <span id="lbl-framing-mode">${t.framingLabel}</span>
              <div class="chip-grid">
                <button class="chip-btn" data-framing="auto" type="button">${t.framingAuto}</button>
                <button class="chip-btn" data-framing="seated" type="button">${t.framingSeated}</button>
                <button class="chip-btn" data-framing="standing" type="button">${t.framingStanding}</button>
                <button class="chip-btn" data-framing="hands-only" type="button">${t.framingHandsOnly}</button>
              </div>
            </div>
            <div class="control-row">
              <span id="lbl-device-profile">${t.deviceProfileLabel}</span>
              <div class="chip-grid">
                <button class="chip-btn" data-device="auto" type="button">${t.deviceAuto}</button>
                <button class="chip-btn" data-device="desktop" type="button">${t.deviceDesktop}</button>
                <button class="chip-btn" data-device="mobile" type="button">${t.deviceMobile}</button>
              </div>
            </div>
            <div class="control-row">
              <span id="lbl-perf-mode">${t.perfModeLabel}</span>
              <div class="chip-grid">
                <button class="chip-btn" data-perf="auto" type="button">${t.perfAuto}</button>
                <button class="chip-btn" data-perf="high" type="button">${t.perfHigh}</button>
                <button class="chip-btn" data-perf="eco" type="button">${t.perfEco}</button>
              </div>
            </div>
            <div class="control-row">
              <span id="lbl-engine-mode">${t.engineModeLabel}</span>
              <div class="chip-grid">
                <button class="chip-btn" data-engine="yolox-primary" type="button">${t.engineYoloxPrimary}</button>
                <button class="chip-btn" data-engine="mediapipe-hybrid" type="button">${t.engineMediapipeHybrid}</button>
              </div>
            </div>
            <div class="control-row">
              <span id="lbl-opt-reset">${t.optResetScore}</span>
              <button class="chip-btn" id="btn-reset-score" type="button">${t.btnClear}</button>
            </div>
            <div class="control-row">
              <span id="lbl-mobile-drawer">${t.btnMobileOpen}</span>
              <button class="chip-btn" id="btn-mobile-drawer" type="button">📱</button>
            </div>
          </div>

          <div class="kbd-hint" id="kbd-hint">${t.kbdHintHtml}</div>
        </div>
      </aside>

      <!-- 手机一键启动与 PWA 安装弹窗 -->
      <div class="mobile-modal-backdrop" id="mobile-modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="mobile-modal-title">
        <div class="mobile-modal">
          <h2 id="mobile-modal-title">${t.mobileModalTitle}</h2>
          <p id="mobile-modal-desc">${t.mobileModalDesc}</p>
          <div class="mobile-url-box">
            <span class="mobile-url-text" id="mobile-url-text"></span>
            <button class="chip-btn" id="btn-mobile-copy" type="button">${t.mobileCopyBtn}</button>
          </div>
          <div class="mobile-tips">
            <div id="mobile-tip-ios">• ${t.mobileIosGuide}</div>
            <div id="mobile-tip-https">• ${t.mobileHttpsTip}</div>
            <div id="mobile-tip-termux">• ${t.mobileTermuxTip}</div>
            <div id="mobile-tip-local" style="display:none">• ${t.mobileLocalFallbackHint}</div>
          </div>
          <div class="mobile-modal-actions">
            <button class="btn btn-primary" id="btn-mobile-install" type="button" style="display:none">${t.mobileInstallBtn}</button>
            <button class="btn btn-ghost" id="btn-mobile-close" type="button">${t.mobileCloseBtn}</button>
          </div>
        </div>
      </div>
    </div>
  `;
}

class SixSevenApp {
  private locale: Locale = detectInitialLocale();
  private t: Translations = getTranslations(this.locale);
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

  private mode: 'idle' | 'camera' | 'video' | 'demo' = 'idle';
  private mediaStream: MediaStream | null = null;
  private importedVideoUrl: string | null = null;
  private savedMirrorBeforeVideo: boolean | null = null;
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
  private deferredInstallPrompt: (Event & { prompt: () => Promise<void>; userChoice: Promise<{ outcome: string }> }) | null = null;
  private resolvedMobileUrl = '';
  private exportingVideo = false;
  private exportPhase: 'idle' | 'analyzing' | 'recording' = 'idle';
  private exportAbortToken = 0;
  private exportMediaAudioCtx: AudioContext | null = null;
  private exportMediaSource: MediaElementAudioSourceNode | null = null;
  private exportAudioDest: MediaStreamAudioDestinationNode | null = null;
  private recordAudioCleanup: (() => void) | null = null;
  private startingLiveRecord = false;
  private dbgLastRecord: Record<string, unknown> | null = null;
  // 性能监控与 DOM 节流状态
  private detectedDevice = detectDeviceProfile({
    userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : '',
    screenWidth: typeof window !== 'undefined' ? window.screen.width : 1280,
    screenHeight: typeof window !== 'undefined' ? window.screen.height : 720,
    hasCoarsePointer:
      typeof window !== 'undefined' && typeof window.matchMedia === 'function'
        ? window.matchMedia('(pointer: coarse)').matches
        : false,
    maxTouchPoints: typeof navigator !== 'undefined' ? navigator.maxTouchPoints ?? 0 : 0,
  });
  private autoLowFx = false;
  private perfSampleCount = 0;
  private perfSampleStartMs = 0;
  private smoothRenderFps = 60;
  private lastStatusText = '';
  private lastFpsUpdateMs = 0;
  // 只读诊断遥测（供自动化回归实测，无 UI 侵入）
  private dbgFrames = 0;
  private dbgFramesWithHands = 0;
  private dbgFramesWith2PlusHands = 0;
  private dbgFramesWith6Hands = 0;
  private dbgSinglePersonOver2Frames = 0;
  private dbgCrossPersonOrderViolations = 0;
  private dbgSameLabelPerPersonViolations = 0;
  private dbgIdChurnCount = 0;
  private dbgLastSingleHandIds = '';
  private dbgLastSinglePersonId: number | null = null;
  private dbgMaxPeople = 0;
  private dbgMaxHands = 0;
  private dbgLastStatus = '';
  private dbgLastFraming = '';
  private dbgPrevAnchors = new Map<string, { x: number; y: number }>();
  private dbgPrevDeltas = new Map<string, { dx: number; dy: number }>();
  private dbgHandLifetimes = new Map<string, number>();
  private dbgGhostBurstCount = 0;
  private dbgLowSpeedJitterSum = 0;
  private dbgLowSpeedJitterCount = 0;
  private dbgHighSpeedJitterSum = 0;
  private dbgHighSpeedJitterCount = 0;
  private dbgLastExport: Record<string, unknown> | null = null;

  private getActiveDevicePreset(): DevicePreset {
    const resolved = resolveDeviceProfile(this.settings.deviceProfile, this.detectedDevice);
    return getDevicePreset(resolved);
  }
  private cachedPalette = resolvePalette(
    DEFAULT_SETTINGS.themeId,
    DEFAULT_SETTINGS.useCustomColors,
    DEFAULT_SETTINGS.customPrimary,
    DEFAULT_SETTINGS.customSecondary,
  );
  private cachedFont = getFontById(DEFAULT_SETTINGS.fontId);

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
  private videoPad!: HTMLElement;
  private videoFileInput!: HTMLInputElement;

  mount(): void {
    const root = document.getElementById('app');
    if (!root) return;
    root.innerHTML = createAppMarkup(this.t);

    this.stage = document.getElementById('stage')!;
    this.canvas = document.getElementById('scene-canvas') as HTMLCanvasElement;
    this.ctx =
      this.canvas.getContext('2d', { desynchronized: true }) ??
      this.canvas.getContext('2d')!;
    this.video = document.getElementById('camera-video') as HTMLVideoElement;
    this.startOverlay = document.getElementById('start-overlay')!;
    this.startError = document.getElementById('start-error')!;
    this.statusDot = document.getElementById('status-dot')!;
    this.statusText = document.getElementById('status-text')!;
    this.fpsBadge = document.getElementById('fps-badge')!;
    this.drawer = document.getElementById('drawer')!;
    this.toast = document.getElementById('toast')!;
    this.demoPad = document.getElementById('demo-pad')!;
    this.videoPad = document.getElementById('video-pad')!;
    this.videoFileInput = document.getElementById('video-file-input') as HTMLInputElement;

    this.bindEvents();
    this.handleResize();
    this.applyLocale();
    this.syncUiFromSettings();
    this.applyPerfBudget();
    this.registerServiceWorker();
    this.installDebugHook();

    // Web 字体加载完成后刷新 67 雪花离屏精灵缓存，保证艺术字锐利
    if (document.fonts && document.fonts.ready) {
      void document.fonts.ready.then(() => {
        this.particles.clearSpriteCache();
      });
    }

    this.lastFrameMs = performance.now();
    this.perfSampleStartMs = this.lastFrameMs;
    this.loop(this.lastFrameMs);
  }

  private registerServiceWorker(): void {
    if ('serviceWorker' in navigator && window.isSecureContext) {
      navigator.serviceWorker.register('./sw.js').catch(() => {});
    }
  }

  private toggleLocale(): void {
    this.locale = this.locale === 'zh' ? 'en' : 'zh';
    this.t = getTranslations(this.locale);
    saveLocale(this.locale);
    this.applyLocale();
    this.syncUiFromSettings();
  }

  private applyLocale(): void {
    const t = this.t;
    document.documentElement.lang = this.locale === 'zh' ? 'zh-CN' : 'en';
    document.title = t.pageTitle;

    const setText = (id: string, value: string) => {
      const el = document.getElementById(id);
      if (el) el.textContent = value;
    };
    const setHtml = (id: string, value: string) => {
      const el = document.getElementById(id);
      if (el) el.innerHTML = value;
    };

    setText('hero-kicker', t.heroKicker);
    setHtml('hero-subtitle', t.heroSubtitleHtml);
    setText('btn-start-camera', t.btnStartCamera);
    setText('btn-start-video', t.btnImportVideo);
    setText('btn-start-demo', t.btnStartDemo);
    setText('btn-import-dock', t.btnImportShort);
    setText('btn-video-reimport', t.btnImportShort);
    setText('btn-video-export', this.exportingVideo ? `${t.videoExportingPrefix}...` : t.videoExportBtn);
    setText('btn-video-cam', t.demoCamBtn);
    setText('btn-video-play', this.video && this.video.paused ? t.videoPlay : t.videoPause);
    setText('btn-video-mute', this.video && !this.video.muted ? t.videoUnmute : t.videoMute);
    setText('privacy-note', t.privacyNote);

    for (const id of ['btn-lang-overlay', 'btn-lang-dock', 'btn-lang-drawer']) {
      const btn = document.getElementById(id);
      if (btn) {
        btn.textContent = t.langSwitchShort;
        btn.setAttribute('aria-label', t.langSwitchAria);
      }
    }

    setText('btn-demo-alt', t.demoAltBtn);
    setText('btn-demo-cam', t.demoCamBtn);
    this.updateDemoToggleLabel();

    setText('btn-open-drawer', t.dockStyle);
    setText('btn-snap', t.dockSnap);
    setText('btn-record', this.recorder.isRecording() ? t.dockStopRecord : t.dockRecord);
    setText('btn-hide-ui', t.dockHideUi);
    setText('btn-restore-ui', t.restoreUi);

    setText('drawer-title', t.drawerTitle);
    setText('lbl-sec-ny', t.secNewYearMode);
    setText('lbl-sec-colors', t.secColors);
    setText('lbl-custom-color', t.customColor);
    setText('lbl-sec-fonts', t.secFonts);
    setText('lbl-sec-filters', t.secFilters);
    setText('lbl-sec-tracking', t.secTracking);
    const lblSize = document.getElementById('lbl-sticker-size');
    if (lblSize) {
      lblSize.innerHTML = `${t.stickerSize} <strong id="val-sticker-size" style="color:var(--primary)">${Math.round(this.settings.stickerScale * 100)}%</strong>`;
    }
    setText('lbl-hand-mapping', t.handMapping);
    setText('lbl-year-pos', t.yearPos);
    setText('lbl-max-people', t.maxPeople);
    setText('lbl-opt-mirror', t.optMirror);
    setText('lbl-opt-skeleton', t.optSkeleton);
    setText('lbl-opt-trails', t.optTrails);
    setText('lbl-opt-rhythm', t.optRhythm);
    setText('lbl-opt-reset', t.optResetScore);
    setText('lbl-framing-mode', t.framingLabel);
    const framingLabels: Record<string, string> = {
      auto: t.framingAuto,
      seated: t.framingSeated,
      standing: t.framingStanding,
      'hands-only': t.framingHandsOnly,
    };
    this.drawer.querySelectorAll<HTMLButtonElement>('[data-framing]').forEach((b) => {
      const k = b.dataset.framing;
      if (k && framingLabels[k]) b.textContent = framingLabels[k];
    });
    setText('lbl-device-profile', t.deviceProfileLabel);
    const deviceLabels: Record<string, string> = {
      auto: t.deviceAuto,
      desktop: t.deviceDesktop,
      mobile: t.deviceMobile,
    };
    this.drawer.querySelectorAll<HTMLButtonElement>('[data-device]').forEach((b) => {
      const k = b.dataset.device;
      if (k && deviceLabels[k]) b.textContent = deviceLabels[k];
    });
    setText('lbl-perf-mode', t.perfModeLabel);
    const perfLabels: Record<string, string> = {
      auto: t.perfAuto,
      high: t.perfHigh,
      eco: t.perfEco,
    };
    this.drawer.querySelectorAll<HTMLButtonElement>('[data-framing]').forEach((b) => {
      b.classList.toggle('active', b.dataset.framing === this.settings.framingMode);
    });
    this.drawer.querySelectorAll<HTMLButtonElement>('[data-device]').forEach((b) => {
      b.classList.toggle('active', b.dataset.device === this.settings.deviceProfile);
    });
    this.drawer.querySelectorAll<HTMLButtonElement>('[data-perf]').forEach((b) => {
      const k = b.dataset.perf;
      if (k && perfLabels[k]) b.textContent = perfLabels[k];
    });
    setText('lbl-engine-mode', t.engineModeLabel);
    const engineLabels: Record<string, string> = {
      'yolox-primary': t.engineYoloxPrimary,
      'mediapipe-hybrid': t.engineMediapipeHybrid,
    };
    this.drawer.querySelectorAll<HTMLButtonElement>('[data-engine]').forEach((b) => {
      const k = b.dataset.engine;
      if (k && engineLabels[k]) b.textContent = engineLabels[k];
      b.classList.toggle('active', b.dataset.engine === this.settings.engineMode);
    });
    setText('btn-reset-score', t.btnClear);
    setText('btn-mobile-overlay', `📱 ${t.btnMobileOpen}`);
    setText('lbl-mobile-drawer', t.btnMobileOpen);
    setText('mobile-modal-title', t.mobileModalTitle);
    setText('mobile-modal-desc', t.mobileModalDesc);
    setText('btn-mobile-copy', t.mobileCopyBtn);
    setText('mobile-tip-ios', `• ${t.mobileIosGuide}`);
    setText('mobile-tip-https', `• ${t.mobileHttpsTip}`);
    setText('mobile-tip-termux', `• ${t.mobileTermuxTip}`);
    setText('mobile-tip-local', `• ${t.mobileLocalFallbackHint}`);
    setText('btn-mobile-install', t.mobileInstallBtn);
    setText('btn-mobile-close', t.mobileCloseBtn);
    setHtml('kbd-hint', t.kbdHintHtml);

    const simLabels: Record<string, string> = {
      auto: t.simAuto,
      countdown: t.simCountdown,
      celebration: t.simCelebration,
    };
    this.drawer.querySelectorAll<HTMLButtonElement>('[data-sim]').forEach((b) => {
      const k = b.dataset.sim;
      if (k && simLabels[k]) b.textContent = simLabels[k];
    });

    this.drawer.querySelectorAll<HTMLElement>('[data-theme-name]').forEach((el) => {
      const id = el.dataset.themeName;
      if (id && t.themes[id]) el.textContent = t.themes[id];
    });

    this.drawer.querySelectorAll<HTMLButtonElement>('[data-font]').forEach((b) => {
      const id = b.dataset.font;
      if (id && t.fonts[id]) b.textContent = t.fonts[id];
    });

    this.drawer.querySelectorAll<HTMLButtonElement>('[data-filter]').forEach((b) => {
      const id = b.dataset.filter;
      const meta = id ? t.filters[id] : undefined;
      if (meta) {
        b.textContent = meta.name;
        b.title = meta.desc;
      }
    });

    this.drawer.querySelectorAll<HTMLButtonElement>('[data-people]').forEach((b) => {
      const count = b.dataset.people ?? '0';
      b.textContent = count === '0' ? t.peopleUnlimited : `${count}${t.peopleUnit}`;
    });

    if (this.mode === 'idle') {
      this.statusText.textContent = t.statusReady;
    }
  }

  private localizeStatus(frame: TrackingFrame): string {
    const t = this.t;
    if (frame.source === 'demo') {
      if (this.mode === 'idle') return t.idleStatus;
      return this.demo.isAutoWave() ? t.demoStatusAuto : t.demoStatusManual;
    }
    if (!this.vision.isReady()) return frame.status;
    const framingTag =
      frame.framing === 'seated'
        ? t.framingSeated
        : frame.framing === 'standing'
          ? t.framingStanding
          : frame.framing === 'hands-only'
            ? t.framingHandsOnly
            : '';
    const prefix = framingTag ? `${framingTag} · ` : '';
    const effectivePeople =
      frame.persons.length > 0
        ? Math.max(frame.persons.length, Math.ceil(frame.hands.length / 2))
        : Math.ceil(frame.hands.length / 2);
    if (effectivePeople > 0) {
      return `${prefix}${t.visionTrackingPeople(effectivePeople, frame.hands.length)}`;
    }
    if (frame.hands.length > 0) {
      return `${prefix}${t.visionTrackingHands(frame.hands.length)}`;
    }
    return t.visionPromptRaise;
  }

  private bindEvents(): void {
    window.addEventListener('resize', () => this.handleResize());
    window.addEventListener('beforeinstallprompt', (ev) => {
      ev.preventDefault();
      this.deferredInstallPrompt = ev as Event & {
        prompt: () => Promise<void>;
        userChoice: Promise<{ outcome: string }>;
      };
      const installBtn = document.getElementById('btn-mobile-install');
      if (installBtn) installBtn.style.display = 'inline-flex';
    });

    for (const id of ['btn-mobile-overlay', 'btn-mobile-drawer']) {
      document.getElementById(id)?.addEventListener('click', () => void this.openMobileModal());
    }
    document.getElementById('btn-mobile-close')?.addEventListener('click', () => {
      document.getElementById('mobile-modal-backdrop')?.classList.remove('open');
    });
    document.getElementById('mobile-modal-backdrop')?.addEventListener('click', (ev) => {
      if (ev.target === ev.currentTarget) {
        (ev.currentTarget as HTMLElement).classList.remove('open');
      }
    });
    document.getElementById('btn-mobile-copy')?.addEventListener('click', () => {
      const url = this.resolvedMobileUrl || window.location.href;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard
          .writeText(url)
          .then(() => this.showToast(this.t.mobileCopiedToast))
          .catch(() => this.showToast(url));
      } else {
        this.showToast(url);
      }
    });
    document.getElementById('btn-mobile-install')?.addEventListener('click', () => {
      if (!this.deferredInstallPrompt) return;
      void this.deferredInstallPrompt.prompt().then(async () => {
        const res = await this.deferredInstallPrompt?.userChoice;
        if (res?.outcome === 'accepted') {
          this.showToast(this.t.mobileInstalledToast);
        }
        this.deferredInstallPrompt = null;
        const installBtn = document.getElementById('btn-mobile-install');
        if (installBtn) installBtn.style.display = 'none';
      });
    });

    for (const id of ['btn-lang-overlay', 'btn-lang-dock', 'btn-lang-drawer']) {
      document.getElementById(id)?.addEventListener('click', () => this.toggleLocale());
    }

    document.getElementById('btn-start-camera')?.addEventListener('click', () => {
      this.sound.unlock();
      void this.startCameraMode();
    });

    document.getElementById('btn-start-demo')?.addEventListener('click', () => {
      this.sound.unlock();
      this.startDemoMode();
    });

    for (const id of ['btn-start-video', 'btn-import-dock', 'btn-video-reimport']) {
      document.getElementById(id)?.addEventListener('click', () => {
        this.sound.unlock();
        this.videoFileInput.value = '';
        this.videoFileInput.click();
      });
    }

    this.videoFileInput.addEventListener('change', () => {
      const file = this.videoFileInput.files?.[0];
      if (file) {
        void this.startVideoFileMode(file);
      }
    });

    document.getElementById('btn-video-play')?.addEventListener('click', () => {
      if (this.mode !== 'video') return;
      if (this.video.paused) {
        void this.video.play();
      } else {
        this.video.pause();
      }
      const playBtn = document.getElementById('btn-video-play');
      if (playBtn) playBtn.textContent = this.video.paused ? this.t.videoPlay : this.t.videoPause;
    });

    document.getElementById('btn-video-mute')?.addEventListener('click', () => {
      if (this.mode !== 'video') return;
      this.video.muted = !this.video.muted;
      const muteBtn = document.getElementById('btn-video-mute');
      if (muteBtn) muteBtn.textContent = this.video.muted ? this.t.videoMute : this.t.videoUnmute;
    });

    document.getElementById('btn-video-export')?.addEventListener('click', () => {
      this.toggleExportImportedVideo();
    });

    this.video.addEventListener('ended', () => {
      if (this.exportingVideo && this.recorder.isRecording()) {
        this.recorder.stop();
        this.exportingVideo = false;
        this.video.loop = true;
        void this.video.play().catch(() => {});
        const exportBtn = document.getElementById('btn-video-export');
        if (exportBtn) {
          exportBtn.classList.remove('recording');
          exportBtn.textContent = this.t.videoExportBtn;
        }
        this.showToast(this.t.videoExportDoneToast);
      }
    });

    document.getElementById('btn-video-cam')?.addEventListener('click', () => {
      void this.startCameraMode();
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
        this.showToast(this.t.toastCountdownStarted);
      } else if (this.sim.mode === 'countdown') {
        this.setSimulationMode('celebration');
        this.showToast(this.t.toastJumpCelebration);
      } else {
        this.setSimulationMode('auto');
        this.showToast(this.t.toastRestoreLive);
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
      this.showToast(ok ? this.t.toastSnapOk : this.t.toastSnapFail);
    });

    document.getElementById('btn-record')?.addEventListener('click', (ev) => {
      const btn = ev.currentTarget as HTMLButtonElement;
      void this.handleToggleLiveRecord(btn);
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

    this.drawer.querySelectorAll<HTMLButtonElement>('[data-framing]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.settings.framingMode = btn.dataset.framing as AppSettings['framingMode'];
        saveSettings(this.settings);
        this.syncUiFromSettings();
      });
    });

    this.drawer.querySelectorAll<HTMLButtonElement>('[data-device]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = btn.dataset.device as AppSettings['deviceProfile'];
        if (!mode || this.settings.deviceProfile === mode) return;
        this.settings.deviceProfile = mode;
        const preset = this.getActiveDevicePreset();
        this.autoLowFx = this.settings.perfMode === 'auto' ? preset.defaultLowFx : this.settings.perfMode === 'eco';
        saveSettings(this.settings);
        this.applyPerfBudget();
        this.handleResize();
        this.syncUiFromSettings();
        this.showToast(this.t.toastSwitchDevice(mode));
      });
    });

    this.drawer.querySelectorAll<HTMLButtonElement>('[data-perf]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = btn.dataset.perf as AppSettings['perfMode'];
        this.settings.perfMode = mode;
        this.autoLowFx = mode === 'eco';
        saveSettings(this.settings);
        this.applyPerfBudget();
        this.handleResize();
        this.syncUiFromSettings();
      });
    });

    this.drawer.querySelectorAll<HTMLButtonElement>('[data-engine]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = btn.dataset.engine as TrackingEngineMode;
        if (!mode || this.settings.engineMode === mode) return;
        this.settings.engineMode = mode;
        saveSettings(this.settings);
        this.vision.resetTrackingState(true);
        this.renderer.resetStickers();
        this.resetDebugStats();
        this.syncUiFromSettings();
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
        // 切换字体后立即清空离屏精灵缓存，并主动触发 WebFont 加载完成后再次刷新
        this.particles.clearSpriteCache();
        const preset = getFontById(id);
        if (document.fonts && document.fonts.load) {
          void document.fonts.load(`${preset.weight} 64px ${preset.family}`).then(() => {
            this.particles.clearSpriteCache();
          }).catch(() => {});
        }
        this.showToast(`${this.t.fonts[id] ?? preset.name}`);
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
        const preset = this.getActiveDevicePreset();
        if (this.mode === 'camera' || this.mode === 'video') {
          this.showToast(this.t.toastSwitchPeople(count));
          void this.vision.init(
            count,
            (msg) => {
              this.statusText.textContent = msg;
            },
            {
              loadingWasm: this.t.visionLoadingWasm,
              loadingPose: this.t.visionLoadingPose,
              loadingHand: this.t.visionLoadingHand,
              ready: this.t.visionReady,
              failedPrefix: this.t.visionFailedPrefix,
            },
            this.mode === 'video' ? true : preset.enableOnnx,
          );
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
      const valEl = document.getElementById('val-sticker-size');
      if (valEl) valEl.textContent = `${Math.round(this.settings.stickerScale * 100)}%`;
      saveSettings(this.settings);
    });

    document.getElementById('btn-mapping')?.addEventListener('click', () => {
      const cur = this.settings.mappingMode;
      if (cur === 'near-202-6') {
        this.settings.mappingMode = 'left6-right7';
        this.showToast(this.t.toastMapLeft6);
      } else if (cur === 'left6-right7') {
        this.settings.mappingMode = 'left7-right6';
        this.showToast(this.t.toastMapLeft7);
      } else {
        this.settings.mappingMode = 'near-202-6';
        this.showToast(this.t.toastMapNear202);
      }
      saveSettings(this.settings);
      this.syncUiFromSettings();
    });

    document.getElementById('btn-year-pos')?.addEventListener('click', () => {
      const cur = this.settings.yearPlacement;
      if (cur === 'left' || cur === 'left-mid') {
        this.settings.yearPlacement = 'left-bottom';
      } else if (cur === 'left-bottom') {
        this.settings.yearPlacement = 'right-mid';
      } else {
        this.settings.yearPlacement = 'left-mid';
      }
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
      this.showToast(this.t.toastScoreCleared);
    });

    // 键盘快捷键
    window.addEventListener('keydown', (ev) => {
      if (ev.target instanceof HTMLInputElement || ev.target instanceof HTMLTextAreaElement) return;
      const key = ev.key.toLowerCase();
      if (key === 'h') {
        this.toggleHideUi(!this.settings.hideUi);
      } else if (key === 'l') {
        this.toggleLocale();
      } else if (key === 'c') {
        this.setSimulationMode('countdown');
        this.showToast(this.t.toastCountdownStarted);
      } else if (key === 'n') {
        this.setSimulationMode('celebration');
        this.showToast(this.t.toastJumpCelebration);
      } else if (key === 's') {
        captureCanvasPhoto(this.canvas, '67-2027');
        this.flashAlpha = 0.72;
        this.showToast(this.t.toastSnapOk);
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
      this.startError.textContent = this.t.noCameraSupport;
      this.startError.classList.add('visible');
      return;
    }

    try {
      this.releaseVideoSource();
      this.vision.resetTrackingState(true);
      this.renderer.resetStickers();
      this.resetDebugStats();
      if (this.savedMirrorBeforeVideo !== null) {
        this.settings.mirror = this.savedMirrorBeforeVideo;
        this.savedMirrorBeforeVideo = null;
        this.syncUiFromSettings();
      }
      this.statusText.textContent = this.t.requestingCamera;
      const preset = this.getActiveDevicePreset();
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: 'user',
          width: { ideal: preset.cameraWidth },
          height: { ideal: preset.cameraHeight },
          frameRate: { ideal: preset.cameraFpsIdeal, max: preset.cameraFpsMax },
        },
      });
      this.mediaStream = stream;
      this.video.loop = false;
      this.video.muted = true;
      this.video.srcObject = stream;
      await this.video.play();

      this.mode = 'camera';
      this.autoLowFx = this.settings.perfMode === 'auto' ? preset.defaultLowFx : this.settings.perfMode === 'eco';
      this.vision.resetTrackingState();
      this.renderer.resetStickers();
      this.resetDebugStats();
      this.applyPerfBudget();
      this.handleResize();
      this.startOverlay.classList.add('hidden');
      this.demoPad.classList.remove('visible');
      this.videoPad.classList.remove('visible');
      this.statusDot.className = 'status-dot live';

      await this.vision.init(
        this.settings.maxPeople,
        (msg) => {
          this.statusText.textContent = msg;
        },
        {
          loadingWasm: this.t.visionLoadingWasm,
          loadingPose: this.t.visionLoadingPose,
          loadingHand: this.t.visionLoadingHand,
          ready: this.t.visionReady,
          failedPrefix: this.t.visionFailedPrefix,
        },
        preset.enableOnnx,
      );
      this.showToast(this.t.cameraReadyToast);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.startError.textContent = `${this.t.cameraFailedPrefix}${msg}${this.t.cameraFailedSuffix}`;
      this.startError.classList.add('visible');
      this.statusText.textContent = this.t.cameraNotStarted;
    }
  }

  private async startVideoFileMode(file: File): Promise<void> {
    this.startError.classList.remove('visible');
    try {
      this.releaseVideoSource();
      this.vision.resetTrackingState(true);
      this.renderer.resetStickers();
      this.resetDebugStats();
      const url = URL.createObjectURL(file);
      this.importedVideoUrl = url;

      this.video.srcObject = null;
      this.video.src = url;
      this.video.loop = true;
      this.video.muted = true;
      this.video.playsInline = true;
      await this.video.play();

      // 导入的成片视频默认关闭镜像，保留原画面左右方向
      if (this.savedMirrorBeforeVideo === null) {
        this.savedMirrorBeforeVideo = this.settings.mirror;
      }
      this.settings.mirror = false;

      this.mode = 'video';
      this.vision.resetTrackingState();
      this.renderer.resetStickers();
      this.resetDebugStats();
      this.applyPerfBudget();
      this.handleResize();
      this.startOverlay.classList.add('hidden');
      this.demoPad.classList.remove('visible');
      this.videoPad.classList.add('visible');
      this.statusDot.className = 'status-dot live';
      this.syncUiFromSettings();

      const playBtn = document.getElementById('btn-video-play');
      const muteBtn = document.getElementById('btn-video-mute');
      if (playBtn) playBtn.textContent = this.t.videoPause;
      if (muteBtn) muteBtn.textContent = this.t.videoMute;

      await this.vision.init(
        this.settings.maxPeople,
        (msg) => {
          this.statusText.textContent = msg;
        },
        {
          loadingWasm: this.t.visionLoadingWasm,
          loadingPose: this.t.visionLoadingPose,
          loadingHand: this.t.visionLoadingHand,
          ready: this.t.visionReady,
          failedPrefix: this.t.visionFailedPrefix,
        },
      );
      this.showToast(this.t.videoLoadedToast);
    } catch {
      this.showToast(this.t.videoLoadFailToast);
      this.startError.textContent = this.t.videoLoadFailToast;
      this.startError.classList.add('visible');
    }
  }

  private startDemoMode(): void {
    this.releaseVideoSource();
    if (this.savedMirrorBeforeVideo !== null) {
      this.settings.mirror = this.savedMirrorBeforeVideo;
      this.savedMirrorBeforeVideo = null;
      this.syncUiFromSettings();
    }
    this.mode = 'demo';
    this.demo.setAutoWave(true);
    this.startOverlay.classList.add('hidden');
    this.demoPad.classList.add('visible');
    this.videoPad.classList.remove('visible');
    this.statusDot.className = 'status-dot demo';
    this.updateDemoToggleLabel();
    this.showToast(this.t.demoEnteredToast);
  }

  private releaseVideoSource(): void {
    if (this.mediaStream) {
      for (const track of this.mediaStream.getTracks()) track.stop();
      this.mediaStream = null;
    }
    if (this.importedVideoUrl) {
      this.video.pause();
      this.video.removeAttribute('src');
      this.video.load();
      URL.revokeObjectURL(this.importedVideoUrl);
      this.importedVideoUrl = null;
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

  private async openMobileModal(): Promise<void> {
    const backdrop = document.getElementById('mobile-modal-backdrop');
    const urlEl = document.getElementById('mobile-url-text');
    const localTip = document.getElementById('mobile-tip-local');
    const installBtn = document.getElementById('btn-mobile-install');
    if (installBtn) {
      installBtn.style.display = this.deferredInstallPrompt ? 'inline-flex' : 'none';
    }

    let targetUrl = window.location.href;
    let showLocalHint =
      window.location.hostname === '127.0.0.1' || window.location.hostname === 'localhost';

    try {
      const res = await fetch('./api/launch-info', { cache: 'no-store' });
      if (res.ok) {
        const info = (await res.json()) as { mobileUrl?: string; lanIp?: string };
        if (info.mobileUrl) {
          targetUrl = info.mobileUrl;
          showLocalHint = info.lanIp === '127.0.0.1';
        }
      }
    } catch {
      // 非一键启动器环境（如 GitHub Pages）直接使用当前页面 URL
    }

    this.resolvedMobileUrl = targetUrl;
    if (urlEl) urlEl.textContent = targetUrl;
    if (localTip) localTip.style.display = showLocalHint ? 'block' : 'none';
    backdrop?.classList.add('open');
  }

  private seekVideoTo(video: HTMLVideoElement, targetTimeSec: number): Promise<void> {
    const safeTime = Math.max(0, Math.min(Math.max(0, (video.duration || 0) - 0.01), targetTimeSec));
    if (Math.abs(video.currentTime - safeTime) < 0.008 && video.readyState >= 2) {
      return Promise.resolve();
    }
    return new Promise((resolve) => {
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        window.clearTimeout(timer);
        video.removeEventListener('seeked', onSeeked);
        resolve();
      };
      const onSeeked = () => {
        requestAnimationFrame(() => done());
      };
      const timer = window.setTimeout(done, 450);
      video.addEventListener('seeked', onSeeked, { once: true });
      try {
        video.currentTime = safeTime;
      } catch {
        done();
      }
    });
  }

  private getOrCreateVideoAudioTracks(): MediaStreamTrack[] {
    // 优先使用原生 video.captureStream() 获取音轨（无侵入）
    try {
      const vWithCapture = this.video as HTMLVideoElement & {
        captureStream?: () => MediaStream;
        mozCaptureStream?: () => MediaStream;
      };
      const vStream = vWithCapture.captureStream?.() ?? vWithCapture.mozCaptureStream?.();
      const tracks = vStream?.getAudioTracks() ?? [];
      if (tracks.length > 0) return tracks;
    } catch {
      // 忽略并走 Web Audio 兜底
    }

    // 兜底：通过复用的 Web Audio 节点捕获原视频高保真音频
    try {
      const AudioCtx =
        window.AudioContext ||
        (window as Window & { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return [];
      if (!this.exportMediaAudioCtx) {
        this.exportMediaAudioCtx = new AudioCtx();
      }
      if (this.exportMediaAudioCtx.state === 'suspended') {
        void this.exportMediaAudioCtx.resume().catch(() => {});
      }
      if (!this.exportMediaSource) {
        this.exportMediaSource = this.exportMediaAudioCtx.createMediaElementSource(this.video);
        this.exportAudioDest = this.exportMediaAudioCtx.createMediaStreamDestination();
        this.exportMediaSource.connect(this.exportAudioDest);
        this.exportMediaSource.connect(this.exportMediaAudioCtx.destination);
      }
      return this.exportAudioDest?.stream.getAudioTracks() ?? [];
    } catch {
      return [];
    }
  }

  private cloneTrackingFrame(frame: TrackingFrame): TrackingFrame {
    return {
      source: frame.source,
      timestamp: frame.timestamp,
      fps: frame.fps,
      status: frame.status,
      framing: frame.framing,
      persons: frame.persons.map((p) => ({
        ...p,
        landmarks: p.landmarks.map((pt) => ({ x: pt.x, y: pt.y })),
        nose: p.nose ? { ...p.nose } : undefined,
        leftWrist: p.leftWrist ? { ...p.leftWrist } : undefined,
        rightWrist: p.rightWrist ? { ...p.rightWrist } : undefined,
        leftShoulder: p.leftShoulder ? { ...p.leftShoulder } : undefined,
        rightShoulder: p.rightShoulder ? { ...p.rightShoulder } : undefined,
        leftElbow: p.leftElbow ? { ...p.leftElbow } : undefined,
        rightElbow: p.rightElbow ? { ...p.rightElbow } : undefined,
      })),
      hands: frame.hands.map((h) => ({
        ...h,
        anchor: { x: h.anchor.x, y: h.anchor.y },
        wrist: { x: h.wrist.x, y: h.wrist.y },
        landmarks: h.landmarks ? h.landmarks.map((pt) => ({ x: pt.x, y: pt.y })) : undefined,
      })),
    };
  }

  private restoreAfterExport(exportBtn: HTMLElement | null, prevMuted: boolean, prevTime: number): void {
    this.exportingVideo = false;
    this.exportPhase = 'idle';
    this.video.loop = true;
    this.video.muted = prevMuted;
    try {
      this.video.currentTime = prevTime;
    } catch {
      // 忽略恢复 seek 失败
    }
    if (exportBtn) {
      exportBtn.classList.remove('recording');
      exportBtn.textContent = this.t.videoExportBtn;
    }
    this.stage.dataset.debugReport = JSON.stringify(this.buildDebugReport());
    void this.video.play().catch(() => {});
  }

  private toggleExportImportedVideo(): void {
    if (this.mode !== 'video') return;
    if (!CanvasRecorder.isSupported()) {
      this.showToast(this.t.toastRecUnsupported);
      return;
    }

    const exportBtn = document.getElementById('btn-video-export');
    if (this.exportPhase !== 'idle') {
      // 取消正在进行的分析或停止录制
      this.exportAbortToken += 1;
      if (this.recorder.isRecording()) {
        this.recorder.stop();
      } else {
        this.exportingVideo = false;
        this.exportPhase = 'idle';
        this.video.loop = true;
        if (exportBtn) {
          exportBtn.classList.remove('recording');
          exportBtn.textContent = this.t.videoExportBtn;
        }
        void this.video.play().catch(() => {});
      }
      this.showToast(this.t.videoExportDoneToast);
      return;
    }

    void this.runTwoPassVideoExport(exportBtn);
  }

  private async runTwoPassVideoExport(exportBtn: HTMLElement | null): Promise<void> {
    const token = ++this.exportAbortToken;
    const duration = this.video.duration;
    if (!Number.isFinite(duration) || duration <= 0.1) {
      this.showToast(this.t.videoLoadFailToast);
      return;
    }

    const prevMuted = this.video.muted;
    const prevTime = this.video.currentTime;
    const yearIsLeft =
      this.settings.yearPlacement !== 'right' && this.settings.yearPlacement !== 'right-mid';

    this.exportingVideo = true;
    this.exportPhase = 'analyzing';
    this.video.pause();
    this.video.loop = false;
    if (exportBtn) {
      exportBtn.classList.add('recording');
      exportBtn.textContent = `${this.t.videoExportAnalyzingPrefix} 0%`;
    }
    this.showToast(this.t.videoExportStartedToast);

    // ===== Pass 1：离线逐帧全精度预推理（完全消除实时 AI 算力抢占掉帧！）=====
    const stepSec = 1 / 30;
    const maxSteps = Math.min(3600, Math.ceil(duration / stepSec) + 1);
    const cachedFrames: CachedTrackSample[] = [];
    const baseWallMs = performance.now();

    this.vision.resetTrackingState();
    const previewW = window.innerWidth;
    const previewH = window.innerHeight;
    const palette = this.cachedPalette;
    const font = this.cachedFont;

    for (let i = 0; i < maxSteps; i++) {
      if (token !== this.exportAbortToken) {
        this.restoreAfterExport(exportBtn, prevMuted, prevTime);
        return;
      }
      const tSec = Math.min(duration, i * stepSec);
      await this.seekVideoTo(this.video, tSec);
      if (token !== this.exportAbortToken) {
        this.restoreAfterExport(exportBtn, prevMuted, prevTime);
        return;
      }
      const virtMs = baseWallMs + Math.round(tSec * 1000);
      await this.vision.awaitOnnxForOffline(this.video, virtMs, this.settings.mirror);
      const tracked = this.vision.detect(this.video, virtMs, {
        maxPeople: this.settings.maxPeople,
        mirror: this.settings.mirror,
        mappingMode: this.settings.mappingMode,
        yearIsLeft,
        framingMode: this.settings.framingMode,
        priority: 'quality',
        forceInfer: true,
        forcedDtSec: stepSec,
        engineMode: this.settings.engineMode,
        showSkeleton: this.settings.showSkeleton,
      });
      cachedFrames.push({ timeSec: tSec, frame: this.cloneTrackingFrame(tracked) });

      // 刷新分析进度与预览画面
      if (i % 2 === 0 || i === maxSteps - 1) {
        const pct = Math.min(50, Math.round(((i + 1) / maxSteps) * 50));
        if (exportBtn) {
          exportBtn.textContent = `${this.t.videoExportAnalyzingPrefix} ${pct}%`;
        }
        const clockSnap = computeClockSnapshot(Date.now(), this.sim);
        this.renderer.render({
          ctx: this.ctx,
          width: previewW,
          height: previewH,
          video: this.video,
          frame: tracked,
          wave: this.waveDetector.update([], virtMs, clockSnap.phase === 'celebration'),
          clock: clockSnap,
          settings: this.settings,
          palette,
          font,
          particles: this.particles,
          nowMs: virtMs,
          dt: stepSec,
          flashAlpha: 0,
          shakeAmount: 0,
          beatPulse: 0,
          bannerAlpha: 0,
          t: this.t,
          lowFx: false,
          videoPadScale: 0.94,
        });
      }
      if (tSec >= duration - 0.005) break;
    }

    if (token !== this.exportAbortToken || cachedFrames.length === 0) {
      this.restoreAfterExport(exportBtn, prevMuted, prevTime);
      return;
    }

    // ===== Pass 2：零 AI 负担 60 FPS 原生分辨率满帧高清录制 =====
    this.exportPhase = 'recording';
    const { width: expW, height: expH, videoBitsPerSecond } = computeExportCanvasSize(
      this.video.videoWidth,
      this.video.videoHeight,
    );
    const exportCanvas = document.createElement('canvas');
    exportCanvas.width = expW;
    exportCanvas.height = expH;
    const exportCtx = exportCanvas.getContext('2d', { alpha: false });
    if (!exportCtx) {
      this.restoreAfterExport(exportBtn, prevMuted, prevTime);
      return;
    }

    const expRenderer = new SceneRenderer();
    const expParticles = new ParticleSystem();
    const expWaveDetector = new WaveDetector();
    expParticles.setBudget(240, 280);

    let renderedFrames = 0;
    const recStartWallMs = performance.now();
    const audioTracks = this.getOrCreateVideoAudioTracks();
    const padScale = 0.94;
    const expVRect = computeVideoRect(expW, expH, this.video.videoWidth, this.video.videoHeight, padScale);

    const onStopped = (_url: string, _ext: string, info: {
      mimeType: string;
      ext: string;
      sizeBytes: number;
      width: number;
      height: number;
      videoBitsPerSecond: number;
      fps: number;
    }) => {
      const elapsedSec = Math.max(0.1, (performance.now() - recStartWallMs) / 1000);
      this.dbgLastExport = {
        width: info.width,
        height: info.height,
        videoBitsPerSecond: info.videoBitsPerSecond,
        mimeType: info.mimeType,
        ext: info.ext,
        sizeBytes: info.sizeBytes,
        targetFps: info.fps,
        analyzedFrames: cachedFrames.length,
        renderedFrames,
        avgExportFps: Number((renderedFrames / elapsedSec).toFixed(1)),
      };
      this.restoreAfterExport(exportBtn, prevMuted, prevTime);
      this.showToast(this.t.videoExportDoneToast);
    };

    const ok = this.recorder.start(
      exportCanvas,
      onStopped,
      this.video,
      '67-2027-hd',
      {
        fps: 60,
        videoBitsPerSecond,
        audioBitsPerSecond: 192_000,
        extraAudioTracks: audioTracks,
      },
    );
    if (!ok) {
      this.restoreAfterExport(exportBtn, prevMuted, prevTime);
      return;
    }

    await this.seekVideoTo(this.video, 0);
    // 先尝试保留原声播放；若自动播放策略阻拦则回退静音重试
    try {
      this.video.muted = false;
      await this.video.play();
    } catch {
      this.video.muted = true;
      await this.video.play().catch(() => {});
    }

    let lastRenderMs = performance.now();
    const renderExportTick = (nowMs: number) => {
      if (token !== this.exportAbortToken || !this.recorder.isRecording()) return;
      const dt = Math.min(0.05, Math.max(0.004, (nowMs - lastRenderMs) / 1000));
      lastRenderMs = nowMs;

      const curTime = this.video.currentTime;
      const frame = interpolateTrackingFrames(cachedFrames, curTime);
      const clock = computeClockSnapshot(Date.now(), this.sim);
      const wave = expWaveDetector.update(frame.hands, nowMs, clock.phase === 'celebration');

      if (wave.emitLeft > 0) {
        expParticles.emitSideSnow('left', wave.emitLeft, expW, expH, wave.intensity, palette, clock.phase === 'celebration');
      }
      if (wave.emitRight > 0) {
        expParticles.emitSideSnow('right', wave.emitRight, expW, expH, wave.intensity, palette, clock.phase === 'celebration');
      }
      expParticles.updateTrails(frame.hands, expVRect, nowMs, this.settings.showTrails);
      expParticles.step(dt, expW, expH, nowMs / 1000);

      expRenderer.render({
        ctx: exportCtx,
        width: expW,
        height: expH,
        video: this.video,
        frame,
        wave,
        clock,
        settings: this.settings,
        palette,
        font,
        particles: expParticles,
        nowMs,
        dt,
        flashAlpha: 0,
        shakeAmount: 0,
        beatPulse: 0,
        bannerAlpha: clock.phase === 'celebration' ? 0.9 : 0,
        t: this.t,
        lowFx: false,
        videoPadScale: padScale,
      });

      // 将高清导出画面等比同步回预览画布，让用户实时看到丝滑成片
      this.ctx.save();
      this.ctx.fillStyle = '#06060b';
      this.ctx.fillRect(0, 0, previewW, previewH);
      const fit = computeVideoRect(previewW, previewH, expW, expH, 0.96);
      this.ctx.drawImage(exportCanvas, fit.dx, fit.dy, fit.dw, fit.dh);
      this.ctx.restore();

      renderedFrames += 1;
      const pct = Math.min(99, 50 + Math.round((curTime / duration) * 50));
      if (exportBtn) {
        exportBtn.textContent = `${this.t.videoExportRecordingPrefix} ${pct}%`;
      }

      if (this.video.ended || curTime >= duration - 0.04) {
        this.recorder.stop();
        return;
      }
      requestAnimationFrame(renderExportTick);
    };
    requestAnimationFrame(renderExportTick);
  }

  private toggleHideUi(hide: boolean): void {
    this.settings.hideUi = hide;
    this.stage.classList.toggle('ui-hidden', hide);
    if (hide) {
      this.drawer.classList.remove('open');
      this.showToast(this.t.toastHiddenUi);
    }
  }

  private updateDemoToggleLabel(): void {
    const btn = document.getElementById('btn-demo-toggle-auto');
    if (btn) btn.textContent = this.demo.isAutoWave() ? this.t.demoAutoOn : this.t.demoAutoOff;
  }

  private showToast(msg: string): void {
    this.toast.textContent = msg;
    this.toast.classList.add('visible');
    window.clearTimeout(this.toastTimer);
    this.toastTimer = window.setTimeout(() => {
      this.toast.classList.remove('visible');
    }, 2400);
  }

  private isLowFxActive(): boolean {
    // 实录视频 / 导出成片模式：优先保证最高画质
    if (this.mode === 'video' || this.exportingVideo) return false;
    if (this.settings.perfMode === 'eco') return true;
    if (this.settings.perfMode === 'high') return false;
    return this.autoLowFx || this.getActiveDevicePreset().defaultLowFx;
  }

  private applyPerfBudget(): void {
    const low = this.isLowFxActive();
    const preset = this.getActiveDevicePreset();
    if (this.settings.perfMode === 'high') {
      this.particles.setBudget(160, 340);
    } else if (low) {
      this.particles.setBudget(Math.min(72, preset.snowBudget), Math.min(150, preset.sparkBudget));
    } else {
      this.particles.setBudget(preset.snowBudget, preset.sparkBudget);
    }
  }

  private syncUiFromSettings(): void {
    const palette = resolvePalette(
      this.settings.themeId,
      this.settings.useCustomColors,
      this.settings.customPrimary,
      this.settings.customSecondary,
    );
    const prevFontId = this.cachedFont.id;
    this.cachedPalette = palette;
    this.cachedFont = getFontById(this.settings.fontId);
    if (prevFontId !== this.cachedFont.id) {
      this.particles.clearSpriteCache();
    }
    document.documentElement.style.setProperty('--primary', palette.primary);
    document.documentElement.style.setProperty('--secondary', palette.secondary);
    document.documentElement.style.setProperty('--accent', palette.accent);

    this.drawer.querySelectorAll<HTMLButtonElement>('[data-framing]').forEach((b) => {
      b.classList.toggle('active', b.dataset.framing === this.settings.framingMode);
    });
    this.drawer.querySelectorAll<HTMLButtonElement>('[data-device]').forEach((b) => {
      b.classList.toggle('active', b.dataset.device === this.settings.deviceProfile);
    });
    this.drawer.querySelectorAll<HTMLButtonElement>('[data-perf]').forEach((b) => {
      b.classList.toggle('active', b.dataset.perf === this.settings.perfMode);
    });
    this.drawer.querySelectorAll<HTMLButtonElement>('[data-engine]').forEach((b) => {
      b.classList.toggle('active', b.dataset.engine === this.settings.engineMode);
    });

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
    const valScale = document.getElementById('val-sticker-size');
    if (valScale) valScale.textContent = `${Math.round(this.settings.stickerScale * 100)}%`;

    const mapBtn = document.getElementById('btn-mapping');
    if (mapBtn) {
      mapBtn.textContent =
        this.settings.mappingMode === 'near-202-6'
          ? this.t.mapNear202
          : this.settings.mappingMode === 'left6-right7'
            ? this.t.mapLeft6Right7
            : this.t.mapLeft7Right6;
    }

    const yearPosBtn = document.getElementById('btn-year-pos');
    if (yearPosBtn) {
      const p = this.settings.yearPlacement;
      yearPosBtn.textContent =
        p === 'left-bottom'
          ? this.t.posLeftBottom
          : p === 'right' || p === 'right-mid'
            ? this.t.posRight
            : this.t.posLeft;
    }

    document.getElementById('tog-mirror')?.classList.toggle('on', this.settings.mirror);
    document.getElementById('tog-skeleton')?.classList.toggle('on', this.settings.showSkeleton);
    document.getElementById('tog-trails')?.classList.toggle('on', this.settings.showTrails);
    document.getElementById('tog-rhythm')?.classList.toggle('on', this.settings.showRhythmHud);

    const soundBtn = document.getElementById('btn-sound');
    if (soundBtn) {
      soundBtn.textContent = this.settings.soundEnabled ? this.t.dockSoundOn : this.t.dockSoundOff;
      soundBtn.classList.toggle('active', this.settings.soundEnabled);
    }

    const simBtn = document.getElementById('btn-sim-ny');
    if (simBtn) {
      simBtn.textContent =
        this.sim.mode === 'countdown'
          ? this.t.dockSimJump
          : this.sim.mode === 'celebration'
            ? this.t.dockSimReset
            : this.t.dockSimCountdown;
    }
  }

  private handleResize(): void {
    // 策略分离：实录视频/导出优先高画质（最高 2x）；实时摄像头按设备档位分流（桌面 1.5x / 手机 1.0x）
    const isQualityMode = this.mode === 'video' || this.exportingVideo;
    const preset = this.getActiveDevicePreset();
    const maxDpr = isQualityMode
      ? 2
      : this.settings.perfMode === 'eco'
        ? 1
        : this.settings.perfMode === 'high'
          ? 2
          : this.autoLowFx
            ? 1.0
            : preset.maxDpr;
    const dpr = Math.min(maxDpr, window.devicePixelRatio || 1);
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
    if (this.exportPhase !== 'idle') {
      this.lastFrameMs = nowMs;
      return;
    }
    const dt = Math.min(0.05, Math.max(0.004, (nowMs - this.lastFrameMs) / 1000));
    this.lastFrameMs = nowMs;

    const width = window.innerWidth;
    const height = window.innerHeight;
    const palette = this.cachedPalette;
    const font = this.cachedFont;
    const lowFx = this.isLowFxActive();

    // 自动性能调控器：每 1.2 秒评估真实平均帧率，优先保障流畅不掉帧
    const instRenderFps = 1 / dt;
    this.smoothRenderFps = this.smoothRenderFps * 0.9 + Math.min(120, instRenderFps) * 0.1;
    this.perfSampleCount += 1;
    const elapsedPerfMs = nowMs - this.perfSampleStartMs;
    if (elapsedPerfMs >= 1200) {
      const avgFps = (this.perfSampleCount * 1000) / elapsedPerfMs;
      this.perfSampleCount = 0;
      this.perfSampleStartMs = nowMs;
      if (this.settings.perfMode === 'auto' && this.mode !== 'video' && !this.exportingVideo) {
        if (!this.autoLowFx && avgFps < 36) {
          this.autoLowFx = true;
          this.applyPerfBudget();
          this.handleResize();
        } else if (this.autoLowFx && avgFps >= 52) {
          this.autoLowFx = false;
          this.applyPerfBudget();
          this.handleResize();
        }
      }
    }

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
    const yearIsLeft =
      this.settings.yearPlacement !== 'right' && this.settings.yearPlacement !== 'right-mid';

    if (this.mode === 'camera' || this.mode === 'video') {
      const priority = this.mode === 'video' || this.exportingVideo ? 'quality' : 'fps';
      const preset = this.getActiveDevicePreset();
      frame = this.vision.detect(this.video, nowMs, {
        maxPeople: this.settings.maxPeople,
        mirror: this.settings.mirror,
        mappingMode: this.settings.mappingMode,
        yearIsLeft,
        framingMode: this.settings.framingMode,
        minDetectIntervalMs:
          priority === 'quality'
            ? 16
            : preset.profile === 'mobile'
              ? preset.minDetectIntervalMs
              : lowFx
                ? 28
                : preset.minDetectIntervalMs,
        inferMaxDim: priority === 'quality' ? undefined : preset.inferMaxDim,
        enableOnnx: priority === 'quality' ? true : preset.enableOnnx,
        onnxIntervalMs: priority === 'quality' ? 45 : preset.onnxIntervalMs,
        enableRoiRescue: priority === 'quality' ? true : preset.enableRoiRescue,
        engineMode: this.settings.engineMode,
        showSkeleton: this.settings.showSkeleton,
        priority,
      });
    } else if (this.mode === 'demo') {
      frame = this.demo.step(nowMs, this.settings.mappingMode, clock.phase === 'celebration', yearIsLeft);
    } else {
      frame = {
        source: 'demo',
        persons: [],
        hands: [],
        timestamp: nowMs,
        fps: 60,
        status: this.t.idleStatus,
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
      this.showToast(this.t.toastSupernova);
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

    // 4. 更新拖尾（严格对齐视频真实矩形）与粒子物理
    const hasActiveVideo =
      (this.mode === 'camera' || this.mode === 'video') &&
      this.video.readyState >= 2 &&
      this.video.videoWidth > 0;
    const trailRect = hasActiveVideo
      ? computeVideoRect(width, height, this.video.videoWidth, this.video.videoHeight)
      : { dx: 0, dy: 0, dw: width, dh: height };
    this.particles.updateTrails(frame.hands, trailRect, nowMs, this.settings.showTrails);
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
      video: this.mode === 'camera' || this.mode === 'video' ? this.video : null,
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
      t: this.t,
      lowFx,
    });

    // 诊断统计（仅在 camera / video 模式下累计）
    if (this.mode === 'video' || this.mode === 'camera') {
      this.recordDebugFrame(frame);
    }

    // DOM 节流更新：状态文字仅在变化时写 DOM，FPS 每 250ms 刷新一次，消除每帧重排
    if (this.mode !== 'idle') {
      if (this.exportingVideo && this.video.duration > 0) {
        const exportBtn = document.getElementById('btn-video-export');
        if (exportBtn) {
          const pct = Math.min(99, Math.round((this.video.currentTime / this.video.duration) * 100));
          exportBtn.textContent = `${this.t.videoExportingPrefix} ${pct}%`;
        }
      }
      const nextStatus = this.localizeStatus(frame);
      if (nextStatus !== this.lastStatusText) {
        this.lastStatusText = nextStatus;
        this.statusText.textContent = nextStatus;
      }
      if (nowMs - this.lastFpsUpdateMs >= 250) {
        this.lastFpsUpdateMs = nowMs;
        this.fpsBadge.textContent = `${Math.round(this.smoothRenderFps)} FPS`;
        if (this.mode === 'video' || this.mode === 'camera') {
          this.stage.dataset.debugReport = JSON.stringify(this.buildDebugReport());
        }
      }
    }
  };

  private resetDebugStats(): void {
    this.dbgFrames = 0;
    this.dbgFramesWithHands = 0;
    this.dbgFramesWith2PlusHands = 0;
    this.dbgFramesWith6Hands = 0;
    this.dbgSinglePersonOver2Frames = 0;
    this.dbgCrossPersonOrderViolations = 0;
    this.dbgSameLabelPerPersonViolations = 0;
    this.dbgIdChurnCount = 0;
    this.dbgLastSingleHandIds = '';
    this.dbgLastSinglePersonId = null;
    this.dbgMaxPeople = 0;
    this.dbgMaxHands = 0;
    this.dbgLastStatus = '';
    this.dbgLastFraming = '';
    this.dbgPrevAnchors.clear();
    this.dbgPrevDeltas.clear();
    this.dbgHandLifetimes.clear();
    this.dbgGhostBurstCount = 0;
    this.dbgLowSpeedJitterSum = 0;
    this.dbgLowSpeedJitterCount = 0;
    this.dbgHighSpeedJitterSum = 0;
    this.dbgHighSpeedJitterCount = 0;
  }

  private recordDebugFrame(frame: TrackingFrame): void {
    if (this.mode !== 'demo' && !this.vision.isReady()) return;
    this.dbgFrames += 1;
    const hCount = frame.hands.length;
    const uniquePeople = new Set<number>();
    for (const p of frame.persons) uniquePeople.add(p.personIndex);
    for (const h of frame.hands) uniquePeople.add(h.personIndex);
    const pCount = uniquePeople.size;

    if (pCount > this.dbgMaxPeople) this.dbgMaxPeople = pCount;
    if (hCount > this.dbgMaxHands) this.dbgMaxHands = hCount;
    if (hCount > 0) this.dbgFramesWithHands += 1;
    if (hCount >= 2) this.dbgFramesWith2PlusHands += 1;
    if (hCount >= 6) this.dbgFramesWith6Hands += 1;
    this.dbgLastStatus = frame.status;
    this.dbgLastFraming = frame.framing ?? '';

    // 统计低速微颤均值、高速二阶折返抖动均值与短命幽灵闪现次数（<=2 帧即消失）
    const seenIdsNow = new Set<string>();
    for (const h of frame.hands) {
      seenIdsNow.add(h.id);
      this.dbgHandLifetimes.set(h.id, (this.dbgHandLifetimes.get(h.id) ?? 0) + 1);
      const prevPt = this.dbgPrevAnchors.get(h.id);
      const spd = Math.hypot(h.vx ?? 0, h.vy);
      if (prevPt && Number.isFinite(h.anchor.x) && Number.isFinite(h.anchor.y)) {
        const dx = h.anchor.x - prevPt.x;
        const dy = h.anchor.y - prevPt.y;
        const d = Math.hypot(dx, dy);
        if (spd < 0.45 && d < 0.15) {
          this.dbgLowSpeedJitterSum += d;
          this.dbgLowSpeedJitterCount += 1;
        }
        const prevDelta = this.dbgPrevDeltas.get(h.id);
        if (spd >= 0.75 && prevDelta && d < 0.2) {
          const reversalY = prevDelta.dy * dy < 0;
          const jerking = Math.abs(dy - prevDelta.dy);
          if (reversalY || jerking > 0.025) {
            this.dbgHighSpeedJitterSum += jerking;
            this.dbgHighSpeedJitterCount += 1;
          }
        }
        this.dbgPrevDeltas.set(h.id, { dx, dy });
      }
      this.dbgPrevAnchors.set(h.id, { x: h.anchor.x, y: h.anchor.y });
    }
    for (const k of [...this.dbgPrevAnchors.keys()]) {
      if (!seenIdsNow.has(k)) {
        const life = this.dbgHandLifetimes.get(k) ?? 0;
        if (life > 0 && life <= 2) {
          this.dbgGhostBurstCount += 1;
        }
        this.dbgPrevAnchors.delete(k);
        this.dbgPrevDeltas.delete(k);
        this.dbgHandLifetimes.delete(k);
      }
    }

    if (pCount <= 1) {
      if (hCount > 2) this.dbgSinglePersonOver2Frames += 1;
      if (hCount > 0) {
        const sortedIds = frame.hands.map((h) => h.id).sort().join(',');
        const curPid = frame.persons[0]?.personIndex ?? frame.hands[0]?.personIndex ?? null;
        if (this.dbgLastSinglePersonId !== null && curPid !== null && curPid !== this.dbgLastSinglePersonId) {
          this.dbgIdChurnCount += 1;
        }
        const hasUnexpectedId = frame.hands.some((h) => h.id !== `p${h.personIndex}-Left` && h.id !== `p${h.personIndex}-Right`);
        if (hasUnexpectedId) this.dbgIdChurnCount += 1;
        this.dbgLastSingleHandIds = sortedIds;
        this.dbgLastSinglePersonId = curPid;
      }
    } else {
      // 多人防串手检查：1) 同一人是否出现两个相同数字标签；2) 按 personIndex 聚合的水平范围是否出现交叉倒挂
      const byPerson = new Map<number, { minX: number; maxX: number; labels: Set<string> }>();
      for (const h of frame.hands) {
        let entry = byPerson.get(h.personIndex);
        if (!entry) {
          entry = { minX: h.anchor.x, maxX: h.anchor.x, labels: new Set() };
          byPerson.set(h.personIndex, entry);
        }
        if (entry.labels.has(h.label)) {
          this.dbgSameLabelPerPersonViolations += 1;
        }
        entry.labels.add(h.label);
        entry.minX = Math.min(entry.minX, h.anchor.x);
        entry.maxX = Math.max(entry.maxX, h.anchor.x);
      }
      const pList = frame.persons
        .map((p) => ({
          id: p.personIndex,
          cx:
            p.leftShoulder && p.rightShoulder
              ? (p.leftShoulder.x + p.rightShoulder.x) * 0.5
              : p.nose?.x ?? 0.5,
        }))
        .sort((a, b) => a.cx - b.cx);
      for (let i = 0; i < pList.length - 1; i++) {
        const leftBox = byPerson.get(pList[i].id);
        const rightBox = byPerson.get(pList[i + 1].id);
        if (leftBox && rightBox && leftBox.maxX > rightBox.minX + 0.04) {
          this.dbgCrossPersonOrderViolations += 1;
        }
      }
    }
  }

  private buildDebugReport(): Record<string, unknown> {
    const diag = this.vision.getDiagnostics();
    return {
      mode: this.mode,
      engineMode: this.settings.engineMode,
      deviceProfile: resolveDeviceProfile(this.settings.deviceProfile, this.detectedDevice),
      mirror: this.settings.mirror,
      maxPeopleSetting: this.settings.maxPeople,
      frames: this.dbgFrames,
      framesWithHands: this.dbgFramesWithHands,
      framesWith2PlusHands: this.dbgFramesWith2PlusHands,
      framesWith6Hands: this.dbgFramesWith6Hands,
      continuityRate: this.dbgFrames > 0 ? Number((this.dbgFramesWithHands / this.dbgFrames).toFixed(3)) : 0,
      dualHandRate: this.dbgFrames > 0 ? Number((this.dbgFramesWith2PlusHands / this.dbgFrames).toFixed(3)) : 0,
      singlePersonOver2Frames: this.dbgSinglePersonOver2Frames,
      crossPersonOrderViolations: this.dbgCrossPersonOrderViolations,
      sameLabelPerPersonViolations: this.dbgSameLabelPerPersonViolations,
      idChurnCount: this.dbgIdChurnCount,
      ghostBurstCount: this.dbgGhostBurstCount,
      roiRescueHits: diag.roiRescueHits,
      posePalmHits: diag.posePalmHits,
      onnxHandHits: diag.onnxHandHits,
      faceRejectedCount: diag.faceRejectedCount,
      skinRejectedCount: diag.skinRejectedCount,
      clutterRejectedCount: diag.clutterRejectedCount,
      faceCalibrated: diag.faceCalibrated,
      onnxReady: diag.onnxReady,
      onnxProvider: diag.onnxProvider,
      onnxAvgInferMs: diag.onnxAvgInferMs,
      opticalFlowHits: diag.opticalFlowHits,
      staticFlowGatedHits: diag.staticFlowGatedHits,
      byteTrackLowHits: diag.byteTrackLowHits,
      yoloxBodyCount: diag.yoloxBodyCount,
      lowSpeedJitterMilli:
        this.dbgLowSpeedJitterCount > 0
          ? Number(((this.dbgLowSpeedJitterSum / this.dbgLowSpeedJitterCount) * 1000).toFixed(2))
          : 0,
      highSpeedJitterMilli:
        this.dbgHighSpeedJitterCount > 0
          ? Number(((this.dbgHighSpeedJitterSum / this.dbgHighSpeedJitterCount) * 1000).toFixed(2))
          : 0,
      lastSingleHandIds: this.dbgLastSingleHandIds,
      avgFps: Number(this.smoothRenderFps.toFixed(1)),
      maxPeople: this.dbgMaxPeople,
      maxHands: this.dbgMaxHands,
      lastStatus: this.dbgLastStatus,
      lastFraming: this.dbgLastFraming,
      videoTime: Number((this.video.currentTime || 0).toFixed(2)),
      videoWidth: this.video.videoWidth,
      videoHeight: this.video.videoHeight,
      lastExport: this.dbgLastExport,
      lastRecord: this.dbgLastRecord,
    };
  }

  private async prepareLiveRecordingAudio(): Promise<{
    tracks: MediaStreamTrack[];
    cleanup: () => void;
  }> {
    this.sound.unlock();
    const extraStreams: MediaStream[] = [];
    let micStream: MediaStream | null = null;

    if (
      this.mode === 'camera' &&
      typeof navigator !== 'undefined' &&
      navigator.mediaDevices &&
      typeof navigator.mediaDevices.getUserMedia === 'function'
    ) {
      try {
        micStream = await navigator.mediaDevices.getUserMedia({
          video: false,
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          },
        });
        extraStreams.push(micStream);
      } catch {
        // 用户拒绝麦克风或无麦克风设备时静默回退，仍保留 Web Audio 合成音效轨
        micStream = null;
      }
    } else if (this.mode === 'video') {
      if (this.video.muted) {
        this.video.muted = false;
        const muteBtn = document.getElementById('btn-video-mute');
        if (muteBtn) muteBtn.textContent = this.t.videoUnmute;
      }
      const vTracks = this.getOrCreateVideoAudioTracks();
      if (vTracks.length > 0 && typeof MediaStream !== 'undefined') {
        extraStreams.push(new MediaStream(vTracks));
      }
    }

    const mix = this.sound.createRecordingAudioMix(extraStreams);
    const cleanup = () => {
      mix.cleanup();
      if (micStream) {
        for (const t of micStream.getTracks()) {
          t.stop();
        }
        micStream = null;
      }
    };
    return { tracks: mix.tracks, cleanup };
  }

  private async handleToggleLiveRecord(btn: HTMLButtonElement): Promise<void> {
    if (!CanvasRecorder.isSupported()) {
      this.showToast(this.t.toastRecUnsupported);
      return;
    }
    if (this.recorder.isRecording()) {
      this.recorder.stop();
      btn.classList.remove('recording');
      btn.textContent = this.t.dockRecord;
      this.showToast(this.t.toastRecSaved);
      return;
    }
    if (this.startingLiveRecord) return;
    this.startingLiveRecord = true;
    try {
      const audioMix = await this.prepareLiveRecordingAudio();
      const autoSize = computeExportCanvasSize(this.canvas.width, this.canvas.height);
      const started = this.recorder.start(
        this.canvas,
        (_url, _ext, info) => {
          this.recordAudioCleanup?.();
          this.recordAudioCleanup = null;
          this.dbgLastRecord = {
            hasAudio: info.hasAudio,
            audioTrackCount: info.audioTrackCount,
            mimeType: info.mimeType,
            ext: info.ext,
            sizeBytes: info.sizeBytes,
          };
          btn.classList.remove('recording');
          btn.textContent = this.t.dockRecord;
          this.stage.dataset.debugReport = JSON.stringify(this.buildDebugReport());
        },
        null,
        '67-2027-hd',
        {
          fps: 60,
          videoBitsPerSecond: autoSize.videoBitsPerSecond,
          audioBitsPerSecond: 192_000,
          extraAudioTracks: audioMix.tracks,
        },
      );
      if (started) {
        this.recordAudioCleanup = audioMix.cleanup;
        btn.classList.add('recording');
        btn.textContent = this.t.dockStopRecord;
        this.showToast(this.t.toastRecStarted);
      } else {
        audioMix.cleanup();
      }
    } finally {
      this.startingLiveRecord = false;
    }
  }

  private installDebugHook(): void {
    const win = window as Window & {
      __sixSevenDebug?: {
        reset: () => void;
        getReport: () => Record<string, unknown>;
        setEngineMode: (mode: TrackingEngineMode) => void;
        setMaxPeople: (n: number) => void;
        setShowSkeleton: (show: boolean) => void;
      };
    };
    win.__sixSevenDebug = {
      reset: () => this.resetDebugStats(),
      getReport: () => this.buildDebugReport(),
      setEngineMode: (mode: TrackingEngineMode) => {
        if (mode !== 'yolox-primary' && mode !== 'mediapipe-hybrid') return;
        this.settings.engineMode = mode;
        saveSettings(this.settings);
        this.vision.resetTrackingState(true);
        this.renderer.resetStickers();
        this.resetDebugStats();
        this.syncUiFromSettings();
      },
      setMaxPeople: (n: number) => {
        this.settings.maxPeople = n;
        saveSettings(this.settings);
        this.vision.resetTrackingState(true);
        this.renderer.resetStickers();
        this.resetDebugStats();
        this.syncUiFromSettings();
      },
      setShowSkeleton: (show: boolean) => {
        this.settings.showSkeleton = Boolean(show);
        saveSettings(this.settings);
        this.syncUiFromSettings();
      },
    };
  }

  dispose(): void {
    cancelAnimationFrame(this.rafId);
    this.recordAudioCleanup?.();
    this.recordAudioCleanup = null;
    this.releaseVideoSource();
    this.vision.dispose();
  }
}

const app = new SixSevenApp();
app.mount();
window.addEventListener('beforeunload', () => app.dispose());
