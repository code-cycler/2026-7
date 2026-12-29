export type Locale = 'zh' | 'en';

export interface Translations {
  pageTitle: string;
  langSwitchShort: string;
  langSwitchAria: string;
  statusReady: string;
  heroKicker: string;
  heroSubtitleHtml: string;
  btnStartCamera: string;
  btnStartDemo: string;
  privacyNote: string;
  noCameraSupport: string;
  cameraFailedPrefix: string;
  cameraFailedSuffix: string;
  requestingCamera: string;
  cameraNotStarted: string;
  cameraReadyToast: string;
  demoAutoOn: string;
  demoAutoOff: string;
  demoAltBtn: string;
  demoCamBtn: string;
  demoEnteredToast: string;
  demoStatusAuto: string;
  demoStatusManual: string;
  idleStatus: string;
  btnMobileOpen: string;
  mobileModalTitle: string;
  mobileModalDesc: string;
  mobileCopyBtn: string;
  mobileCopiedToast: string;
  mobileInstallBtn: string;
  mobileInstalledToast: string;
  mobileIosGuide: string;
  mobileHttpsTip: string;
  mobileTermuxTip: string;
  mobileCloseBtn: string;
  mobileLocalFallbackHint: string;
  perfModeLabel: string;
  perfAuto: string;
  perfHigh: string;
  perfEco: string;
  deviceProfileLabel: string;
  deviceAuto: string;
  deviceDesktop: string;
  deviceMobile: string;
  engineModeLabel: string;
  engineYoloxPrimary: string;
  engineMediapipeHybrid: string;
  toastSwitchDevice: (profile: 'auto' | 'desktop' | 'mobile') => string;
  btnImportVideo: string;
  btnImportShort: string;
  videoModeStatus: string;
  videoPlay: string;
  videoPause: string;
  videoMute: string;
  videoUnmute: string;
  videoLoadedToast: string;
  videoLoadFailToast: string;
  videoUnsupportedHint: string;
  framingLabel: string;
  framingAuto: string;
  framingSeated: string;
  framingStanding: string;
  framingHandsOnly: string;
  dockSimCountdown: string;
  dockSimJump: string;
  dockSimReset: string;
  dockStyle: string;
  dockSnap: string;
  dockRecord: string;
  dockStopRecord: string;
  dockSoundOn: string;
  dockSoundOff: string;
  dockHideUi: string;
  restoreUi: string;
  drawerTitle: string;
  secNewYearMode: string;
  simAuto: string;
  simCountdown: string;
  simCelebration: string;
  secColors: string;
  customColor: string;
  secFonts: string;
  secFilters: string;
  secTracking: string;
  stickerSize: string;
  handMapping: string;
  mapNear202: string;
  mapLeft6Right7: string;
  mapLeft7Right6: string;
  toastMapNear202: string;
  yearPos: string;
  posLeft: string;
  posLeftBottom: string;
  posRight: string;
  maxPeople: string;
  peopleUnit: string;
  peopleUnlimited: string;
  videoExportBtn: string;
  videoExportingPrefix: string;
  videoExportAnalyzingPrefix: string;
  videoExportRecordingPrefix: string;
  videoExportStartedToast: string;
  videoExportDoneToast: string;
  optMirror: string;
  optSkeleton: string;
  optTrails: string;
  optRhythm: string;
  optResetScore: string;
  btnClear: string;
  kbdHintHtml: string;
  // Toast 消息
  toastCountdownStarted: string;
  toastJumpCelebration: string;
  toastRestoreLive: string;
  toastSnapOk: string;
  toastSnapFail: string;
  toastRecUnsupported: string;
  toastRecSaved: string;
  toastRecStarted: string;
  toastSwitchPeople: (count: number) => string;
  toastMapLeft6: string;
  toastMapLeft7: string;
  toastScoreCleared: string;
  toastHiddenUi: string;
  toastSupernova: string;
  // Canvas 内部文案
  canvasYearPrompt: string;
  canvasClockSimCelebration: string;
  canvasClockRealCelebration: string;
  canvasClockSimCountdown: string;
  canvasClockRealCountdown: string;
  canvasClockUntilPrefix: string;
  canvasBannerSubtitle: string;
  canvasAltWaveBadge: string;
  canvasWaveBadge: string;
  canvasHypeBadge: string;
  canvasBestLabel: string;
  dayUnit: string;
  // Vision 状态文案
  visionIdle: string;
  visionLoadingWasm: string;
  visionLoadingPose: string;
  visionLoadingHand: string;
  visionReady: string;
  visionFailedPrefix: string;
  visionTrackingPeople: (people: number, hands: number) => string;
  visionTrackingHands: (hands: number) => string;
  visionPromptRaise: string;
  // 主题、字体、滤镜映射
  themes: Record<string, string>;
  fonts: Record<string, string>;
  filters: Record<string, { name: string; desc: string }>;
}

const ZH: Translations = {
  pageTitle: '67 · 2026→2027 跨年互动',
  langSwitchShort: 'EN',
  langSwitchAria: 'Switch to English',
  statusReady: '准备就绪',
  heroKicker: '2026 → 2027 INTERACTIVE AR',
  heroSubtitleHtml:
    '前置摄像头实时分开识别左右手，举手贴上大大的 <strong>6 / 7</strong>；<br />跨年时刻上下交替挥舞双手，速度越快，满屏 <strong>67 雪花</strong> 炸得越猛！',
  btnStartCamera: '开启前置摄像头',
  btnStartDemo: '先玩演示模式',
  privacyNote: '🔒 全部图像识别与粒子渲染均在你的设备本地完成，不上传任何画面。',
  noCameraSupport:
    '当前浏览器环境不支持摄像头接口（手机请通过 HTTPS 链接打开），你可以先体验演示模式。',
  cameraFailedPrefix: '无法开启摄像头：',
  cameraFailedSuffix: '。已支持点击「先玩演示模式」体验全部功能。',
  requestingCamera: '正在请求前置摄像头...',
  cameraNotStarted: '摄像头未启动',
  cameraReadyToast: '识别引擎就绪 · 举起双手贴上 6 / 7！',
  demoAutoOn: '自动挥舞：开',
  demoAutoOff: '自动挥舞：关',
  demoAltBtn: '交替挥舞 (Space)',
  demoCamBtn: '切摄像头',
  demoEnteredToast: '已进入演示模式 · 拖动画面或按 Space 挥舞',
  demoStatusAuto: '演示模式 · 自动挥舞',
  demoStatusManual: '演示模式 · 拖动或 Space',
  idleStatus: '点击开启摄像头或演示模式',
  btnMobileOpen: '手机一键启动 / 安装',
  mobileModalTitle: '手机一键启动与桌面安装',
  mobileModalDesc: '同一 Wi-Fi 下用手机浏览器打开下方地址即可互动；也支持添加到手机主屏幕，下次一键秒开。',
  mobileCopyBtn: '复制链接',
  mobileCopiedToast: '已复制手机访问链接！',
  mobileInstallBtn: '一键安装到桌面 (PWA)',
  mobileInstalledToast: '已安装到桌面，可直接从主屏幕启动！',
  mobileIosGuide: 'iPhone Safari：点底部分享按钮 → 选择「添加到主屏幕」，即可全屏启动。',
  mobileHttpsTip: '局域网 HTTPS 提示：首次打开本地自签名地址时，点「高级 → 继续前往」即可调前置摄像头。',
  mobileTermuxTip: 'Android 本机免电脑：在 Termux 里运行 ./start.sh 可直接唤起手机浏览器并启用摄像头。',
  mobileCloseBtn: '知道了',
  mobileLocalFallbackHint: '当前为本地地址，用 start.command / start.bat 启动后会自动显示手机局域网 HTTPS 地址。',
  perfModeLabel: '性能档位',
  perfAuto: '自动',
  perfHigh: '画质',
  perfEco: '流畅',
  deviceProfileLabel: '设备场景',
  deviceAuto: '自动',
  deviceDesktop: '电脑',
  deviceMobile: '手机省电',
  engineModeLabel: '识别引擎',
  engineYoloxPrimary: 'YOLOX 主干 (快)',
  engineMediapipeHybrid: 'MediaPipe 混合',
  toastSwitchDevice: (profile) =>
    profile === 'desktop'
      ? '已切换为电脑高帧模式（重开摄像头生效）'
      : profile === 'mobile'
        ? '已切换为手机省电降画质模式（重开摄像头生效）'
        : '已切换为自动识别设备场景',
  btnImportVideo: '导入视频识别',
  btnImportShort: '导入视频',
  videoModeStatus: '视频模式 · 本地识别中',
  videoPlay: '播放',
  videoPause: '暂停',
  videoMute: '原声:关',
  videoUnmute: '原声:开',
  videoLoadedToast: '已导入本地视频，正在识别肢体与左右手！',
  videoLoadFailToast: '无法播放该视频格式，请尝试 MP4 或 WebM',
  videoUnsupportedHint: '纯本地处理视频，不会上传服务器',
  framingLabel: '拍摄模式',
  framingAuto: '自动',
  framingSeated: '坐姿',
  framingStanding: '站姿',
  framingHandsOnly: '仅双手',
  dockSimCountdown: '模拟跨年',
  dockSimJump: '直达 2027',
  dockSimReset: '恢复实时',
  dockStyle: '配色与艺术字',
  dockSnap: '抓拍',
  dockRecord: '录屏',
  dockStopRecord: '停止录制',
  dockSoundOn: '音效:开',
  dockSoundOff: '音效:关',
  dockHideUi: '隐藏UI',
  restoreUi: '显示 UI',
  drawerTitle: '潮酷工坊 · 67 SETTINGS',
  secNewYearMode: '跨年模式',
  simAuto: '实时时间',
  simCountdown: '10秒倒计时',
  simCelebration: '直达 2027 狂欢',
  secColors: '潮流配色（可自定义）',
  customColor: '自定义',
  secFonts: '艺术字体',
  secFilters: '暗场与胶片滤镜',
  secTracking: '识别与贴纸',
  stickerSize: '贴纸大小',
  handMapping: '左右映射',
  mapNear202: '靠近 202 为 6（推荐）',
  mapLeft6Right7: '屏左 6 / 屏右 7',
  mapLeft7Right6: '屏左 7 / 屏右 6',
  toastMapNear202: '已切换：靠近 202 的手为 6',
  yearPos: '202 位置',
  posLeft: '左中',
  posLeftBottom: '左下',
  posRight: '右中',
  maxPeople: '多人同框人数',
  peopleUnit: '人',
  peopleUnlimited: '不限',
  videoExportBtn: '导出成片',
  videoExportingPrefix: '导出',
  videoExportAnalyzingPrefix: '分析中',
  videoExportRecordingPrefix: '高清录制',
  videoExportStartedToast: '正在从头播放并导出带特效视频（保留原声）...',
  videoExportDoneToast: '特效成片已导出下载！',
  optMirror: '画面镜像翻转',
  optSkeleton: '荧光骨架与手部线框',
  optTrails: '手部霓虹拖尾',
  optRhythm: '节奏得分与能量槽',
  optResetScore: '重置本局得分',
  btnClear: '清零',
  kbdHintHtml:
    '快捷键：<kbd>H</kbd> 隐藏/显示 UI · <kbd>C</kbd> 模拟跨年倒数 · <kbd>N</kbd> 直达狂欢 · <kbd>S</kbd> 抓拍 · <kbd>M</kbd> 音效 · <kbd>L</kbd> 切换语言<br />双击画面任意处也可快速切换纯净模式。',
  toastCountdownStarted: '模拟跨年倒计时 10 → 0 开始！',
  toastJumpCelebration: '已直达 2027 跨年狂欢！交替挥舞吧',
  toastRestoreLive: '已恢复真实时间',
  toastSnapOk: '已抓拍高清 PNG！',
  toastSnapFail: '抓拍失败，请检查浏览器权限',
  toastRecUnsupported: '当前浏览器不支持 Canvas 录屏，请使用抓拍',
  toastRecSaved: '视频已保存下载！',
  toastRecStarted: '开始录制短视频...',
  toastSwitchPeople: (count) =>
    count <= 0 ? '已切换为不限人数（自适应多人）...' : `正在切换识别人数上限为 ${count} 人...`,
  toastMapLeft6: '已切换：左手 6 / 右手 7',
  toastMapLeft7: '已切换：左手 7 / 右手 6',
  toastScoreCleared: '本局得分已清零',
  toastHiddenUi: '已进入纯净模式 · 双击屏幕或按 H 恢复',
  toastSupernova: '能量满格！2027 超新星爆发！',
  canvasYearPrompt: '举手拼 6 / 7',
  canvasClockSimCelebration: '模拟跨年狂欢中 · 2026 → 2027',
  canvasClockRealCelebration: 'HAPPY NEW YEAR 2027!',
  canvasClockSimCountdown: '模拟跨年倒计时',
  canvasClockRealCountdown: '即将迈入 2027',
  canvasClockUntilPrefix: '距 2027',
  canvasBannerSubtitle: '上下交替挥舞双手 · 释放 67 暴风雪!',
  canvasAltWaveBadge: 'ALT WAVE · 交替挥舞 ×2',
  canvasWaveBadge: 'WAVE · 挥舞释放 67',
  canvasHypeBadge: 'HYPE METER',
  canvasBestLabel: 'BEST',
  dayUnit: '天',
  visionIdle: '等待启动摄像头与视觉模型',
  visionLoadingWasm: '正在加载视觉推理引擎 (WASM)...',
  visionLoadingPose: '正在加载全向高精度骨架模型 (Pose Full)...',
  visionLoadingHand: '正在加载左右手精密模型...',
  visionReady: '视觉引擎就绪 · 举起双手试试 6 / 7',
  visionFailedPrefix: '模型加载失败：',
  visionTrackingPeople: (p, h) => `识别中 · ${p} 人 · ${h} 只手`,
  visionTrackingHands: (h) => `识别中 · ${h} 只手`,
  visionPromptRaise: '请入镜并举起你的双手',
  themes: {
    'cyber-lime': '赛博霓虹',
    'y2k-chrome': '酸性千禧',
    'aurora-ice': '极光冰蓝',
    'solar-flare': '熔岩落日',
    'obsidian-gold': '黑金高奢',
    vaporwave: '复古蒸汽波',
  },
  fonts: {
    bungee: '街头积木',
    syne: '先锋镂空',
    'rubik-glitch': '故障赛博',
    orbitron: '机甲镀铬',
    'black-ops': '霓虹灯管',
    shrikhand: '酸性复古',
    pixel: '像素街机',
  },
  filters: {
    'dark-neon': { name: '暗场霓虹', desc: '压暗背景，突出荧光骨架与 6/7' },
    none: { name: '通透原画', desc: '保留真实画面，自然光感' },
    vaporwave: { name: '紫粉氛围', desc: '柔和霓虹双色调，复古出片' },
    thermal: { name: '热感幻彩', desc: '高对比潮酷热成像视觉' },
    'noir-grain': { name: '胶片黑白', desc: '高反差黑白底片配彩色 6/7' },
  },
};

const EN: Translations = {
  pageTitle: '67 · 2026→2027 Interactive NYE',
  langSwitchShort: '中',
  langSwitchAria: '切换到中文',
  statusReady: 'Ready',
  heroKicker: '2026 → 2027 INTERACTIVE AR',
  heroSubtitleHtml:
    'Front camera tracks both hands separately — raise one for a giant <strong>6</strong>, the other for <strong>7</strong>.<br />Alternate your waves at midnight to unleash a <strong>67 snowstorm</strong>!',
  btnStartCamera: 'Start Camera',
  btnStartDemo: 'Try Demo Mode',
  privacyNote: '🔒 All vision tracking and rendering happen locally on your device. Nothing is uploaded.',
  noCameraSupport:
    'Camera API is unavailable in this browser (HTTPS is required on mobile). Try Demo Mode instead.',
  cameraFailedPrefix: 'Unable to open camera: ',
  cameraFailedSuffix: '. You can tap "Try Demo Mode" to explore all effects.',
  requestingCamera: 'Requesting front camera...',
  cameraNotStarted: 'Camera not started',
  cameraReadyToast: 'Tracker ready · Raise both hands for 6 / 7!',
  demoAutoOn: 'Auto Wave: ON',
  demoAutoOff: 'Auto Wave: OFF',
  demoAltBtn: 'Alt Wave (Space)',
  demoCamBtn: 'Use Camera',
  demoEnteredToast: 'Demo mode active · Drag canvas or press Space to wave',
  demoStatusAuto: 'Demo · Auto Wave',
  demoStatusManual: 'Demo · Drag / Space',
  idleStatus: 'Start camera or demo mode',
  btnMobileOpen: 'Mobile / Install',
  mobileModalTitle: 'Mobile Launch & Install',
  mobileModalDesc: 'Open this link on your phone over the same Wi-Fi, or install it to your home screen for one-tap full-screen launch.',
  mobileCopyBtn: 'Copy Link',
  mobileCopiedToast: 'Mobile link copied!',
  mobileInstallBtn: 'Install App (PWA)',
  mobileInstalledToast: 'Installed to home screen!',
  mobileIosGuide: 'iPhone Safari: tap Share → Add to Home Screen for full-screen one-tap launch.',
  mobileHttpsTip: 'Local HTTPS tip: on first visit to a self-signed LAN address, tap Advanced → Proceed to enable the front camera.',
  mobileTermuxTip: 'Android standalone: run ./start.sh inside Termux to launch directly on your phone with camera access.',
  mobileCloseBtn: 'Got it',
  mobileLocalFallbackHint: 'Launch via start.command / start.bat to auto-detect your LAN HTTPS mobile URL.',
  perfModeLabel: 'Performance',
  perfAuto: 'Auto',
  perfHigh: 'Quality',
  perfEco: 'Smooth',
  deviceProfileLabel: 'Device Profile',
  deviceAuto: 'Auto',
  deviceDesktop: 'Desktop',
  deviceMobile: 'Mobile Lite',
  engineModeLabel: 'Tracking Engine',
  engineYoloxPrimary: 'YOLOX Primary (Fast)',
  engineMediapipeHybrid: 'MediaPipe Hybrid',
  toastSwitchDevice: (profile) =>
    profile === 'desktop'
      ? 'Switched to Desktop 60fps mode (restart camera to apply)'
      : profile === 'mobile'
        ? 'Switched to Mobile Lite mode (restart camera to apply)'
        : 'Switched to Auto device detection',
  btnImportVideo: 'Import Video',
  btnImportShort: 'Video',
  videoModeStatus: 'Video Mode · Local Tracking',
  videoPlay: 'Play',
  videoPause: 'Pause',
  videoMute: 'Audio: OFF',
  videoUnmute: 'Audio: ON',
  videoLoadedToast: 'Video loaded — tracking hands locally!',
  videoLoadFailToast: 'Unable to play this video. Try MP4 or WebM.',
  videoUnsupportedHint: 'Video stays local on your device — never uploaded',
  framingLabel: 'Shot Mode',
  framingAuto: 'Auto',
  framingSeated: 'Seated',
  framingStanding: 'Standing',
  framingHandsOnly: 'Hands Only',
  dockSimCountdown: 'Sim NYE',
  dockSimJump: 'Jump 2027',
  dockSimReset: 'Live Time',
  dockStyle: 'Style & Fonts',
  dockSnap: 'Photo',
  dockRecord: 'Record',
  dockStopRecord: 'Stop Rec',
  dockSoundOn: 'SFX: ON',
  dockSoundOff: 'SFX: OFF',
  dockHideUi: 'Hide UI',
  restoreUi: 'Show UI',
  drawerTitle: 'STYLE LAB · 67 SETTINGS',
  secNewYearMode: 'New Year Mode',
  simAuto: 'Live Clock',
  simCountdown: '10s Countdown',
  simCelebration: '2027 Party',
  secColors: 'Neon Palettes (Custom)',
  customColor: 'Custom',
  secFonts: 'Display Fonts',
  secFilters: 'Camera Filters',
  secTracking: 'Tracking & Stickers',
  stickerSize: 'Sticker Size',
  handMapping: 'Hand Map',
  mapNear202: 'Near 202 = 6 (Auto)',
  mapLeft6Right7: 'Left 6 / Right 7',
  mapLeft7Right6: 'Left 7 / Right 6',
  toastMapNear202: 'Mapped: hand closer to 202 is 6',
  yearPos: '202 Side',
  posLeft: 'Left Mid',
  posLeftBottom: 'Left Bottom',
  posRight: 'Right Mid',
  maxPeople: 'Max People',
  peopleUnit: 'P',
  peopleUnlimited: 'Auto',
  videoExportBtn: 'Export',
  videoExportingPrefix: 'Export',
  videoExportAnalyzingPrefix: 'Analyzing',
  videoExportRecordingPrefix: 'Recording HD',
  videoExportStartedToast: 'Exporting video with effects & audio from start...',
  videoExportDoneToast: 'Exported video downloaded!',
  optMirror: 'Mirror Camera',
  optSkeleton: 'Neon Skeleton & Hands',
  optTrails: 'Hand Motion Trails',
  optRhythm: 'Rhythm Score & Hype',
  optResetScore: 'Reset Score',
  btnClear: 'Reset',
  kbdHintHtml:
    'Shortcuts: <kbd>H</kbd> Hide/Show UI · <kbd>C</kbd> Sim Countdown · <kbd>N</kbd> 2027 Party · <kbd>S</kbd> Snap · <kbd>M</kbd> SFX · <kbd>L</kbd> Language<br />Double-tap the screen anytime for clean mode.',
  toastCountdownStarted: 'Simulated 10 → 0 countdown started!',
  toastJumpCelebration: 'Welcome to 2027 Party! Wave both hands!',
  toastRestoreLive: 'Back to live clock',
  toastSnapOk: 'PNG snapshot saved!',
  toastSnapFail: 'Snapshot failed — check browser permissions',
  toastRecUnsupported: 'Canvas recording unsupported here; use Photo instead',
  toastRecSaved: 'Video saved & downloaded!',
  toastRecStarted: 'Recording video clip...',
  toastSwitchPeople: (count) =>
    count <= 0
      ? 'Switched to unlimited adaptive people...'
      : `Switching tracker limit to ${count} ${count > 1 ? 'people' : 'person'}...`,
  toastMapLeft6: 'Mapped: Left 6 / Right 7',
  toastMapLeft7: 'Mapped: Left 7 / Right 6',
  toastScoreCleared: 'Score reset to 0',
  toastHiddenUi: 'Clean mode · Double-tap or press H to restore',
  toastSupernova: 'MAX HYPE! 2027 Supernova burst!',
  canvasYearPrompt: 'RAISE 6 / 7',
  canvasClockSimCelebration: 'SIMULATED NYE · 2026 → 2027',
  canvasClockRealCelebration: 'HAPPY NEW YEAR 2027!',
  canvasClockSimCountdown: 'SIMULATED COUNTDOWN',
  canvasClockRealCountdown: 'ALMOST 2027',
  canvasClockUntilPrefix: 'TO 2027',
  canvasBannerSubtitle: 'WAVE ALTERNATELY · UNLEASH 67 SNOW!',
  canvasAltWaveBadge: 'ALT WAVE · ×2 BONUS',
  canvasWaveBadge: 'WAVE · RELEASE 67',
  canvasHypeBadge: 'HYPE METER',
  canvasBestLabel: 'BEST',
  dayUnit: 'D',
  visionIdle: 'Waiting for camera & vision models',
  visionLoadingWasm: 'Loading vision engine (WASM)...',
  visionLoadingPose: 'Loading high-accuracy pose model (Pose Full)...',
  visionLoadingHand: 'Loading hand landmark model...',
  visionReady: 'Vision ready · Raise both hands for 6 / 7',
  visionFailedPrefix: 'Model load failed: ',
  visionTrackingPeople: (p, h) => `Tracking · ${p}P · ${h} ${h === 1 ? 'hand' : 'hands'}`,
  visionTrackingHands: (h) => `Tracking · ${h} ${h === 1 ? 'hand' : 'hands'}`,
  visionPromptRaise: 'Step into frame & raise your hands',
  themes: {
    'cyber-lime': 'Cyber Lime',
    'y2k-chrome': 'Y2K Chrome',
    'aurora-ice': 'Aurora Ice',
    'solar-flare': 'Solar Flare',
    'obsidian-gold': 'Obsidian Gold',
    vaporwave: 'Vaporwave',
  },
  fonts: {
    bungee: 'Bungee Block',
    syne: 'Outline Avant',
    'rubik-glitch': 'Cyber Glitch',
    orbitron: 'Chrome Mech',
    'black-ops': 'Neon Tube',
    shrikhand: 'Acid Groovy',
    pixel: '8-Bit Pixel',
  },
  filters: {
    'dark-neon': { name: 'Dark Neon', desc: 'Dim background to pop neon 6/7' },
    none: { name: 'Natural', desc: 'Raw camera feed with natural light' },
    vaporwave: { name: 'Vaporwave', desc: 'Soft magenta-cyan dual-tone glow' },
    thermal: { name: 'Thermal', desc: 'High-contrast neon heat map' },
    'noir-grain': { name: 'Noir Grain', desc: 'B&W film grain with neon 6/7' },
  },
};

export const DICTIONARIES: Record<Locale, Translations> = { zh: ZH, en: EN };

const LOCALE_STORAGE_KEY = 'six-seven-locale-v1';

export function detectInitialLocale(): Locale {
  try {
    if (typeof localStorage !== 'undefined') {
      const saved = localStorage.getItem(LOCALE_STORAGE_KEY);
      if (saved === 'zh' || saved === 'en') return saved;
    }
  } catch {
    // 忽略无痕模式受限存储
  }
  if (typeof navigator !== 'undefined' && navigator.language) {
    return navigator.language.toLowerCase().startsWith('zh') ? 'zh' : 'en';
  }
  return 'zh';
}

export function saveLocale(locale: Locale): void {
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(LOCALE_STORAGE_KEY, locale);
    }
  } catch {
    // 忽略存储限制
  }
}

export function getTranslations(locale: Locale): Translations {
  return DICTIONARIES[locale] ?? DICTIONARIES.zh;
}
