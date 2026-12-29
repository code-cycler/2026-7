export type HandLabel = '6' | '7';

export type FilterMode = 'none' | 'dark-neon' | 'vaporwave' | 'thermal' | 'noir-grain';

export type TrackingSource = 'camera' | 'demo';

export type PerfMode = 'auto' | 'high' | 'eco';

export type FramingMode = 'auto' | 'seated' | 'standing' | 'hands-only';

export type TrackingEngineMode = 'yolox-primary' | 'mediapipe-hybrid';

export type DeviceProfileMode = 'auto' | 'desktop' | 'mobile';

export type ResolvedDeviceProfile = 'desktop' | 'mobile';

export type DetectedFraming = 'seated' | 'standing' | 'hands-only';

export type NewYearPhase =
  | 'standby'      // 日常待机：显示 202，举手贴 6/7
  | 'countdown'    // 跨年倒数：10→1
  | 'celebration'; // 跨年狂欢：2026→2027 + 双手交替挥舞暴风雪

export type MappingMode = 'near-202-6' | 'left6-right7' | 'left7-right6';

export interface Point2D {
  x: number; // 归一化坐标 0..1（已按镜像设置映射为最终屏幕方向）
  y: number; // 归一化坐标 0..1
}

export interface HandState {
  id: string;
  personIndex: number;
  /** 人体真实解剖学左右手（'Left' | 'Right'），避免镜像混淆 */
  anatomicalSide: 'Left' | 'Right';
  /** 贴纸显示的数字 6 或 7 */
  label: HandLabel;
  /** 贴纸锚点（手掌/手腕上方，归一化 0..1） */
  anchor: Point2D;
  /** 手腕坐标（归一化 0..1） */
  wrist: Point2D;
  /** 掌心角度（弧度），用于贴纸随手腕自然倾斜 */
  angle: number;
  /** 是否判定为「举起」状态 */
  raised: boolean;
  /** 手部置信度或活跃度 0..1 */
  confidence: number;
  /** 垂直速度（正值向下，负值向上，单位：屏幕高度/秒） */
  vy: number;
  /** 水平速度（正值向右，负值向左，单位：屏幕宽度/秒），用于前向预测跟手 */
  vx?: number;
  /** 手掌全部关键点（21 点），用于荧光手部连线 */
  landmarks?: Point2D[];
  /** 最后更新时间（毫秒） */
  timestamp: number;
}

export interface PersonPose {
  personIndex: number;
  /** 33 个姿态关键点（归一化 0..1） */
  landmarks: Point2D[];
  /** 肩宽估算，用于跨距离缩放 6/7 贴纸 */
  shoulderWidth: number;
  /** 头部大致位置（可选） */
  nose?: Point2D;
  /** 基于 Pose 11 个面部点估算的头脸排除框（归一化屏幕坐标） */
  faceBox?: { x1: number; y1: number; x2: number; y2: number };
  leftWrist?: Point2D;
  rightWrist?: Point2D;
  leftWristVis?: number;
  rightWristVis?: number;
  leftPalm?: Point2D;
  rightPalm?: Point2D;
  leftHandAngle?: number;
  rightHandAngle?: number;
  leftShoulder?: Point2D;
  rightShoulder?: Point2D;
  leftElbow?: Point2D;
  rightElbow?: Point2D;
}

export interface TrackingFrame {
  source: TrackingSource;
  persons: PersonPose[];
  hands: HandState[];
  timestamp: number;
  fps: number;
  /** 模型加载状态提示 */
  status: string;
  /** 当前自动识别或指定的拍摄场景 */
  framing?: DetectedFraming;
}

export interface WaveMetrics {
  /** 当前瞬时挥舞频率（Hz，即每秒交替/挥动周期数） */
  frequencyHz: number;
  /** 平滑后的挥舞频率，用于稳定驱动雪花与能量槽 */
  smoothedHz: number;
  /** 0..1 强度级别 */
  intensity: number;
  /** 是否正在「双手上下交替挥舞」（反相振荡） */
  isAlternating: boolean;
  /** 挥舞能量槽 0..100 */
  hype: number;
  /** 攒满能量瞬间触发一次（本帧） */
  hypeBurst: boolean;
  /** 累计挥舞次数 */
  waveCount: number;
  /** 节奏连击数 */
  combo: number;
  /** 最高连击 */
  maxCombo: number;
  /** 节奏挑战得分 */
  score: number;
  /** 历史最高分 */
  bestScore: number;
  /** 左侧 6 发射速率（本帧应产粒子数） */
  emitLeft: number;
  /** 右侧 7 发射速率（本帧应产粒子数） */
  emitRight: number;
}

export interface ColorTheme {
  id: string;
  name: string;
  subtitle: string;
  primary: string;   // 「6」主色
  secondary: string; // 「7」主色
  accent: string;    // 「202」与能量槽高亮色
  glow: string;      // 氛围光晕色
  bgTint: string;    // 暗场叠加底色
  swatches: [string, string, string];
}

export interface FontPreset {
  id: string;
  name: string;
  tag: string;
  family: string;
  weight: string;
  letterSpacing: string;
  skewX: number; // 倾斜角度营造动感
  strokeWidthRatio: number;
  useGlitch?: boolean;
  /** 视觉渲染风格变体：确保即使离线回退字体时 7 款艺术字也肉眼截然不同 */
  visualStyle: 'solid' | 'outline' | 'glitch' | 'chrome' | 'neon-tube' | 'retro' | 'pixel';
}

export interface AppSettings {
  themeId: string;
  fontId: string;
  customPrimary: string;
  customSecondary: string;
  useCustomColors: boolean;
  filterMode: FilterMode;
  mappingMode: MappingMode;
  mirror: boolean;
  stickerScale: number;     // 0.7 .. 1.6
  showSkeleton: boolean;
  showTrails: boolean;
  showRhythmHud: boolean;
  maxPeople: number;        // 1 .. 3
  soundEnabled: boolean;
  hideUi: boolean;
  simulateMode: 'auto' | 'countdown' | 'celebration';
  yearPlacement: 'left-mid' | 'left-bottom' | 'right-mid' | 'left' | 'right';
  perfMode: PerfMode;
  framingMode: FramingMode;
  deviceProfile: DeviceProfileMode;
  engineMode: TrackingEngineMode;
}
