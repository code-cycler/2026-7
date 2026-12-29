import type { ColorTheme, FilterMode, FontPreset } from './types.ts';

export const COLOR_THEMES: ColorTheme[] = [
  {
    id: 'cyber-lime',
    name: '赛博霓虹',
    subtitle: 'Acid Lime × Hot Magenta',
    primary: '#c8ff00',
    secondary: '#ff2e97',
    accent: '#00f5ff',
    glow: '#9d4edd',
    bgTint: 'rgba(10, 6, 22, 0.56)',
    swatches: ['#c8ff00', '#ff2e97', '#00f5ff'],
  },
  {
    id: 'y2k-chrome',
    name: '酸性千禧',
    subtitle: 'Chrome × Electric Pink',
    primary: '#e8f7ff',
    secondary: '#ff52c8',
    accent: '#7bf1ff',
    glow: '#7f5af0',
    bgTint: 'rgba(12, 10, 26, 0.52)',
    swatches: ['#e8f7ff', '#ff52c8', '#7bf1ff'],
  },
  {
    id: 'aurora-ice',
    name: '极光冰蓝',
    subtitle: 'Glacier × Neon Mint',
    primary: '#00e5ff',
    secondary: '#52ffb8',
    accent: '#a991ff',
    glow: '#00a6fb',
    bgTint: 'rgba(4, 16, 28, 0.56)',
    swatches: ['#00e5ff', '#52ffb8', '#a991ff'],
  },
  {
    id: 'solar-flare',
    name: '熔岩落日',
    subtitle: 'Tangerine × Crimson',
    primary: '#ffbe0b',
    secondary: '#ff006e',
    accent: '#ff5400',
    glow: '#fb5607',
    bgTint: 'rgba(24, 6, 12, 0.52)',
    swatches: ['#ffbe0b', '#ff006e', '#ff5400'],
  },
  {
    id: 'obsidian-gold',
    name: '黑金高奢',
    subtitle: 'Champagne × White Gold',
    primary: '#f7d774',
    secondary: '#fff3c4',
    accent: '#ff9f1c',
    glow: '#d4af37',
    bgTint: 'rgba(6, 5, 4, 0.62)',
    swatches: ['#f7d774', '#fff3c4', '#ff9f1c'],
  },
  {
    id: 'vaporwave',
    name: '复古蒸汽波',
    subtitle: 'Coral × Aqua Violet',
    primary: '#ff71ce',
    secondary: '#01cdfe',
    accent: '#05ffa1',
    glow: '#b967ff',
    bgTint: 'rgba(22, 8, 38, 0.56)',
    swatches: ['#ff71ce', '#01cdfe', '#05ffa1'],
  },
];

export const FONT_PRESETS: FontPreset[] = [
  {
    id: 'bungee',
    name: '街头积木',
    tag: 'Bungee',
    family: '"Bungee", "Impact", "Arial Black", system-ui, sans-serif',
    weight: '400',
    letterSpacing: '0.02em',
    skewX: -6,
    strokeWidthRatio: 0.085,
    visualStyle: 'solid',
  },
  {
    id: 'syne',
    name: '先锋镂空',
    tag: 'Outline',
    family: '"Syne", "Arial Black", "PingFang SC", sans-serif',
    weight: '800',
    letterSpacing: '-0.04em',
    skewX: -10,
    strokeWidthRatio: 0.08,
    visualStyle: 'outline',
  },
  {
    id: 'rubik-glitch',
    name: '故障赛博',
    tag: 'Glitch',
    family: '"Rubik Glitch", "Impact", "Arial Black", sans-serif',
    weight: '400',
    letterSpacing: '0.03em',
    skewX: -4,
    strokeWidthRatio: 0.055,
    useGlitch: true,
    visualStyle: 'glitch',
  },
  {
    id: 'orbitron',
    name: '机甲镀铬',
    tag: 'Chrome',
    family: '"Orbitron", "Eurostile", "Arial Black", sans-serif',
    weight: '900',
    letterSpacing: '0.06em',
    skewX: -14,
    strokeWidthRatio: 0.065,
    visualStyle: 'chrome',
  },
  {
    id: 'black-ops',
    name: '霓虹灯管',
    tag: 'Neon',
    family: '"Black Ops One", "Impact", "Arial Black", sans-serif',
    weight: '400',
    letterSpacing: '0.04em',
    skewX: -2,
    strokeWidthRatio: 0.075,
    visualStyle: 'neon-tube',
  },
  {
    id: 'shrikhand',
    name: '酸性复古',
    tag: 'Groovy',
    family: '"Shrikhand", "Georgia", "Times New Roman", serif',
    weight: '400',
    letterSpacing: '0.02em',
    skewX: 6,
    strokeWidthRatio: 0.085,
    visualStyle: 'retro',
  },
  {
    id: 'pixel',
    name: '像素街机',
    tag: '8-Bit',
    family: '"Press Start 2P", "Courier New", monospace',
    weight: '400',
    letterSpacing: '0em',
    skewX: 0,
    strokeWidthRatio: 0.09,
    visualStyle: 'pixel',
  },
];

export const FILTER_PRESETS: Array<{ id: FilterMode; name: string; desc: string }> = [
  { id: 'dark-neon', name: '暗场霓虹', desc: '压暗背景，突出荧光骨架与 6/7' },
  { id: 'none', name: '通透原画', desc: '保留真实画面，自然光感' },
  { id: 'vaporwave', name: '紫粉氛围', desc: '柔和霓虹双色调，复古出片' },
  { id: 'thermal', name: '热感幻彩', desc: '高对比潮酷热成像视觉' },
  { id: 'noir-grain', name: '胶片黑白', desc: '高反差黑白底片配彩色 6/7' },
];

export function getThemeById(id: string): ColorTheme {
  return COLOR_THEMES.find((t) => t.id === id) ?? COLOR_THEMES[0];
}

export function getFontById(id: string): FontPreset {
  return FONT_PRESETS.find((f) => f.id === id) ?? FONT_PRESETS[0];
}

export function resolvePalette(
  themeId: string,
  useCustom: boolean,
  customPrimary: string,
  customSecondary: string,
): ColorTheme {
  const base = getThemeById(themeId);
  if (!useCustom) return base;
  return {
    ...base,
    primary: customPrimary || base.primary,
    secondary: customSecondary || base.secondary,
    swatches: [customPrimary || base.primary, customSecondary || base.secondary, base.accent],
  };
}
