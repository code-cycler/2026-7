import type { DeviceProfileMode, ResolvedDeviceProfile } from '../types.ts';

export interface DeviceEnvInfo {
  userAgent: string;
  screenWidth: number;
  screenHeight: number;
  hasCoarsePointer: boolean;
  maxTouchPoints: number;
}

export interface DevicePreset {
  profile: ResolvedDeviceProfile;
  cameraWidth: number;
  cameraHeight: number;
  cameraFpsIdeal: number;
  cameraFpsMax: number;
  minDetectIntervalMs: number;
  inferMaxDim: number;
  maxDpr: number;
  enableOnnx: boolean;
  onnxIntervalMs: number;
  enableRoiRescue: boolean;
  defaultLowFx: boolean;
  snowBudget: number;
  sparkBudget: number;
}

const MOBILE_UA_RE = /Android|iPhone|iPad|iPod|Mobile|HarmonyOS|MicroMessenger/i;

/**
 * 判断当前运行设备档位（默认偏向电脑桌面）：
 * - UA 明确命中移动设备 / 平板 → mobile
 * - 粗指针（触控）且短边 <= 820px → mobile（避免触屏笔记本被误判）
 * - 其余情况一律返回 desktop
 */
export function detectDeviceProfile(info: DeviceEnvInfo): ResolvedDeviceProfile {
  if (MOBILE_UA_RE.test(info.userAgent)) {
    return 'mobile';
  }
  const shortSide = Math.min(info.screenWidth, info.screenHeight);
  if (info.hasCoarsePointer && info.maxTouchPoints > 0 && shortSide > 0 && shortSide <= 820) {
    return 'mobile';
  }
  return 'desktop';
}

export function resolveDeviceProfile(
  mode: DeviceProfileMode,
  detected: ResolvedDeviceProfile,
): ResolvedDeviceProfile {
  if (mode === 'desktop' || mode === 'mobile') return mode;
  return detected;
}

const DESKTOP_PRESET: DevicePreset = {
  profile: 'desktop',
  cameraWidth: 1280,
  cameraHeight: 720,
  cameraFpsIdeal: 60,
  cameraFpsMax: 60,
  minDetectIntervalMs: 16,
  inferMaxDim: 416,
  maxDpr: 1.5,
  enableOnnx: true,
  onnxIntervalMs: 42,
  enableRoiRescue: true,
  defaultLowFx: false,
  snowBudget: 140,
  sparkBudget: 260,
};

const MOBILE_PRESET: DevicePreset = {
  profile: 'mobile',
  cameraWidth: 640,
  cameraHeight: 360,
  cameraFpsIdeal: 30,
  cameraFpsMax: 30,
  minDetectIntervalMs: 36,
  inferMaxDim: 320,
  maxDpr: 1.0,
  enableOnnx: false,
  onnxIntervalMs: 120,
  enableRoiRescue: false,
  defaultLowFx: true,
  snowBudget: 64,
  sparkBudget: 120,
};

export function getDevicePreset(profile: ResolvedDeviceProfile): DevicePreset {
  return profile === 'mobile' ? MOBILE_PRESET : DESKTOP_PRESET;
}
