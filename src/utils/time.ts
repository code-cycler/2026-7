import type { NewYearPhase } from '../types.ts';

export interface ClockSnapshot {
  /** 24 小时制 HH:MM:SS */
  timeText: string;
  /** 日期 YYYY.MM.DD */
  dateText: string;
  /** 星期几 */
  weekdayText: string;
  /** 当前阶段 */
  phase: NewYearPhase;
  /** 倒计时秒数（仅 countdown 阶段为 1..10，其他为 0） */
  countdownSeconds: number;
  /** 当前距离 2027-01-01 00:00:00 的剩余毫秒数（负数表示已跨入 2027） */
  msUntil2027: number;
  /** 当前建议的年份尾数：'6' 或 '7' 或 '6→7' */
  yearSuffix: '6' | '7';
  /** 是否正处于模拟跨年状态 */
  isSimulated: boolean;
}

const TARGET_2027_MS = new Date('2027-01-01T00:00:00').getTime();
const WEEKDAYS = ['SUN', 'MON', 'TUE', 'WED', 'THU', 'FRI', 'SAT'];

function pad2(n: number): string {
  return String(Math.max(0, Math.floor(n))).padStart(2, '0');
}

export function formatTimeText(date: Date): string {
  return `${pad2(date.getHours())}:${pad2(date.getMinutes())}:${pad2(date.getSeconds())}`;
}

export function formatDateText(date: Date): string {
  return `${date.getFullYear()}.${pad2(date.getMonth() + 1)}.${pad2(date.getDate())}`;
}

export function formatDurationCompact(ms: number, dayUnit = '天'): string {
  const safe = Math.max(0, Math.floor(ms / 1000));
  const days = Math.floor(safe / 86400);
  const hours = Math.floor((safe % 86400) / 3600);
  const minutes = Math.floor((safe % 3600) / 60);
  const seconds = safe % 60;
  if (days > 0) return `${days}${dayUnit} ${pad2(hours)}:${pad2(minutes)}:${pad2(seconds)}`;
  return `${pad2(hours)}:${pad2(minutes)}:${pad2(seconds)}`;
}

export interface SimulationState {
  mode: 'auto' | 'countdown' | 'celebration';
  startedAtMs: number;
  countdownDurationSec: number;
}

export function computeClockSnapshot(
  nowMs: number,
  sim: SimulationState,
): ClockSnapshot {
  const date = new Date(nowMs);
  const msUntil2027 = TARGET_2027_MS - nowMs;

  let phase: NewYearPhase = 'standby';
  let countdownSeconds = 0;
  let isSimulated = false;

  if (sim.mode === 'celebration') {
    phase = 'celebration';
    isSimulated = true;
  } else if (sim.mode === 'countdown') {
    isSimulated = true;
    const elapsedSec = (nowMs - sim.startedAtMs) / 1000;
    const remaining = sim.countdownDurationSec - elapsedSec;
    if (remaining > 0) {
      phase = 'countdown';
      countdownSeconds = Math.ceil(remaining);
    } else {
      phase = 'celebration';
      countdownSeconds = 0;
    }
  } else {
    // auto：真实跨年判定
    // 1) 2026-12-31 23:59:50 ~ 2027-01-01 00:00:00 进入 10 秒倒计时
    // 2) 2027-01-01 00:00:00 ~ 2027-01-02 06:00:00 自动进入跨年狂欢态
    if (msUntil2027 > 0 && msUntil2027 <= 10_000) {
      phase = 'countdown';
      countdownSeconds = Math.ceil(msUntil2027 / 1000);
    } else if (msUntil2027 <= 0 && msUntil2027 >= -30 * 3600_000) {
      phase = 'celebration';
    } else {
      phase = 'standby';
    }
  }

  const yearSuffix: '6' | '7' =
    phase === 'celebration' || msUntil2027 <= 0 ? '7' : '6';

  return {
    timeText: formatTimeText(date),
    dateText: formatDateText(date),
    weekdayText: WEEKDAYS[date.getDay()] ?? 'DAY',
    phase,
    countdownSeconds,
    msUntil2027,
    yearSuffix,
    isSimulated,
  };
}
