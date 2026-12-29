import assert from 'node:assert/strict';
import { test } from 'node:test';
import { DICTIONARIES, getTranslations } from '../src/i18n.ts';
import { computeClockSnapshot, formatDurationCompact } from '../src/utils/time.ts';
import { WaveDetector, computeRhythmGrade } from '../src/utils/waveDetector.ts';
import { sideToLabel } from '../src/vision/tracker.ts';
import type { HandState } from '../src/types.ts';

function makeHand(
  id: string,
  side: 'Left' | 'Right',
  label: '6' | '7',
  y: number,
  vy: number,
  t: number,
): HandState {
  return {
    id,
    personIndex: 0,
    anatomicalSide: side,
    label,
    anchor: { x: side === 'Left' ? 0.35 : 0.65, y },
    wrist: { x: side === 'Left' ? 0.35 : 0.65, y },
    angle: 0,
    raised: true,
    confidence: 0.95,
    vy,
    timestamp: t,
  };
}

test('sideToLabel supports both mapping modes accurately', () => {
  assert.equal(sideToLabel('Left', 'left6-right7'), '6');
  assert.equal(sideToLabel('Right', 'left6-right7'), '7');
  assert.equal(sideToLabel('Left', 'left7-right6'), '7');
  assert.equal(sideToLabel('Right', 'left7-right6'), '6');
});

test('computeClockSnapshot handles standby, countdown, and celebration transitions', () => {
  const before = new Date('2026-12-29T20:15:30').getTime();
  const snapStandby = computeClockSnapshot(before, {
    mode: 'auto',
    startedAtMs: before,
    countdownDurationSec: 10,
  });
  assert.equal(snapStandby.phase, 'standby');
  assert.equal(snapStandby.yearSuffix, '6');
  assert.equal(snapStandby.timeText, '20:15:30');
  assert.equal(snapStandby.isSimulated, false);

  const realCountdownMs = new Date('2026-12-31T23:59:55').getTime();
  const snapRealCountdown = computeClockSnapshot(realCountdownMs, {
    mode: 'auto',
    startedAtMs: realCountdownMs,
    countdownDurationSec: 10,
  });
  assert.equal(snapRealCountdown.phase, 'countdown');
  assert.equal(snapRealCountdown.countdownSeconds, 5);

  const realNewYearMs = new Date('2027-01-01T00:00:02').getTime();
  const snapRealNY = computeClockSnapshot(realNewYearMs, {
    mode: 'auto',
    startedAtMs: realNewYearMs,
    countdownDurationSec: 10,
  });
  assert.equal(snapRealNY.phase, 'celebration');
  assert.equal(snapRealNY.yearSuffix, '7');

  // 模拟跨年倒计时：第 4 秒应剩余 6 秒，顶部时间仍保持真实日期时间
  const simStart = before;
  const snapSimCount = computeClockSnapshot(simStart + 4000, {
    mode: 'countdown',
    startedAtMs: simStart,
    countdownDurationSec: 10,
  });
  assert.equal(snapSimCount.phase, 'countdown');
  assert.equal(snapSimCount.countdownSeconds, 6);
  assert.equal(snapSimCount.isSimulated, true);
  assert.equal(snapSimCount.timeText, '20:15:34');

  // 模拟倒计时结束自动转入狂欢态
  const snapSimDone = computeClockSnapshot(simStart + 10_500, {
    mode: 'countdown',
    startedAtMs: simStart,
    countdownDurationSec: 10,
  });
  assert.equal(snapSimDone.phase, 'celebration');
  assert.equal(snapSimDone.yearSuffix, '7');
});

test('WaveDetector distinguishes fast alternating waves from slow waves and emits more 67 snow', () => {
  const slowDetector = new WaveDetector();
  const fastDetector = new WaveDetector();

  let slowLeft = 0;
  let slowRight = 0;
  let fastLeft = 0;
  let fastRight = 0;
  let lastFastMetrics = fastDetector.update([], 0, true);

  // 模拟 2.5 秒（60 fps）
  for (let i = 1; i <= 150; i++) {
    const t = i * (1000 / 60);
    const sec = t / 1000;

    // 慢挥：0.8 Hz 反相
    const slowFreq = 0.8;
    const sY6 = 0.45 + Math.sin(sec * Math.PI * 2 * slowFreq) * 0.2;
    const sY7 = 0.45 + Math.sin(sec * Math.PI * 2 * slowFreq + Math.PI) * 0.2;
    const sVy6 = Math.cos(sec * Math.PI * 2 * slowFreq) * Math.PI * 2 * slowFreq * 0.2;
    const sVy7 = -sVy6;
    const sm = slowDetector.update(
      [makeHand('L', 'Left', '6', sY6, sVy6, t), makeHand('R', 'Right', '7', sY7, sVy7, t)],
      t,
      true,
    );
    slowLeft += sm.emitLeft;
    slowRight += sm.emitRight;

    // 快挥：2.8 Hz 反相
    const fastFreq = 2.8;
    const fY6 = 0.45 + Math.sin(sec * Math.PI * 2 * fastFreq) * 0.22;
    const fY7 = 0.45 + Math.sin(sec * Math.PI * 2 * fastFreq + Math.PI) * 0.22;
    const fVy6 = Math.cos(sec * Math.PI * 2 * fastFreq) * Math.PI * 2 * fastFreq * 0.22;
    const fVy7 = -fVy6;
    lastFastMetrics = fastDetector.update(
      [makeHand('L', 'Left', '6', fY6, fVy6, t), makeHand('R', 'Right', '7', fY7, fVy7, t)],
      t,
      true,
    );
    fastLeft += lastFastMetrics.emitLeft;
    fastRight += lastFastMetrics.emitRight;
  }

  assert.equal(lastFastMetrics.isAlternating, true);
  assert.ok(lastFastMetrics.smoothedHz > 1.8, `Expected fast smoothedHz > 1.8, got ${lastFastMetrics.smoothedHz}`);
  assert.ok(fastLeft + fastRight > (slowLeft + slowRight) * 2, 'Fast waving should emit far more 67 snowflakes');
  assert.ok(lastFastMetrics.score > 0);
  assert.ok(lastFastMetrics.maxCombo >= 4);
});

test('i18n dictionaries stay in sync between zh and en', () => {
  const zh = DICTIONARIES.zh;
  const en = DICTIONARIES.en;
  assert.deepEqual(Object.keys(zh).sort(), Object.keys(en).sort());
  assert.deepEqual(Object.keys(zh.themes).sort(), Object.keys(en.themes).sort());
  assert.deepEqual(Object.keys(zh.fonts).sort(), Object.keys(en.fonts).sort());
  assert.deepEqual(Object.keys(zh.filters).sort(), Object.keys(en.filters).sort());

  // 确认语言切换后的倒计时单位
  const twoDaysMs = 2 * 86400_000 + 3 * 3600_000 + 4 * 60_000 + 5_000;
  assert.equal(formatDurationCompact(twoDaysMs, getTranslations('zh').dayUnit), '2天 03:04:05');
  assert.equal(formatDurationCompact(twoDaysMs, getTranslations('en').dayUnit), '2D 03:04:05');
});

test('computeRhythmGrade returns expected tiers', () => {
  assert.equal(computeRhythmGrade(0), 'START');
  assert.equal(computeRhythmGrade(500), 'C');
  assert.equal(computeRhythmGrade(1500), 'B');
  assert.equal(computeRhythmGrade(3000), 'A');
  assert.equal(computeRhythmGrade(5500), 'S');
  assert.equal(computeRhythmGrade(9000), 'S+');
});
