import assert from 'node:assert/strict';
import { test } from 'node:test';
import { DICTIONARIES, getTranslations } from '../src/i18n.ts';
import { computeVideoRect } from '../src/render/renderer.ts';
import { computeClockSnapshot, formatDurationCompact } from '../src/utils/time.ts';
import { WaveDetector, computeRhythmGrade } from '../src/utils/waveDetector.ts';
import { sideToLabel } from '../src/vision/tracker.ts';
import {
  OneEuroFilter1D,
  SideVoter,
  assignStablePersonIds,
  clampToVisibleEdge,
  dedupeHandsSpatial,
  detectFramingMode,
  groupHandsByHorizontalPairs,
  inferSideWithSpatialFallback,
  isOutlierJump,
  isValidHandGeometry,
  isWristRaisedNormalized,
  matchHandsToPoses,
  predictPointWithDamping,
  screenSideToLabel,
} from '../src/vision/trackingMath.ts';
import type { HandState, PersonPose } from '../src/types.ts';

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

test('OneEuroFilter1D suppresses static jitter while tracking fast swings with low lag', () => {
  const f = new OneEuroFilter1D(1.5, 0.28, 1.0);
  // 静态抖动输入
  const outputs: number[] = [];
  for (let i = 0; i < 20; i++) {
    const jitter = i % 2 === 0 ? 0.012 : -0.012;
    outputs.push(f.filter(0.5 + jitter, i * 16));
  }
  const maxStaticDev = Math.max(...outputs.slice(5).map((v) => Math.abs(v - 0.5)));
  assert.ok(maxStaticDev < 0.008, `Expected jitter suppression < 0.008, got ${maxStaticDev}`);

  // 突然大幅快速挥动：滤波应快速跟上目标值
  let val = 0;
  for (let i = 20; i < 26; i++) {
    val = f.filter(0.2, i * 16);
  }
  assert.ok(val < 0.28, `Expected fast response < 0.28, got ${val}`);
});

test('isWristRaisedNormalized scales by shoulder width and applies hysteresis', () => {
  const shoulder = { x: 0.4, y: 0.4 };
  const elbow = { x: 0.38, y: 0.58 };
  // 远景小肩宽：手垂在 0.54 不应误判举起
  assert.equal(isWristRaisedNormalized(shoulder, elbow, { x: 0.38, y: 0.54 }, 0.12, false), false);
  // 举到胸肩上方应立即触发
  assert.equal(isWristRaisedNormalized(shoulder, elbow, { x: 0.38, y: 0.43 }, 0.12, false), true);
  // 保持态允许略低于触发线而不闪灭
  assert.equal(isWristRaisedNormalized(shoulder, elbow, { x: 0.38, y: 0.47 }, 0.12, true), true);
});

test('assignStablePersonIds prevents P1/P2 swapping when detection order flips', () => {
  const nextId = { value: 0 };
  const frame1 = assignStablePersonIds(
    [{ x: 0.25, y: 0.4 }, { x: 0.75, y: 0.4 }],
    [],
    1000,
    nextId,
  );
  assert.deepEqual(frame1.assignedIds, [0, 1]);

  // 下一帧 MediaPipe 把两人返回顺序反过来了
  const frame2 = assignStablePersonIds(
    [{ x: 0.76, y: 0.41 }, { x: 0.24, y: 0.39 }],
    frame1.updatedTracked,
    1033,
    nextId,
  );
  assert.deepEqual(frame2.assignedIds, [1, 0]);
});

test('matchHandsToPoses uses global min-cost assignment with handedness hints', () => {
  const person: PersonPose = {
    personIndex: 0,
    landmarks: [],
    shoulderWidth: 0.2,
    leftWrist: { x: 0.45, y: 0.45 },
    rightWrist: { x: 0.55, y: 0.45 },
  };
  // 交叉挥舞时两只手靠近中线，借助 hintSide 确保准确绑回真实左/右手
  const matches = matchHandsToPoses(
    [
      { index: 0, wrist: { x: 0.49, y: 0.45 }, hintSide: 'Right', hintScore: 0.92 },
      { index: 1, wrist: { x: 0.51, y: 0.45 }, hintSide: 'Left', hintScore: 0.92 },
    ],
    [person],
    new Map(),
  );
  const m0 = matches.find((m) => m.handIndex === 0);
  const m1 = matches.find((m) => m.handIndex === 1);
  assert.equal(m0?.side, 'Right');
  assert.equal(m1?.side, 'Left');
});

test('SideVoter ignores single-frame flip noise', () => {
  const voter = new SideVoter(5);
  voter.vote('Left', 0.85);
  voter.vote('Left', 0.85);
  voter.vote('Left', 0.85);
  // 单帧背面翻掌误判 Right，结果仍保持 Left
  assert.equal(voter.vote('Right', 0.78), 'Left');
});

test('detectFramingMode accurately separates seated, standing, and hands-only scenes', () => {
  // 无人体 → 仅双手
  assert.equal(detectFramingMode([], false, false), 'hands-only');

  // 超近景大肩宽 + 无髋无肘 → 仅双手
  const closeUp: PersonPose = {
    personIndex: 0,
    landmarks: [],
    shoulderWidth: 0.78,
    leftShoulder: { x: 0.12, y: 0.7 },
    rightShoulder: { x: 0.88, y: 0.7 },
  };
  assert.equal(detectFramingMode([closeUp], false, false), 'hands-only');

  // 坐姿近景：可见肩线在中下部、无髋部 → 坐姿
  const seated: PersonPose = {
    personIndex: 0,
    landmarks: [],
    shoulderWidth: 0.62,
    leftShoulder: { x: 0.2, y: 0.56 },
    rightShoulder: { x: 0.8, y: 0.56 },
  };
  assert.equal(detectFramingMode([seated], false, true), 'seated');

  // 站姿：可见髋部 → 站姿
  const standing: PersonPose = {
    personIndex: 0,
    landmarks: [],
    shoulderWidth: 0.52,
    leftShoulder: { x: 0.24, y: 0.36 },
    rightShoulder: { x: 0.76, y: 0.36 },
  };
  assert.equal(detectFramingMode([standing], true, true), 'standing');
});

test('inferSideWithSpatialFallback prevents motion-blur palm flips', () => {
  // 镜像自拍模式下：手在画面极左（0.22），即使模型低置信度误判为 Right，应纠正为真实 Left
  assert.equal(
    inferSideWithSpatialFallback(0.22, 0.5, true, 'Right', 0.68, 'hands-only'),
    'Left',
  );
  // 非镜像视频模式下：手在画面极左（0.22）对应真实 Right
  assert.equal(
    inferSideWithSpatialFallback(0.22, 0.5, false, 'Left', 0.68, 'seated'),
    'Right',
  );
});

test('isWristRaisedNormalized handles seated and hands-only low chest waves', () => {
  const shoulder = { x: 0.2, y: 0.58 };
  // 坐姿胸前挥手（y = 0.82，低于肩但仍在活跃挥手区）
  assert.equal(
    isWristRaisedNormalized(shoulder, undefined, { x: 0.25, y: 0.82 }, 0.62, false, 'seated', 0.2),
    true,
  );
  // 仅双手超近景：手在 y = 0.91 挥舞依然稳定贴 6/7
  assert.equal(
    isWristRaisedNormalized(undefined, undefined, { x: 0.3, y: 0.91 }, 0.2, false, 'hands-only', 0.1),
    true,
  );
});

test('screenSideToLabel defaults hand near 202 (screen-left) to 6', () => {
  assert.equal(screenSideToLabel(true, 'near-202-6', true), '6');
  assert.equal(screenSideToLabel(false, 'near-202-6', true), '7');
  // 202 放右侧时，靠近 202 的屏幕右侧手变成 6
  assert.equal(screenSideToLabel(false, 'near-202-6', false), '6');
  assert.equal(screenSideToLabel(true, 'near-202-6', false), '7');
});

test('isValidHandGeometry rejects implausibly tiny or huge false positives', () => {
  const makeHandLm = (palmLen: number, palmWidth: number) => {
    const arr = new Array(21).fill(null).map(() => ({ x: 0.5, y: 0.5 }));
    arr[0] = { x: 0.5, y: 0.6 };
    arr[9] = { x: 0.5, y: 0.6 - palmLen };
    arr[5] = { x: 0.5 - palmWidth * 0.5, y: 0.6 - palmLen };
    arr[17] = { x: 0.5 + palmWidth * 0.5, y: 0.6 - palmLen };
    return arr;
  };
  assert.equal(isValidHandGeometry(makeHandLm(0.12, 0.09)), true);
  // 太小的背景噪声
  assert.equal(isValidHandGeometry(makeHandLm(0.01, 0.01)), false);
  // 过大铺满画面的误检
  assert.equal(isValidHandGeometry(makeHandLm(0.45, 0.3)), false);
});

test('groupHandsByHorizontalPairs preserves all 6 hands in a trio and pairs them left-to-right', () => {
  const raw6: HandState[] = [
    { ...makeHand('a', 'Left', '6', 0.5, 0, 100), anchor: { x: 0.78, y: 0.5 }, wrist: { x: 0.78, y: 0.52 }, confidence: 0.8 },
    { ...makeHand('b', 'Left', '6', 0.5, 0, 100), anchor: { x: 0.18, y: 0.5 }, wrist: { x: 0.18, y: 0.52 }, confidence: 0.82 },
    { ...makeHand('c', 'Left', '6', 0.5, 0, 100), anchor: { x: 0.45, y: 0.5 }, wrist: { x: 0.45, y: 0.52 }, confidence: 0.75 },
    { ...makeHand('d', 'Left', '6', 0.5, 0, 100), anchor: { x: 0.68, y: 0.5 }, wrist: { x: 0.68, y: 0.52 }, confidence: 0.79 },
    { ...makeHand('e', 'Left', '6', 0.5, 0, 100), anchor: { x: 0.28, y: 0.5 }, wrist: { x: 0.28, y: 0.52 }, confidence: 0.88 },
    { ...makeHand('f', 'Left', '6', 0.5, 0, 100), anchor: { x: 0.55, y: 0.5 }, wrist: { x: 0.55, y: 0.52 }, confidence: 0.84 },
  ];
  const paired = groupHandsByHorizontalPairs(raw6, 'near-202-6', true, 0.055);
  assert.equal(paired.length, 6);
  assert.deepEqual(
    paired.map((h) => `${h.personIndex}:${h.label}`),
    ['0:6', '0:7', '1:6', '1:7', '2:6', '2:7'],
  );
});

test('dedupeHandsSpatial eliminates duplicate 6/7 artifacts for a single person', () => {
  const h6High: HandState = { ...makeHand('p0-Left', 'Left', '6', 0.4, 0, 100), anchor: { x: 0.25, y: 0.4 }, confidence: 0.9 };
  const h6Dup: HandState = { ...makeHand('p1-Left', 'Left', '6', 0.42, 0, 100), anchor: { x: 0.28, y: 0.42 }, confidence: 0.55 };
  const h6Far: HandState = { ...makeHand('p2-Left', 'Left', '6', 0.7, 0, 100), anchor: { x: 0.65, y: 0.7 }, confidence: 0.4 };
  const h7High: HandState = { ...makeHand('p0-Right', 'Right', '7', 0.45, 0, 100), anchor: { x: 0.75, y: 0.45 }, confidence: 0.88 };

  // 单人强锁：只保留置信度最高的一个 6 和一个 7
  const singleResult = dedupeHandsSpatial([h6High, h6Dup, h6Far, h7High], 0.14, true);
  assert.equal(singleResult.length, 2);
  assert.equal(singleResult.filter((h) => h.label === '6').length, 1);
  assert.equal(singleResult.filter((h) => h.label === '7').length, 1);

  // 多人模式：剔除重叠副本 h6Dup，保留距离足够远的 h6Far
  const multiResult = dedupeHandsSpatial([h6High, h6Dup, h6Far, h7High], 0.14, false);
  assert.equal(multiResult.length, 3);

  // 三人肩并肩近距：不同人的异侧手距离仅 0.085，跨人模式必须同时保留两人双手
  const p0Right: HandState = { ...makeHand('p0-Right', 'Right', '7', 0.5, 0, 100), personIndex: 0, anchor: { x: 0.36, y: 0.5 }, wrist: { x: 0.36, y: 0.52 }, confidence: 0.85 };
  const p1Left: HandState = { ...makeHand('p1-Left', 'Left', '6', 0.5, 0, 100), personIndex: 1, anchor: { x: 0.445, y: 0.5 }, wrist: { x: 0.445, y: 0.52 }, confidence: 0.82 };
  const trioResult = dedupeHandsSpatial([p0Right, p1Left], 0.11, false);
  assert.equal(trioResult.length, 2);
});

test('isOutlierJump and predictPointWithDamping prevent flying 6/7 artifacts', () => {
  assert.equal(isOutlierJump({ x: 0.2, y: 0.5 }, { x: 0.8, y: 0.5 }, 0.033), true);
  assert.equal(isOutlierJump({ x: 0.2, y: 0.5 }, { x: 0.24, y: 0.46 }, 0.033), false);

  const pred = predictPointWithDamping({ x: 0.3, y: 0.5 }, 0, -2.0, 0.025, 10);
  assert.ok(pred.y < 0.5 && pred.y > 0.41, `Expected smooth upward prediction, got ${pred.y}`);
  // 缓冲带撞边保护 + 最大单步限幅（允许略微超出视频边缘至 -0.05）
  const clamped = predictPointWithDamping({ x: 0.3, y: 0.02 }, 0, -10.0, 0.1, 0);
  assert.ok(clamped.y >= -0.05 && clamped.y <= 1.05);
  // NaN 免疫校验
  const safe = predictPointWithDamping({ x: Number.NaN, y: 0.5 }, Number.NaN, Number.NaN, Number.NaN, 10);
  assert.ok(Number.isFinite(safe.x) && Number.isFinite(safe.y));
  // 上下优先断言：相同初速度下，Y 轴预测位移应显著大于 X 轴，防止左右乱飘
  const vp = predictPointWithDamping({ x: 0.5, y: 0.5 }, 2.5, -2.5, 0.04, 10, true);
  assert.ok(Math.abs(vp.y - 0.5) > Math.abs(vp.x - 0.5) * 2.5, 'Vertical prediction should strongly dominate horizontal');
  // 边缘安全吸附校验：配合居中缩小缓冲带，允许略微超出视频边缘 (-0.06..1.06)
  assert.deepEqual(clampToVisibleEdge({ x: -0.1, y: 1.2 }), { x: -0.06, y: 1.05 });
});

test('WaveDetector stays immune to NaN hand velocity', () => {
  const wd = new WaveDetector();
  const res = wd.update([makeHand('L', 'Left', '6', 0.4, Number.NaN, 100)], 100, true);
  assert.ok(Number.isFinite(res.smoothedHz) && Number.isFinite(res.intensity));
});

test('computeVideoRect prioritizes video width with centered padding for edge hand tracking', () => {
  // 横屏 1280×720 三人视频放入 980×986 方屏：默认 86% 居中缩放留出边缘追踪缓冲带
  const r = computeVideoRect(980, 986, 1280, 720);
  assert.equal(Math.round(r.dw), Math.round(980 * 0.86));
  assert.ok(r.dx > 0 && r.dy > 0);

  // 竖屏 720×1280 视频放入极宽 1600×600 画布：回退等比 contain，确保头部与双手不被裁掉
  const rv = computeVideoRect(1600, 600, 720, 1280);
  assert.ok(rv.dh <= 600 * 0.86 + 0.5 && rv.dw < 1600);
});
