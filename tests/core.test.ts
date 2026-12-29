import assert from 'node:assert/strict';
import fs from 'node:fs';
import { test } from 'node:test';
import { DICTIONARIES, getTranslations } from '../src/i18n.ts';
import { computeVideoRect } from '../src/render/renderer.ts';
import { computeClockSnapshot, formatDurationCompact } from '../src/utils/time.ts';
import { computeExportCanvasSize, interpolateTrackingFrames } from '../src/utils/recorder.ts';
import { WaveDetector, computeRhythmGrade } from '../src/utils/waveDetector.ts';
import { computeLeadingEdgeCentroid } from '../src/vision/motionTracker.ts';
import {
  applyLowLightSharpenRGBA,
  buildGammaLut,
  computeLowLightProfile,
  computeRoiCropBox,
  mapRoiPointToNormalized,
} from '../src/vision/lowLightEnhance.ts';
import {
  nmsHandBoxes,
  parseYoloxPostOutput,
  rgbaToYoloxBgrFloat32,
  type OnnxHandBox,
} from '../src/vision/onnxHandDetector.ts';
import { sideToLabel } from '../src/vision/tracker.ts';
import {
  HandKalman2D,
  OneEuroFilter1D,
  OneEuroFilter2D,
  SideVoter,
  applyLowSpeedDeadzone,
  assignStablePersonIds,
  associateHandsToCorridors,
  associateHandsWithoutPose,
  clampToVisibleEdge,
  computeHandLandmarkAnchor,
  computeOnnxBoxAnchor,
  computePersonCorridors,
  computePosePalmAnchor,
  dedupeHandsSpatial,
  dedupeRawHandCandidates,
  detectFramingMode,
  groupHandsByHorizontalPairs,
  inferSideWithSpatialFallback,
  isActiveForegroundPerson,
  isOutlierJump,
  isValidHandGeometry,
  isWristRaisedNormalized,
  matchHandsToPoses,
  predictPointWithDamping,
  screenSideToLabel,
  synthesizeVirtualPersonsFromUnmatchedHands,
  type SlotTrackSnapshot,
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

test('isActiveForegroundPerson filters back-facing static passersby while keeping active foreground people', () => {
  const baseBackPasserby = {
    noseVis: 0.08,
    leftEyeVis: 0.05,
    rightEyeVis: 0.05,
    leftShoulder: { x: 0.82, y: 0.52 },
    rightShoulder: { x: 0.94, y: 0.52 },
    leftShoulderVis: 0.82,
    rightShoulderVis: 0.78,
    leftWristVis: 0.12,
    rightWristVis: 0.1,
  };
  // 后排背身无脸无手路人 → 必须剔除
  assert.equal(isActiveForegroundPerson(baseBackPasserby, 0.48, [{ x: 0.35, y: 0.6 }, { x: 0.55, y: 0.6 }]), false);

  // 面向镜头前景人物（三人并排小肩宽）→ 必须保留
  const trioMember = {
    noseVis: 0.88,
    leftEyeVis: 0.85,
    rightEyeVis: 0.86,
    leftShoulder: { x: 0.42, y: 0.46 },
    rightShoulder: { x: 0.58, y: 0.46 },
    leftShoulderVis: 0.9,
    rightShoulderVis: 0.9,
    leftWristVis: 0.7,
    rightWristVis: 0.72,
  };
  assert.equal(isActiveForegroundPerson(trioMember, 0.18, []), true);

  // 低头背角但手掌就在附近活跃挥舞的前景主角 → 必须保留
  assert.equal(
    isActiveForegroundPerson(baseBackPasserby, 0.48, [{ x: 0.86, y: 0.56 }]),
    true,
  );
});

test('computePersonCorridors builds full-width solo corridor and midpoint-split trio corridors', () => {
  // 单人：放宽至全屏 [-0.14, 1.14] 支持大范围横跳
  const soloCorridors = computePersonCorridors(
    [{ stableId: 0, center: { x: 0.3, y: 0.45 }, lastSeenMs: 1000, shoulderWidth: 0.36 }],
    [],
    1050,
    700,
  );
  assert.equal(soloCorridors.length, 1);
  assert.equal(soloCorridors[0].minX, -0.14);
  assert.equal(soloCorridors[0].maxX, 1.14);

  // 三人：按中点硬隔离，且某人 Pose 短暂失联 400ms 护栏仍然稳固存在
  const trioCorridors = computePersonCorridors(
    [
      { stableId: 0, center: { x: 0.2, y: 0.45 }, lastSeenMs: 1000, shoulderWidth: 0.18 },
      { stableId: 1, center: { x: 0.5, y: 0.45 }, lastSeenMs: 600, shoulderWidth: 0.18 }, // 失联 400ms
      { stableId: 2, center: { x: 0.8, y: 0.45 }, lastSeenMs: 1000, shoulderWidth: 0.18 },
    ],
    [],
    1000,
    700,
  );
  assert.equal(trioCorridors.length, 3);
  assert.ok(Math.abs(trioCorridors[0].maxX - 0.35) < 0.001);
  assert.ok(Math.abs(trioCorridors[1].minX - 0.35) < 0.001);
  assert.ok(Math.abs(trioCorridors[1].maxX - 0.65) < 0.001);
  assert.ok(Math.abs(trioCorridors[2].minX - 0.65) < 0.001);
});

test('associateHandsToCorridors prevents cross-person hand swapping when middle hand drops', () => {
  const corridors = computePersonCorridors(
    [
      { stableId: 0, center: { x: 0.2, y: 0.45 }, lastSeenMs: 1000, shoulderWidth: 0.18 },
      { stableId: 1, center: { x: 0.5, y: 0.45 }, lastSeenMs: 1000, shoulderWidth: 0.18 },
      { stableId: 2, center: { x: 0.8, y: 0.45 }, lastSeenMs: 1000, shoulderWidth: 0.18 },
    ],
    [],
    1000,
    700,
  );
  // 中间人右手漏检，仅剩 5 只手：绝不能错配或整体平移串联
  const candidates = [
    { index: 0, wrist: { x: 0.13, y: 0.55 }, hintSide: 'Left' as const, hintScore: 0.9 },
    { index: 1, wrist: { x: 0.27, y: 0.52 }, hintSide: 'Right' as const, hintScore: 0.9 },
    { index: 2, wrist: { x: 0.43, y: 0.54 }, hintSide: 'Left' as const, hintScore: 0.88 },
    { index: 3, wrist: { x: 0.73, y: 0.51 }, hintSide: 'Left' as const, hintScore: 0.91 },
    { index: 4, wrist: { x: 0.87, y: 0.53 }, hintSide: 'Right' as const, hintScore: 0.89 },
  ];
  const assigns = associateHandsToCorridors(candidates, corridors, new Map());
  assert.equal(assigns.length, 5);
  const byIdx = new Map(assigns.map((a) => [a.handIndex, `${a.personIndex}:${a.side}`]));
  assert.equal(byIdx.get(0), '0:Left');
  assert.equal(byIdx.get(1), '0:Right');
  assert.equal(byIdx.get(2), '1:Left');
  assert.equal(byIdx.get(3), '2:Left');
  assert.equal(byIdx.get(4), '2:Right');

  // 单人高速甩手脱离 Pose 腕部：借助前向预测轨迹仍锁回原 p0-Left
  const soloCorridor = computePersonCorridors(
    [{ stableId: 0, center: { x: 0.5, y: 0.5 }, lastSeenMs: 1000, shoulderWidth: 0.4 }],
    [],
    1000,
    700,
  );
  const prevTracks = new Map<string, SlotTrackSnapshot>([
    [
      'p0-Left',
      {
        id: 'p0-Left',
        personIndex: 0,
        side: 'Left',
        wrist: { x: 0.28, y: 0.48 },
        predictedWrist: { x: 0.26, y: 0.22 },
        ageMs: 33,
        seenStreak: 6,
      },
    ],
  ]);
  const soloAssign = associateHandsToCorridors(
    [{ index: 0, wrist: { x: 0.25, y: 0.2 }, hintSide: 'Left', hintScore: 0.85 }],
    soloCorridor,
    prevTracks,
  );
  assert.equal(soloAssign[0]?.slotId, 'p0-Left');
});

test('isOutlierJump allows fast vertical swings matching prediction while blocking horizontal teleports', () => {
  // 高速垂直向上挥舞且紧贴预测点 → 必须放行不断连
  assert.equal(
    isOutlierJump({ x: 0.3, y: 0.65 }, { x: 0.31, y: 0.32 }, 0.033, 3.2, { x: 0.31, y: 0.34 }, 6.2),
    false,
  );
  // 水平瞬移乱飞 → 必须拦截
  assert.equal(
    isOutlierJump({ x: 0.2, y: 0.5 }, { x: 0.72, y: 0.5 }, 0.033, 3.2, { x: 0.22, y: 0.49 }, 6.2),
    true,
  );
});

test('associateHandsWithoutPose keeps stable hand IDs across frames in closeup mode', () => {
  const prevTracks = new Map<string, SlotTrackSnapshot>([
    [
      'p0-Left',
      {
        id: 'p0-Left',
        personIndex: 0,
        side: 'Left',
        wrist: { x: 0.32, y: 0.55 },
        predictedWrist: { x: 0.34, y: 0.42 },
        ageMs: 33,
        seenStreak: 5,
      },
    ],
    [
      'p0-Right',
      {
        id: 'p0-Right',
        personIndex: 0,
        side: 'Right',
        wrist: { x: 0.68, y: 0.45 },
        predictedWrist: { x: 0.66, y: 0.58 },
        ageMs: 33,
        seenStreak: 5,
      },
    ],
  ]);
  // 刻意打乱候选顺序并模拟靠近预测位置
  const assigns = associateHandsWithoutPose(
    [
      { index: 0, wrist: { x: 0.65, y: 0.6 }, hintSide: 'Right', hintScore: 0.85 },
      { index: 1, wrist: { x: 0.35, y: 0.4 }, hintSide: 'Left', hintScore: 0.85 },
    ],
    prevTracks,
    0,
  );
  const byIdx = new Map(assigns.map((a) => [a.handIndex, a.slotId]));
  assert.equal(byIdx.get(0), 'p0-Right');
  assert.equal(byIdx.get(1), 'p0-Left');
});

test('dedupeRawHandCandidates merges double-detected ghost hands before slot assignment', () => {
  const deduped = dedupeRawHandCandidates([
    { index: 0, wrist: { x: 0.3, y: 0.5 }, hintSide: 'Left', hintScore: 0.91 },
    { index: 1, wrist: { x: 0.32, y: 0.51 }, hintSide: 'Left', hintScore: 0.54 },
    { index: 2, wrist: { x: 0.72, y: 0.48 }, hintSide: 'Right', hintScore: 0.84 },
  ]);
  assert.equal(deduped.length, 2);
  assert.deepEqual(deduped.map((c) => c.index), [0, 2]);
});

test('synthesizeVirtualPersonsFromUnmatchedHands recovers missing trio member without breaking solo tracking', () => {
  // 单人仅 2 只手时绝不误派生虚拟人物
  assert.deepEqual(
    synthesizeVirtualPersonsFromUnmatchedHands(
      [{ x: 0.2, y: 0.5 }, { x: 0.8, y: 0.5 }],
      [{ center: { x: 0.5, y: 0.45 }, shoulderWidth: 0.32 }],
    ),
    [],
  );

  // 三人并排，Pose 漏检了左边第 1 人（只检出中间 0.52 和右边 0.80），但 Hand 检出全部 6 只真手
  const sixWrists = [
    { x: 0.14, y: 0.54 },
    { x: 0.28, y: 0.52 },
    { x: 0.46, y: 0.55 },
    { x: 0.58, y: 0.51 },
    { x: 0.74, y: 0.53 },
    { x: 0.86, y: 0.52 },
  ];
  const poseCenters = [
    { center: { x: 0.52, y: 0.46 }, shoulderWidth: 0.18 },
    { center: { x: 0.80, y: 0.46 }, shoulderWidth: 0.18 },
  ];
  const virtuals = synthesizeVirtualPersonsFromUnmatchedHands(sixWrists, poseCenters, 3);
  assert.equal(virtuals.length, 1);
  assert.ok(virtuals[0].center.x > 0.15 && virtuals[0].center.x < 0.28);

  const tracked = [
    { stableId: 0, center: poseCenters[0].center, lastSeenMs: 1000, shoulderWidth: 0.18 },
    { stableId: 1, center: poseCenters[1].center, lastSeenMs: 1000, shoulderWidth: 0.18 },
    { stableId: 2, center: virtuals[0].center, lastSeenMs: 1000, shoulderWidth: virtuals[0].shoulderWidth },
  ];
  const corridors = computePersonCorridors(tracked, [], 1000, 700);
  assert.equal(corridors.length, 3);

  const assigns = associateHandsToCorridors(
    sixWrists.map((w, i) => ({ index: i, wrist: w, hintSide: i % 2 === 0 ? 'Left' : 'Right', hintScore: 0.88 })),
    corridors,
    new Map(),
  );
  assert.equal(assigns.length, 6);
  const byIdx = new Map(assigns.map((a) => [a.handIndex, `${a.personIndex}:${a.side}`]));
  assert.equal(byIdx.get(0), '2:Left');
  assert.equal(byIdx.get(1), '2:Right');
  assert.equal(byIdx.get(2), '0:Left');
  assert.equal(byIdx.get(3), '0:Right');
  assert.equal(byIdx.get(4), '1:Left');
  assert.equal(byIdx.get(5), '1:Right');
});

test('computeExportCanvasSize preserves native resolution, aligns even dims, and scales bitrate', () => {
  // 1080p 竖屏：原样保留 1080×1920，给 22 Mbps
  const fhd = computeExportCanvasSize(1080, 1920);
  assert.deepEqual(fhd, { width: 1080, height: 1920, videoBitsPerSecond: 22_000_000 });

  // 720p 竖屏：原样保留 720×1280，给 16 Mbps
  const hd = computeExportCanvasSize(720, 1280);
  assert.deepEqual(hd, { width: 720, height: 1280, videoBitsPerSecond: 16_000_000 });

  // 4K 超大源视频：等比限幅长边 1920 且保持偶数
  const uhd = computeExportCanvasSize(3840, 2160);
  assert.equal(uhd.width, 1920);
  assert.equal(uhd.height, 1080);
  assert.equal(uhd.videoBitsPerSecond, 22_000_000);

  // 奇数尺寸强制对齐偶数
  const odd = computeExportCanvasSize(721, 1281);
  assert.equal(odd.width % 2, 0);
  assert.equal(odd.height % 2, 0);
});

test('interpolateTrackingFrames smoothly interpolates cached 30fps hands for 60fps export', () => {
  const f0 = {
    source: 'camera' as const,
    persons: [],
    hands: [{ ...makeHand('p0-Left', 'Left', '6', 0.4, 1.0, 0), anchor: { x: 0.2, y: 0.4 }, angle: 0 }],
    timestamp: 0,
    fps: 30,
    status: 'ok',
  };
  const f1 = {
    source: 'camera' as const,
    persons: [],
    hands: [{ ...makeHand('p0-Left', 'Left', '6', 0.6, 1.0, 33), anchor: { x: 0.4, y: 0.6 }, angle: 0.4 }],
    timestamp: 33,
    fps: 30,
    status: 'ok',
  };
  const samples = [
    { timeSec: 0, frame: f0 },
    { timeSec: 1 / 30, frame: f1 },
  ];

  // 正中时间点：精确插值到中点
  const mid = interpolateTrackingFrames(samples, 1 / 60);
  assert.equal(mid.hands.length, 1);
  assert.ok(Math.abs(mid.hands[0].anchor.x - 0.3) < 0.001);
  assert.ok(Math.abs(mid.hands[0].anchor.y - 0.5) < 0.001);
  assert.ok(Math.abs(mid.hands[0].angle - 0.2) < 0.001);

  // 越界时间返回首尾帧
  assert.equal(interpolateTrackingFrames(samples, -0.1).hands[0].anchor.x, 0.2);
  assert.equal(interpolateTrackingFrames(samples, 1.0).hands[0].anchor.x, 0.4);
});

test('computeLeadingEdgeCentroid biases toward motion leading edge to eliminate blur lag', () => {
  const gw = 64;
  const gh = 80;
  const diff = new Uint8Array(gw * gh);
  // 构造一段模拟低快门模糊拖尾的垂直条状运动像素（y = 20..50）
  for (let y = 20; y <= 50; y++) {
    for (let x = 28; x <= 34; x++) {
      diff[y * gw + x] = 40;
    }
  }
  const center = { x: 0.5, y: 0.45 };
  const neutral = computeLeadingEdgeCentroid(diff, gw, gh, 20, 42, 10, 60, center, true, 0);
  const movingUp = computeLeadingEdgeCentroid(diff, gw, gh, 20, 42, 10, 60, center, true, -2.5);
  const movingDown = computeLeadingEdgeCentroid(diff, gw, gh, 20, 42, 10, 60, center, true, 2.5);
  assert.ok(neutral && movingUp && movingDown);
  assert.ok(
    movingUp.point.y < neutral.point.y - 0.05,
    `Expected upward leading edge (${movingUp.point.y}) well above neutral (${neutral.point.y})`,
  );
  assert.ok(
    movingDown.point.y > neutral.point.y + 0.05,
    `Expected downward leading edge (${movingDown.point.y}) well below neutral (${neutral.point.y})`,
  );
});

test('synthesizeVirtualPersonsFromUnmatchedHands blocks stray solo reflection when requirePair is true', () => {
  // 单人前景主角 + 1 只远离主角的背景假手：requirePair=true 时必须拦截
  const blocked = synthesizeVirtualPersonsFromUnmatchedHands(
    [{ x: 0.36, y: 0.5 }, { x: 0.64, y: 0.5 }, { x: 0.92, y: 0.45 }],
    [{ center: { x: 0.5, y: 0.46 }, shoulderWidth: 0.34 }],
    3,
    true,
  );
  assert.deepEqual(blocked, []);

  // 成对 2 只离群真手依然可以合法派生
  const allowed = synthesizeVirtualPersonsFromUnmatchedHands(
    [{ x: 0.14, y: 0.5 }, { x: 0.24, y: 0.5 }, { x: 0.52, y: 0.5 }, { x: 0.68, y: 0.5 }],
    [{ center: { x: 0.6, y: 0.46 }, shoulderWidth: 0.28 }],
    3,
    true,
  );
  assert.equal(allowed.length, 1);
});

test('isOutlierJump and predictPointWithDamping support large solo vertical swings', () => {
  // 单人大振幅垂直甩手（单帧位移 0.42，maxSpeedY=8.5）必须放行不断连
  assert.equal(
    isOutlierJump({ x: 0.32, y: 0.72 }, { x: 0.33, y: 0.3 }, 0.033, 3.4, undefined, 8.5),
    false,
  );
  // 大初速度预测支持超过旧 0.095 限幅的垂直前向位移，同时严格限制水平偏移 <= 0.025
  const pred = predictPointWithDamping({ x: 0.5, y: 0.6 }, 3.0, -5.0, 0.04, 8, true);
  assert.ok(0.6 - pred.y > 0.1, `Expected large vertical step > 0.10, got ${0.6 - pred.y}`);
  assert.ok(Math.abs(pred.x - 0.5) <= 0.0251, `Expected tight horizontal clamp <= 0.025, got ${pred.x - 0.5}`);
});

test('isValidHandGeometry accepts side-profile hands while rejecting tiny noise and 1D lines', () => {
  // 1) 正面张开手掌
  const frontHand = Array.from({ length: 21 }, (_, i) => ({
    x: 0.5 + ((i % 5) - 2) * 0.015,
    y: 0.6 - Math.floor(i / 5) * 0.028,
  }));
  frontHand[0] = { x: 0.5, y: 0.65 };
  frontHand[5] = { x: 0.46, y: 0.56 };
  frontHand[9] = { x: 0.5, y: 0.55 };
  frontHand[17] = { x: 0.54, y: 0.57 };
  assert.equal(isValidHandGeometry(frontHand), true);

  // 2) 侧手 / 刀手：食指根到小指根投影极窄（palmWidth = 0.008），但指尖向上延伸 > 1.08 * palmLen
  const sideHand = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.55 }));
  sideHand[0] = { x: 0.5, y: 0.65 };
  sideHand[5] = { x: 0.496, y: 0.56 };
  sideHand[9] = { x: 0.5, y: 0.55 };
  sideHand[17] = { x: 0.504, y: 0.56 };
  sideHand[8] = { x: 0.512, y: 0.44 };
  sideHand[12] = { x: 0.51, y: 0.42 };
  sideHand[20] = { x: 0.495, y: 0.48 };
  assert.equal(isValidHandGeometry(sideHand), true);

  // 3) 极小噪点必须拒识
  const tinyNoise = Array.from({ length: 21 }, (_, i) => ({
    x: 0.5 + (i % 3) * 0.002,
    y: 0.5 + Math.floor(i / 3) * 0.002,
  }));
  assert.equal(isValidHandGeometry(tinyNoise), false);

  // 4) 退化 1D 直线必须拒识（minSpan < 0.008）
  const lineArtifact = Array.from({ length: 21 }, (_, i) => ({
    x: 0.5,
    y: 0.65 - i * 0.01,
  }));
  assert.equal(isValidHandGeometry(lineArtifact), false);
});

test('computePosePalmAnchor computes anatomical palm center and falls back to elbow extrapolation', () => {
  const withHandPts = computePosePalmAnchor(
    { x: 0.4, y: 0.6 },
    { x: 0.36, y: 0.5 },
    { x: 0.42, y: 0.48 },
    { x: 0.44, y: 0.55 },
    { x: 0.4, y: 0.78 },
    0.24,
  );
  assert.ok(withHandPts.palm.y < 0.56 && withHandPts.palm.y > 0.5);
  assert.ok(Number.isFinite(withHandPts.angle) && Math.abs(withHandPts.angle) <= 0.85);

  const elbowFallback = computePosePalmAnchor(
    { x: 0.6, y: 0.5 },
    undefined,
    undefined,
    undefined,
    { x: 0.5, y: 0.7 },
    0.24,
  );
  assert.ok(elbowFallback.palm.x > 0.6 && elbowFallback.palm.y < 0.5);
  assert.ok(elbowFallback.angle > 0, 'Tilting right from elbow should produce positive angle');
});

test('HandKalman2D tracks fast vertical reversal smoothly and coasts without NaN', () => {
  const kf = new HandKalman2D();
  // 向上快速移动
  for (let i = 0; i < 6; i++) {
    if (i > 0) kf.predict(0.033, true);
    kf.update(0.4, 0.7 - i * 0.05, 0.6);
  }
  const coast = kf.predict(0.033, true);
  assert.ok(coast.y < 0.45 && coast.vy < -0.5, `Expected upward coasting velocity, got vy=${coast.vy}`);

  // 拐点骤然反向向下
  const rev = kf.update(0.4, 0.56, 0.6);
  assert.ok(Number.isFinite(rev.x) && Number.isFinite(rev.y) && Number.isFinite(rev.vy));
  const rev2 = kf.predict(0.033, true);
  assert.ok(rev2.y > 0.48);

  // 异常 NaN 观测不污染状态
  const safe = kf.update(Number.NaN, Number.NaN, 1.0);
  assert.ok(Number.isFinite(safe.x) && Number.isFinite(safe.y) && Number.isFinite(safe.vy));
});

test('computeLowLightProfile avoids overexposing bright scenes while keeping ROI boost active', () => {
  const bright = computeLowLightProfile(165);
  const indoor = computeLowLightProfile(100);
  const dark = computeLowLightProfile(45);
  // 正常光照不触发全图 CSS 滤镜过曝，但 ROI 局部 Gamma 与锐化保持开启
  assert.equal(bright.cssFilter, 'none');
  assert.ok(bright.gamma < 0.9 && bright.sharpen >= 0.2);
  // 暗光下逐步增强全图提亮与 ROI 锐化
  assert.ok(indoor.brightness > bright.brightness && dark.brightness > indoor.brightness);
  assert.ok(dark.gamma < indoor.gamma && indoor.gamma < bright.gamma);
  assert.ok(dark.sharpen > indoor.sharpen);
  assert.match(dark.cssFilter, /^brightness\(.+\) contrast\(.+\) saturate\(.+\)$/);
});

test('applyLowLightSharpenRGBA brightens dark pixels and stays clamped within 0..255', () => {
  const w = 4;
  const h = 4;
  const data = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    data[i * 4] = i % 2 === 0 ? 40 : 250;
    data[i * 4 + 1] = 40;
    data[i * 4 + 2] = 40;
    data[i * 4 + 3] = 255;
  }
  const lut = buildGammaLut(0.6);
  applyLowLightSharpenRGBA(data, w, h, lut, 0.5);
  // 边缘像素（下标 0）直接经过 Gamma 提亮，应明显大于 40
  assert.ok(data[0] > 70, `Expected gamma-lifted pixel > 70, got ${data[0]}`);
  // 所有通道值保持在合法 0..255
  for (let i = 0; i < data.length; i++) {
    assert.ok(data[i] >= 0 && data[i] <= 255);
  }
  // Alpha 不变
  assert.equal(data[3], 255);
});

test('computeRoiCropBox and mapRoiPointToNormalized round-trip accurately for mirror on and off', () => {
  const vw = 720;
  const vh = 1280;
  for (const mirror of [true, false]) {
    const screenPt = { x: 0.34, y: 0.42 };
    const crop = computeRoiCropBox(screenPt, vw, vh, mirror, 0.4);
    assert.equal(crop.sw, crop.sh);
    // 屏幕目标点在未镜像原视频 ROI 中的归一化坐标应约为 (0.5, 0.5)
    const mapped = mapRoiPointToNormalized({ x: 0.5, y: 0.5 }, crop, vw, vh, mirror);
    assert.ok(
      Math.abs(mapped.x - screenPt.x) < 0.005,
      `mirror=${mirror}: expected x≈${screenPt.x}, got ${mapped.x}`,
    );
    assert.ok(
      Math.abs(mapped.y - screenPt.y) < 0.005,
      `mirror=${mirror}: expected y≈${screenPt.y}, got ${mapped.y}`,
    );
  }
});

test('rgbaToYoloxBgrFloat32 converts RGBA to BGR NCHW float32 in 0..255 range', () => {
  // 2x1 像素：左红 (255,10,20,255)，右蓝 (5,30,240,255)
  const rgba = new Uint8ClampedArray([255, 10, 20, 255, 5, 30, 240, 255]);
  const out = rgbaToYoloxBgrFloat32(rgba, 2, 1);
  assert.equal(out.length, 6);
  // B 通道
  assert.equal(out[0], 20);
  assert.equal(out[1], 240);
  // G 通道
  assert.equal(out[2], 10);
  assert.equal(out[3], 30);
  // R 通道
  assert.equal(out[4], 255);
  assert.equal(out[5], 5);
});

test('parseYoloxPostOutput extracts Hand(3), maps Left/Right IoU, mirrors coords, and filters tiny/low-score boxes', () => {
  // 每行 7 项：[batchno, classid, score, x1, y1, x2, y2]
  const raw = new Float32Array([
    0, 0, 0.95, 10, 10, 200, 300, // Body(0) 忽略
    0, 3, 0.72, 32, 64, 96, 128, // Hand(3) -> 归一化 [0.1,0.2,0.3,0.4]
    0, 4, 0.68, 34, 66, 94, 126, // Left-Hand(4) 高 IoU -> handedness=0
    0, 5, 0.52, 224, 96, 288, 160, // 高分 Right-Hand(5) 未被 Hand(3) 覆盖 -> 补充收入
    0, 3, 0.12, 100, 100, 160, 160, // 低分过滤
    0, 3, 0.88, 10, 10, 13, 13, // 超小噪点过滤
  ]);

  const unmirrored = parseYoloxPostOutput(raw, 320, 320, false, 0.24);
  assert.equal(unmirrored.length, 2);
  assert.equal(unmirrored[0].handedness, 0);
  assert.ok(Math.abs(unmirrored[0].cx - 0.2) < 0.005);
  assert.ok(Math.abs(unmirrored[0].cy - 0.3) < 0.005);
  assert.equal(unmirrored[1].handedness, 1);
  assert.ok(Math.abs(unmirrored[1].cx - 0.8) < 0.005);

  const mirrored = parseYoloxPostOutput(raw, 320, 320, true, 0.24);
  assert.equal(mirrored.length, 2);
  assert.ok(Math.abs(mirrored[0].cx - 0.8) < 0.005, `Expected mirrored cx≈0.8, got ${mirrored[0].cx}`);
  assert.ok(Math.abs(mirrored[1].cx - 0.2) < 0.005, `Expected mirrored cx≈0.2, got ${mirrored[1].cx}`);
});

test('nmsHandBoxes suppresses overlapping duplicates and keeps distinct hands', () => {
  const boxes: OnnxHandBox[] = [
    { cx: 0.3, cy: 0.5, x1: 0.2, y1: 0.4, x2: 0.4, y2: 0.6, score: 0.9, handedness: -1 },
    { cx: 0.31, cy: 0.51, x1: 0.21, y1: 0.41, x2: 0.41, y2: 0.61, score: 0.6, handedness: 0 },
    { cx: 0.7, cy: 0.5, x1: 0.6, y1: 0.4, x2: 0.8, y2: 0.6, score: 0.75, handedness: 1 },
  ];
  const kept = nmsHandBoxes(boxes, 0.45);
  assert.equal(kept.length, 2);
  assert.equal(kept[0].score, 0.9);
  assert.equal(kept[1].score, 0.75);
});

test('public/models ships lightweight YOLOX-Nano ONNX model and Apache-2.0 LICENSE', () => {
  const modelPath = new URL('../public/models/yolox_n_hand_320.onnx', import.meta.url);
  const licPath = new URL('../public/models/LICENSE-APACHE-2.0.txt', import.meta.url);
  assert.equal(fs.existsSync(modelPath), true);
  assert.equal(fs.existsSync(licPath), true);
  const sizeBytes = fs.statSync(modelPath).size;
  assert.ok(sizeBytes > 1_000_000 && sizeBytes < 10_000_000, `Unexpected model size: ${sizeBytes}`);
});

test('computeHandLandmarkAnchor and computeOnnxBoxAnchor align to palm center', () => {
  const lm = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.5 }));
  lm[0] = { x: 0.4, y: 0.66 };
  lm[5] = { x: 0.36, y: 0.54 };
  lm[9] = { x: 0.4, y: 0.52 };
  lm[10] = { x: 0.4, y: 0.46 };
  lm[17] = { x: 0.44, y: 0.55 };
  const handAnchor = computeHandLandmarkAnchor(lm);
  assert.ok(handAnchor.y > 0.52 && handAnchor.y < 0.57, `Unexpected handAnchor.y=${handAnchor.y}`);

  const boxAnchor = computeOnnxBoxAnchor({ cx: 0.4, cy: 0.52, y1: 0.4, y2: 0.66 });
  assert.ok(Math.abs(boxAnchor.x - handAnchor.x) < 0.01);
  assert.ok(Math.abs(boxAnchor.y - handAnchor.y) < 0.025, `Expected boxAnchor (${boxAnchor.y}) near handAnchor (${handAnchor.y})`);
});

test('applyLowSpeedDeadzone suppresses tiny jitter at low speed and passes fast swings untouched', () => {
  const prev = { x: 0.5, y: 0.5 };
  // 低速微颤（d = 0.005 < deadzone 0.0085）：抑制 > 85%
  const micro = applyLowSpeedDeadzone(prev, { x: 0.503, y: 0.504 }, 0.15);
  assert.ok(Math.hypot(micro.x - prev.x, micro.y - prev.y) < 0.0008);

  // 高速大幅位移（speedNorm >= 0.75）：100% 零延迟直通
  const fastTarget = { x: 0.503, y: 0.504 };
  const fastOut = applyLowSpeedDeadzone(prev, fastTarget, 1.2);
  assert.deepEqual(fastOut, fastTarget);

  // 过渡带连续单调（不跳变）
  const midLow = applyLowSpeedDeadzone(prev, { x: 0.512, y: 0.5 }, 0.1);
  const midHigh = applyLowSpeedDeadzone(prev, { x: 0.522, y: 0.5 }, 0.1);
  assert.ok(midLow.x > prev.x && midHigh.x > midLow.x && midHigh.x <= 0.522);
});

test('tuned OneEuroFilter2D holds steady against low-speed jitter while tracking fast swings', () => {
  const f = new OneEuroFilter2D(0.55, 0.14, 0.95, 1.45, 1.2);
  let maxDevY = 0;
  for (let i = 0; i < 30; i++) {
    const jy = i % 2 === 0 ? 0.01 : -0.01;
    const out = f.filter({ x: 0.5, y: 0.5 + jy }, i * 33);
    if (i >= 10) maxDevY = Math.max(maxDevY, Math.abs(out.y - 0.5));
  }
  assert.ok(maxDevY < 0.005, `Expected low-speed Y deviation < 0.005, got ${maxDevY}`);

  let last = { x: 0.5, y: 0.5 };
  for (let i = 30; i < 36; i++) {
    last = f.filter({ x: 0.5, y: 0.2 }, i * 33);
  }
  assert.ok(last.y < 0.26, `Expected fast vertical follow < 0.26, got ${last.y}`);
});
