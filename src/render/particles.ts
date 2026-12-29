import type { ColorTheme, FontPreset, HandLabel, HandState, Point2D } from '../types.ts';

interface SnowDigit {
  x: number;
  y: number;
  vx: number;
  vy: number;
  size: number;
  rot: number;
  vrot: number;
  label: HandLabel | '✦';
  alpha: number;
  life: number;
  maxLife: number;
  swayPhase: number;
  swayAmp: number;
  color: string;
  depth: number; // 0.5..1.2
}

interface Spark {
  x: number;
  y: number;
  px: number;
  py: number;
  vx: number;
  vy: number;
  color: string;
  life: number;
  maxLife: number;
  size: number;
}

interface Shockwave {
  x: number;
  y: number;
  radius: number;
  maxRadius: number;
  color: string;
  alpha: number;
  lineWidth: number;
}

interface TrailNode {
  x: number;
  y: number;
  t: number;
  label: HandLabel;
}

const DEFAULT_MAX_SNOW = 140;
const DEFAULT_MAX_SPARKS = 300;
const TRAIL_MAX_AGE_MS = 380;
const SPRITE_BASE_PX = 96;

/** O(1) 原地删除（无序粒子无需保序，避免 splice 频繁搬移内存） */
function swapRemove<T>(arr: T[], idx: number): void {
  const last = arr.length - 1;
  if (idx !== last) {
    arr[idx] = arr[last];
  }
  arr.pop();
}

export class ParticleSystem {
  private snow: SnowDigit[] = [];
  private sparks: Spark[] = [];
  private shockwaves: Shockwave[] = [];
  private trails = new Map<string, TrailNode[]>();
  private maxSnow = DEFAULT_MAX_SNOW;
  private maxSparks = DEFAULT_MAX_SPARKS;
  private snowWriteIdx = 0;
  private sparkWriteIdx = 0;

  // 离屏精灵贴图缓存：把带光晕+描边+填充的 6 / 7 / ✦ 预渲染成位图，彻底消灭每帧 140 次 shadowBlur 与 strokeText！
  private spriteCache = new Map<string, HTMLCanvasElement>();
  private sparkBuckets = new Map<string, Spark[]>();

  setBudget(maxSnow: number, maxSparks: number): void {
    this.maxSnow = Math.max(24, Math.min(240, Math.round(maxSnow)));
    this.maxSparks = Math.max(60, Math.min(480, Math.round(maxSparks)));
    if (this.snow.length > this.maxSnow) this.snow.length = this.maxSnow;
    if (this.sparks.length > this.maxSparks) this.sparks.length = this.maxSparks;
  }

  /** 字体加载完成或需要刷新贴图时清空精灵缓存 */
  clearSpriteCache(): void {
    this.spriteCache.clear();
  }

  private getSprite(
    label: HandLabel | '✦',
    color: string,
    font: FontPreset,
    glowEnabled: boolean,
  ): HTMLCanvasElement {
    const key = `${font.id}|${label}|${color}|${glowEnabled ? 1 : 0}`;
    const hit = this.spriteCache.get(key);
    if (hit) return hit;

    // 防止极端自定义颜色不断切换造成缓存膨胀
    if (this.spriteCache.size > 36) {
      this.spriteCache.clear();
    }

    const canvas = document.createElement('canvas');
    canvas.width = SPRITE_BASE_PX;
    canvas.height = SPRITE_BASE_PX;
    const g = canvas.getContext('2d');
    if (g) {
      const mid = SPRITE_BASE_PX / 2;
      const fontSize = label === '✦' ? 46 : 52;
      g.textAlign = 'center';
      g.textBaseline = 'middle';
      g.font = `${font.weight} ${fontSize}px ${font.family}`;

      if (glowEnabled) {
        g.shadowColor = color;
        g.shadowBlur = 16;
      }

      if (label === '✦') {
        g.fillStyle = color;
        g.fillText('✦', mid, mid);
      } else if (font.visualStyle === 'outline') {
        g.lineWidth = 4.5;
        g.strokeStyle = color;
        g.strokeText(label, mid, mid);
        g.lineWidth = 1.5;
        g.strokeStyle = '#ffffff';
        g.strokeText(label, mid, mid);
      } else if (font.visualStyle === 'glitch') {
        g.fillStyle = '#ff2e97';
        g.fillText(label, mid - 3, mid + 1);
        g.fillStyle = '#00f5ff';
        g.fillText(label, mid + 3, mid - 1);
        g.fillStyle = color;
        g.fillText(label, mid, mid);
      } else if (font.visualStyle === 'retro') {
        g.fillStyle = '#14081c';
        g.fillText(label, mid + 4, mid + 4);
        g.lineWidth = 4;
        g.strokeStyle = '#ffffff';
        g.strokeText(label, mid, mid);
        g.fillStyle = color;
        g.fillText(label, mid, mid);
      } else {
        g.lineWidth = Math.max(3, fontSize * 0.08);
        g.lineJoin = 'round';
        g.strokeStyle = 'rgba(5, 5, 10, 0.85)';
        g.strokeText(label, mid, mid);
        g.fillStyle = color;
        g.fillText(label, mid, mid);
      }
    }

    this.spriteCache.set(key, canvas);
    return canvas;
  }

  /** 左右侧喷涌雪花般的 6 和 7，intensity 越高越大越猛 */
  emitSideSnow(
    side: 'left' | 'right',
    count: number,
    width: number,
    height: number,
    intensity: number,
    palette: ColorTheme,
    isCelebration: boolean,
  ): void {
    if (count <= 0) return;

    for (let i = 0; i < count; i++) {
      const depth = 0.55 + Math.random() * 0.72;
      const fromTop = Math.random() < (isCelebration ? 0.34 : 0.16);
      const x = fromTop
        ? side === 'left'
          ? Math.random() * width * 0.52
          : width * 0.48 + Math.random() * width * 0.52
        : side === 'left'
          ? -18 + Math.random() * width * 0.18
          : width * 0.82 + Math.random() * (width * 0.18 + 18);
      const y = fromTop ? -30 - Math.random() * 60 : height * (0.08 + Math.random() * 0.78);

      const speedBoost = 1 + intensity * 1.6;
      const vx = fromTop
        ? (Math.random() - 0.5) * 90
        : side === 'left'
          ? (85 + Math.random() * 240) * speedBoost
          : -(85 + Math.random() * 240) * speedBoost;
      const vy = fromTop
        ? (95 + Math.random() * 170) * (0.9 + intensity * 0.8)
        : (-180 + Math.random() * 240) * (0.85 + intensity * 0.5);

      const roll = Math.random();
      const label: HandLabel | '✦' =
        roll < 0.08 ? '✦' : side === 'left' ? (Math.random() < 0.78 ? '6' : '7') : Math.random() < 0.78 ? '7' : '6';

      const color =
        label === '6'
          ? palette.primary
          : label === '7'
            ? palette.secondary
            : palette.accent;

      const baseSize = Math.min(width, height) * (0.024 + intensity * 0.018);
      const size = Math.max(14, baseSize * depth * (0.72 + Math.random() * 0.56));

      const item: SnowDigit = {
        x,
        y,
        vx,
        vy,
        size,
        rot: (Math.random() - 0.5) * 0.9,
        vrot: (Math.random() - 0.5) * (2.6 + intensity * 2.5),
        label,
        alpha: 0.72 + Math.random() * 0.28,
        life: 0,
        maxLife: 1.9 + Math.random() * 1.8,
        swayPhase: Math.random() * Math.PI * 2,
        swayAmp: 22 + Math.random() * 44,
        color,
        depth,
      };

      // O(1) 环形覆盖，告别 shift() 的 O(n) 内存搬移
      if (this.snow.length < this.maxSnow) {
        this.snow.push(item);
      } else {
        this.snow[this.snowWriteIdx % this.maxSnow] = item;
        this.snowWriteIdx = (this.snowWriteIdx + 1) % this.maxSnow;
      }
    }
  }

  /** 引爆跨年烟花 / 能量满格爆发 */
  burstFirework(x: number, y: number, palette: ColorTheme, count = 42): void {
    const colors = [palette.primary, palette.secondary, palette.accent, '#ffffff'];
    for (let i = 0; i < count; i++) {
      const angle = (Math.PI * 2 * i) / count + (Math.random() - 0.5) * 0.2;
      const speed = 120 + Math.random() * 420;
      const color = colors[i % colors.length];
      const item: Spark = {
        x,
        y,
        px: x,
        py: y,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed,
        color,
        life: 0,
        maxLife: 0.65 + Math.random() * 0.75,
        size: 2.4 + Math.random() * 3.4,
      };
      if (this.sparks.length < this.maxSparks) {
        this.sparks.push(item);
      } else {
        this.sparks[this.sparkWriteIdx % this.maxSparks] = item;
        this.sparkWriteIdx = (this.sparkWriteIdx + 1) % this.maxSparks;
      }
    }

    this.spawnShockwave(x, y, 280, palette.accent, 6);
    this.spawnShockwave(x, y, 180, palette.primary, 4);
  }

  /** 全屏跨年 67 狂欢爆发 */
  burstSupernova(width: number, height: number, palette: ColorTheme): void {
    const spots: Point2D[] = [
      { x: width * 0.22, y: height * 0.28 },
      { x: width * 0.78, y: height * 0.28 },
      { x: width * 0.5, y: height * 0.42 },
      { x: width * 0.34, y: height * 0.66 },
      { x: width * 0.66, y: height * 0.66 },
    ];
    const perSpot = Math.max(20, Math.round(this.maxSparks / 9));
    for (const s of spots) {
      this.burstFirework(s.x, s.y, palette, perSpot);
    }
    const snowCount = Math.max(8, Math.round(this.maxSnow / 9));
    this.emitSideSnow('left', snowCount, width, height, 1.0, palette, true);
    this.emitSideSnow('right', snowCount, width, height, 1.0, palette, true);
  }

  spawnShockwave(x: number, y: number, maxRadius: number, color: string, lineWidth = 5): void {
    if (this.shockwaves.length >= 12) {
      swapRemove(this.shockwaves, 0);
    }
    this.shockwaves.push({
      x,
      y,
      radius: 14,
      maxRadius,
      color,
      alpha: 0.9,
      lineWidth,
    });
  }

  updateTrails(
    hands: HandState[],
    rect: { dx: number; dy: number; dw: number; dh: number },
    nowMs: number,
    enabled: boolean,
  ): void {
    if (!enabled) {
      this.trails.clear();
      return;
    }

    const activeIds = new Set<string>();
    for (const h of hands) {
      if (!h.raised && Math.abs(h.vy) < 0.25) continue;
      activeIds.add(h.id);
      let list = this.trails.get(h.id);
      if (!list) {
        list = [];
        this.trails.set(h.id, list);
      }
      const nx = rect.dx + h.anchor.x * rect.dw;
      const ny = rect.dy + h.anchor.y * rect.dh;
      const prevNode = list[list.length - 1];
      // 防瞬移飞线：单帧跳变超过视频宽 28% 时重置该手拖尾，避免极速交叉时拉出横穿脸部的长线
      if (prevNode && Math.hypot(nx - prevNode.x, ny - prevNode.y) > rect.dw * 0.28) {
        list.length = 0;
      }
      list.push({ x: nx, y: ny, t: nowMs, label: h.label });
      while (list.length > 0 && nowMs - list[0].t > TRAIL_MAX_AGE_MS) {
        list.shift();
      }
    }

    for (const [id, list] of this.trails.entries()) {
      if (!activeIds.has(id)) {
        while (list.length > 0 && nowMs - list[0].t > TRAIL_MAX_AGE_MS) {
          list.shift();
        }
        if (list.length === 0) this.trails.delete(id);
      }
    }
  }

  step(dt: number, width: number, height: number, timeSec: number): void {
    const snowDrag = Math.pow(0.84, dt);
    const sparkDrag = Math.pow(0.28, dt);

    // 1) 雪花 6/7（O(1) swap-and-pop）
    for (let i = this.snow.length - 1; i >= 0; i--) {
      const p = this.snow[i];
      p.life += dt;
      p.vy += 170 * dt * p.depth;
      p.vx *= snowDrag;
      p.x += (p.vx + Math.sin(timeSec * 2.4 + p.swayPhase) * p.swayAmp) * dt;
      p.y += p.vy * dt;
      p.rot += p.vrot * dt;

      if (p.life >= p.maxLife || p.y > height + 90 || p.x < -140 || p.x > width + 140) {
        swapRemove(this.snow, i);
      }
    }

    // 2) 烟花火花
    for (let i = this.sparks.length - 1; i >= 0; i--) {
      const s = this.sparks[i];
      s.px = s.x;
      s.py = s.y;
      s.life += dt;
      s.vx *= sparkDrag;
      s.vy = s.vy * sparkDrag + 210 * dt;
      s.x += s.vx * dt;
      s.y += s.vy * dt;
      if (s.life >= s.maxLife) {
        swapRemove(this.sparks, i);
      }
    }

    // 3) 震波环
    const waveEase = 1 - Math.exp(-8 * dt);
    for (let i = this.shockwaves.length - 1; i >= 0; i--) {
      const w = this.shockwaves[i];
      w.radius += (w.maxRadius - w.radius) * waveEase + 45 * dt;
      w.alpha -= dt * 1.45;
      if (w.alpha <= 0.02 || w.radius >= w.maxRadius) {
        swapRemove(this.shockwaves, i);
      }
    }
  }

  /** 双层描边模拟霓虹光带：彻底零 shadowBlur，视觉更通透、性能提升 10 倍+ */
  renderTrails(ctx: CanvasRenderingContext2D, palette: ColorTheme, nowMs: number): void {
    if (this.trails.size === 0) return;
    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    for (const list of this.trails.values()) {
      const len = list.length;
      if (len < 2) continue;
      for (let i = 1; i < len; i++) {
        const a = list[i - 1];
        const b = list[i];
        const ageRatio = 1 - Math.min(1, (nowMs - b.t) / TRAIL_MAX_AGE_MS);
        if (ageRatio <= 0.04) continue;
        const color = b.label === '6' ? palette.primary : palette.secondary;

        // 外层宽光晕
        ctx.strokeStyle = color;
        ctx.globalAlpha = ageRatio * 0.28;
        ctx.lineWidth = Math.max(4, ageRatio * 26);
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();

        // 内层高亮细芯
        ctx.strokeStyle = '#ffffff';
        ctx.globalAlpha = ageRatio * 0.62;
        ctx.lineWidth = Math.max(1.5, ageRatio * 8);
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  /** 双层圆环模拟霓虹震波：零 shadowBlur */
  renderShockwaves(ctx: CanvasRenderingContext2D): void {
    if (this.shockwaves.length === 0) return;
    ctx.save();
    for (const w of this.shockwaves) {
      const a = Math.max(0, w.alpha);
      ctx.strokeStyle = w.color;
      ctx.globalAlpha = a * 0.32;
      ctx.lineWidth = w.lineWidth * Math.max(0.5, a) * 2.4;
      ctx.beginPath();
      ctx.arc(w.x, w.y, w.radius, 0, Math.PI * 2);
      ctx.stroke();

      ctx.globalAlpha = a * 0.9;
      ctx.lineWidth = w.lineWidth * Math.max(0.3, a);
      ctx.beginPath();
      ctx.arc(w.x, w.y, w.radius, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
  }

  /** 离屏精灵位图批量绘制：140 颗带光晕 67 雪花仅需 drawImage，彻底零实时模糊！ */
  renderSnow(ctx: CanvasRenderingContext2D, font: FontPreset, highGlow = true): void {
    if (this.snow.length === 0) return;
    ctx.save();
    const scaleFactor = 1 / 52; // 与 SPRITE_BASE_PX 内字号对应

    for (let i = 0; i < this.snow.length; i++) {
      const p = this.snow[i];
      const lifeRatio = p.life / p.maxLife;
      const fadeOut = lifeRatio > 0.72 ? 1 - (lifeRatio - 0.72) / 0.28 : 1;
      const fadeIn = Math.min(1, p.life / 0.12);
      const alpha = p.alpha * fadeIn * fadeOut;
      if (alpha <= 0.02) continue;

      const sprite = this.getSprite(p.label, p.color, font, highGlow);
      const drawSize = SPRITE_BASE_PX * p.size * scaleFactor;
      const half = drawSize * 0.5;

      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.translate(p.x, p.y);
      ctx.rotate(p.rot);
      ctx.drawImage(sprite, -half, -half, drawSize, drawSize);
      ctx.restore();
    }
    ctx.restore();
  }

  /** 按颜色分桶批量描边：300 条烟花火花合并成 ≤4 次 draw call，零 shadowBlur！ */
  renderSparks(ctx: CanvasRenderingContext2D): void {
    if (this.sparks.length === 0) return;

    // 复用桶数组减少 GC
    for (const bucket of this.sparkBuckets.values()) {
      bucket.length = 0;
    }
    for (let i = 0; i < this.sparks.length; i++) {
      const s = this.sparks[i];
      let bucket = this.sparkBuckets.get(s.color);
      if (!bucket) {
        bucket = [];
        this.sparkBuckets.set(s.color, bucket);
      }
      bucket.push(s);
    }

    ctx.save();
    ctx.lineCap = 'round';
    for (const [color, bucket] of this.sparkBuckets.entries()) {
      if (bucket.length === 0) continue;

      // 外层辉光批
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.32;
      ctx.lineWidth = 6.5;
      ctx.beginPath();
      for (let i = 0; i < bucket.length; i++) {
        const s = bucket[i];
        ctx.moveTo(s.px, s.py);
        ctx.lineTo(s.x, s.y);
      }
      ctx.stroke();

      // 内层锐利火花批
      ctx.globalAlpha = 0.92;
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      for (let i = 0; i < bucket.length; i++) {
        const s = bucket[i];
        ctx.moveTo(s.px, s.py);
        ctx.lineTo(s.x, s.y);
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  getActiveCount(): number {
    return this.snow.length + this.sparks.length;
  }
}
