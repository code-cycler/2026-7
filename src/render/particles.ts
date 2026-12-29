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

const MAX_SNOW = 140;
const MAX_SPARKS = 320;
const TRAIL_MAX_AGE_MS = 380;

export class ParticleSystem {
  private snow: SnowDigit[] = [];
  private sparks: Spark[] = [];
  private shockwaves: Shockwave[] = [];
  private trails = new Map<string, TrailNode[]>();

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
      if (this.snow.length >= MAX_SNOW) {
        this.snow.shift();
      }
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

      this.snow.push({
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
      });
    }
  }

  /** 引爆跨年烟花 / 能量满格爆发 */
  burstFirework(x: number, y: number, palette: ColorTheme, count = 48): void {
    const colors = [palette.primary, palette.secondary, palette.accent, '#ffffff'];
    for (let i = 0; i < count; i++) {
      if (this.sparks.length >= MAX_SPARKS) this.sparks.shift();
      const angle = (Math.PI * 2 * i) / count + (Math.random() - 0.5) * 0.2;
      const speed = 120 + Math.random() * 420;
      const color = colors[i % colors.length];
      this.sparks.push({
        x,
        y,
        px: x,
        py: y,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed,
        color,
        life: 0,
        maxLife: 0.65 + Math.random() * 0.75,
        size: 2.2 + Math.random() * 3.5,
      });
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
    for (const s of spots) {
      this.burstFirework(s.x, s.y, palette, 38);
    }
    this.emitSideSnow('left', 18, width, height, 1.0, palette, true);
    this.emitSideSnow('right', 18, width, height, 1.0, palette, true);
  }

  spawnShockwave(x: number, y: number, maxRadius: number, color: string, lineWidth = 5): void {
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

  updateTrails(hands: HandState[], width: number, height: number, nowMs: number, enabled: boolean): void {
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
      list.push({ x: h.anchor.x * width, y: h.anchor.y * height, t: nowMs, label: h.label });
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
    // 1) 雪花 6/7
    for (let i = this.snow.length - 1; i >= 0; i--) {
      const p = this.snow[i];
      p.life += dt;
      p.vy += 170 * dt * p.depth; // 轻微雪花重力
      p.vx *= Math.pow(0.84, dt);
      p.x += (p.vx + Math.sin(timeSec * 2.4 + p.swayPhase) * p.swayAmp) * dt;
      p.y += p.vy * dt;
      p.rot += p.vrot * dt;

      if (p.life >= p.maxLife || p.y > height + 90 || p.x < -140 || p.x > width + 140) {
        this.snow.splice(i, 1);
      }
    }

    // 2) 烟花火花
    for (let i = this.sparks.length - 1; i >= 0; i--) {
      const s = this.sparks[i];
      s.px = s.x;
      s.py = s.y;
      s.life += dt;
      s.vx *= Math.pow(0.28, dt);
      s.vy = s.vy * Math.pow(0.28, dt) + 210 * dt;
      s.x += s.vx * dt;
      s.y += s.vy * dt;
      if (s.life >= s.maxLife) {
        this.sparks.splice(i, 1);
      }
    }

    // 3) 震波环
    for (let i = this.shockwaves.length - 1; i >= 0; i--) {
      const w = this.shockwaves[i];
      w.radius += (w.maxRadius - w.radius) * (1 - Math.exp(-8 * dt)) + 45 * dt;
      w.alpha -= dt * 1.45;
      if (w.alpha <= 0.02 || w.radius >= w.maxRadius) {
        this.shockwaves.splice(i, 1);
      }
    }
  }

  renderTrails(ctx: CanvasRenderingContext2D, palette: ColorTheme, nowMs: number): void {
    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    for (const list of this.trails.values()) {
      if (list.length < 2) continue;
      for (let i = 1; i < list.length; i++) {
        const a = list[i - 1];
        const b = list[i];
        const ageRatio = 1 - Math.min(1, (nowMs - b.t) / TRAIL_MAX_AGE_MS);
        const color = b.label === '6' ? palette.primary : palette.secondary;
        ctx.strokeStyle = color;
        ctx.globalAlpha = ageRatio * 0.58;
        ctx.lineWidth = Math.max(2, ageRatio * 18);
        ctx.shadowColor = color;
        ctx.shadowBlur = 16;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  renderShockwaves(ctx: CanvasRenderingContext2D): void {
    ctx.save();
    for (const w of this.shockwaves) {
      ctx.globalAlpha = Math.max(0, w.alpha);
      ctx.strokeStyle = w.color;
      ctx.lineWidth = w.lineWidth * Math.max(0.3, w.alpha);
      ctx.shadowColor = w.color;
      ctx.shadowBlur = 22;
      ctx.beginPath();
      ctx.arc(w.x, w.y, w.radius, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
  }

  renderSnow(ctx: CanvasRenderingContext2D, font: FontPreset, palette: ColorTheme): void {
    ctx.save();
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    for (const p of this.snow) {
      const lifeRatio = p.life / p.maxLife;
      const fadeOut = lifeRatio > 0.72 ? 1 - (lifeRatio - 0.72) / 0.28 : 1;
      const fadeIn = Math.min(1, p.life / 0.12);
      const alpha = p.alpha * fadeIn * fadeOut;
      if (alpha <= 0.02) continue;

      ctx.save();
      ctx.translate(p.x, p.y);
      ctx.rotate(p.rot);
      ctx.globalAlpha = alpha;
      ctx.font = `${font.weight} ${Math.round(p.size)}px ${font.family}`;

      if (p.label === '✦') {
        ctx.fillStyle = palette.accent;
        ctx.shadowColor = palette.accent;
        ctx.shadowBlur = 14;
        ctx.fillText('✦', 0, 0);
      } else {
        ctx.shadowColor = p.color;
        ctx.shadowBlur = 14 * p.depth;
        ctx.lineWidth = Math.max(1.5, p.size * 0.06);
        ctx.strokeStyle = 'rgba(5, 5, 10, 0.78)';
        ctx.strokeText(p.label, 0, 0);
        ctx.fillStyle = p.color;
        ctx.fillText(p.label, 0, 0);
      }
      ctx.restore();
    }
    ctx.restore();
  }

  renderSparks(ctx: CanvasRenderingContext2D): void {
    ctx.save();
    ctx.lineCap = 'round';
    for (const s of this.sparks) {
      const alpha = Math.max(0, 1 - s.life / s.maxLife);
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.size * alpha;
      ctx.shadowColor = s.color;
      ctx.shadowBlur = 12;
      ctx.beginPath();
      ctx.moveTo(s.px, s.py);
      ctx.lineTo(s.x, s.y);
      ctx.stroke();
    }
    ctx.restore();
  }

  getActiveCount(): number {
    return this.snow.length + this.sparks.length;
  }
}
