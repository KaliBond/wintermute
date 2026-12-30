import { useEffect, useRef } from "react";
import {
  anchorY,
  bond,
  EDGES,
  LAYER_ANCHOR,
  layerSpan,
  measure,
  NODES,
  type LayerId,
  type NodeId,
} from "@/lib/cams/model";
import { useCams } from "@/lib/cams/store";

type SimNode = {
  id: NodeId;
  x: number;
  y: number;
  vx: number;
  vy: number;
  phase: number;
  pin: boolean;
};

type Palette = {
  bg: string;
  fg: string;
  muted: string;
  faint: string;
  line: string;
  mythic: string;
  conduit: string;
  ground: string;
  stress: string;
};

const LAYER_COLOR: Record<LayerId, keyof Palette> = {
  mythic: "mythic",
  interface: "conduit",
  material: "ground",
};

const LAYER_GLOSS: Record<LayerId, string> = {
  mythic: "meaning",
  interface: "command",
  material: "metabolism",
};

function cssColor(name: string, fallback: string): string {
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return value || fallback;
}

function loadPalette(): Palette {
  return {
    bg: cssColor("--color-bg", "#f7f1e3"),
    fg: cssColor("--color-fg", "#1b2a33"),
    muted: cssColor("--color-muted", "#5a6e78"),
    faint: cssColor("--color-faint", "#6e6452"),
    line: cssColor("--color-line", "#dad2b8"),
    mythic: cssColor("--color-mythic", "#8c6232"),
    conduit: cssColor("--color-conduit", "#2f6f7d"),
    ground: cssColor("--color-ground", "#a34e30"),
    stress: cssColor("--color-stress", "#9c3428"),
  };
}

function parseColor(input: string): [number, number, number] {
  const s = input.trim();
  const hex = /^#?([0-9a-f]{6})$/i.exec(s);
  if (hex) {
    const h = hex[1];
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
  }
  const rgb = /rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)/i.exec(s);
  if (rgb) return [Number(rgb[1]), Number(rgb[2]), Number(rgb[3])];
  return [239, 231, 214];
}

function rgba(input: string, a: number): string {
  const [r, g, b] = parseColor(input);
  return `rgba(${Math.round(r)}, ${Math.round(g)}, ${Math.round(b)}, ${a})`;
}

function mix(a: string, b: string, t: number): string {
  const [ar, ag, ab] = parseColor(a);
  const [br, bg, bb] = parseColor(b);
  const u = Math.min(1, Math.max(0, t));
  const c = (x: number, y: number) => Math.round(x + (y - x) * u);
  return `rgb(${c(ar, br)}, ${c(ag, bg)}, ${c(ab, bb)})`;
}

function radiusFor(v: number): number {
  const t = Math.min(1, Math.max(0, (v + 6) / 24));
  return 18 + t * 22;
}

type Box = { x: number; y: number; w: number; h: number };

function overlaps(a: Box, b: Box): boolean {
  return Math.abs(a.x - b.x) * 2 < a.w + b.w && Math.abs(a.y - b.y) * 2 < a.h + b.h;
}

export function Field() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const surfaceNode = canvasRef.current;
    const wrap = wrapRef.current;
    if (!surfaceNode || !wrap) return;
    const penNode = surfaceNode.getContext("2d");
    if (!penNode) return;
    const surface: HTMLCanvasElement = surfaceNode;
    const pen: CanvasRenderingContext2D = penNode;

    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const palette = loadPalette();

    const sim: SimNode[] = NODES.map((n, i) => ({
      id: n.id,
      x: n.homeX,
      y: n.homeY,
      vx: 0,
      vy: 0,
      phase: (i / NODES.length) * Math.PI * 2,
      pin: false,
    }));

    const motes = EDGES.map((_, i) => (i % 5) / 5);
    const bandY: Record<LayerId, number> = { ...LAYER_ANCHOR };

    let zoom = 1;
    let panX = 0;
    let panY = 40;
    let alpha = reduce ? 0 : 1;
    let heatSeen = useCams.getState().heatPulse;
    let fitSeen = useCams.getState().fitPulse;
    let releaseSeen = useCams.getState().releasePulse;
    let epochSeen = useCams.getState().layoutEpoch;
    const history: { t: number; mean: number; sigma: number }[] = [];

    const pointers = new Map<number, { x: number; y: number }>();
    let dragId: NodeId | null = null;
    let panning = false;
    let moved = 0;
    let pinchDist = 0;
    let lastX = 0;
    let lastY = 0;
    let hover: NodeId | null = null;
    let userCam = false;
    let didSettleFit = false;

    function cssSize() {
      const rect = surface.getBoundingClientRect();
      return { w: rect.width, h: rect.height };
    }

    function resize() {
      const { w, h } = cssSize();
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      surface.width = Math.max(1, Math.floor(w * dpr));
      surface.height = Math.max(1, Math.floor(h * dpr));
      if (w > 0 && h > 0 && !userCam) fitView();
    }

    function worldFrom(clientX: number, clientY: number) {
      const rect = surface.getBoundingClientRect();
      const x = clientX - rect.left;
      const y = clientY - rect.top;
      return {
        sx: x,
        sy: y,
        wx: (x - rect.width / 2) / zoom - panX,
        wy: (y - rect.height / 2) / zoom - panY,
      };
    }

    function hitNode(wx: number, wy: number): NodeId | null {
      const st = useCams.getState();
      const m = measure(st.scores, st.sync, st.cptLive);
      let best: NodeId | null = null;
      let bestD = Infinity;
      for (const n of sim) {
        const reach = radiusFor(m.byId[n.id].v) + 14;
        const d = Math.hypot(n.x - wx, n.y - wy);
        if (d <= reach && d < bestD) {
          best = n.id;
          bestD = d;
        }
      }
      return best;
    }

    function fitView() {
      const { w, h } = cssSize();
      if (w < 20 || h < 20) return;
      let minX = Infinity;
      let maxX = -Infinity;
      let minY = Infinity;
      let maxY = -Infinity;
      for (const n of sim) {
        minX = Math.min(minX, n.x);
        maxX = Math.max(maxX, n.x);
        minY = Math.min(minY, n.y);
        maxY = Math.max(maxY, n.y);
      }
      const padX = 70;
      const padY = 64;
      const gutter = w > 720 ? 132 : 72;
      const topInset = 36;
      const bottomPad = w > 720 ? 150 : 20;
      const bw = maxX - minX + padX * 2;
      const bh = maxY - minY + padY * 2;
      zoom = Math.min(1.15, (w - gutter * 0.2) / bw, (h - topInset - bottomPad) / bh);
      zoom = Math.max(0.42, zoom);
      const cx = (minX + maxX) / 2;
      const cy = (minY + maxY) / 2;
      panX = -cx + gutter / 2 / zoom;
      panY = -cy + (topInset - bottomPad) / 2 / zoom;
    }

    function resetLayout() {
      for (const n of sim) {
        const def = NODES.find((d) => d.id === n.id)!;
        n.x = def.homeX;
        n.y = def.homeY;
        n.vx = 0;
        n.vy = 0;
        n.pin = false;
      }
      bandY.mythic = LAYER_ANCHOR.mythic;
      bandY.interface = LAYER_ANCHOR.interface;
      bandY.material = LAYER_ANCHOR.material;
    }

    function step(dt: number) {
      const st = useCams.getState();
      if (st.layoutEpoch !== epochSeen) {
        epochSeen = st.layoutEpoch;
        resetLayout();
        history.length = 0;
        alpha = 1;
        userCam = false;
        didSettleFit = false;
        for (let i = 0; i < sim.length; i++) sim[i].phase = ((i * 1.7) % NODES.length) * 0.9;
        fitView();
      }
      if (st.releasePulse !== releaseSeen) {
        releaseSeen = st.releasePulse;
        for (const n of sim) n.pin = false;
      }
      if (st.heatPulse !== heatSeen) {
        heatSeen = st.heatPulse;
        if (!st.frozen) alpha = 1;
      }
      if (st.fitPulse !== fitSeen) {
        fitSeen = st.fitPulse;
        fitView();
      }
      if (st.frozen) alpha = 0;

      const metrics = measure(st.scores, 0, false);
      const by = metrics.byId;

      if (alpha > 0) {
        const lambda = metrics.lambda;
        const couple = Math.min(1, lambda / 0.72);
        const anchorK = 0.003 + (1 - couple) * 0.034;
        const forces = sim.map(() => ({ x: 0, y: 0 }));

        for (let i = 0; i < sim.length; i++) {
          for (let j = i + 1; j < sim.length; j++) {
            let dx = sim[j].x - sim[i].x;
            let dy = sim[j].y - sim[i].y;
            let dist = Math.hypot(dx, dy);
            if (dist < 1) {
              dist = 1;
              dx = 1;
              dy = 0;
            }
            const push = 3800 / (dist * dist);
            const ux = dx / dist;
            const uy = dy / dist;
            forces[i].x -= ux * push;
            forces[i].y -= uy * push;
            forces[j].x += ux * push;
            forces[j].y += uy * push;
          }
        }

        for (const edge of EDGES) {
          const ia = sim.findIndex((n) => n.id === edge.a);
          const ib = sim.findIndex((n) => n.id === edge.b);
          const a = sim[ia];
          const b = sim[ib];
          let dx = b.x - a.x;
          let dy = b.y - a.y;
          let dist = Math.hypot(dx, dy) || 1;
          const B = bond(by[a.id].v, by[b.id].v);
          const span = layerSpan(by[a.id].layer, by[b.id].layer);
          const rest = (span === 0 ? 150 : span === 1 ? 210 : 300) + (1 - B) * (span === 2 ? 220 : 120);
          const k = 0.014 + B * 0.055;
          const f = (dist - rest) * k;
          const ux = dx / dist;
          const uy = dy / dist;
          forces[ia].x += ux * f;
          forces[ia].y += uy * f;
          forces[ib].x -= ux * f;
          forces[ib].y -= uy * f;
        }

        for (let i = 0; i < sim.length; i++) {
          const n = sim[i];
          const snap = by[n.id];
          const yTarget = anchorY(snap, by);
          const xTarget = snap.homeX;
          forces[i].y += (yTarget - n.y) * anchorK;
          forces[i].x += (xTarget - n.x) * 0.003;
          forces[i].x += -n.x * 0.0004;
          forces[i].y += -n.y * 0.0002;
        }

        const damp = Math.pow(0.78, dt);
        for (let i = 0; i < sim.length; i++) {
          const n = sim[i];
          if (n.pin || n.id === dragId) {
            n.vx = 0;
            n.vy = 0;
            continue;
          }
          n.vx = (n.vx + forces[i].x) * damp;
          n.vy = (n.vy + forces[i].y) * damp;
          const sp = Math.hypot(n.vx, n.vy);
          if (sp > 48) {
            n.vx = (n.vx / sp) * 48;
            n.vy = (n.vy / sp) * 48;
          }
          n.x += n.vx * alpha * dt;
          n.y += n.vy * alpha * dt;
          n.x = Math.max(-820, Math.min(820, n.x));
          n.y = Math.max(-680, Math.min(680, n.y));
        }

        for (let i = 0; i < sim.length; i++) {
          for (let j = i + 1; j < sim.length; j++) {
            const ri = radiusFor(by[sim[i].id].v);
            const rj = radiusFor(by[sim[j].id].v);
            const min = ri + rj + 16;
            let dx = sim[j].x - sim[i].x;
            let dy = sim[j].y - sim[i].y;
            let dist = Math.hypot(dx, dy) || 1;
            if (dist < min) {
              const push = (min - dist) / 2;
              const ux = dx / dist;
              const uy = dy / dist;
              if (!sim[i].pin && sim[i].id !== dragId) {
                sim[i].x -= ux * push;
                sim[i].y -= uy * push;
              }
              if (!sim[j].pin && sim[j].id !== dragId) {
                sim[j].x += ux * push;
                sim[j].y += uy * push;
              }
            }
          }
        }

        alpha *= Math.pow(0.992, dt);
        if (alpha < 0.012) alpha = 0;
      }

      if (!userCam && !didSettleFit && alpha < 0.2) {
        fitView();
        didSettleFit = true;
      }

      let cx = 0;
      let cy = 0;
      const neigh = sim.map(() => 0);
      if (!reduce) {
        const omega = sim.map((n) => (by[n.id].scores.S - 5) * 0.7);
        const dTheta = sim.map(() => 0);
        for (const edge of EDGES) {
          const ia = sim.findIndex((n) => n.id === edge.a);
          const ib = sim.findIndex((n) => n.id === edge.b);
          const B = bond(by[sim[ia].id].v, by[sim[ib].id].v);
          const pull = B * Math.sin(sim[ib].phase - sim[ia].phase);
          dTheta[ia] += pull;
          dTheta[ib] -= pull;
          neigh[ia] += 1;
          neigh[ib] += 1;
        }
        for (let i = 0; i < sim.length; i++) {
          const gain = 1.8 / Math.max(1, neigh[i]);
          sim[i].phase += (omega[i] + dTheta[i] * gain) * dt * 0.016 * 3.2;
        }
        for (let i = 0; i < motes.length; i++) {
          const edge = EDGES[i];
          const B = bond(by[edge.a].v, by[edge.b].v);
          if (B < 0.12) continue;
          motes[i] = (motes[i] + dt * 0.016 * (0.25 + B * 1.1)) % 1;
        }
      }

      for (const n of sim) {
        cx += Math.cos(n.phase);
        cy += Math.sin(n.phase);
      }
      const sync = Math.min(1, Math.hypot(cx, cy) / sim.length);

      const now = performance.now();
      history.push({ t: now, mean: metrics.mean, sigma: metrics.sigma });
      while (history.length && now - history[0].t > 900) history.shift();
      let cptLive = false;
      if (history.length > 2) {
        const a = history[0];
        const b = history[history.length - 1];
        const sec = Math.max(0.2, (b.t - a.t) / 1000);
        const dMean = (b.mean - a.mean) / sec;
        const dSigma = (b.sigma - a.sigma) / sec;
        cptLive =
          metrics.regime === "Crisis" &&
          metrics.lambda < 0.45 &&
          dMean < -0.35 &&
          dSigma > 0.15;
      }

      const layerSum: Record<LayerId, { y: number; n: number }> = {
        mythic: { y: 0, n: 0 },
        interface: { y: 0, n: 0 },
        material: { y: 0, n: 0 },
      };
      let pinned = 0;
      for (const n of sim) {
        if (n.pin) pinned += 1;
        const layer = by[n.id].layer;
        layerSum[layer].y += n.y;
        layerSum[layer].n += 1;
      }
      for (const layer of Object.keys(bandY) as LayerId[]) {
        const target = layerSum[layer].y / layerSum[layer].n;
        bandY[layer] += (target - bandY[layer]) * (reduce ? 1 : 0.08 * dt);
      }

      useCams.getState().publish({
        heat: st.frozen ? 0 : alpha,
        sync,
        cptLive,
        pinned,
      });

      draw(metrics, sync);
    }

    function draw(metrics: ReturnType<typeof measure>, sync: number) {
      const { w, h } = cssSize();
      if (w < 2 || h < 2) return;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      pen.setTransform(dpr, 0, 0, dpr, 0, 0);
      pen.clearRect(0, 0, w, h);

      const st = useCams.getState();
      const selected = st.selected;
      const by = metrics.byId;

      pen.save();
      pen.translate(w / 2, h / 2);
      pen.scale(zoom, zoom);
      pen.translate(panX, panY);

      const bands: { id: LayerId; y: number }[] = [
        { id: "mythic", y: bandY.mythic },
        { id: "interface", y: bandY.interface },
        { id: "material", y: bandY.material },
      ];
      for (const band of bands) {
        const color = palette[LAYER_COLOR[band.id]];
        pen.fillStyle = rgba(color, 0.16);
        pen.beginPath();
        pen.roundRect(-2400, band.y - 78, 4800, 156, 36);
        pen.fill();
      }

      if (metrics.lambda < 0.48) {
        const gutter = (yA: number, yB: number) => {
          const top = Math.min(yA, yB);
          const bot = Math.max(yA, yB);
          const start = top + 78;
          const end = bot - 78;
          return { y: (start + end) / 2, size: end - start };
        };
        const g = [gutter(bandY.mythic, bandY.interface), gutter(bandY.interface, bandY.material)].sort(
          (a, b) => b.size - a.size,
        )[0];
        if (g.size > 28) {
          pen.save();
          pen.strokeStyle = rgba(palette.stress, 0.45 + (0.48 - metrics.lambda));
          pen.setLineDash([5, 9]);
          pen.lineWidth = 1.25;
          pen.beginPath();
          pen.moveTo(-460, g.y);
          pen.lineTo(480, g.y);
          pen.stroke();
          pen.setLineDash([]);
          pen.save();
          pen.translate(0, g.y);
          pen.scale(1 / zoom, 1 / zoom);
          pen.font = "italic 14px Fraunces, Palatino, serif";
          pen.fillStyle = rgba(palette.stress, 0.92);
          pen.textAlign = "center";
          pen.textBaseline = "bottom";
          pen.fillText("Λ decoupling — myth and matter no longer meet", 0, -8);
          pen.restore();
          pen.restore();
        }
      }

      const nodeBox: Box[] = sim.map((n) => {
        const r = radiusFor(by[n.id].v);
        return {
          x: n.x,
          y: n.y + 10 / zoom,
          w: r * 2 + 36 / zoom,
          h: r * 2 + 48 / zoom,
        };
      });
      const placed: Box[] = [...nodeBox];

      for (const edge of EDGES) {
        const a = sim.find((n) => n.id === edge.a)!;
        const b = sim.find((n) => n.id === edge.b)!;
        const B = bond(by[a.id].v, by[b.id].v);
        const span = layerSpan(by[a.id].layer, by[b.id].layer);
        const hot = selected === a.id || selected === b.id;
        const color = mix(palette[LAYER_COLOR[by[a.id].layer]], palette[LAYER_COLOR[by[b.id].layer]], 0.5);
        pen.strokeStyle = rgba(color, hot ? 0.95 : 0.28 + B * 0.62);
        pen.lineWidth = (hot ? 1.4 : 0.4) + B * (span === 2 ? 5 : 3.4);
        pen.beginPath();
        pen.moveTo(a.x, a.y);
        pen.lineTo(b.x, b.y);
        pen.stroke();
      }

      if (!reduce) {
        for (let i = 0; i < EDGES.length; i++) {
          const edge = EDGES[i];
          const B = bond(by[edge.a].v, by[edge.b].v);
          if (B < 0.12) continue;
          const a = sim.find((n) => n.id === edge.a)!;
          const b = sim.find((n) => n.id === edge.b)!;
          const from = by[a.id].v >= by[b.id].v ? a : b;
          const to = from === a ? b : a;
          const t = motes[i];
          const x = from.x + (to.x - from.x) * t;
          const y = from.y + (to.y - from.y) * t;
          pen.fillStyle = rgba(palette[LAYER_COLOR[by[from.id].layer]], 0.35 + B * 0.65);
          pen.beginPath();
          pen.arc(x, y, 2.4 + B * 1.6, 0, Math.PI * 2);
          pen.fill();
        }
      }

      const labelEdges = [...EDGES].sort((e1, e2) => {
        const s1 = selected === e1.a || selected === e1.b ? 1 : 0;
        const s2 = selected === e2.a || selected === e2.b ? 1 : 0;
        if (s1 !== s2) return s2 - s1;
        return bond(by[e2.a].v, by[e2.b].v) - bond(by[e1.a].v, by[e1.b].v);
      });

      for (const edge of labelEdges) {
        const a = sim.find((n) => n.id === edge.a)!;
        const b = sim.find((n) => n.id === edge.b)!;
        const B = bond(by[a.id].v, by[b.id].v);
        const hot = selected === a.id || selected === b.id;
        if (!hot && B < 0.2 && st.labels === "auto") continue;
        const ang = Math.atan2(b.y - a.y, b.x - a.x);
        const side = EDGES.indexOf(edge) % 2 === 0 ? 1 : -1;
        const off = 26 / zoom;
        let lx = (a.x + b.x) / 2 + Math.cos(ang + Math.PI / 2) * off * side;
        let ly = (a.y + b.y) / 2 + Math.sin(ang + Math.PI / 2) * off * side;
        const text = `${edge.verb}  ${B.toFixed(2)}`;
        pen.font = "italic 12px Fraunces, Palatino, serif";
        const width = pen.measureText(text).width + 14;
        const box: Box = { x: lx, y: ly, w: width / zoom, h: 18 / zoom };
        if (st.labels === "auto" && !hot) {
          let clear = !placed.some((p) => overlaps(box, p));
          if (!clear) {
            lx += Math.cos(ang + Math.PI / 2) * (20 / zoom) * side;
            ly += Math.sin(ang + Math.PI / 2) * (20 / zoom) * side;
            box.x = lx;
            box.y = ly;
            clear = !placed.some((p) => overlaps(box, p));
          }
          if (!clear) continue;
        }
        placed.push(box);
        pen.save();
        pen.translate(lx, ly);
        pen.scale(1 / zoom, 1 / zoom);
        pen.fillStyle = rgba(palette.bg, 0.94);
        pen.beginPath();
        pen.roundRect(-width / 2, -9, width, 18, 8);
        pen.fill();
        pen.strokeStyle = rgba(palette.line, 0.95);
        pen.lineWidth = 1;
        pen.stroke();
        pen.fillStyle = B < 0.28 ? rgba(palette.faint, 0.95) : rgba(palette.fg, 0.92);
        pen.textAlign = "center";
        pen.textBaseline = "middle";
        pen.fillText(text, 0, 0.5);
        pen.restore();
      }

      for (const n of sim) {
        const snap = by[n.id];
        const base = palette[LAYER_COLOR[snap.layer]];
        const stressed = mix(base, palette.stress, ((snap.scores.S - 1) / 9) * 0.62);
        const color = snap.v < 0 ? mix(stressed, palette.bg, 0.45) : stressed;
        const breathe = reduce ? 1 : 1 + Math.sin(n.phase) * 0.03 * Math.min(1, sync + 0.35);
        const r = radiusFor(snap.v) * breathe;
        const hot = selected === n.id || hover === n.id;

        const glow = pen.createRadialGradient(n.x, n.y, r * 0.2, n.x, n.y, r * 2.4);
        glow.addColorStop(0, rgba(color, snap.v < 0 ? 0.12 : 0.28));
        glow.addColorStop(1, rgba(color, 0));
        pen.fillStyle = glow;
        pen.beginPath();
        pen.arc(n.x, n.y, r * 2.4, 0, Math.PI * 2);
        pen.fill();

        pen.beginPath();
        pen.arc(n.x, n.y, r, 0, Math.PI * 2);
        pen.fillStyle = snap.v < 0 ? rgba(palette.bg, 0.92) : rgba(color, 0.92);
        pen.fill();
        pen.lineWidth = hot ? 2.4 : 1.5;
        pen.strokeStyle = snap.v < 0 ? palette.stress : hot ? palette.fg : color;
        pen.setLineDash(snap.v < 0 ? [3, 3] : []);
        pen.stroke();
        pen.setLineDash([]);

        const stressSweep = (snap.scores.S / 10) * Math.PI * 2;
        pen.beginPath();
        pen.strokeStyle = rgba(palette.stress, 0.35 + snap.scores.S / 16);
        pen.lineWidth = 2;
        pen.arc(n.x, n.y, r + 5, -Math.PI / 2, -Math.PI / 2 + stressSweep);
        pen.stroke();

        const handInk = snap.v < 0 ? palette.fg : palette.bg;
        const hand = r * 0.62;
        pen.strokeStyle = handInk;
        pen.lineWidth = 1.6;
        pen.beginPath();
        pen.moveTo(n.x, n.y);
        pen.lineTo(n.x + Math.cos(n.phase) * hand, n.y + Math.sin(n.phase) * hand);
        pen.stroke();
        pen.fillStyle = handInk;
        pen.beginPath();
        pen.arc(n.x, n.y, 2.1, 0, Math.PI * 2);
        pen.fill();

        pen.save();
        pen.translate(n.x, n.y);
        pen.scale(1 / zoom, 1 / zoom);
        pen.textAlign = "center";
        pen.textBaseline = "top";
        pen.font = "620 15px Fraunces, Palatino, serif";
        pen.fillStyle = palette.fg;
        pen.fillText(snap.name, 0, r * zoom + 8);
        pen.font = "500 11px 'IBM Plex Mono', ui-monospace, monospace";
        pen.fillStyle = snap.v < 4 ? palette.stress : palette.muted;
        pen.fillText(snap.v.toFixed(1), 0, r * zoom + 26);
        pen.restore();
      }

      if (metrics.annotation && metrics.focus) {
        const n = sim.find((s) => s.id === metrics.focus)!;
        const r = radiusFor(by[n.id].v);
        pen.font = "italic 14px Fraunces, Palatino, serif";
        const tw = pen.measureText(metrics.annotation).width;
        const pw = tw + 22;
        const sx = (n.x + panX) * zoom + w / 2;
        const flip = sx + r * zoom + 18 + pw > w - 16;
        const ox = flip ? -(r * zoom + 18 + pw) : r * zoom + 18;
        pen.save();
        pen.translate(n.x, n.y);
        pen.scale(1 / zoom, 1 / zoom);
        pen.strokeStyle = rgba(palette.fg, 0.4);
        pen.lineWidth = 1;
        pen.beginPath();
        pen.moveTo(flip ? -r * zoom : r * zoom, 0);
        pen.lineTo(flip ? ox + pw : ox, 0);
        pen.stroke();
        pen.fillStyle = rgba(palette.bg, 0.96);
        pen.beginPath();
        pen.roundRect(ox, -16, pw, 32, 10);
        pen.fill();
        pen.strokeStyle = palette.fg;
        pen.lineWidth = 1;
        pen.stroke();
        pen.fillStyle = palette.fg;
        pen.textAlign = "left";
        pen.textBaseline = "middle";
        pen.fillText(metrics.annotation, ox + 11, 0);
        pen.restore();
      }

      pen.restore();

      pen.textAlign = "left";
      pen.textBaseline = "middle";
      for (const band of bands) {
        const sy = (band.y + panY) * zoom + h / 2;
        if (sy < 28 || sy > h - 20) continue;
        const color = palette[LAYER_COLOR[band.id]];
        pen.font = "500 11px 'IBM Plex Mono', ui-monospace, monospace";
        pen.fillStyle = color;
        const title = band.id === "interface" ? "INTERFACE" : band.id.toUpperCase();
        pen.fillText(title, 16, sy - 8);
        pen.fillStyle = rgba(palette.muted, 0.95);
        pen.font = "italic 12px Fraunces, Palatino, serif";
        pen.fillText(LAYER_GLOSS[band.id], 16, sy + 10);
      }

      pen.textAlign = "right";
      pen.textBaseline = "bottom";
      pen.font = "400 11px 'IBM Plex Mono', ui-monospace, monospace";
      pen.fillStyle = rgba(palette.faint, 0.95);
      const heatWord = st.frozen || alpha === 0 ? "field held" : alpha > 0.2 ? "field seeking" : "field settling";
      pen.fillText(heatWord, w - 16, h - 14);
    }

    function zoomAt(sx: number, sy: number, factor: number) {
      userCam = true;
      didSettleFit = true;
      const { w, h } = cssSize();
      const beforeX = (sx - w / 2) / zoom - panX;
      const beforeY = (sy - h / 2) / zoom - panY;
      zoom = Math.min(2.6, Math.max(0.32, zoom * factor));
      panX = (sx - w / 2) / zoom - beforeX;
      panY = (sy - h / 2) / zoom - beforeY;
    }

    function onPointerDown(ev: PointerEvent) {
      surface.setPointerCapture(ev.pointerId);
      pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
      moved = 0;
      if (pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        pinchDist = Math.hypot(a.x - b.x, a.y - b.y);
        dragId = null;
        panning = false;
        return;
      }
      const { wx, wy, sx, sy } = worldFrom(ev.clientX, ev.clientY);
      lastX = sx;
      lastY = sy;
      const hit = hitNode(wx, wy);
      if (hit) {
        dragId = hit;
        panning = false;
        useCams.getState().select(hit);
      } else {
        dragId = null;
        panning = true;
      }
    }

    function onPointerMove(ev: PointerEvent) {
      if (!pointers.has(ev.pointerId) && dragId === null && !panning) {
        const { wx, wy } = worldFrom(ev.clientX, ev.clientY);
        const next = hitNode(wx, wy);
        if (next !== hover) {
          hover = next;
          surface.style.cursor = next ? "grab" : "grab";
        }
        return;
      }
      const prev = pointers.get(ev.pointerId);
      if (!prev) return;
      pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
      if (pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        const dist = Math.hypot(a.x - b.x, a.y - b.y);
        const midX = (a.x + b.x) / 2;
        const midY = (a.y + b.y) / 2;
        const rect = surface.getBoundingClientRect();
        if (pinchDist > 0) zoomAt(midX - rect.left, midY - rect.top, dist / pinchDist);
        pinchDist = dist;
        return;
      }
      const { sx, sy, wx, wy } = worldFrom(ev.clientX, ev.clientY);
      const dx = sx - lastX;
      const dy = sy - lastY;
      moved += Math.hypot(dx, dy);
      lastX = sx;
      lastY = sy;
      if (dragId && moved > 3) {
        const n = sim.find((s) => s.id === dragId)!;
        n.pin = true;
        n.x = wx;
        n.y = wy;
        n.vx = 0;
        n.vy = 0;
        surface.style.cursor = "grabbing";
      } else if (panning && moved > 2) {
        userCam = true;
        didSettleFit = true;
        panX += dx / zoom;
        panY += dy / zoom;
        surface.style.cursor = "grabbing";
      }
    }

    function onPointerUp(ev: PointerEvent) {
      const wasDrag = dragId;
      const travel = moved;
      pointers.delete(ev.pointerId);
      if (pointers.size < 2) pinchDist = 0;
      if (ev.pointerId && surface.hasPointerCapture(ev.pointerId)) {
        surface.releasePointerCapture(ev.pointerId);
      }
      if (!wasDrag && panning && travel < 5) useCams.getState().select(null);
      dragId = null;
      panning = false;
      surface.style.cursor = "grab";
    }

    function onWheel(ev: WheelEvent) {
      ev.preventDefault();
      const rect = surface.getBoundingClientRect();
      const delta = ev.deltaMode === 1 ? ev.deltaY * 16 : ev.deltaY;
      zoomAt(ev.clientX - rect.left, ev.clientY - rect.top, Math.exp(-delta * 0.0014));
    }

    function onKey(ev: KeyboardEvent) {
      if (ev.key === "Escape") useCams.getState().select(null);
    }

    resize();
    const observer = new ResizeObserver(() => resize());
    observer.observe(wrap);
    surface.addEventListener("pointerdown", onPointerDown);
    surface.addEventListener("pointermove", onPointerMove);
    surface.addEventListener("pointerup", onPointerUp);
    surface.addEventListener("pointercancel", onPointerUp);
    surface.addEventListener("wheel", onWheel, { passive: false });
    window.addEventListener("keydown", onKey);
    surface.style.cursor = "grab";

    let frame = 0;
    let last = performance.now();
    let stopped = false;

    if (reduce) {
      for (let i = 0; i < 240; i++) {
        alpha = 1;
        step(1.4);
      }
      alpha = 0;
      useCams.setState({ frozen: true, heat: 0 });
    }

    function loop(now: number) {
      if (stopped) return;
      const dt = Math.min(2.4, (now - last) / 16.7);
      last = now;
      step(dt || 1);
      frame = requestAnimationFrame(loop);
    }
    frame = requestAnimationFrame(loop);

    return () => {
      stopped = true;
      cancelAnimationFrame(frame);
      observer.disconnect();
      surface.removeEventListener("pointerdown", onPointerDown);
      surface.removeEventListener("pointermove", onPointerMove);
      surface.removeEventListener("pointerup", onPointerUp);
      surface.removeEventListener("pointercancel", onPointerUp);
      surface.removeEventListener("wheel", onWheel);
      window.removeEventListener("keydown", onKey);
    };
  }, []);

  return (
    <div ref={wrapRef} className="paper-grid absolute inset-0 bg-bg">
      <canvas
        ref={canvasRef}
        className="h-full w-full touch-none"
        aria-hidden="true"
      />
    </div>
  );
}
