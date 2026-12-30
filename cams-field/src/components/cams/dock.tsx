import { Flame, Frame, LockOpen, Snowflake, Tags } from "lucide-react";
import type { ReactNode } from "react";
import {
  EDGES,
  edgeBond,
  LAMBDA_WALL,
  nodeDef,
  SCENARIOS,
  SIGMA_WALL,
  VECTORS,
  V_WALL,
  type LayerId,
} from "@/lib/cams/model";
import { useCams } from "@/lib/cams/store";

const ACCENT: Record<LayerId, string> = {
  mythic: "var(--color-mythic)",
  interface: "var(--color-conduit)",
  material: "var(--color-ground)",
};

function regimeTone(regime: string, lambda: number): string {
  if (regime === "Crisis" || lambda < LAMBDA_WALL) return "text-stress";
  if (regime === "Coherent-Capable") return "text-mythic";
  return "text-conduit";
}

export function Story({ className = "" }: { className?: string }) {
  const lead = useCams((s) => s.metrics.lead);
  const note = useCams((s) => s.metrics.note);
  return (
    <div className={`rounded-r-xl border border-line border-l-4 border-l-conduit bg-chip py-3 pr-4 pl-4 ${className}`}>
      <p className="font-mono text-xs tracking-widest text-conduit uppercase">The reading</p>
      <p className="mt-1 text-balance font-sans text-xl leading-snug font-medium text-fg italic" aria-live="polite">
        {lead}
      </p>
      <p className="mt-2 font-mono text-xs leading-relaxed text-pretty text-muted">{note}</p>
    </div>
  );
}

function PhaseSeal() {
  const mean = useCams((s) => s.metrics.mean);
  const sigma = useCams((s) => s.metrics.sigma);
  const xOf = (v: number) => 18 + ((v + 4) / 26) * 164;
  const yOf = (s: number) => 22 + (1 - Math.min(8, Math.max(0, s)) / 8) * 96;
  const wallX = xOf(V_WALL);
  const wallY = yOf(SIGMA_WALL);
  const px = xOf(Math.min(22, Math.max(-4, mean)));
  const py = yOf(sigma);
  return (
    <svg viewBox="0 0 200 148" className="w-full" role="img" aria-label="Coordination phase space">
      <rect x="18" y="22" width={wallX - 18} height={wallY - 22} className="fill-stress/15" />
      <rect x={wallX} y="22" width={182 - wallX} height={wallY - 22} className="fill-mythic/10" />
      <rect x="18" y={wallY} width={wallX - 18} height={118 - wallY} className="fill-conduit/10" />
      <rect x={wallX} y={wallY} width={182 - wallX} height={118 - wallY} className="fill-mythic/20" />
      <rect x="18" y="22" width="164" height="96" className="fill-none stroke-line" />
      <line x1={wallX} y1="22" x2={wallX} y2="118" className="stroke-faint" strokeDasharray="3 3" />
      <line x1="18" y1={wallY} x2="182" y2={wallY} className="stroke-faint" strokeDasharray="3 3" />
      <text x="22" y="34" className="fill-stress font-mono" fontSize="8">
        Crisis
      </text>
      <text x="126" y="34" className="fill-mythic font-mono" fontSize="8">
        Polarised
      </text>
      <text x="22" y="112" className="fill-conduit font-mono" fontSize="8">
        Strained
      </text>
      <text x="128" y="112" className="fill-mythic font-mono" fontSize="8">
        Coherent
      </text>
      <circle cx={px} cy={py} r="5.5" className="fill-fg" />
      <circle cx={px} cy={py} r="2.4" className="fill-mythic" />
      <text x="18" y="140" className="fill-faint font-mono" fontSize="9">
        Φ (V̄, σ) · walls 12 and 3.5
      </text>
    </svg>
  );
}

export function Dock() {
  const baseId = useCams((s) => s.baseId);
  const scenarioId = useCams((s) => s.scenarioId);
  const metrics = useCams((s) => s.metrics);
  const selected = useCams((s) => s.selected);
  const frozen = useCams((s) => s.frozen);
  const heat = useCams((s) => s.heat);
  const labels = useCams((s) => s.labels);
  const pinned = useCams((s) => s.pinned);
  const sync = useCams((s) => s.sync);
  const cptLive = useCams((s) => s.cptLive);
  const setScenario = useCams((s) => s.setScenario);
  const restore = useCams((s) => s.restore);
  const setVector = useCams((s) => s.setVector);
  const reheat = useCams((s) => s.reheat);
  const freeze = useCams((s) => s.freeze);
  const fit = useCams((s) => s.fit);
  const releasePins = useCams((s) => s.releasePins);
  const toggleLabels = useCams((s) => s.toggleLabels);
  const select = useCams((s) => s.select);

  const node = selected ? metrics.byId[selected] : null;
  const bonds = node
    ? EDGES.filter((e) => e.a === node.id || e.b === node.id)
        .map((e) => {
          const other = e.a === node.id ? e.b : e.a;
          return { other, verb: e.verb, from: e.a, b: edgeBond(e, metrics.byId) };
        })
        .sort((a, b) => b.b - a.b)
    : [];

  const archetype = SCENARIOS.find((s) => s.id === baseId);

  return (
    <aside className="flex max-h-[46dvh] min-h-0 w-full flex-col gap-4 overflow-y-auto border-t border-line bg-raise p-4 xl:max-h-none xl:w-96 xl:flex-none xl:border-t-0 xl:border-l">
      <Story className="xl:hidden" />

      <div className="flex flex-wrap gap-2">
        <ToolButton onClick={reheat} pressed={!frozen && heat > 0.2} label="Reheat">
          <Flame className="size-4" />
        </ToolButton>
        <ToolButton onClick={freeze} pressed={frozen} label="Freeze">
          <Snowflake className="size-4" />
        </ToolButton>
        <ToolButton onClick={fit} label="Frame">
          <Frame className="size-4" />
        </ToolButton>
        <ToolButton onClick={toggleLabels} pressed={labels === "all"} label={labels === "all" ? "All labels" : "Labels"}>
          <Tags className="size-4" />
        </ToolButton>
        {pinned > 0 ? (
          <ToolButton onClick={releasePins} label="Release">
            <LockOpen className="size-4" />
          </ToolButton>
        ) : null}
      </div>
      <p className="font-mono text-xs leading-relaxed text-faint">
        Drag an organ to pin it. Drag the dark to pan. Scroll or pinch to zoom. A mote runs from the stronger
        organ toward the weaker — value diffusing along the bond.
      </p>

      <div className="grid grid-cols-4 gap-2">
        <Metric label="V̄" value={metrics.mean.toFixed(1)} />
        <Metric label="σ" value={metrics.sigma.toFixed(1)} />
        <Metric
          label="Λ"
          value={metrics.lambda.toFixed(2)}
          tone={metrics.lambda < LAMBDA_WALL ? "text-stress" : "text-mythic"}
        />
        <Metric label="sync" value={`${Math.round(sync * 100)}%`} />
      </div>

      <div className="flex items-center justify-between gap-3">
        <p className={`font-mono text-xs tracking-wide ${regimeTone(metrics.regime, metrics.lambda)}`}>
          {metrics.regime}
          {cptLive ? " · CPT live" : metrics.cptStatic ? " · Λ under 0.45" : ""}
        </p>
        <p className="font-mono text-xs text-faint">{frozen ? "held" : heat > 0.15 ? "seeking" : "settled"}</p>
      </div>
      <div className="h-1 overflow-hidden rounded-full bg-line">
        <div
          className="h-full origin-left bg-conduit"
          style={{ transform: `scaleX(${frozen ? 0 : Math.max(0.04, heat)})` }}
        />
      </div>

      <div>
        <div className="mb-2 flex items-baseline justify-between gap-2">
          <h2 className="font-mono text-xs tracking-widest text-faint uppercase">Archetypal fields</h2>
          {scenarioId === "tuned" ? (
            <button type="button" onClick={restore} className="font-mono text-xs text-mythic">
              Restore {archetype?.name}
            </button>
          ) : null}
        </div>
        <div className="flex gap-2 overflow-x-auto pb-1">
          {SCENARIOS.map((s) => {
            const on = scenarioId === s.id;
            return (
              <button
                key={s.id}
                type="button"
                aria-pressed={on}
                onClick={() => setScenario(s.id)}
                className={`h-11 shrink-0 rounded-lg border px-3 font-mono text-xs tracking-wide transition-colors duration-200 ${
                  on ? "border-conduit bg-chip text-fg" : "border-line bg-raise text-muted"
                }`}
              >
                {s.name}
              </button>
            );
          })}
        </div>
        <p className="mt-2 text-sm leading-snug text-pretty text-muted">{archetype?.blurb}</p>
      </div>

      <PhaseSeal />

      {node ? (
        <section className="rounded-xl border border-line bg-chip p-3">
          <div className="flex items-start justify-between gap-3">
            <div>
              <p className="font-mono text-xs tracking-wide text-muted">
                Node {node.index} · {node.layer}
              </p>
              <h2 className="font-sans text-2xl leading-tight">{node.name}</h2>
            </div>
            <div className="text-right">
              <p className={`font-mono text-lg tabular-nums ${node.v < 4 ? "text-stress" : "text-fg"}`}>
                {node.v.toFixed(1)}
              </p>
              <p className="font-mono text-xs text-faint">node value</p>
            </div>
          </div>
          <p className="mt-2 text-sm leading-snug text-pretty text-muted">{node.role}</p>
          <div className="mt-3 flex flex-col gap-2">
            {VECTORS.map((v) => (
              <label key={v.key} className="grid grid-cols-[5.5rem_1fr_1.25rem] items-center gap-2">
                <span className="font-mono text-xs text-muted" title={v.hint}>
                  {v.name}
                </span>
                <input
                  type="range"
                  min={1}
                  max={10}
                  step={1}
                  value={node.scores[v.key]}
                  aria-label={`${node.name} ${v.name}`}
                  style={{ accentColor: ACCENT[node.layer] }}
                  onChange={(e) => setVector(node.id, v.key, Number(e.target.value))}
                />
                <span className="text-right font-mono text-xs tabular-nums text-fg">{node.scores[v.key]}</span>
              </label>
            ))}
          </div>
          <ul className="mt-3 flex flex-col gap-1.5">
            {bonds.map((b) => (
              <li key={b.other}>
                <button
                  type="button"
                  onClick={() => select(b.other)}
                  className="flex w-full items-baseline gap-2 text-left"
                >
                  <span className="w-[4.5rem] shrink-0 font-mono text-xs text-muted">{nodeDef(b.other).name}</span>
                  <span className="min-w-0 flex-1 truncate font-sans text-sm italic text-fg">
                    {b.from === node.id ? b.verb : `— ${nodeDef(b.from).name} ${b.verb}`}
                  </span>
                  <span className="font-mono text-xs tabular-nums text-muted">{b.b.toFixed(2)}</span>
                </button>
              </li>
            ))}
          </ul>
        </section>
      ) : (
        <p className="text-sm leading-snug text-pretty text-muted">
          Select an organ to tune coherence, capacity, stress and abstraction. Stress is the neuromodulator: it
          spends node value and pulls that clock off the common beat.
        </p>
      )}

      <div className="border-t border-line pt-3 font-mono text-xs leading-relaxed text-faint">
        <p>V = C + K + A/2 − S</p>
        <p>B = √(max(V+8, 0) · max(V+8, 0)) / 32</p>
        <p>Λ = mean Mythic–Material bond</p>
        <p>ΔVᵢ = α Σ Bᵢⱼ (Vⱼ − Vᵢ)</p>
        <p className="mt-2 text-pretty">
          Archetypal fields, not a census. Arithmetic is CAMS v2.3. Shield is material, and rises if it captures
          command. Phase ticks are a Kuramoto reading of the same bonds.
        </p>
      </div>
    </aside>
  );
}

function Metric({ label, value, tone = "text-fg" }: { label: string; value: string; tone?: string }) {
  return (
    <div className="rounded-lg border border-line bg-chip px-2 py-2">
      <p className="font-mono text-xs text-faint">{label}</p>
      <p className={`font-mono text-lg tabular-nums ${tone}`}>{value}</p>
    </div>
  );
}

function ToolButton({
  children,
  label,
  onClick,
  pressed = false,
}: {
  children: React.ReactNode;
  label: string;
  onClick: () => void;
  pressed?: boolean;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={pressed}
      className={`inline-flex h-11 items-center gap-2 rounded-lg border px-3 font-mono text-xs tracking-wide transition-colors duration-200 ${
        pressed ? "border-fg bg-fg text-bg" : "border-line bg-raise text-fg"
      }`}
    >
      {children}
      {label}
    </button>
  );
}
