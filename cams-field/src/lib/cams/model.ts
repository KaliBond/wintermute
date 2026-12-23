export type NodeId =
  | "helm"
  | "shield"
  | "lore"
  | "archive"
  | "stewards"
  | "craft"
  | "hands"
  | "flow";

export type LayerId = "mythic" | "interface" | "material";

export type VectorKey = "C" | "K" | "S" | "A";

export type Scores = Record<VectorKey, number>;

export type Regime =
  | "Coherent-Capable"
  | "Strained-Coherent"
  | "Polarised-Capable"
  | "Crisis";

export type ModeId =
  | "shield"
  | "flow"
  | "archive"
  | "rigid"
  | "decouple"
  | "helm"
  | null;

export type ScenarioId =
  | "coherent"
  | "strained"
  | "polarised"
  | "praetorian"
  | "flow"
  | "decoupled"
  | "amnesia"
  | "rigidity";

export type NodeDef = {
  id: NodeId;
  name: string;
  index: number;
  layer: LayerId;
  role: string;
  homeX: number;
  homeY: number;
};

export type EdgeDef = {
  id: string;
  a: NodeId;
  b: NodeId;
  /** Reads as “a verbs b”. */
  verb: string;
};

export type NodeSnapshot = NodeDef & { scores: Scores; v: number };

export type Metrics = {
  mean: number;
  sigma: number;
  lambda: number;
  regime: Regime;
  nodes: NodeSnapshot[];
  byId: Record<NodeId, NodeSnapshot>;
  mode: ModeId;
  focus: NodeId | null;
  lead: string;
  note: string;
  annotation: string | null;
  cptStatic: boolean;
};

export const V_WALL = 12;
export const SIGMA_WALL = 3.5;
export const LAMBDA_WALL = 0.45;

export const LAYER_ANCHOR: Record<LayerId, number> = {
  mythic: -230,
  interface: 0,
  material: 230,
};

export const NODES: NodeDef[] = [
  {
    id: "helm",
    name: "Helm",
    index: 1,
    layer: "interface",
    role: "Executive conduit. The office that must listen upward into meaning and downward into the metabolism.",
    homeX: -80,
    homeY: LAYER_ANCHOR.interface,
  },
  {
    id: "shield",
    name: "Shield",
    index: 2,
    layer: "material",
    role: "Defence and coercion. It protects the metabolism — or, in a praetorian turn, replaces command.",
    homeX: -190,
    homeY: LAYER_ANCHOR.material,
  },
  {
    id: "lore",
    name: "Lore",
    index: 3,
    layer: "mythic",
    role: "Meaning. The stories a society tells so that effort still feels legitimate.",
    homeX: -90,
    homeY: LAYER_ANCHOR.mythic,
  },
  {
    id: "archive",
    name: "Archive",
    index: 4,
    layer: "mythic",
    role: "Memory. Records, law, and the knowledge of which action already failed.",
    homeX: 100,
    homeY: LAYER_ANCHOR.mythic,
  },
  {
    id: "stewards",
    name: "Stewards",
    index: 5,
    layer: "interface",
    role: "Resource command. Treasury and tenure — the allocation of what Hands and Craft produce.",
    homeX: 120,
    homeY: LAYER_ANCHOR.interface,
  },
  {
    id: "craft",
    name: "Craft",
    index: 6,
    layer: "material",
    role: "Skilled making. The professions and the people who can still build a new tool.",
    homeX: -40,
    homeY: LAYER_ANCHOR.material,
  },
  {
    id: "hands",
    name: "Hands",
    index: 7,
    layer: "material",
    role: "Labour. Civic muscle. The broad workforce the rest of the metabolism stands on.",
    homeX: 70,
    homeY: LAYER_ANCHOR.material,
  },
  {
    id: "flow",
    name: "Flow",
    index: 8,
    layer: "material",
    role: "Distribution. Merchants, logistics, the circulation that pays every other organ.",
    homeX: 190,
    homeY: LAYER_ANCHOR.material,
  },
];

export const EDGES: EdgeDef[] = [
  { id: "lore-archive", a: "lore", b: "archive", verb: "remembers with" },
  { id: "helm-stewards", a: "helm", b: "stewards", verb: "directs" },
  { id: "hands-craft", a: "hands", b: "craft", verb: "labours for" },
  { id: "craft-flow", a: "craft", b: "flow", verb: "supplies" },
  { id: "flow-hands", a: "flow", b: "hands", verb: "provisions" },
  { id: "shield-hands", a: "shield", b: "hands", verb: "levies" },
  { id: "flow-shield", a: "flow", b: "shield", verb: "arms" },
  { id: "lore-helm", a: "lore", b: "helm", verb: "legitimates" },
  { id: "archive-helm", a: "archive", b: "helm", verb: "advises" },
  { id: "lore-stewards", a: "lore", b: "stewards", verb: "authorises" },
  { id: "archive-stewards", a: "archive", b: "stewards", verb: "audits" },
  { id: "helm-shield", a: "helm", b: "shield", verb: "commands" },
  { id: "stewards-flow", a: "stewards", b: "flow", verb: "allocates" },
  { id: "stewards-craft", a: "stewards", b: "craft", verb: "commissions" },
  { id: "helm-hands", a: "helm", b: "hands", verb: "mobilises" },
  { id: "lore-hands", a: "lore", b: "hands", verb: "names" },
  { id: "archive-craft", a: "archive", b: "craft", verb: "instructs" },
  { id: "lore-shield", a: "lore", b: "shield", verb: "blesses" },
  { id: "archive-flow", a: "archive", b: "flow", verb: "records" },
];

const NODE_BY_ID = Object.fromEntries(NODES.map((n) => [n.id, n])) as Record<NodeId, NodeDef>;

export function nodeDef(id: NodeId): NodeDef {
  return NODE_BY_ID[id];
}

export function nodeValue(s: Scores): number {
  return s.C + s.K + s.A / 2 - s.S;
}

/** Negative-domain-safe bond, CAMS v2.3. Range [0, 1]. */
export function bond(vi: number, vj: number): number {
  return Math.sqrt(Math.max(vi + 8, 0) * Math.max(vj + 8, 0)) / 32;
}

export function layerSpan(a: LayerId, b: LayerId): 0 | 1 | 2 {
  const order: Record<LayerId, number> = { mythic: 0, interface: 1, material: 2 };
  return Math.abs(order[a] - order[b]) as 0 | 1 | 2;
}

export function regimeOf(mean: number, sigma: number): Regime {
  const capable = mean >= V_WALL;
  const tight = sigma <= SIGMA_WALL;
  if (capable && tight) return "Coherent-Capable";
  if (!capable && tight) return "Strained-Coherent";
  if (capable && !tight) return "Polarised-Capable";
  return "Crisis";
}

function average(xs: number[]): number {
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}

export type Scenario = {
  id: ScenarioId;
  name: string;
  blurb: string;
  scores: Record<NodeId, Scores>;
};

function field(rows: Record<NodeId, [number, number, number, number]>): Record<NodeId, Scores> {
  const out = {} as Record<NodeId, Scores>;
  for (const id of Object.keys(rows) as NodeId[]) {
    const [C, K, S, A] = rows[id];
    out[id] = { C, K, S, A };
  }
  return out;
}

export const SCENARIOS: Scenario[] = [
  {
    id: "coherent",
    name: "Coherent",
    blurb: "Meaning, command and metabolism still recognise one another.",
    scores: field({
      helm: [8, 8, 3, 6],
      shield: [7, 7, 4, 5],
      lore: [8, 7, 3, 7],
      archive: [8, 8, 2, 8],
      stewards: [7, 8, 3, 6],
      craft: [7, 8, 3, 6],
      hands: [7, 7, 4, 4],
      flow: [8, 8, 3, 5],
    }),
  },
  {
    id: "strained",
    name: "Strained",
    blurb: "The shape holds. The load is the price.",
    scores: field({
      helm: [7, 7, 6, 6],
      shield: [6, 6, 7, 5],
      lore: [7, 6, 6, 7],
      archive: [7, 7, 5, 8],
      stewards: [6, 7, 6, 6],
      craft: [6, 7, 6, 6],
      hands: [6, 6, 7, 4],
      flow: [7, 7, 6, 5],
    }),
  },
  {
    id: "polarised",
    name: "Polarised",
    blurb: "The mean is still capable. Hands have already been spent.",
    scores: field({
      helm: [8, 8, 3, 6],
      shield: [9, 9, 3, 4],
      lore: [9, 8, 2, 9],
      archive: [8, 7, 3, 8],
      stewards: [7, 7, 4, 5],
      craft: [6, 6, 4, 5],
      hands: [3, 4, 7, 3],
      flow: [8, 8, 3, 5],
    }),
  },
  {
    id: "praetorian",
    name: "Praetorian",
    blurb: "Shield rises into the seat Helm can no longer hold.",
    scores: field({
      helm: [4, 4, 7, 4],
      shield: [9, 9, 4, 3],
      lore: [5, 4, 6, 6],
      archive: [4, 4, 6, 5],
      stewards: [5, 5, 6, 4],
      craft: [5, 5, 5, 4],
      hands: [3, 3, 8, 2],
      flow: [5, 5, 6, 4],
    }),
  },
  {
    id: "flow",
    name: "Flow fails",
    blurb: "Distribution breaks, and the other organs go hungry in turn.",
    scores: field({
      helm: [6, 6, 5, 5],
      shield: [5, 5, 6, 4],
      lore: [6, 6, 4, 6],
      archive: [6, 6, 4, 6],
      stewards: [5, 5, 6, 5],
      craft: [4, 5, 6, 4],
      hands: [4, 4, 7, 3],
      flow: [2, 2, 9, 2],
    }),
  },
  {
    id: "decoupled",
    name: "Decoupled",
    blurb: "Myth continues. The material layer cannot answer it.",
    scores: field({
      helm: [4, 3, 7, 5],
      shield: [3, 4, 7, 3],
      lore: [9, 7, 2, 9],
      archive: [8, 7, 2, 9],
      stewards: [4, 4, 6, 4],
      craft: [3, 3, 7, 3],
      hands: [2, 3, 8, 2],
      flow: [3, 3, 8, 2],
    }),
  },
  {
    id: "amnesia",
    name: "Amnesia",
    blurb: "Action continues. Archive no longer remembers why.",
    scores: field({
      helm: [4, 6, 5, 4],
      shield: [6, 6, 4, 4],
      lore: [6, 5, 4, 6],
      archive: [2, 3, 7, 3],
      stewards: [6, 7, 4, 5],
      craft: [6, 6, 4, 5],
      hands: [6, 6, 5, 3],
      flow: [7, 7, 4, 4],
    }),
  },
  {
    id: "rigidity",
    name: "Rigidity",
    blurb: "High myth, a captive helm, and Craft that cannot change its tools.",
    scores: field({
      helm: [8, 6, 3, 3],
      shield: [6, 6, 4, 3],
      lore: [9, 8, 2, 9],
      archive: [8, 8, 2, 8],
      stewards: [7, 6, 3, 3],
      craft: [4, 4, 5, 3],
      hands: [5, 5, 5, 2],
      flow: [5, 5, 4, 3],
    }),
  },
];

export const SCENARIO_BY_ID = Object.fromEntries(SCENARIOS.map((s) => [s.id, s])) as Record<
  ScenarioId,
  Scenario
>;

export function cloneScores(scores: Record<NodeId, Scores>): Record<NodeId, Scores> {
  const out = {} as Record<NodeId, Scores>;
  for (const n of NODES) out[n.id] = { ...scores[n.id] };
  return out;
}

function diagnose(nodes: NodeSnapshot[], mean: number, lambda: number): {
  mode: ModeId;
  focus: NodeId | null;
  annotation: string | null;
  lead: string;
} {
  const by = Object.fromEntries(nodes.map((n) => [n.id, n])) as Record<NodeId, NodeSnapshot>;
  const mythicMean = average(nodes.filter((n) => n.layer === "mythic").map((n) => n.v));
  const materialMean = average(nodes.filter((n) => n.layer === "material").map((n) => n.v));
  const weakest = [...nodes].sort((a, b) => a.v - b.v)[0];

  if (by.shield.v >= by.helm.v + 8 && by.shield.v > 12 && by.helm.v < 8) {
    return {
      mode: "shield",
      focus: "shield",
      annotation: "Coercion now coordinates.",
      lead: "Shield has climbed into the seat of command. The titles remain. The bonds have moved to force.",
    };
  }

  if (by.flow.v < 2 && weakest.id === "flow") {
    return {
      mode: "flow",
      focus: "flow",
      annotation: "Circulation is broken.",
      lead: "Flow has failed, so the metabolism starts to eat itself. Distribution is how every other organ gets paid.",
    };
  }

  if (by.archive.scores.C <= 3 && by.archive.v <= 2 && by.lore.v >= by.archive.v + 6) {
    return {
      mode: "archive",
      focus: "archive",
      annotation: "Memory is failing.",
      lead: "Archive is losing coherence. The society can still act. It cannot remember which act worked last time.",
    };
  }

  if (by.lore.v >= 16 && by.craft.v <= 6 && by.craft.scores.A <= 4 && by.helm.scores.A <= 4 && materialMean > 4) {
    return {
      mode: "rigid",
      focus: "lore",
      annotation: "Myth has captured Helm.",
      lead: "Legitimacy is high and the tools are frozen. Myth is holding Helm, and Craft can no longer change what it makes.",
    };
  }

  if (mythicMean >= 14 && materialMean <= 3 && lambda < 0.5) {
    return {
      mode: "decouple",
      focus: "lore",
      annotation: "Meaning without ground.",
      lead: "The stories are still being told. The ground can no longer answer them. That gap is Λ — it arrives before the headline.",
    };
  }

  const others = nodes.filter((n) => n.id !== "helm");
  const othersMean = average(others.map((n) => n.v));
  if (by.helm.v <= 4 && othersMean >= by.helm.v + 7 && by.shield.v < 12) {
    return {
      mode: "helm",
      focus: "helm",
      annotation: "Helm is uncoupled.",
      lead: "Helm is isolated. Decisions are still issued. The bonds that would make them real have gone thin.",
    };
  }

  if (mean - weakest.v > 7) {
    const name = weakest.name;
    return {
      mode: null,
      focus: weakest.id,
      annotation: `${name} is spent.`,
      lead:
        weakest.id === "hands"
          ? "Hands are carrying the dispersion. A capable mean can hide an organ that has already been spent."
          : `${name} is the wound. The mean is being held up by organs that have not yet failed.`,
    };
  }

  return { mode: null, focus: null, annotation: null, lead: "" };
}

export function measure(
  scores: Record<NodeId, Scores>,
  sync: number,
  cptLive: boolean,
): Metrics {
  const nodes: NodeSnapshot[] = NODES.map((n) => {
    const s = scores[n.id];
    return { ...n, scores: s, v: nodeValue(s) };
  });
  const byId = Object.fromEntries(nodes.map((n) => [n.id, n])) as Record<NodeId, NodeSnapshot>;
  const mean = average(nodes.map((n) => n.v));
  const sigma = Math.sqrt(average(nodes.map((n) => (n.v - mean) ** 2)));

  let acc = 0;
  let count = 0;
  for (const a of nodes) {
    if (a.layer !== "mythic") continue;
    for (const b of nodes) {
      if (b.layer !== "material") continue;
      acc += bond(a.v, b.v);
      count += 1;
    }
  }
  const lambda = acc / count;
  const regime = regimeOf(mean, sigma);
  const found = diagnose(nodes, mean, lambda);

  const regimeLead: Record<Regime, string> = {
    "Coherent-Capable":
      "Eight organs, one metabolism. Meaning still licenses command, and command still reaches the ground.",
    "Strained-Coherent":
      "The field is holding, and it is expensive. Capacity is still there. The load is doing the talking.",
    "Polarised-Capable":
      "Capability is not coherence. The average is being held up by the organs that have not yet failed.",
    Crisis:
      "The basin wall is behind this field. The mean is down, dispersion is up, and the organs are no longer one system.",
  };

  const lead = found.lead || regimeLead[regime];

  const syncClause =
    sync >= 0.8
      ? "Phases are locked — the organs are keeping one time."
      : sync >= 0.55
        ? "Partial lock. Some clocks agree; stress is pulling others off the beat."
        : "The oscillators have drifted. Bonds may still be drawn, but the tempo is gone.";

  const cptClause = cptLive
    ? " The motion agrees with a critical transition: mean falling, dispersion rising, Λ under 0.45."
    : regime === "Crisis" && lambda < LAMBDA_WALL
      ? " Φ is already inside the crisis basin, and Λ is under 0.45."
      : "";

  const note = `${regime} · V̄ ${mean.toFixed(1)} · σ ${sigma.toFixed(1)} · Λ ${lambda.toFixed(2)} · sync ${(sync * 100).toFixed(0)}%. ${syncClause}${cptClause}`;

  return {
    mean,
    sigma,
    lambda,
    regime,
    nodes,
    byId,
    mode: found.mode,
    focus: found.focus,
    lead,
    note,
    annotation: found.annotation,
    cptStatic: regime === "Crisis" && lambda < LAMBDA_WALL,
  };
}

export function edgeBond(edge: EdgeDef, byId: Record<NodeId, NodeSnapshot>): number {
  return bond(byId[edge.a].v, byId[edge.b].v);
}

/** Shield’s anchor climbs toward command when force has captured the helm. */
export function anchorY(node: NodeSnapshot, byId: Record<NodeId, NodeSnapshot>): number {
  if (
    node.id === "shield" &&
    node.v >= byId.helm.v + 8 &&
    node.v > 12 &&
    byId.helm.v < 8
  ) {
    return LAYER_ANCHOR.interface + 36;
  }
  return node.homeY;
}

export const VECTORS: { key: VectorKey; name: string; hint: string }[] = [
  { key: "C", name: "Coherence", hint: "Internal order. Can the organ still agree with itself?" },
  { key: "K", name: "Capacity", hint: "Resources, competence, reach." },
  { key: "S", name: "Stress", hint: "Load. The neuromodulator — it detunes the clock and spends value." },
  { key: "A", name: "Abstraction", hint: "Symbolic depth. How much of the organ is institution rather than impulse." },
];
