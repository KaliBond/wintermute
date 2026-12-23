import { create } from "zustand";
import {
  cloneScores,
  measure,
  SCENARIO_BY_ID,
  type Metrics,
  type NodeId,
  type ScenarioId,
  type Scores,
  type VectorKey,
} from "@/lib/cams/model";

export type LabelMode = "auto" | "all";

type CamsState = {
  baseId: ScenarioId;
  scenarioId: ScenarioId | "tuned";
  scores: Record<NodeId, Scores>;
  selected: NodeId | null;
  frozen: boolean;
  heat: number;
  heatPulse: number;
  fitPulse: number;
  releasePulse: number;
  layoutEpoch: number;
  labels: LabelMode;
  pinned: number;
  sync: number;
  cptLive: boolean;
  metrics: Metrics;
  select: (id: NodeId | null) => void;
  setScenario: (id: ScenarioId) => void;
  restore: () => void;
  setVector: (id: NodeId, key: VectorKey, value: number) => void;
  reheat: () => void;
  freeze: () => void;
  fit: () => void;
  releasePins: () => void;
  toggleLabels: () => void;
  publish: (patch: { heat: number; sync: number; cptLive: boolean; pinned: number }) => void;
};

function fresh(id: ScenarioId) {
  const scores = cloneScores(SCENARIO_BY_ID[id].scores);
  return {
    baseId: id,
    scenarioId: id as ScenarioId | "tuned",
    scores,
    metrics: measure(scores, 0, false),
  };
}

const initial = fresh("coherent");

export const useCams = create<CamsState>((set, get) => ({
  ...initial,
  selected: null,
  frozen: false,
  heat: 1,
  heatPulse: 1,
  fitPulse: 0,
  releasePulse: 0,
  layoutEpoch: 0,
  labels: "auto",
  pinned: 0,
  sync: 0,
  cptLive: false,
  select: (id) => set({ selected: id }),
  setScenario: (id) =>
    set({
      ...fresh(id),
      selected: null,
      frozen: false,
      heat: 1,
      heatPulse: get().heatPulse + 1,
      releasePulse: get().releasePulse + 1,
      layoutEpoch: get().layoutEpoch + 1,
    }),
  restore: () => {
    const prev = get();
    set({
      ...fresh(prev.baseId),
      selected: prev.selected,
      frozen: false,
      heat: 1,
      heatPulse: prev.heatPulse + 1,
      layoutEpoch: prev.layoutEpoch + 1,
      releasePulse: prev.releasePulse + 1,
    });
  },
  setVector: (id, key, value) => {
    const prev = get();
    const scores = cloneScores(prev.scores);
    scores[id] = { ...scores[id], [key]: value };
    set({
      scores,
      scenarioId: "tuned",
      metrics: measure(scores, prev.sync, prev.cptLive),
      frozen: false,
      heat: Math.max(prev.heat, 0.55),
      heatPulse: prev.heatPulse + 1,
    });
  },
  reheat: () => set((s) => ({ frozen: false, heat: 1, heatPulse: s.heatPulse + 1 })),
  freeze: () => set({ frozen: true, heat: 0 }),
  fit: () => set((s) => ({ fitPulse: s.fitPulse + 1 })),
  releasePins: () =>
    set((s) => ({
      releasePulse: s.releasePulse + 1,
      pinned: 0,
      frozen: false,
      heat: 1,
      heatPulse: s.heatPulse + 1,
    })),
  toggleLabels: () => set((s) => ({ labels: s.labels === "auto" ? "all" : "auto" })),
  publish: (patch) => {
    const { scores, sync, cptLive, heat, pinned } = get();
    const changed =
      Math.abs(patch.heat - heat) > 0.02 ||
      Math.abs(patch.sync - sync) > 0.015 ||
      patch.cptLive !== cptLive ||
      patch.pinned !== pinned;
    if (!changed) return;
    set({
      ...patch,
      metrics: measure(scores, patch.sync, patch.cptLive),
    });
  },
}));
