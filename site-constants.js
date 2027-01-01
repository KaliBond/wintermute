/**
 * site-constants.js — CAMS Site Constants
 *
 * Single source of truth for corpus counts and version labels.
 * Corpus counts are written from datasets.json by scripts/build_site_constants.py.
 * Pages that display counts load this file and may use data-const="KEY"
 * spans to auto-populate values on DOMContentLoaded.
 *
 * Sources
 *   SOCIETIES / INDEX_SERIES / INDEX_RECORDS  →  datasets.json
 *     SOCIETIES      unique society labels
 *     INDEX_SERIES   dataset files (total_files), including envelopes
 *     INDEX_RECORDS  node-year records (total_records)
 *   Other counts stay separate: JUNO 48-society panel; cams_index.json series.
 *   VALIDATED_DATASETS            →  datasets.html audit, Stress-column pass
 *   FRAMEWORK_VERSION             →  README.md badge + research-diary.html tags
 *   OPERATORS_EXTENSION           →  cams-explorer.html, cams-interpreter.html
const CAMS_SITE = {

  // ── Corpus (from datasets.json) ──────────────────────────────────────────
  SOCIETIES:              85,     // Unique society labels in datasets.json
  INDEX_SERIES:           276,    // Dataset files in datasets.json, including envelopes
  INDEX_RECORDS:       321185,    // Node-year records in datasets.json
  TIME_SPAN:      "5 CE – 2026",  // Roman series (earliest) to 2026 (latest)
  AI_SCORERS:              3,     // GPT-4o, Grok, Gemini — ensemble averaged

  // ── Validated dataset status (manual audit, August 2025) ───────────────────
  VALIDATED_DATASETS:     28,     // Datasets passing full Stress-column validation
  UNDER_REVIEW:            8,     // Further datasets undergoing quality review

  // ── Model versions ─────────────────────────────────────────────────────────
  FRAMEWORK_VERSION:    "2.3",    // Stable canonical framework — README.md
  OPERATORS_EXTENSION: "v3.2-R", // Research-grade operator extension (ESCH σ,
                                  // κ capacity fraction, headroom, attractor).
                                  // Used in CAMS Explorer and Interpreter.
                                  // This is NOT a new framework version.

  // ── TODO ───────────────────────────────────────────────────────────────────
  // RECORD_COUNT_VALIDATED: earlier pages used a smaller validated-CSV count
  // from the Aug 2025 set (32 files). Current corpus counts come from
  // datasets.json. Keep older figures only in historically dated notes.
};

// Auto-populate data-const="KEY" elements on DOMContentLoaded
document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('[data-const]').forEach(el => {
    const key = el.dataset.const;
    if (CAMS_SITE[key] === undefined) return;
    const value = CAMS_SITE[key];
    el.textContent = typeof value === 'number' ? value.toLocaleString('en-AU') : value;
  });
});
