/* Nations Lens page configuration.
   The interpreter does not read this file. The page passes these values in.
   captureEndpoint empty means capture is off and the browser makes no request. */
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.NationsLensConfig = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const NODES = ["Helm", "Shield", "Lore", "Stewards", "Craft", "Hands", "Archive", "Flow"];

  /* One line each. Page text, not part of the scorer template. */
  const ORG_GLOSSES = {
    Corporation: "For a corporation the eight functions are unchanged. Helm is direction that binds. Shield is protection and the rules that are enforced. Lore is the story that still gets people to act. Stewards is custody of resources against real constraint. Craft is difficult work that can still be done and taught. Hands is people working together at the needed intensity. Archive is memory that can still be found and used. Flow is goods, money and messages arriving where the work needs them.",
    "Government Department": "For a government department the eight functions are unchanged. Helm is direction that is carried out. Shield is protection of the public and enforcement of the department's rules. Lore is whether the public purpose still organises the work. Stewards is custody of the resources and entitlements it administers. Craft is specialist work that can still be done. Hands is the workforce that delivers the service. Archive is records and precedent that can still be used. Flow is cases, funds and information reaching the point of action.",
    NGO: "For an NGO the eight functions are unchanged. Helm is a decision that staff and volunteers carry out. Shield is protection of the people served, and of its own people. Lore is whether the mission still binds action. Stewards is custody of supplies and obligations over time. Craft is method that can be done and passed on. Hands is the people who do the work, and whether that effort holds together. Archive is memory of what was tried. Flow is help, supplies and information reaching the place of need."
  };

  /* Starting public-source text, from templates/CAMS_Public_Source_Set.md.
     The visitor can replace it. An empty box is refused before a prompt is built. */
  const SOURCE_DEFAULTS = {
    Nation: "Source families from CAMS Curated Public-Source Set v0.3, section 3.2 (Nation): constitutional and legal records; parliamentary and executive records; public administration; official statistics; oversight bodies; treaties and external relations; regional and affected communities; archived history. Replace this with public URLs or bibliographic citations for the subject.",
    Corporation: "Source families from CAMS Curated Public-Source Set v0.3, section 3.1 (Company): incorporation and governance records; annual reports as context only, with no financial figures; public operational and safety records; courts, regulators and inquiries; workers and affected communities; dated public history. Replace this with public URLs or bibliographic citations for the subject.",
    "Government Department": "Source families from CAMS Curated Public-Source Set v0.3, section 3.4 (Government department): enabling legislation and administrative arrangements; corporate plans and annual reports; portfolio budget papers as context only, with no financial figures; service standards and evaluations; workforce and records policies; audit and parliamentary oversight; public consultations. Replace this with public URLs or bibliographic citations for the subject.",
    NGO: "The curated public-source set has no separate NGO section. Use public sources of the same kinds as section 3.1 (Company) where they exist: registration and rules, annual reports as context only with no financial figures, operational reports, regulators and courts, and accounts from the people served. Replace this with public URLs or bibliographic citations for the subject."
  };

  return {
    captureEndpoint: "",
    templateVersion: "0.2",
    templateFile: "templates/Universal_CAMS_Scorer_v0.2.txt",
    sourceTemplateFile: "templates/Universal_CAMS_Scorer_v0.1.txt",
    protocolRef: "CAMS Scoring Protocol v2.1 (CAMS_SCORING_PROTOCOL_V2_1.md). Evidence families: CAMS Curated Public-Source Set v0.3 (templates/CAMS_Public_Source_Set.md).",
    junoFile: "juno/v3/JUNO_Unified_Dataset_v3_2026-10-19.csv",
    junoLabel: "JUNO Unified Dataset v3 (19 October 2026)",
    nationYearMin: 1900,
    nationYearMax: 2010,
    /* 10 five-year snapshots need 50 years. 1950 to 2026 leaves room for that set. */
    orgYearMin: 1950,
    orgYearMax: 2026,
    minSnapshots: 10,
    maxSnapshots: null,
    promptBatch: 10,
    nodes: NODES,
    orgGlosses: ORG_GLOSSES,
    sourceDefaults: SOURCE_DEFAULTS,
    defaultQuestion: "Score the subject on the eight functions for each listed snapshot. Do not write an interpretation."
  };
});
