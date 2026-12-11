/* Records a scoring request. Never sends scores, replies, or readings.
   An empty endpoint disables capture: fetch is not called. */
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.NationsLensCapture = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const FIELDS = [
    "route",
    "entity_name",
    "entity_type",
    "country",
    "sector",
    "snapshot_years",
    "start_year",
    "snapshot_count",
    "span_end",
    "timestamp"
  ];

  const ROUTES = [
    "nation run-on-empty",
    "nation prompt",
    "organisation prompt",
    "own scores upload"
  ];

  function clean(value) {
    if (value == null || value === "") return null;
    return String(value).replace(/[\r\n]+/g, " ").trim() || null;
  }

  function payloadOf(fields, now) {
    const src = fields || {};
    const payload = {};
    FIELDS.forEach(function (key) {
      if (key === "timestamp") return;
      if (key === "snapshot_years" || key === "start_year" || key === "snapshot_count" || key === "span_end") {
        const n = src[key];
        payload[key] = n == null || n === "" || !isFinite(Number(n)) ? null : Number(n);
        return;
      }
      payload[key] = clean(src[key]);
    });
    payload.timestamp = typeof now === "function" ? now() : new Date().toISOString();
    return payload;
  }

  function captureRequest(fields, options) {
    const opts = options || {};
    const endpoint = opts.endpoint == null ? "" : String(opts.endpoint).trim();
    const payload = payloadOf(fields, opts.now);
    if (!endpoint) return Promise.resolve({ sent: false, payload: payload });
    const fetchFn = opts.fetch || (typeof fetch === "function" ? fetch : null);
    if (!fetchFn) return Promise.resolve({ sent: false, payload: payload, error: "no fetch" });
    return fetchFn(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      credentials: "omit",
      cache: "no-store",
      keepalive: true
    }).then(function () {
      return { sent: true, payload: payload };
    }).catch(function () {
      return { sent: false, payload: payload };
    });
  }

  return {
    FIELDS: FIELDS,
    ROUTES: ROUTES,
    payloadOf: payloadOf,
    captureRequest: captureRequest
  };
});
