// Runs the Reference Library's own startup code (sdrl/bootstrap.js) in a Node
// sandbox, serving data/nations files from disk, and returns the series it mounts.
// app.js is not run: init() is replaced so the bootstrap stops after mounting.
import fs from 'node:fs'; import path from 'node:path'; import vm from 'node:vm';
export async function runSdrl(repo) {
  const dataSrc = fs.readFileSync(path.join(repo, 'sdrl/data/data.js'), 'utf8');
  const bootSrc = fs.readFileSync(path.join(repo, 'sdrl/bootstrap.js'), 'utf8');
  const nations = path.join(repo, 'data/nations');
  let done;
  const finished = new Promise(r => (done = r));
  const ctx = {
    console, Math, Promise, Map, Set, Float64Array, Array, Object, Number, String, Error, JSON, Date,
    fetch: async (url) => {
      const f = String(url).replace(/^.*\/data\/nations\//, '');
      const p = path.join(nations, f);
      if (!fs.existsSync(p)) return { ok: false, status: 404, statusText: 'Not Found', text: async () => '' };
      return { ok: true, status: 200, statusText: 'OK', text: async () => fs.readFileSync(p, 'utf8') };
    },
    document: {
      readyState: 'complete',
      getElementById: () => null,
      createElement: () => ({}),
      body: { appendChild: (s) => { setTimeout(() => s.onload && s.onload(), 0); } },
      addEventListener: () => {},
    },
    setTimeout,
  };
  ctx.window = ctx;
  vm.createContext(ctx);
  vm.runInContext(dataSrc + '\nglobalThis.CAMS_DATA = CAMS_DATA;', ctx);
  ctx.init = () => done();
  vm.runInContext(bootSrc, ctx);
  await finished;
  // Copy out of the sandbox realm so node:assert compares plain values.
  const plain = (v) => (ArrayBuffer.isView(v) || Array.isArray(v)) ? Array.from(v, plain)
    : (v && typeof v === "object") ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, plain(x)])) : v;
  return { data: plain(ctx.CAMS_DATA), report: plain(ctx.SDRL_MOUNT) };
}
