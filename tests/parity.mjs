// The same pictures through Python and through real Chrome.
//
//   npm install && python build_web.py && npm run parity
//
// Fails if the browser picks a different class than Python too often, in the
// modes the demo can run in. "image GPU" is reported but not enforced: on a
// single cold frame the GPU's lower precision places the face crop differently.
// The demo always tracks a video, where that settles within a few frames.
// Writes reports/parity.json. PARITY_CHANNEL=msedge uses Edge.
import { chromium } from "playwright-core";
import { createServer } from "node:http";
import { readFile, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const PICTURES = join(process.env.CATMEME_CACHE || join(homedir(), ".cache", "catmeme-mirror"), "parity");
const MIN_AGREEMENT = 0.97;
const TYPES = { ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".json": "application/json", ".png": "image/png" };

const server = createServer(async (req, res) => {
  const path = normalize(decodeURIComponent(new URL(req.url, "http://x").pathname));
  if (path === "/" || path === "\\") { res.setHeader("content-type", "text/html"); return res.end("<!doctype html><link rel=icon href=data:,>"); }
  const [, top, ...rest] = path.split(/[\\/]/);
  try {
    const body = await readFile(join(top === "pictures" ? PICTURES : join(ROOT, "dist"), ...rest));
    res.setHeader("content-type", TYPES[extname(path)] || "application/octet-stream");
    res.end(body);
  } catch { res.statusCode = 404; res.end(); }
}).listen(0, "127.0.0.1");
await new Promise((r) => server.once("listening", r));
const base = `http://127.0.0.1:${server.address().port}/`;

const browser = await chromium.launch({ channel: process.env.PARITY_CHANNEL || "chrome", args: ["--enable-gpu"] });
const page = await browser.newPage();
const outside = [];
page.on("request", (r) => { if (!r.url().startsWith(base) && /^(https?|wss?):/.test(r.url())) outside.push(r.url()); });

async function compare(mode, delegate) {
  await page.goto(base);
  return page.evaluate(async ({ mode, delegate }) => {
    const { FeatureExtractor, Model, Decider } = await import("/dist/catmeme.js");
    const ref = await (await fetch("/pictures/reference.json")).json();
    const model = new Model(await (await fetch("/dist/model.json")).json());
    const t0 = performance.now();
    const extractor = await FeatureExtractor.create("/dist/", { delegate, runningMode: mode.toUpperCase() });
    const loadMs = performance.now() - t0;
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d", { willReadFrequently: delegate === "CPU" });
    const mine = new Decider(model), theirs = new Decider(model);
    const out = { frames: 0, facePresenceDiffers: 0, handPresenceDiffers: 0, handednessDiffers: 0,
      topClassAgrees: 0, topClassTotal: 0, shownAgrees: 0, face: [], hand: [], prob: [], ms: [] };
    for (const [i, r] of ref[mode].entries()) {
      const bmp = await createImageBitmap(await (await fetch(`/pictures/${r.file}`)).blob());
      canvas.width = bmp.width; canvas.height = bmp.height;
      ctx.drawImage(bmp, 0, 0);
      const t = performance.now();
      const f = extractor.process(canvas, i * ref.frameMs);
      out.ms.push(performance.now() - t);
      out.frames++;
      const p = f && model.predict(f);
      if (mode === "video") out.shownAgrees += mine.update(p) === theirs.update(r.probs);
      if (!f !== !r.features) { out.facePresenceDiffers++; continue; }
      if (!f) continue;
      const gap = (a, b, from, to) => { let m = 0; for (let k = from; k < to; k++) m = Math.max(m, Math.abs(a[k] - b[k])); return m; };
      out.face.push(gap(f, r.features, 0, 52));
      if (f[52] !== r.features[52]) out.handPresenceDiffers++;
      else if (f[52]) { if (f[53] !== r.features[53]) out.handednessDiffers++; out.hand.push(gap(f, r.features, 54, 117)); }
      out.prob.push(gap(p, r.probs, 0, p.length));
      const top = (q) => q.indexOf(Math.max(...q));
      out.topClassTotal++;
      out.topClassAgrees += top(p) === top(r.probs);
    }
    extractor.close();
    const q = (a, x) => { const s = [...a].sort((m, n) => m - n); return s.length ? +s[Math.min(s.length - 1, Math.floor(x * s.length))].toPrecision(3) : null; };
    const spread = (a) => ({ median: q(a, 0.5), p95: q(a, 0.95), max: q(a, 1) });
    return { ...out, loadMs: Math.round(loadMs), face: spread(out.face), hand: spread(out.hand), prob: spread(out.prob), ms: spread(out.ms.slice(5)) };
  }, { mode, delegate });
}

const results = { browser: browser.version() };
let failed = false;
try {
  results.renderer = await page.evaluate(() => {
    const gl = document.createElement("canvas").getContext("webgl2");
    return gl?.getParameter(gl.getExtension("WEBGL_debug_renderer_info")?.UNMASKED_RENDERER_WEBGL ?? gl.RENDERER) ?? "no webgl2";
  });
  for (const delegate of ["CPU", "GPU"]) for (const mode of ["image", "video"]) {
    const r = results[`${mode} ${delegate}`] = await compare(mode, delegate);
    const agreement = r.topClassAgrees / r.topClassTotal;
    const enforced = !(mode === "image" && delegate === "GPU");
    const ok = agreement >= MIN_AGREEMENT;
    failed ||= enforced && !ok;
    console.log(`${ok ? "PASS" : enforced ? "FAIL" : "INFO"} ${mode} ${delegate}: same class ${r.topClassAgrees}/${r.topClassTotal}`, JSON.stringify(r));
  }
  results.requestsToOtherHosts = outside;
  if (outside.length) { failed = true; console.log("FAIL contacted", outside); } else console.log("PASS no requests to other hosts");
  await writeFile(join(ROOT, "reports", "parity.json"), JSON.stringify(results, null, 1) + "\n");
} finally {
  await browser.close();
  server.close();
}
process.exit(failed ? 1 : 0);
