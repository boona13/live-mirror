// The Face Groove student (distilled from SYSTMS-Pose + Wan 2.2 VACE): live 256 crop + two dot pictures (where the face is,
// where the act wants it) -> motion field + colour correction. ONNX Runtime Web: WebGPU when the browser has it, else WASM.
import * as ort from "../vendor/ort/ort.webgpu.min.mjs";

const S = 256, N = S * S;
// dot picture, the same as training (Face Groove train_student.render_dots): soft discs radius 2.2, max blend, group colours
const GROUP = [...Array(10).fill(0), ...Array(4).fill(1), ...Array(5).fill(2), ...Array(12).fill(3), ...Array(12).fill(4), ...Array(8).fill(5), 6, 6, 7];
const COLORS = [[1, 1, 1], [1, 1, 0], [0, 1, 0], [1, 0, 1], [1, .3, .3], [.3, 1, 1], [1, .6, 0], [.5, .5, 1]];
const DOT_R = 2.2;

/** 54 points (crop px) drawn into a 1x3x256x256 Float32 tensor at 0..255 */
export function drawDots(P, out) {
  out.fill(0);
  for (let i = 0; i < 54; i++) {
    const px = P[i][0], py = P[i][1], col = COLORS[GROUP[i]];
    const x0 = Math.trunc(px) - 4, y0 = Math.trunc(py) - 4;
    if (x0 < -8 || y0 < -8 || x0 > S + 8 || y0 > S + 8) continue;
    for (let y = Math.max(0, y0); y < Math.min(S, y0 + 9); y++) for (let x = Math.max(0, x0); x < Math.min(S, x0 + 9); x++) {
      const a = Math.min(1, Math.max(0, DOT_R + 0.5 - Math.hypot(x - px, y - py)));
      if (a <= 0) continue;
      const j = y * S + x;
      for (let k = 0; k < 3; k++) { const v = a * col[k] * 255; if (v > out[k * N + j]) out[k * N + j] = v; }
    }
  }
  return out;
}

export class Student {
  static async create(base, onProgress) {
    ort.env.wasm.wasmPaths = base + "vendor/ort/";
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
    const url = base + "assets/models/face_student.onnx";
    const buf = await fetchWithProgress(url, onProgress);
    let session = null, ep = "webgpu";
    if (navigator.gpu) {
      // NCHW: ORT 1.31's default NHWC WebGPU path gives a wrong, much weaker motion field for this model (checked against WASM
      // and Python: max 2.9 px instead of 18.4 px on the same inputs)
      try { session = await ort.InferenceSession.create(buf, { executionProviders: [{ name: "webgpu", preferredLayout: "NCHW" }], graphOptimizationLevel: "all" }); }
      catch (e) { console.warn("WebGPU session failed, WASM", e); session = null; }
    }
    if (!session) { ep = "wasm"; session = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"], graphOptimizationLevel: "all" }); }
    const s = new Student(); s.session = session; s.ep = ep;
    s.photo = new Float32Array(3 * N); s.db = new Float32Array(3 * N); s.dt = new Float32Array(3 * N);
    return s;
  }
  /** crop = RGBA bytes row 0 top; base / target = 54 points in crop px. Resolves to { flow, res } Float32 NCHW (0..255 codes) */
  async run(crop, base, target) {
    const p = this.photo;
    for (let i = 0; i < N; i++) { p[i] = crop[i * 4]; p[N + i] = crop[i * 4 + 1]; p[2 * N + i] = crop[i * 4 + 2]; }
    drawDots(base, this.db); drawDots(target, this.dt);
    const shape = [1, 3, S, S];
    const r = await this.session.run({ photo: new ort.Tensor("float32", p, shape), dots_base: new ort.Tensor("float32", this.db, shape), dots_target: new ort.Tensor("float32", this.dt, shape) });
    return { flow: r.flow.data, res: r.res.data };
  }
}

async function fetchWithProgress(url, onProgress) {
  const r = await fetch(url); if (!r.ok) throw new Error(url + " " + r.status);
  const total = Number(r.headers.get("content-length")) || 0;
  if (!r.body || !total || !onProgress) return new Uint8Array(await r.arrayBuffer());
  const reader = r.body.getReader(); const parts = []; let got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); got += value.length; onProgress(got / total); }
  const out = new Uint8Array(got); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}
