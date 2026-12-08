// Live Mirror (المراية الحية): the front camera is a mirror that copies you... until it doesn't.
// Live mode: phone front camera. Render mode (?render=name&video=url): steps through a video file frame by frame and posts
// every output frame to the local dev server (Tools/serve.py), for the demo videos.
import { Renderer } from "./gl.js";
import { createTracker, cPoints, cropTransform, invert, apply } from "./face.js";
import { Student } from "./student.js";
import { ACTS, buildPoses, Mind } from "./acts.js";
import { Sounds } from "./sounds.js";

const Q = new URLSearchParams(location.search);
const BASE = new URL("./", location.href).href;
const OPTS = { resGain: 1.0, browResGain: 0.1, ramp: true, rampMargin: 8, smooth: 0.03,
  lidUp: 0.0, lidLo: 1.1, lidClose: 0.35, lidLash: 0.25, lidRes: 0.85 };
const $ = (id) => document.getElementById(id);
const log = (...a) => { console.log("[LM]", ...a); if (Q.has("render")) post("log", { msg: a.join(" ") }); };
function post(kind, data, body) {
  const u = new URL("/__" + kind, location.href); for (const k in data) u.searchParams.set(k, data[k]);
  return fetch(u, { method: "POST", body: body || "" }).catch(() => {});
}

let renderer, tracker, student, sounds, mind;
let C = null, Cs = null, vis = 0, busy = false, lastT = -1, modelRuns = 0;
let lastLid = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
const CAL_OFF = () => tracker.cal.points.map((e) => e.off);

async function load(onProgress) {
  const raw = await (await fetch(BASE + "assets/models/poses.json")).json();
  const [tr, st] = await Promise.all([createTracker(BASE), Student.create(BASE, onProgress)]);
  tracker = tr; student = st;
  renderer = new Renderer($("view"));
  const mopts = {};
  for (const k of ["firstMin", "firstMax", "gapMin", "gapMax", "stillSpeed", "stillTime", "strength"]) if (Q.has(k)) mopts[k] = Number(Q.get(k));
  if (Q.has("next")) mopts.next = Q.get("next");
  if (Q.has("schedule")) mopts.schedule = Q.get("schedule");
  mind = new Mind(buildPoses(raw), mopts); mind.log = log;
  log(`ready: student on ${student.ep}, face tracker on ${tracker.delegate}`);
  // the first run compiles the GPU kernels: do it now, not on the first act
  const z = new Uint8Array(256 * 256 * 4), pts = Array.from({ length: 54 }, () => [128, 128]);
  const t0 = performance.now(); await student.run(z, pts, pts); log(`warm-up run ${(performance.now() - t0).toFixed(0)} ms`);
}

/** one frame: src = video element; now = seconds; returns when the picture is on the canvas */
async function step(src, w, h, now, tMs, waitModel) {
  const dt = lastT < 0 ? 1 / 30 : Math.min(0.1, Math.max(0, now - lastT)); lastT = now;
  const tA = performance.now();
  renderer.frame(src, w, h);
  const Cr = cPoints(tracker, src, tMs, w, h);
  const tB = performance.now(); PERF.mp += tB - tA; PERF.n++;
  vis = Math.max(0, Math.min(1, vis + (Cr ? 1 : -1) * dt * 4));
  if (Cr) {
    const k = 1 - Math.exp(-dt / Math.max(0.001, OPTS.smooth));
    if (!Cs) Cs = Cr.map((p) => p.slice()); else for (let i = 0; i < 54; i++) { Cs[i][0] += (Cr[i][0] - Cs[i][0]) * k; Cs[i][1] += (Cr[i][1] - Cs[i][1]) * k; }
    C = Cr;
  }
  const r = Q.has("hold") ? mind.holdPose(Q.get("hold")) : mind.step(now, dt, Cr);
  if (!Cs) { renderer.paste([1, 0, 0, 0, 1, 0], [1, 0, 0, 0, 1, 0], 0, lastLid, OPTS); return r; }
  const M = cropTransform(Cs), Mi = invert(M), off = CAL_OFF();
  const base = Cs.map((p, i) => { const q = apply(M, p); return [q[0] + off[i][0], q[1] + off[i][1]]; });
  const tgt = base.map((p, i) => [p[0] + r.off[i * 2] * vis, p[1] + r.off[i * 2 + 1] * vis]);
  const amt = Q.get("off") === "1" ? 0 : r.paste * vis;
  if (amt > 0 && !busy) {
    busy = true;
    const crop = renderer.crop(Mi);
    const ramp = rampParams(base, tgt), lid = lidParams(base, tgt, r.lid * vis, r.lidSide);
    const cropCopy = Q.has("debug") ? crop.slice() : null;
    const job = student.run(crop, base, tgt).then((o) => {
      renderer.outputs(o.flow, o.res); renderer.ramp(ramp); lastLid = lid; busy = false; modelRuns++;
      if (cropCopy) window.__lm = { crop: cropCopy, base, tgt, flow: o.flow.slice(), res: o.res.slice(), M, Cs: Cs.map((p) => p.slice()) };
    })
      .catch((e) => { busy = false; log("model error " + e); });
    if (waitModel) await job;
  }
  if (amt <= 0) lastLid = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
  renderer.paste(M, Mi, amt, lastLid, OPTS);
  PERF.rest += performance.now() - tB;
  return r;
}
const PERF = { mp: 0, rest: 0, n: 0 }; window.__perf = PERF;

/** FGRamp inputs: target and real upper-lid points of both eyes, per-eye stop margins (Face Groove v3.2) */
function rampParams(base, tgt) {
  const v4 = (P, a, b) => [P[a][0], P[a][1], P[b][0], P[b][1]];
  const gap = (lid, brow) => { let l = 0, bb = 0; for (let i = 0; i < 4; i++) l += base[lid + i][1]; for (let i = 0; i < 5; i++) bb += base[brow + i][1]; return l / 4 - bb / 5; };
  const mg = (g) => Math.max(Math.min(5, OPTS.rampMargin), Math.min(OPTS.rampMargin, 0.3 * g));
  return [v4(tgt, 19, 20), v4(tgt, 21, 22), v4(tgt, 25, 26), v4(tgt, 27, 28), [mg(gap(19, 0)), 2, 2, mg(gap(25, 5))],
    v4(base, 19, 20), v4(base, 21, 22), v4(base, 25, 26), v4(base, 27, 28)];
}
/** wink lid cover: the winking eye's corner line, where the student's slit is and where it closes */
function lidParams(base, tgt, k, side) {
  if (k <= 0.001) return [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
  const e0 = side === 0 ? 19 : 25, c1 = tgt[e0], c2 = tgt[e0 + 3];
  const ax = [c2[0] - c1[0], c2[1] - c1[1]], L = Math.max(1e-3, Math.hypot(ax[0], ax[1]));
  const ey = [-ax[1] / L, ax[0] / L], m = [(c1[0] + c2[0]) / 2, (c1[1] + c2[1]) / 2];
  const v = (p) => (p[0] - m[0]) * ey[0] + (p[1] - m[1]) * ey[1];
  const hu = Math.max(1, -(v(base[e0 + 1]) + v(base[e0 + 2])) / 2), hl = Math.max(1, (v(base[e0 + 4]) + v(base[e0 + 5])) / 2);
  const lo = OPTS.lidLo * hl, cl = OPTS.lidClose * lo, up = Math.max(hu - OPTS.lidUp * (hu + hl), -cl + 0.5);
  return [[k, 0.9 * hu + 3, 0.6 * hl + 2, OPTS.lidLash], [c1[0], c1[1], c2[0], c2[1]], [up, lo, cl, OPTS.lidRes]];
}

/** show the whole camera picture (no zoom); fill the screen only when that crops less than 10 % */
function fitView(vw, vh) {
  if (!vw || !vh) return;
  const sr = innerWidth / innerHeight, vr = vw / vh, crop = 1 - Math.min(sr / vr, vr / sr);
  document.body.classList.toggle("fill", crop < 0.1);
}

// ---------------------------------------------------------------- live camera
async function live() {
  $("go").disabled = true; $("status").textContent = "لحظة… نجهّز المراية";
  sounds = new Sounds(BASE); sounds.unlock();                    // inside the tap: iOS lets audio start only from a gesture
  const video = $("cam");
  if (Q.has("cam")) { video.src = Q.get("cam"); video.loop = true; await video.play(); }         // dev: a clip stands in for the camera
  else {
    let stream;
    // ask in landscape terms (the phone rotates the stream for portrait): asking 720 x 1280 made phones fall back to
    // 640 x 480, which the full-screen view then cropped and blew up (owner: "super bad quality, super zoomed in")
    const tries = [{ facingMode: "user", width: { ideal: 1920 }, height: { ideal: 1080 } }, { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } }, { facingMode: "user" }];
    for (const v of tries) { try { stream = await navigator.mediaDevices.getUserMedia({ video: v, audio: false }); break; } catch (e) { stream = null; } }
    try { if (!stream) throw new Error("no camera"); }
    catch (e) { $("status").textContent = "نحتاج الكاميرا عشان تشتغل المراية. اسمح لها وجرّب مرة ثانية"; $("go").disabled = false; return; }
    video.srcObject = stream; await video.play();
  }
  try { await load((f) => { $("bar").style.width = Math.round(f * 100) + "%"; }); }
  catch (e) { $("status").textContent = "جهازك ما قدر يشغّل المراية: " + e.message; log(e.stack || e); return; }
  await sounds.load(); mind.onSound = (n) => sounds.play(n);
  document.body.classList.add("running");
  const fit = () => fitView(video.videoWidth, video.videoHeight);
  fit(); window.addEventListener("resize", fit); video.addEventListener("resize", fit);
  let nF = 0, tF = performance.now();
  const tick = async () => {
    if (video.readyState >= 2) await step(video, video.videoWidth, video.videoHeight, performance.now() / 1000, performance.now(), false);
    if (++nF % 60 === 0) {
      const now = performance.now(), fps = 60000 / (now - tF);
      if (Q.has("info")) $("info").textContent = `${video.videoWidth}x${video.videoHeight} · ${student.ep} · ${fps.toFixed(0)} fps · model ${(modelRuns * 1000 / (now - tF)).toFixed(0)}/s`;
      log(`fps ${fps.toFixed(1)} model runs ${modelRuns}`); tF = now; modelRuns = 0;
    }
    if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(tick); else requestAnimationFrame(tick);
  };
  tick();
}

// ---------------------------------------------------------------- render mode (dev only): video file -> frames on disk
async function render() {
  document.body.classList.add("running", "render");
  const name = Q.get("render"), fps = Number(Q.get("fps") || 30);
  const video = $("cam"); video.muted = true; video.playsInline = true; video.crossOrigin = "anonymous"; video.src = Q.get("video");
  await new Promise((r) => { video.onloadeddata = r; video.load(); });
  await load();
  const n = Number(Q.get("frames") || Math.floor(video.duration * fps));
  mind.onSound = (s) => post("event", { name, kind: "sound", sound: s, frame: frameNo });
  let frameNo = 0;
  for (frameNo = 0; frameNo < n; frameNo++) {
    const t = frameNo / fps;
    await new Promise((r) => { video.onseeked = r; video.currentTime = Math.min(video.duration - 0.001, t + 0.5 / fps); });
    const r = await step(video, video.videoWidth, video.videoHeight, t, t * 1000, true);
    if (r && r.act >= 0) post("event", { name, kind: "act", act: ACTS[r.act].name, frame: frameNo, paste: r.paste.toFixed(3) });
    const blob = await new Promise((res) => $("view").toBlob(res, "image/png"));
    await post("frame", { name, i: frameNo }, blob);
  }
  await post("done", { name, frames: n });
  log("render done " + name + " " + n);
}

window.addEventListener("load", () => {
  if (Q.has("render")) render().catch((e) => log("render error " + (e.stack || e)));
  else $("go").addEventListener("click", live);
});
