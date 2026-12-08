// Live Mirror acts: what the reflection does on its own, and when. Every pose is cut from the teacher's own motion
// (assets/models/poses.json, from Face Groove's MotionLib), so the student only sees dot pictures it was trained on.
// Offsets are crop px for the 54 points (C layout): 0..4 brow A, 5..9 brow B, 10..18 nose, 19..24 eye A, 25..30 eye B,
// 31..42 outer lips, 43..50 inner lips, 51/52 pupils, 53 chin. "A" = the face's side on the image left.

export const ACTS = [
  // a cheeky wink: eye shut, cheek and mouth corner up, the other brow cocked
  { name: "wink", pre: 0.15, inT: 0.17, hold: 0.42, outT: 0.32, sound: 0.10, sides: 2 },
  // one brow up in an arch, the other down with a squint: "really?"
  { name: "brow", pre: 0.15, inT: 0.40, hold: 1.00, outT: 0.50, sound: 0.05, sides: 2 },
  // surprise: the mouth drops open in an O, both brows up, eyes wider
  { name: "surprise", pre: 0.15, inT: 0.22, hold: 0.85, outT: 0.55, sound: 0.0, sides: 1 },
];
export const TUNE = { winkEye: 1.5, browUp: 1.5, browDown: 0.8, surpriseMouth: 1.3, surpriseFace: 1.6 };

const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const sst = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const rand = (a, b) => a + Math.random() * (b - a);

/** poses[act][side] = 108 offsets at the act's peak */
export function buildPoses(raw, T = TUNE) {
  const wink = raw.wink.map((f) => f.slice()), brow = raw.brow.map((f) => f.slice()), s = raw.goofy.slice();
  for (let i = 19; i <= 24; i++) { wink[0][i * 2] *= T.winkEye; wink[0][i * 2 + 1] *= T.winkEye; }
  for (let i = 25; i <= 30; i++) { wink[1][i * 2] *= T.winkEye; wink[1][i * 2 + 1] *= T.winkEye; }
  for (let sd = 0; sd < 2; sd++) {
    const upB = sd === 0 ? 0 : 5, dnB = sd === 0 ? 5 : 0, dnE = sd === 0 ? 25 : 19, upE = sd === 0 ? 19 : 25;
    for (let i = 0; i < 5; i++) { brow[sd][(upB + i) * 2 + 1] *= T.browUp; brow[sd][(dnB + i) * 2 + 1] *= T.browDown; }
    for (let i = 0; i < 6; i++) { brow[sd][(dnE + i) * 2 + 1] *= T.browDown; brow[sd][(upE + i) * 2 + 1] *= T.browUp; }
  }
  for (const i of [51, 52]) { s[i * 2] = 0; s[i * 2 + 1] = 0; }            // eyes look straight ahead
  for (let i = 10; i <= 18; i++) { s[i * 2] = 0; s[i * 2 + 1] = 0; }      // no nose scrunch
  let mx = 0; for (let i = 31; i <= 50; i++) mx += s[i * 2]; mx /= 20;    // the goofy mouth slides sideways: centre it
  for (let i = 31; i <= 50; i++) { s[i * 2] = (s[i * 2] - mx) * T.surpriseMouth; s[i * 2 + 1] *= T.surpriseMouth; }
  s[53 * 2] = 0; s[53 * 2 + 1] *= T.surpriseMouth;
  for (let i = 0; i <= 9; i++) s[i * 2 + 1] *= T.surpriseFace;
  for (let i = 19; i <= 30; i++) s[i * 2 + 1] *= T.surpriseFace;
  return [wink, brow, [s, s]];
}

function actEnv(d, hold, t) {
  const a = d.pre, b = a + d.inT, c = b + hold, e = c + d.outT;
  if (t <= a || t >= e) return 0;
  if (t < b) return sst(a, b, t);
  if (t <= c) return 1;
  return 1 - sst(c, e, t);
}
function actPaste(d, hold, t) {
  const end = d.pre + d.inT + hold + d.outT + 0.08;
  if (t < 0) return 0;
  if (t < d.pre) return sst(0, d.pre, t);
  if (t <= end) return 1;
  return 1 - sst(end, end + 0.15, t);
}
const actLength = (d, hold) => d.pre + d.inT + hold + d.outT + 0.25;

/** the mirror's mind: a still / neutral trigger and the act timeline. Times in seconds (camera or video clock). */
export class Mind {
  constructor(poses, opts = {}) {
    this.poses = poses;
    this.o = Object.assign({ firstMin: 3.0, firstMax: 4.5, gapMin: 4.0, gapMax: 7.0, stillSpeed: 0.45, stillTime: 0.4, strength: 1.0,
      next: "", schedule: "" }, opts);
    this.t0 = -1; this.nextAt = 1e9; this.act = -1; this.side = 0; this.actT0 = 0; this.hold = 1; this.amp = 1; this.lastAct = -1;
    this.sounded = false; this.prev = null; this.speed = 0; this.earRef = [0, 0]; this.stillFor = 0; this.info = "";
    this.seq = this.o.schedule ? this.o.schedule.split(",").map((p) => p.trim().split(":")).filter((m) => m.length === 2)
      .map(([at, code]) => ({ at: Number(at), act: "wbs".indexOf(code[0]), side: Number(code[1] || 0), done: false })).filter((s) => s.act >= 0) : null;
    this.onSound = null; this.log = () => {};
  }
  /** still, both eyes open, mouth closed, facing the camera (C points in screen px) */
  ready(C, dt) {
    const dist = (i, j) => Math.hypot(C[i][0] - C[j][0], C[i][1] - C[j][1]);
    const mean = (a, b) => { let x = 0, y = 0; for (let i = a; i < b; i++) { x += C[i][0]; y += C[i][1]; } return [x / (b - a), y / (b - a)]; };
    const eA = mean(19, 25), eB = mean(25, 31);
    const d = Math.max(1, Math.hypot(eB[0] - eA[0], eB[1] - eA[1]));
    const c = [(eA[0] + eB[0]) / 2, (eA[1] + eB[1]) / 2], roll = Math.atan2(eB[1] - eA[1], eB[0] - eA[0]);
    if (this.prev && dt > 0) {
      const v = Math.hypot(c[0] - this.prev[0], c[1] - this.prev[1]) / d / dt + Math.abs(d - this.prev[2]) / d / dt * 2 + Math.abs(roll - this.prev[3]) / dt;
      this.speed += (Math.min(v, 5) - this.speed) * (1 - Math.exp(-dt / 0.25));
    }
    this.prev = [c[0], c[1], d, roll];
    // eye openness: lid gap / eye width (C 19 outer, 20/21 upper, 22 inner, 23/24 lower; 25 inner, 26/27, 28 outer, 29/30)
    const ear = (o, t1, t2, i, b2, b1) => (dist(t1, b1) + dist(t2, b2)) / 2 / Math.max(1, dist(o, i));
    const ea = [ear(19, 20, 21, 22, 23, 24), ear(28, 27, 26, 25, 30, 29)];
    let open = true;
    for (let k = 0; k < 2; k++) { this.earRef[k] = Math.max(ea[k], this.earRef[k] - dt * 0.01); if (ea[k] < 0.65 * this.earRef[k] || ea[k] < 0.1) open = false; }
    // mouth closed: inner lip gap (C 44..46 over 50..48) / mouth width (31..37)
    const gap = (dist(44, 50) + dist(45, 49) + dist(46, 48)) / 3 / Math.max(1, dist(31, 37));
    const closed = gap < 0.07;
    const n = C[13]; const yaw = ((n[0] - c[0]) * Math.cos(roll) + (n[1] - c[1]) * Math.sin(roll)) / d;
    const frontal = Math.abs(yaw) < 0.22;
    const ok = this.speed < this.o.stillSpeed && open && closed && frontal;
    this.stillFor = ok ? this.stillFor + dt : 0;
    this.info = `speed ${this.speed.toFixed(2)} eyes ${ea[0].toFixed(2)}/${this.earRef[0].toFixed(2)} ${ea[1].toFixed(2)}/${this.earRef[1].toFixed(2)} mouth ${gap.toFixed(3)} yaw ${yaw.toFixed(2)}${ok ? " READY" : ""}`;
    return this.stillFor >= this.o.stillTime;
  }
  start(a, side, now) {
    this.act = a; this.side = side % ACTS[a].sides; this.actT0 = now; this.sounded = false;
    this.hold = ACTS[a].hold * rand(0.85, 1.15); this.amp = rand(0.92, 1.04); this.lastAct = a;
    this.log(`act ${ACTS[a].name} side ${this.side} at ${now.toFixed(2)} (${this.info})`);
  }
  recordStart(now) { if (this.act < 0) this.nextAt = now + rand(2.2, 3.2); }
  /** per frame: offsets (crop px, 108), how much of the student's picture to show, and the wink lid cover amount + side */
  step(now, dt, C) {
    const off = new Float32Array(108);
    const tracked = !!C;
    if (tracked && this.t0 < 0) { this.t0 = now; this.nextAt = now + rand(this.o.firstMin, this.o.firstMax); this.log(`face found at ${now.toFixed(2)}`); }
    const ready = tracked ? this.ready(C, dt) : (this.stillFor = 0, false);
    if (this.seq) {
      if (this.t0 >= 0) for (const s of this.seq) if (!s.done && now - this.t0 >= s.at) { s.done = true; this.start(s.act, s.side, now); }
    } else if (this.act < 0 && tracked && now >= this.nextAt && ready) {
      const fa = this.o.next ? "wbs".indexOf(this.o.next[0]) : -1;
      if (fa >= 0) this.start(fa, Number(this.o.next[1] || 0), now);
      else { const opts = [0, 1, 2].filter((i) => i !== this.lastAct); this.start(opts[Math.floor(Math.random() * opts.length)], Math.floor(Math.random() * 2), now); }
    }
    if (this.act < 0) return { off, paste: 0, lid: 0, lidSide: 0, act: -1 };
    const d = ACTS[this.act], t = now - this.actT0;
    if (t >= actLength(d, this.hold)) { this.act = -1; this.nextAt = now + rand(this.o.gapMin, this.o.gapMax); return { off, paste: 0, lid: 0, lidSide: 0, act: -1 }; }
    if (!this.sounded && t >= d.pre + d.sound) { this.sounded = true; if (this.onSound) this.onSound(d.name); }
    const e = actEnv(d, this.hold, t) * this.amp * this.o.strength;
    const tl = t - d.pre - d.inT; const breathe = tl > 0 && tl < this.hold ? 1 + 0.05 * Math.sin(tl * 5.5) : 1;
    const pose = this.poses[this.act][this.side];
    for (let i = 0; i < 108; i++) off[i] = pose[i] * e * breathe;
    return { off, paste: actPaste(d, this.hold, t), lid: d.name === "wink" ? Math.min(1, e) : 0, lidSide: this.side, act: this.act };
  }
  /** editor-style hold of one act at its peak (w0, w1, b0, b1, s) */
  holdPose(code) {
    const a = "wbs".indexOf(code[0]), sd = Number(code[1] || 0) % 2, off = Float32Array.from(this.poses[a][sd]);
    return { off, paste: 1, lid: a === 0 ? 1 : 0, lidSide: sd, act: a };
  }
}
