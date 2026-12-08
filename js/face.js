// MediaPipe FaceLandmarker (478 points) -> the student's 54 points (C layout, Sapiens convention, as trained), using the
// calibration fitted on the teacher's 150 training faces (Tools/calibrate_mediapipe.py -> assets/models/mp_to_c.json).
import { FaceLandmarker, FilesetResolver } from "../vendor/mediapipe/vision_bundle.mjs";

export const CANON = [[87, 108], [169, 108], [128, 194]];   // eye centres + mouth centre in the 256 crop

export async function createTracker(base) {
  const fileset = await FilesetResolver.forVisionTasks(base + "vendor/mediapipe/wasm");
  const make = (delegate) => FaceLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: base + "assets/models/face_landmarker.task", delegate },
    runningMode: "VIDEO", numFaces: 1, minFaceDetectionConfidence: 0.5, minTrackingConfidence: 0.5,
  });
  let lm, delegate = "GPU";
  try { lm = await make("GPU"); } catch (e) { console.warn("MediaPipe GPU failed, CPU", e); lm = await make("CPU"); delegate = "CPU"; }
  const cal = await (await fetch(base + "assets/models/mp_to_c.json")).json();
  return { lm, cal, delegate };
}

/** 54 points in screen px (before the crop offsets) or null when no face */
export function cPoints(tracker, src, tMs, w, h) {
  const r = tracker.lm.detectForVideo(src, tMs);
  if (!r.faceLandmarks || !r.faceLandmarks.length) return null;
  const L = r.faceLandmarks[0];
  return tracker.cal.points.map((e) => {
    let x = 0, y = 0;
    for (let k = 0; k < e.idx.length; k++) { const p = L[e.idx[k]]; x += e.w[k] * p.x * w; y += e.w[k] * p.y * h; }
    return [x, y];
  });
}

/** least-squares similarity taking src points to dst points: [a, -b, tx, b, a, ty] */
export function similarity(src, dst) {
  const n = src.length; let sx = 0, sy = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) { sx += src[i][0]; sy += src[i][1]; dx += dst[i][0]; dy += dst[i][1]; }
  sx /= n; sy /= n; dx /= n; dy /= n;
  let n1 = 0, n2 = 0, den = 0;
  for (let i = 0; i < n; i++) {
    const ax = src[i][0] - sx, ay = src[i][1] - sy, bx = dst[i][0] - dx, by = dst[i][1] - dy;
    n1 += ax * bx + ay * by; n2 += ax * by - ay * bx; den += ax * ax + ay * ay;
  }
  const a = n1 / Math.max(den, 1e-6), b = n2 / Math.max(den, 1e-6);
  return [a, -b, dx - (a * sx - b * sy), b, a, dy - (b * sx + a * sy)];
}
export function invert(M) {
  const [a, b, c, d, e, f] = M, det = a * e - b * d;
  const ia = e / det, ib = -b / det, id = -d / det, ie = a / det;
  return [ia, ib, -(ia * c + ib * f), id, ie, -(id * c + ie * f)];
}
export const apply = (M, p) => [M[0] * p[0] + M[1] * p[1] + M[2], M[3] * p[0] + M[4] * p[1] + M[5]];

/** the crop transform from the (smoothed) points: eye centres + mouth centre to their canonical places */
export function cropTransform(C) {
  const mean = (a, b) => { let x = 0, y = 0; for (let i = a; i < b; i++) { x += C[i][0]; y += C[i][1]; } return [x / (b - a), y / (b - a)]; };
  return similarity([mean(19, 25), mean(25, 31), [(C[31][0] + C[37][0]) / 2, (C[31][1] + C[37][1]) / 2]], CANON);
}
