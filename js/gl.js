// WebGL2 passes, ported from the Face Groove lens shaders (FGCrop, FGRamp, FGPaste) + the Live Mirror wink lid cover.
// Conventions: every image is top-down (row 0 = top, as video frames upload), pixel centres at integer coordinates
// (OpenCV, as the student's training crops). M = screen px -> crop px (similarity), Mi = its inverse, both [a, b, c, d, e, f].

const VS = `#version 300 es
in vec2 p; void main() { gl_Position = vec4(p, 0.0, 1.0); }`;

const CROP_FS = `#version 300 es
precision highp float;
uniform sampler2D uCam; uniform vec2 uSize; uniform vec3 uMi0, uMi1;
out vec4 o;
void main() {
  vec2 c = gl_FragCoord.xy - 0.5;                    // crop px; FBO row k = crop row k (read back top-down)
  vec2 p = vec2(dot(uMi0, vec3(c, 1.0)), dot(uMi1, vec3(c, 1.0)));
  o = vec4(texture(uCam, (p + 0.5) / uSize).rgb, 1.0);
}`;

// FGRamp (Face Groove v3.1/3.2): under a raised brow the skin moves up too, fading to zero just above the eyelid (no second
// brow); G = brow zone (colour correction turned down there). Lid points: p0/p1 target eye A, p2/p3 target eye B,
// p4 = (margin A, step px, zone margin, margin B), p5..p8 = the real lid points.
const RAMP_FS = `#version 300 es
precision highp float;
uniform sampler2D uFlow; uniform vec4 p0, p1, p2, p3, p4, p5, p6, p7, p8;
out vec4 o;
float fyAt(vec2 c) { return (texture(uFlow, (c + 0.5) / 256.0).g * 255.0 - 128.0) / 4.0; }
float lidOf(float x, vec4 a, vec4 b, vec4 c, vec4 d) {
  vec2 P0 = a.xy; vec2 P1 = a.zw; vec2 P2 = b.xy; vec2 P3 = b.zw;
  if (x >= 0.5 * (b.z + c.x)) { P0 = c.xy; P1 = c.zw; P2 = d.xy; P3 = d.zw; }
  float y = P3.y;
  if (x <= P0.x) y = P0.y;
  else if (x <= P1.x) y = mix(P0.y, P1.y, (x - P0.x) / max(P1.x - P0.x, 1.0e-3));
  else if (x <= P2.x) y = mix(P1.y, P2.y, (x - P1.x) / max(P2.x - P1.x, 1.0e-3));
  else if (x <= P3.x) y = mix(P2.y, P3.y, (x - P2.x) / max(P3.x - P2.x, 1.0e-3));
  return y;
}
float lidAt(float x) { return lidOf(x, p0, p1, p2, p3); }
float rampAt(vec2 c) {
  float fy = fyAt(c);
  float yl = lidAt(c.x) - (c.x < 0.5 * (p1.z + p2.x) ? p4.x : p4.w);
  if (c.y >= yl) return 0.0;
  float wv = clamp((fy + 3.0) / 2.0, 0.0, 1.0);
  float r = fy;
  for (int k = 1; k <= 12; k++) {
    float ya = c.y - float(k) * p4.y;
    float fa = fyAt(vec2(c.x, ya));
    float ext = fa * clamp((yl - c.y) / max(yl - ya, 1.0e-3), 0.0, 1.0);
    if (ext > 0.0 && fa < yl - ya) r = max(r, ext * wv + fy * (1.0 - wv));
  }
  return r - fy;
}
void main() {
  vec2 c = gl_FragCoord.xy * 4.0 - 0.5;
  float d = 0.25 * (rampAt(c + vec2(-1.0, -1.0)) + rampAt(c + vec2(1.0, -1.0)) + rampAt(c + vec2(-1.0, 1.0)) + rampAt(c + vec2(1.0, 1.0)));
  float zl = min(lidAt(c.x), lidOf(c.x, p5, p6, p7, p8)) - p4.z;
  o = vec4(clamp(d / 25.5, 0.0, 1.0), clamp((zl - c.y) / 3.0, 0.0, 1.0), 0.0, 1.0);
}`;

// FGPaste (flow mode, colour mode 1 = darkening only, brow zone gain) + the wink lid cover (uLid0 = amount, skin band above,
// band below, lash; uLid1 = eye corners; uLid2 = slit top height, slit bottom depth, closed line depth, student shading drop)
const PASTE_FS = `#version 300 es
precision highp float;
uniform sampler2D uCam, uFlow, uRes, uRamp;
uniform vec2 uSize; uniform vec3 uM0, uM1, uMi0, uMi1;
uniform float uAmt, uResGain, uBrowResGain, uRampOn;
uniform vec4 uLid0, uLid1, uLid2;
out vec4 o;
void main() {
  vec2 s = vec2(gl_FragCoord.x - 0.5, uSize.y - gl_FragCoord.y - 0.5);
  vec3 cam = texture(uCam, (s + 0.5) / uSize).rgb;
  vec2 c = vec2(dot(uM0, vec3(s, 1.0)), dot(uM1, vec3(s, 1.0)));
  float w = clamp(min(min(c.x, 256.0 - c.x), min(c.y, 256.0 - c.y)) / 12.0, 0.0, 1.0) * uAmt;
  if (w <= 0.0) { o = vec4(cam, 1.0); return; }
  float lash = 0.0; float cov = 0.0;
  if (uLid0.x > 0.001) {
    vec2 ax = uLid1.zw - uLid1.xy; float hw = 0.5 * length(ax); vec2 ex = ax / max(2.0 * hw, 1.0e-3); vec2 ey = vec2(-ex.y, ex.x);
    vec2 m = 0.5 * (uLid1.xy + uLid1.zw); vec2 dq = c - m;
    float u = dot(dq, ex) / max(hw, 1.0); float v = dot(dq, ey);
    float g = clamp(1.0 - u * u, 0.0, 1.0);
    float xm = 1.0 - smoothstep(1.0, 1.3, abs(u));
    float up = -uLid2.x * g; float lo = uLid2.y * g; float cl = uLid2.z * g;
    float top = up - uLid0.y; float bot = lo + uLid0.z;
    float vs = v;
    if (v > top && v <= cl) vs = top + (v - top) * (up - top) / max(cl - top, 1.0e-3);
    else if (v > cl && v < bot) vs = lo + (v - cl) * (bot - lo) / max(bot - cl, 1.0e-3);
    float k = uLid0.x * xm;
    c = m + ex * dot(dq, ex) + ey * mix(v, vs, k);
    float dl = (v - cl) / 1.1;
    lash = k * uLid0.w * smoothstep(0.0, 0.35, g) * exp(-dl * dl);
    cov = k * smoothstep(top - 1.0, top + 1.5, v) * (1.0 - smoothstep(bot - 1.5, bot + 1.0, v));
  }
  vec2 tuv = (c + 0.5) / 256.0;
  vec2 fl = (texture(uFlow, tuv).rg * 255.0 - 128.0) / 4.0;
  vec3 rs = (texture(uRes, tuv).rgb * 255.0 - 128.0) / 255.0;
  vec4 rmp = texture(uRamp, tuv);
  float rfade = 1.0;
  if (uRampOn > 0.5) { float dl = rmp.r * 25.5; fl.y += dl; rfade = 1.0 - clamp(dl / 3.0, 0.0, 1.0); }
  float zgain = mix(1.0, uBrowResGain, rmp.g);
  vec2 cs = c + fl;
  vec2 p = vec2(dot(uMi0, vec3(cs, 1.0)), dot(uMi1, vec3(cs, 1.0)));
  vec3 warped = texture(uCam, (p + 0.5) / uSize).rgb;
  vec3 rg = min(rs * uResGain * zgain, vec3(0.0)) * rfade;
  rg *= 1.0 - uLid2.w * cov;
  o = vec4(mix(cam, clamp(warped + rg, 0.0, 1.0) * (1.0 - lash), w), 1.0);
}`;

export class Renderer {
  constructor(canvas) {
    const gl = canvas.getContext("webgl2", { preserveDrawingBuffer: true, antialias: false, premultipliedAlpha: false });
    if (!gl) throw new Error("WebGL2 is not available");
    this.gl = gl; this.canvas = canvas;
    const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    this.progs = { crop: this.prog(CROP_FS), ramp: this.prog(RAMP_FS), paste: this.prog(PASTE_FS) };
    this.camTex = this.tex(gl.LINEAR); this.flowTex = this.tex(gl.LINEAR); this.resTex = this.tex(gl.LINEAR);
    for (const [t, v] of [[this.flowTex, [128, 128, 128, 255]], [this.resTex, [128, 128, 128, 255]]]) {
      gl.bindTexture(gl.TEXTURE_2D, t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(v));
    }
    this.cropFbo = this.fbo(256, 256); this.rampFbo = this.fbo(64, 64);
    this.cropPx = new Uint8Array(256 * 256 * 4); this.size = [1, 1];
    this.flowPx = new Uint8Array(256 * 256 * 4); this.resPx = new Uint8Array(256 * 256 * 4);
  }
  prog(fs) {
    const gl = this.gl;
    const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
    const p = gl.createProgram(); gl.attachShader(p, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
    gl.bindAttribLocation(p, 0, "p"); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {}; const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) { const a = gl.getActiveUniform(p, i); u[a.name] = gl.getUniformLocation(p, a.name); }
    return { p, u };
  }
  tex(filter) {
    const gl = this.gl, t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }
  fbo(w, h) {
    const gl = this.gl, t = this.tex(gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    const f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { f, t, w, h };
  }
  draw(prog, target) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, target ? target.f : null);
    gl.viewport(0, 0, target ? target.w : this.canvas.width, target ? target.h : this.canvas.height);
    gl.useProgram(prog.p); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }
  bind(prog, name, unit, t) { const gl = this.gl; gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); if (prog.u[name]) gl.uniform1i(prog.u[name], unit); }
  /** upload this frame (video / image / canvas); returns its size */
  frame(src, w, h) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.camTex); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, src);
    this.size = [w, h];
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
  }
  /** the aligned 256 x 256 face crop as RGBA bytes, row 0 = top */
  crop(Mi) {
    const gl = this.gl, P = this.progs.crop;
    gl.useProgram(P.p); this.bind(P, "uCam", 0, this.camTex);
    gl.uniform2f(P.u.uSize, this.size[0], this.size[1]);
    gl.uniform3f(P.u.uMi0, Mi[0], Mi[1], Mi[2]); gl.uniform3f(P.u.uMi1, Mi[3], Mi[4], Mi[5]);
    this.draw(P, this.cropFbo);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.cropFbo.f);
    gl.readPixels(0, 0, 256, 256, gl.RGBA, gl.UNSIGNED_BYTE, this.cropPx);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return this.cropPx;
  }
  /** the student's outputs (Float32 NCHW 1x3x256x256, 0..255 codes) -> RGBA8 textures, as the lens read them */
  outputs(flow, res) {
    const gl = this.gl, N = 256 * 256, F = this.flowPx, R = this.resPx;
    for (let i = 0; i < N; i++) {
      const j = i * 4;
      F[j] = flow[i]; F[j + 1] = flow[N + i]; F[j + 2] = 128; F[j + 3] = 255;     // Uint8Array assignment rounds + clamps
      R[j] = res[i]; R[j + 1] = res[N + i]; R[j + 2] = res[2 * N + i]; R[j + 3] = 255;
    }
    gl.bindTexture(gl.TEXTURE_2D, this.flowTex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 256, 256, 0, gl.RGBA, gl.UNSIGNED_BYTE, F);
    gl.bindTexture(gl.TEXTURE_2D, this.resTex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 256, 256, 0, gl.RGBA, gl.UNSIGNED_BYTE, R);
  }
  /** brow ramp (64 x 64) from the current flow + lid points */
  ramp(r) {
    const gl = this.gl, P = this.progs.ramp;
    gl.useProgram(P.p); this.bind(P, "uFlow", 0, this.flowTex);
    for (let i = 0; i <= 8; i++) gl.uniform4f(P.u["p" + i], ...r[i]);
    this.draw(P, this.rampFbo);
  }
  /** the final picture on the canvas */
  paste(M, Mi, amt, lid, opts) {
    const gl = this.gl, P = this.progs.paste;
    gl.useProgram(P.p);
    this.bind(P, "uCam", 0, this.camTex); this.bind(P, "uFlow", 1, this.flowTex); this.bind(P, "uRes", 2, this.resTex); this.bind(P, "uRamp", 3, this.rampFbo.t);
    gl.uniform2f(P.u.uSize, this.size[0], this.size[1]);
    gl.uniform3f(P.u.uM0, M[0], M[1], M[2]); gl.uniform3f(P.u.uM1, M[3], M[4], M[5]);
    gl.uniform3f(P.u.uMi0, Mi[0], Mi[1], Mi[2]); gl.uniform3f(P.u.uMi1, Mi[3], Mi[4], Mi[5]);
    gl.uniform1f(P.u.uAmt, amt); gl.uniform1f(P.u.uResGain, opts.resGain); gl.uniform1f(P.u.uBrowResGain, opts.browResGain); gl.uniform1f(P.u.uRampOn, opts.ramp ? 1 : 0);
    gl.uniform4f(P.u.uLid0, ...lid[0]); gl.uniform4f(P.u.uLid1, ...lid[1]); gl.uniform4f(P.u.uLid2, ...lid[2]);
    this.draw(P, null);
  }
}
