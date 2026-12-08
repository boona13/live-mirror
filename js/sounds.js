// One quiet glass sound per act (the owner's Tiny Glade folder, cut by Tools/make_sfx.py). Web Audio, unlocked by the tap.
export class Sounds {
  constructor(base) { this.base = base; this.ctx = null; this.buf = {}; this.gain = 0.8; }
  unlock() {
    try {
      const AC = window.AudioContext || window.webkitAudioContext; this.ctx = new AC();
      const b = this.ctx.createBuffer(1, 1, 22050), s = this.ctx.createBufferSource(); s.buffer = b; s.connect(this.ctx.destination); s.start(0);
    } catch (e) { this.ctx = null; }
  }
  async load() {
    if (!this.ctx) return;
    await Promise.all(["wink", "brow", "surprise"].map(async (n) => {
      try { const r = await fetch(this.base + "assets/sounds/" + n + ".mp3"); this.buf[n] = await this.ctx.decodeAudioData(await r.arrayBuffer()); } catch (e) { /* silent */ }
    }));
  }
  play(name) {
    const b = this.buf[name]; if (!this.ctx || !b) return;
    if (this.ctx.state === "suspended") this.ctx.resume();
    const s = this.ctx.createBufferSource(), g = this.ctx.createGain(); g.gain.value = this.gain;
    s.buffer = b; s.connect(g); g.connect(this.ctx.destination); s.start();
  }
}
