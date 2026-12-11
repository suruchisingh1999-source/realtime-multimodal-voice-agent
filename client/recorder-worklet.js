// Runs on the audio thread. Converts mic audio (already 16 kHz, set by the
// AudioContext) to Int16 PCM and posts 20 ms chunks (320 samples) to the page.
class RecorderProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.chunk = new Int16Array(320);
    this.pos = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) {
      for (let i = 0; i < ch.length; i++) {
        const s = Math.max(-1, Math.min(1, ch[i]));
        this.chunk[this.pos++] = s < 0 ? s * 0x8000 : s * 0x7fff;
        if (this.pos === this.chunk.length) {
          this.port.postMessage(this.chunk.buffer.slice(0));
          this.pos = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor("recorder", RecorderProcessor);
