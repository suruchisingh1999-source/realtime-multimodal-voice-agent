// Runs on the audio thread. A ring buffer of 24 kHz float samples.
// Messages in:  {type:"push", samples:Float32Array, turn}  |  {type:"flush"}
// Messages out: {type:"started", turn}  first sample of a turn reached the speakers
//               {type:"ended", turn}    buffer drained after the turn's last chunk
//               {type:"flushed"}        buffer cleared on barge-in
class PlayerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = new Float32Array(24000 * 60);
    this.read = 0;
    this.write = 0;
    this.turn = 0;
    this.playing = false;
    this.endPending = false;
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === "push") {
        if (m.turn !== this.turn) { this.turn = m.turn; this.playing = false; }
        for (let i = 0; i < m.samples.length; i++) {
          this.buf[this.write] = m.samples[i];
          this.write = (this.write + 1) % this.buf.length;
        }
      } else if (m.type === "end") {
        this.endPending = true;
      } else if (m.type === "flush") {
        this.read = this.write;
        this.playing = false;
        this.endPending = false;
        this.port.postMessage({ type: "flushed" });
      }
    };
  }
  process(_inputs, outputs) {
    const out = outputs[0][0];
    for (let i = 0; i < out.length; i++) {
      if (this.read !== this.write) {
        if (!this.playing) {
          this.playing = true;
          this.port.postMessage({ type: "started", turn: this.turn });
        }
        out[i] = this.buf[this.read];
        this.read = (this.read + 1) % this.buf.length;
      } else {
        out[i] = 0;
        if (this.endPending && this.playing) {
          this.endPending = false;
          this.playing = false;
          this.port.postMessage({ type: "ended", turn: this.turn });
        }
      }
    }
    return true;
  }
}
registerProcessor("player", PlayerProcessor);
