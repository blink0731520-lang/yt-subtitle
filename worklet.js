// 把聲音切成 512 個取樣一塊
registerProcessor('chunks', class extends AudioWorkletProcessor {
  constructor() { super(); this.b = new Float32Array(512); this.i = 0 }
  process([inp]) {
    const n = inp[0]?.length; if (!n) return true;
    for (let k = 0; k < n; k++) { let v = 0; for (const c of inp) v += c[k]; this.b[this.i++] = v / inp.length; if (this.i === 512) { this.port.postMessage(this.b, [this.b.buffer]); this.b = new Float32Array(512); this.i = 0 } }
    return true;
  }
});
