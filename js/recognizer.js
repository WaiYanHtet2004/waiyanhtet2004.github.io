// Runs the digit model from the Handwritten Number Recognizer project in the browser.
// Same steps as core/model.py: split the drawing into digits, centre each one in a
// 28x28 image, then run the network. js/digit-model.js holds the weights.
(function (root) {
  "use strict";
  const MEAN = 0.1307, STD = 0.3081;

  function loadModel(data) {
    const bin = atob(data.weights);
    const bytes = new Int8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    let at = 0;
    return data.layers.map((l) => {
      // Each output row was stored as int8 with its own scale.
      const w = new Float32Array(l.out * l.row);
      for (let o = 0; o < l.out; o++)
        for (let i = 0; i < l.row; i++) w[o * l.row + i] = bytes[at++] * l.scale[o];
      return { ...l, w };
    });
  }

  // 3x3 convolution with padding 1, then ReLU.
  function conv(x, size, l) {
    const inC = l.row / 9, n = size * size, out = new Float32Array(l.out * n);
    for (let o = 0; o < l.out; o++) {
      const base = o * n;
      for (let c = 0; c < inC; c++)
        for (let k = 0; k < 9; k++) {
          const w = l.w[o * l.row + c * 9 + k];
          if (w === 0) continue;
          const dy = ((k / 3) | 0) - 1, dx = (k % 3) - 1;
          const y0 = Math.max(0, -dy), y1 = Math.min(size, size - dy);
          const x0 = Math.max(0, -dx), x1 = Math.min(size, size - dx);
          for (let y = y0; y < y1; y++) {
            const to = base + y * size, from = c * n + (y + dy) * size + dx;
            for (let i = x0; i < x1; i++) out[to + i] += w * x[from + i];
          }
        }
      for (let i = base; i < base + n; i++) out[i] = Math.max(0, out[i] + l.bias[o]);
    }
    return out;
  }

  function pool(x, size, channels) {
    const h = size / 2, out = new Float32Array(channels * h * h);
    for (let c = 0; c < channels; c++)
      for (let y = 0; y < h; y++)
        for (let i = 0; i < h; i++) {
          const p = c * size * size + 2 * y * size + 2 * i;
          out[c * h * h + y * h + i] = Math.max(x[p], x[p + 1], x[p + size], x[p + size + 1]);
        }
    return out;
  }

  function dense(x, l, relu) {
    const out = new Float32Array(l.out);
    for (let o = 0; o < l.out; o++) {
      let sum = l.bias[o];
      for (let i = 0; i < l.row; i++) sum += l.w[o * l.row + i] * x[i];
      out[o] = relu ? Math.max(0, sum) : sum;
    }
    return out;
  }

  // img: 784 values from 0 to 1, white ink on black. Returns ten probabilities.
  function predict(m, img) {
    let x = Float32Array.from(img, (v) => (v - MEAN) / STD);
    x = pool(conv(conv(x, 28, m[0]), 28, m[1]), 28, 32);
    x = pool(conv(conv(x, 14, m[2]), 14, m[3]), 14, 64);
    x = dense(dense(x, m[4], true), m[5], false);
    const top = Math.max(...x), e = Array.from(x, (v) => Math.exp(v - top));
    const sum = e.reduce((a, b) => a + b);
    return e.map((v) => v / sum);
  }

  // Boxes [y0, y1, x0, x1] around each digit, left to right.
  function segment(ink, w, h) {
    const seen = new Uint8Array(w * h), boxes = [];
    for (let s = 0; s < w * h; s++) {
      if (seen[s] || ink[s] <= 0.2) continue;
      const stack = [s], b = [h, 0, w, 0];
      seen[s] = 1;
      while (stack.length) {
        const p = stack.pop(), y = (p / w) | 0, x = p % w;
        b[0] = Math.min(b[0], y); b[1] = Math.max(b[1], y + 1);
        b[2] = Math.min(b[2], x); b[3] = Math.max(b[3], x + 1);
        for (let ny = Math.max(0, y - 1); ny <= Math.min(h - 1, y + 1); ny++)
          for (let nx = Math.max(0, x - 1); nx <= Math.min(w - 1, x + 1); nx++) {
            const q = ny * w + nx;
            if (!seen[q] && ink[q] > 0.2) { seen[q] = 1; stack.push(q); }
          }
      }
      if (b[1] - b[0] >= 4 || b[3] - b[2] >= 4) boxes.push(b);
    }
    boxes.sort((a, b) => a[2] - b[2]);
    const merged = [];
    for (const b of boxes) {
      const m = merged[merged.length - 1];
      if (m && Math.min(m[3], b[3]) - Math.max(m[2], b[2]) > 0.4 * Math.min(m[3] - m[2], b[3] - b[2])) {
        merged[merged.length - 1] = [Math.min(m[0], b[0]), Math.max(m[1], b[1]), Math.min(m[2], b[2]), Math.max(m[3], b[3])];
      } else merged.push(b);
    }
    return merged;
  }

  // Fit a digit into 20x20, then centre it by its centre of mass, as MNIST does.
  function toMnist(ink, w, [y0, y1, x0, x1]) {
    const bh = y1 - y0, bw = x1 - x0, k = 20 / Math.max(bh, bw);
    const nh = Math.max(1, Math.round(bh * k)), nw = Math.max(1, Math.round(bw * k));
    const small = new Float32Array(nh * nw);
    let total = 0, cy = 0, cx = 0;
    const top = (28 - nh) >> 1, left = (28 - nw) >> 1;
    for (let y = 0; y < nh; y++)
      for (let x = 0; x < nw; x++) {
        const a0 = y0 + Math.floor((y * bh) / nh), a1 = Math.max(a0 + 1, y0 + Math.floor(((y + 1) * bh) / nh));
        const b0 = x0 + Math.floor((x * bw) / nw), b1 = Math.max(b0 + 1, x0 + Math.floor(((x + 1) * bw) / nw));
        let sum = 0;
        for (let i = a0; i < a1; i++) for (let j = b0; j < b1; j++) sum += ink[i * w + j];
        const v = (small[y * nw + x] = sum / ((a1 - a0) * (b1 - b0)));
        total += v; cy += v * (y + top); cx += v * (x + left);
      }
    const dy = top + Math.round(14 - cy / total), dx = left + Math.round(14 - cx / total);
    const out = new Float32Array(784);
    for (let y = 0; y < nh; y++)
      for (let x = 0; x < nw; x++) {
        const ty = y + dy, tx = x + dx;
        if (ty >= 0 && ty < 28 && tx >= 0 && tx < 28) out[ty * 28 + tx] = small[y * nw + x];
      }
    return out;
  }

  function recognize(m, ink, w, h) {
    return segment(ink, w, h).map((box) => {
      const image = toMnist(ink, w, box), p = predict(m, image);
      const digit = p.indexOf(Math.max(...p));
      return { digit, confidence: p[digit], image };
    });
  }

  root.DigitReader = { loadModel, predict, recognize };
})(typeof window === "undefined" ? globalThis : window);
