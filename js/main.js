"use strict";
{
  const $ = (id) => document.getElementById(id);
  const pad = $("pad"), W = pad.width, H = pad.height, PEN = 20;
  const ctx = pad.getContext("2d", { willReadFrequently: true });
  const INK = "#2438d6";
  ctx.strokeStyle = ctx.fillStyle = INK;
  ctx.lineWidth = PEN;
  ctx.lineCap = ctx.lineJoin = "round";

  // The number shown on load, so the reader has something to read.
  const SAMPLE = [
    "M92 104C100 62 172 58 170 108C168 150 112 184 88 224C118 214 150 222 184 220",
    "M286 70C226 74 216 222 280 226C346 228 344 66 286 70",
    "M398 106C404 64 474 58 474 106C474 148 420 186 394 226C424 214 456 224 490 220",
    "M604 66C560 96 536 150 542 188C550 240 630 236 630 186C630 142 566 138 544 178",
  ];

  let model = null, sample = true, drawing = false, last = null;

  function read() {
    if (!model) return;
    const px = ctx.getImageData(0, 0, W, H).data, ink = new Float32Array(W * H);
    for (let i = 0; i < ink.length; i++) ink[i] = px[i * 4 + 3] / 255;
    const found = DigitReader.recognize(model, ink, W, H);
    $("number").textContent = found.map((d) => d.digit).join("") || "?";
    $("label").textContent = found.length ? "The model reads" : "Write a number on the pad";
    $("digits").replaceChildren(...found.map((d) => {
      const li = document.createElement("li"), c = document.createElement("canvas");
      c.width = c.height = 28;
      c.setAttribute("aria-hidden", "true");
      const g = c.getContext("2d"), im = g.createImageData(28, 28);
      d.image.forEach((v, i) => {
        // Pale pink to blue, matching the pad.
        im.data.set([255 - 219 * v, 211 - 155 * v, 226 - 12 * v, 255], i * 4);
      });
      g.putImageData(im, 0, 0);
      li.append(c, `${Math.floor(d.confidence * 100)}%`);
      return li;
    }));
  }

  function clear() {
    ctx.clearRect(0, 0, W, H);
    sample = false;
    read();
  }

  function point(e) {
    const r = pad.getBoundingClientRect();
    return { x: ((e.clientX - r.left) * W) / r.width, y: ((e.clientY - r.top) * H) / r.height };
  }

  pad.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || drawing) return;
    if (sample) clear();
    drawing = true;
    pad.setPointerCapture(e.pointerId);
    last = point(e);
    ctx.beginPath();
    ctx.arc(last.x, last.y, PEN / 2, 0, Math.PI * 2);
    ctx.fill();
  });
  pad.addEventListener("pointermove", (e) => {
    if (!drawing) return;
    const p = point(e);
    ctx.beginPath();
    ctx.moveTo(last.x, last.y);
    ctx.lineTo(p.x, p.y);
    ctx.stroke();
    last = p;
  });
  const end = () => { if (drawing) { drawing = false; read(); } };
  pad.addEventListener("pointerup", end);
  pad.addEventListener("pointercancel", end);
  $("clear").addEventListener("click", clear);

  SAMPLE.forEach((d) => ctx.stroke(new Path2D(d)));
  try {
    model = DigitReader.loadModel(window.DIGIT_MODEL);
    read();
  } catch (err) {
    console.error(err);
    $("label").textContent = "The model couldn’t load. Try reloading the page.";
    $("number").textContent = "";
  }

  $("copy").addEventListener("click", async () => {
    let text = "Copied";
    try { await navigator.clipboard.writeText("yanw70300@gmail.com"); } catch { text = "Couldn’t copy"; }
    $("copy").textContent = text;
    setTimeout(() => { $("copy").textContent = "Copy email"; }, 2000);
  });
}
