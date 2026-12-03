const fs = require("fs");
const path = require("path");
const { JSDOM, VirtualConsole } = require("jsdom");

const P5 = fs.readFileSync(path.join(__dirname, "node_modules/p5/lib/p5.min.js"), "utf8");

function stats(ctx, w, h) {
  const d = ctx.getImageData(0, 0, w, h).data;
  let n = 0, s = 0, s2 = 0;
  const cols = new Set();
  for (let i = 0; i < d.length; i += 16) {
    const v = (d[i] + d[i + 1] + d[i + 2]) / 3;
    s += v; s2 += v * v; n++;
    if (cols.size < 64) cols.add(((d[i] >> 3) << 10) | ((d[i + 1] >> 3) << 5) | (d[i + 2] >> 3));
  }
  const m = s / n;
  return { std: Math.sqrt(Math.max(0, s2 / n - m * m)), uniq: cols.size, data: d };
}

function diff(a, b) {
  if (!a || !b || a.length !== b.length) return 99;
  let t = 0, n = 0;
  for (let i = 0; i < a.length; i += 16) { t += Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2]); n += 3; }
  return t / n;
}

function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

async function runOne(code) {
  const res = { ok: false, err: "", nonblank: false, moves: false, webgl: /WEBGL/.test(code) };
  if (!code || !/function\s+setup\s*\(/.test(code)) { res.err = "no setup"; return res; }
  if (/load(Image|Sound|Font|JSON|Strings|Model|Table|XML|Bytes)\s*\(|createCapture|createVideo|createAudio|loadPixels\(\)\s*;\s*$/.test(code)) { res.err = "external asset"; return res; }
  const errs = [];
  const vc = new VirtualConsole();
  vc.on("jsdomError", e => errs.push(String(e && (e.message || e)).slice(0, 200)));
  const dom = new JSDOM("<!DOCTYPE html><html><head></head><body><main></main></body></html>", {
    runScripts: "dangerously", pretendToBeVisual: true, virtualConsole: vc, url: "http://localhost/",
  });
  const w = dom.window;
  w.alert = () => {}; w.confirm = () => true; w.prompt = () => "";
  w.addEventListener("error", e => errs.push(String(e.message || e.error || e).slice(0, 200)));
  try {
    const s1 = w.document.createElement("script"); s1.textContent = P5; w.document.head.appendChild(s1);
    const s2 = w.document.createElement("script"); s2.textContent = code; w.document.body.appendChild(s2);
    w.dispatchEvent(new w.Event("load"));
    await sleep(400);
    let cv = w.document.querySelector("canvas");
    let shots = [];
    const grab = () => {
      cv = w.document.querySelector("canvas");
      if (!cv) return null;
      if (res.webgl) return null;
      try { const c = cv.getContext("2d"); return stats(c, cv.width, cv.height); } catch (e) { return null; }
    };
    shots.push(grab());
    await sleep(300);
    shots.push(grab());
    try {
      const ev = (t, x, y) => w.dispatchEvent(new w.MouseEvent(t, { clientX: x, clientY: y, bubbles: true }));
      ev("mousemove", 120, 100); ev("mousedown", 120, 120); ev("mousemove", 160, 140); ev("mouseup", 160, 140);
      w.dispatchEvent(new w.KeyboardEvent("keydown", { key: "ArrowRight", keyCode: 39, bubbles: true }));
      w.dispatchEvent(new w.KeyboardEvent("keyup", { key: "ArrowRight", keyCode: 39, bubbles: true }));
    } catch (e) {}
    await sleep(300);
    const last = grab();
    cv = w.document.querySelector("canvas");
    if (!cv) res.err = res.err || "no canvas";
    else if (cv.width < 20 || cv.height < 20) res.err = res.err || "tiny canvas";
    else if (res.webgl) { res.nonblank = true; res.moves = false; }
    else if (last) {
      res.nonblank = last.std > 3 && last.uniq >= 3;
      res.moves = (shots[0] && shots[1] && diff(shots[0].data, shots[1].data) > 0.3) || (shots[1] && diff(shots[1].data, last.data) > 0.3);
    }
  } catch (e) {
    errs.push(String(e && e.message || e).slice(0, 200));
  }
  if (errs.length) res.err = errs[0];
  res.ok = !errs.length && !res.err && res.nonblank;
  try { w.close(); } catch (e) {}
  return res;
}

async function main() {
  const inp = process.argv[2], out = process.argv[3];
  const lines = fs.readFileSync(inp, "utf8").split("\n").filter(Boolean);
  const outF = fs.openSync(out, "w");
  for (const line of lines) {
    const r = JSON.parse(line);
    let res;
    try {
      res = await Promise.race([runOne(r.code), sleep(8000).then(() => ({ ok: false, err: "timeout" }))]);
    } catch (e) { res = { ok: false, err: String(e).slice(0, 200) }; }
    res.id = r.id;
    fs.writeSync(outF, JSON.stringify(res) + "\n");
  }
  fs.closeSync(outF);
  process.exit(0);
}
main();
