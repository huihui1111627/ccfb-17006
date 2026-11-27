/* 机房平面图回放:解析 dcsim 导出的紧凑二进制帧并绘制。 */
"use strict";

const REASON = ["正常", "热降频", "功耗限电", "热+功耗"];
const METRICS = {
  freq: { label: "处理器频率 (GHz)", lo: 2.2, hi: 3.6, fmt: v => v.toFixed(2) },
  temp: { label: "结温 (℃)", lo: 25, hi: 95, fmt: v => v.toFixed(1) },
  cap:  { label: "当前可扛请求量 (req/s)", lo: 1800, hi: 3400, fmt: v => Math.round(v) },
  util: { label: "利用率", lo: 0, hi: 1, fmt: v => (v * 100).toFixed(0) + "%" },
  p99:  { label: "p99 延迟 (ms)", lo: 0, hi: 12, fmt: v => v.toFixed(2) },
};

const state = {
  meta: null, frames: [], frameIdx: 0, playing: false,
  metric: "freq", timer: null, speed: 1,
};

const $ = id => document.getElementById(id);
const canvas = $("floor"), ctx = canvas.getContext("2d");

async function loadDataset(name) {
  const [metaRes, bufRes] = await Promise.all([
    fetch(`../outputs/${name}.meta.json`),
    fetch(`../outputs/${name}.bin`),
  ]);
  const meta = await metaRes.json();
  const buf = new DataView(await bufRes.arrayBuffer());
  const magic = new Uint8Array(buf.buffer, 0, 8);
  if (String.fromCharCode(...magic.slice(0, 5)) !== "DCSIM1")
    throw new Error("bad magic");
  const N = meta.n_servers;
  const frameSize = 4 + N * (4 * 7 + 1);
  const frames = [];
  let off = 8;
  for (let k = 0; k < meta.frames; k++) {
    const time = buf.getFloat32(off, true); off += 4;
    const read = () => {
      const a = new Float32Array(N);
      for (let i = 0; i < N; i++) { a[i] = buf.getFloat32(off, true); off += 4; }
      return a;
    };
    const inlet = read(), freq = read(), temp = read(), power = read();
    const util = read(), p99 = read(), cap = read();
    const reason = new Int8Array(N);
    for (let i = 0; i < N; i++) { reason[i] = buf.getInt8(off); off += 1; }
    frames.push({ time, inlet, freq, temp, power, util, p99, cap, reason });
  }
  state.meta = meta; state.frames = frames; state.frameIdx = 0;
  $("scrub").max = frames.length - 1;
  $("scrub").value = 0;
  $("scenario-title").textContent = meta.title;
  draw();
}

/* 颜色:蓝→青→绿→黄→橙→红 的 6 段色带 */
const STOPS = [
  [0.00, [44, 123, 182]], [0.20, [0, 166, 202]], [0.40, [69, 183, 100]],
  [0.60, [223, 201, 58]], [0.80, [244, 125, 45]], [1.00, [215, 25, 28]],
];
function colorScale(x) {
  x = Math.max(0, Math.min(1, x));
  for (let i = 1; i < STOPS.length; i++) {
    if (x <= STOPS[i][0]) {
      const [x0, c0] = STOPS[i - 1], [x1, c1] = STOPS[i];
      const a = (x - x0) / (x1 - x0);
      const c = c0.map((v, j) => Math.round(v + (c1[j] - v) * a));
      return `rgb(${c[0]},${c[1]},${c[2]})`;
    }
  }
  return "rgb(215,25,28)";
}

const GEOM = {
  marginX: 70, marginY: 60,
  rackW: 108, rackH: 118, rackGapX: 14, rowGapY: 26,
  cell: 12, cellGap: 2,
};

function serverXY(idx) {
  const s = state.meta.servers[idx];
  const col = s.rack % state.meta.racks_per_row;
  const x0 = GEOM.marginX + col * (GEOM.rackW + GEOM.rackGapX);
  const y0 = GEOM.marginY + s.row * (GEOM.rackH + GEOM.rowGapY);
  return { x: x0 + 4 + s.pos * (GEOM.cell + GEOM.cellGap),
           y: y0 + 30, rackX: x0, rackY: y0, s };
}

function draw() {
  const { meta, frames, frameIdx, metric } = state;
  if (!meta) return;
  const fr = frames[frameIdx];
  const M = METRICS[metric];
  $("legend-title").textContent = M.label;
  $("lg-lo").textContent = M.fmt(M.lo);
  $("lg-hi").textContent = M.fmt(M.hi);
  $("clock").textContent = fmtClock(fr.time);
  $("scrub").value = frameIdx;

  ctx.fillStyle = "#161b22";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // 排标签与冷/热通道提示
  for (let r = 0; r < meta.rows_per_dc; r++) {
    const y = GEOM.marginY + r * (GEOM.rackH + GEOM.rowGapY);
    ctx.fillStyle = "#8b95a1";
    ctx.font = "12px sans-serif";
    ctx.fillText(`第 ${r + 1}排  进风 ${meta.inlet_row_base[r]}℃`, 8, y + 18);
  }

  // 机柜框
  for (const rack of meta.racks) {
    const any = meta.servers.find(s => s.rack === rack.idx);
    const g = serverXY(any.idx);
    ctx.strokeStyle = rack.cap_w ? "#7a5cff" : "#2b323d";
    ctx.lineWidth = rack.cap_w ? 1.6 : 1;
    ctx.strokeRect(g.rackX, g.rackY, GEOM.rackW, GEOM.rackH);
    ctx.fillStyle = rack.cap_w ? "#b3a2ff" : "#8b95a1";
    ctx.font = "11px sans-serif";
    ctx.fillText(rack.name + (rack.cap_w ? " P" : ""), g.rackX + 4, g.rackY + 14);
  }

  // 单机色块
  for (let i = 0; i < meta.n_servers; i++) {
    const { x, y } = serverXY(i);
    let v;
    if (metric === "cap") v = fr.cap[i];
    else v = fr[metric][i];
    ctx.fillStyle = colorScale((v - M.lo) / (M.hi - M.lo));
    ctx.fillRect(x, y, GEOM.cell, GEOM.cell);
    // 降频原因描边
    if (fr.reason[i] === 1) { ctx.strokeStyle = "#ff8c42"; ctx.strokeRect(x - 0.5, y - 0.5, GEOM.cell + 1, GEOM.cell + 1); }
    if (fr.reason[i] === 2) { ctx.strokeStyle = "#b3a2ff"; ctx.strokeRect(x - 0.5, y - 0.5, GEOM.cell + 1, GEOM.cell + 1); }
    if (fr.reason[i] === 3) { ctx.strokeStyle = "#ff5c93"; ctx.strokeRect(x - 0.5, y - 0.5, GEOM.cell + 1, GEOM.cell + 1); }
  }

  // 机队统计
  const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
  let nTh = 0, nPw = 0, nSlo = 0, kw = 0;
  for (let i = 0; i < meta.n_servers; i++) {
    if (fr.reason[i] === 1 || fr.reason[i] === 3) nTh++;
    if (fr.reason[i] === 2 || fr.reason[i] === 3) nPw++;
    if (fr.p99[i] > meta.slo_ms) nSlo++;
    kw += fr.power[i];
  }
  $("st-freq").textContent = mean(fr.freq).toFixed(2) + " GHz";
  $("st-temp").textContent = mean(fr.temp).toFixed(1) + " ℃";
  $("st-thermal").textContent = nTh + " 台";
  $("st-power").textContent = nPw + " 台";
  $("st-slo").textContent = nSlo + " 台";
  $("st-kw").textContent = (kw / 1000).toFixed(1) + " kW";
  $("status").textContent = `帧 ${frameIdx + 1}/${frames.length}`;
}

function fmtClock(sec) {
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60);
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`;
}

/* ---------- 交互 ---------- */
canvas.addEventListener("mousemove", e => {
  const rect = canvas.getBoundingClientRect();
  const mx = (e.clientX - rect.left) * canvas.width / rect.width;
  const my = (e.clientY - rect.top) * canvas.height / rect.height;
  const fr = state.frames[state.frameIdx];
  let hit = -1;
  for (let i = 0; i < state.meta.n_servers; i++) {
    const { x, y } = serverXY(i);
    if (mx >= x && mx <= x + GEOM.cell && my >= y && my <= y + GEOM.cell) { hit = i; break; }
  }
  const tip = $("tooltip");
  if (hit < 0) { tip.style.display = "none"; return; }
  const s = state.meta.servers[hit];
  const r = fr.reason[hit];
  const cls = r === 1 ? "thr-thermal" : r === 2 ? "thr-power" : r === 3 ? "thr-both" : "ok";
  tip.innerHTML = `
    <div class="name">${s.name} <span class="pill ${cls}">${REASON[r]}</span></div>
    <div>第${s.row + 1}排 · 负载类型 ${s.load_type}${s.fan_degraded ? " · 风扇退化" : ""}</div>
    <div>进风 ${fr.inlet[hit].toFixed(1)}℃ · 结温 ${fr.temp[hit].toFixed(1)}℃</div>
    <div>频率 ${fr.freq[hit].toFixed(2)} GHz · 利用率 ${(fr.util[hit] * 100).toFixed(0)}%</div>
    <div>功耗 ${fr.power[hit].toFixed(0)} W · p99 ${fr.p99[hit].toFixed(2)} ms</div>
    <div>当前容量 <b>${Math.round(fr.cap[hit])}</b> req/s
         (规划 ${s.cap} · 设计睿频容量 ${Math.round(s.cap_naive)})</div>`;
  tip.style.display = "block";
  tip.style.left = Math.min(mx + 14, canvas.width - 230) + "px";
  tip.style.top = (my + 14) + "px";
});
canvas.addEventListener("mouseleave", () => $("tooltip").style.display = "none");

$("scrub").addEventListener("input", e => {
  state.frameIdx = +e.target.value;
  draw();
});
$("play").addEventListener("click", () => {
  state.playing = !state.playing;
  $("play").textContent = state.playing ? "⏸ 暂停" : "▶ 播放";
  if (state.playing) tick();
});
$("speed").addEventListener("change", e => state.speed = +e.target.value);
$("dataset").addEventListener("change", async e => {
  stopTick(); await loadDataset(e.target.value);
});
document.querySelectorAll(".metric-tabs button").forEach(b => {
  b.addEventListener("click", () => {
    document.querySelectorAll(".metric-tabs button").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    state.metric = b.dataset.metric;
    draw();
  });
});

function tick() {
  if (!state.playing) return;
  const stepMs = 1000 / state.speed;
  state.timer = setTimeout(() => {
    state.frameIdx = (state.frameIdx + 1) % state.frames.length;
    draw();
    tick();
  }, stepMs);
}
function stopTick() {
  state.playing = false;
  clearTimeout(state.timer);
  $("play").textContent = "▶ 播放";
}

loadDataset("viz_sustain");
