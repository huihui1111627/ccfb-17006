/* Node 端到端校验:用与浏览器相同的解析逻辑读取 Python 导出的二进制,
 * 与元数据交叉核对。运行: node tests/verify_export.js
 */
const fs = require("fs");
const path = require("path");

const OUT = path.join(__dirname, "..", "outputs");
let failures = 0;
function assert(cond, msg) {
  if (!cond) { failures++; console.error("FAIL:", msg); }
  else console.log("ok  :", msg);
}

for (const name of ["viz_sustain", "viz_diurnal"]) {
  const meta = JSON.parse(fs.readFileSync(path.join(OUT, `${name}.meta.json`)));
  const buf = fs.readFileSync(path.join(OUT, `${name}.bin`));
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const magic = Buffer.from(buf.slice(0, 8)).toString("latin1");
  assert(magic.startsWith("DCSIM1"), `${name} magic`);
  const N = meta.n_servers;
  const frameSize = 4 + N * (4 * 7 + 1);
  assert(buf.length === 8 + meta.frames * frameSize,
    `${name} byte length ${buf.length} == ${8 + meta.frames * frameSize}`);

  let off = 8;
  let last = null;
  for (let k = 0; k < meta.frames; k++) {
    const time = dv.getFloat32(off, true); off += 4;
    const arrays = [];
    for (let a = 0; a < 7; a++) {
      const arr = new Float32Array(N);
      for (let i = 0; i < N; i++) { arr[i] = dv.getFloat32(off, true); off += 4; }
      arrays.push(arr);
    }
    const reason = new Int8Array(N);
    for (let i = 0; i < N; i++) { reason[i] = dv.getInt8(off); off += 1; }
    assert(arrays.every(a => a.every(v => Number.isFinite(v))),
      `${name} frame ${k} all finite`);
    assert(arrays[1].every(v => v >= 1.5 && v <= 3.7),
      `${name} frame ${k} freq in physical range`);
    assert(arrays[2].every(v => v > 15 && v < 100),
      `${name} frame ${k} temp in physical range`);
    last = { time, arrays, reason };
  }
  assert(off === buf.length, `${name} fully consumed (${off}/${buf.length})`);
  const throttled = last.reason.filter(r => r !== 0).length;
  console.log(`  ${name}: ${meta.frames} frames, last t=${(last.time / 3600).toFixed(1)}h,` +
    ` throttled=${throttled}, freq=[${Math.min(...last.arrays[1]).toFixed(2)},` +
    `${Math.max(...last.arrays[1]).toFixed(2)}]`);
  assert(meta.servers.length === N && meta.racks.length === meta.n_racks,
    `${name} metadata counts`);
  assert(meta.servers.every(s => typeof s.cap_naive === "number"),
    `${name} naive capacity populated`);
}
process.exit(failures ? 1 : 0);
