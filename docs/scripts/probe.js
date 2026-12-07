const WAFER_READ = document.getElementById("wafer-read");
const PROBE_STATE = document.getElementById("probe-state");
const OUT = {
  dtype: document.getElementById("p-dtype"),
  blockSize: document.getElementById("p-blksz"),
  blockBytes: document.getElementById("p-blkbytes"),
  density: document.getElementById("p-density"),
  err: document.getElementById("p-err"),
  plan: document.getElementById("p-plan"),
  hex: document.getElementById("p-hex"),
  graph: document.getElementById("p-graph"),
  out: document.getElementById("p-out"),
  nodes: document.getElementById("p-nodes"),
  lifetime: document.getElementById("p-lifetime"),
  rows: document.getElementById("p-lrows"),
  profile: document.getElementById("p-profile"),
};
const ERR_LABELS = {
  roundtrip: ["Round trip max |x−x̂|", "往返最大误差 |x−x̂|"],
  peak: ["Unpacked peak |x|", "解包后峰值 |x|"],
};
const STATE = {
  standby: ["Standby", "待机"],
  ready: ["Kernel ready", "内核就绪"],
  absent: ["Engine not built", "引擎未构建"],
};

let engine = null;
let active = "Q8_0";

function setText(node, en, zh) {
  if (!node) return;
  node.dataset.en = en;
  node.dataset.zh = zh;
  node.textContent = document.documentElement.dataset.lang === "zh" ? zh : en;
}

function setState(key) {
  const pair = STATE[key] || STATE.standby;
  setText(PROBE_STATE, pair[0], pair[1]);
  PROBE_STATE.dataset.state = key;
}

function syncDie(name) {
  active = name;
  document.querySelectorAll("[data-die]").forEach((node) => {
    if (node.classList.contains("wdie")) {
      node.classList.toggle("is-active", node.dataset.die === name);
    } else if (node.getAttribute("role") === "tab") {
      node.setAttribute("aria-selected", String(node.dataset.die === name));
    }
  });
  document.querySelectorAll(".wafer-bus path[data-bus]").forEach((path) => {
    path.classList.toggle("live", path.dataset.bus === name);
  });
  if (WAFER_READ) WAFER_READ.textContent = name;
  const curb = document.getElementById("curb");
  if (curb) curb.classList.add("is-live");
}

function drawLifetimes(payload) {
  if (!OUT.lifetime || !OUT.rows) return;
  const slots = Array.isArray(payload.slots) ? payload.slots : [];
  const steps = Number(payload.steps) || slots.length || 1;
  if (!slots.length) {
    OUT.lifetime.classList.remove("is-on");
    return;
  }
  OUT.lifetime.classList.add("is-on");
  const parts = [];
  slots.forEach((slot) => {
    const first = Math.max(0, Number(slot.first) || 0);
    const last = Math.min(steps - 1, Math.max(first, Number(slot.last) || 0));
    const left = (first / steps) * 100;
    const width = Math.max(100 / steps / 2, ((last - first + 1) / steps) * 100);
    const label = String(slot.name || "");
    parts.push(
      `<div class="lrow" title="${label} · ${slot.bytes} B"><span class="lname">${label}</span>` +
        `<span class="ltrack"><span class="lbar" style="left:${left.toFixed(2)}%;width:${width.toFixed(2)}%"></span></span></div>`
    );
  });
  OUT.rows.innerHTML = parts.join("");
}

function drawProfile(payload) {
  if (!OUT.profile) return;
  const values = Array.isArray(payload.blockValues) ? payload.blockValues.slice(0, 32) : [];
  if (!values.length) {
    OUT.profile.innerHTML = "";
    return;
  }
  const peak = Math.max(0.000001, ...values.map((value) => Math.abs(value)));
  OUT.profile.innerHTML = values
    .map((value) => {
      const height = Math.max(1.5, (Math.abs(value) / peak) * 48);
      const style = value >= 0 ? `bottom:50%;height:${height}%` : `top:50%;height:${height}%`;
      return `<span class="pcol${value < 0 ? " neg" : ""}"><span style="${style}"></span></span>`;
    })
    .join("");
}

function paint(payload) {
  const bytes = Number(payload.blockBytes);
  OUT.dtype.textContent = `${payload.dtype} · #${payload.ggufCode}`;
  OUT.blockSize.textContent = String(payload.blockSize);
  OUT.blockBytes.textContent = `${bytes} B`;
  OUT.density.textContent = `${payload.row256Bytes} B · ${Number(payload.compression).toFixed(2)}×`;

  const pair = ERR_LABELS[payload.errKind] || ERR_LABELS.roundtrip;
  const term = document.querySelector("#p-err").closest(".kv").querySelector("dt");
  setText(term, pair[0], pair[1]);
  OUT.err.textContent =
    payload.errKind === "peak"
      ? Number(payload.maxAbsErr).toFixed(4)
      : Number(payload.maxAbsErr).toFixed(6);

  const count = Array.isArray(payload.slots) ? payload.slots.length : 0;
  OUT.plan.textContent = `${count} buf · ${payload.peakBytes} B`;
  OUT.nodes.textContent = `${payload.steps} nodes`;

  const tokens = String(payload.hexBytes || "").split(/\s+/).filter(Boolean);
  const lines = [];
  for (let i = 0; i < tokens.length; i += 6) {
    lines.push(tokens.slice(i, i + 6).join(" "));
  }
  OUT.hex.textContent = lines.join("\n");
  OUT.graph.textContent =
    `${payload.steps} nodes\n${payload.graphSummary.replace(/ -> /g, " → ")}\n\n` +
    `plan   ${payload.plan}\n` +
    `rope   ${payload.ropeSummary}`;
  OUT.out.textContent = `shape 3x2 · F32\n${payload.siluOut}`;
  drawProfile(payload);
  drawLifetimes(payload);
}

function probe(name) {
  syncDie(name);
  if (!engine) return;
  let payload;
  try {
    payload = JSON.parse(engine.probe_wafer_die(name));
  } catch (error) {
    setState("absent");
    return;
  }
  if (!payload.ok) {
    setState("absent");
    if (OUT.graph) OUT.graph.textContent = String(payload.error || "");
    return;
  }
  paint(payload);
}

document.querySelectorAll("[data-die]").forEach((node) => {
  node.addEventListener("click", () => probe(node.dataset.die));
  node.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      probe(node.dataset.die);
    }
  });
});

try {
  engine = await import("../engine/moonggml.js");
  setState("ready");
  probe(active);
} catch (error) {
  setState("absent");
  syncDie(active);
  if (OUT.graph) {
    OUT.graph.textContent =
      "moon build --target js --release src/examples/browser\n" +
      "cp _build/js/release/build/examples/browser/browser.js docs/engine/moonggml.js";
  }
  if (OUT.out) OUT.out.textContent = String((error && error.message) || error);
}
