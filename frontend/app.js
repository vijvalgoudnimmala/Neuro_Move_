const CLASS_NAMES = ["Left Fist", "Right Fist", "Both Fists", "Both Feet"];
const CLASSES_5F = ["Thumb", "Index", "Middle", "Ring", "Pinkie"];
let selectedEdfMode = "compare";
const API_BASE =
  window.location.port === "8000" || window.location.hostname.includes("onrender.com")
    ? ""
    : "http://127.0.0.1:8000";

// Coordinates mapped onto 420x390 dual-hemisphere SVG brain (center 210, 198)
const MOTOR_ELECTRODES = [
  { name: "Fc5", x: 92,  y: 130, region: "Left Premotor", desc: "Left premotor planning and contralateral right-hand movement preparation." },
  { name: "Fc3", x: 128, y: 128, region: "Left Premotor", desc: "Strong mu (8-14 Hz) suppression prior to Right Fist imagery." },
  { name: "Fc1", x: 168, y: 126, region: "Medial-Left Premotor", desc: "Bridges SMA and left hand motor representation." },
  { name: "Fcz", x: 210, y: 124, region: "Supplementary Motor (SMA)", desc: "Bimanual coordination and motor initiation (Both Fists / Both Feet)." },
  { name: "Fc2", x: 252, y: 126, region: "Medial-Right Premotor", desc: "Bridges SMA and right hand motor representation." },
  { name: "Fc4", x: 292, y: 128, region: "Right Premotor", desc: "Strong mu/beta modulation prior to Left Fist imagery." },
  { name: "Fc6", x: 328, y: 130, region: "Right Premotor", desc: "Lateral right premotor cortex activity." },

  { name: "C5",  x: 80,  y: 198, region: "Left Lateral M1", desc: "Lateral left primary motor cortex." },
  { name: "C3",  x: 122, y: 198, region: "Left Primary Motor (M1)", desc: "Primary contralateral hub for Right Fist motor imagery ERD/ERS." },
  { name: "C1",  x: 166, y: 198, region: "Medial-Left M1", desc: "Captures both hand and medial lower-limb motor spillover." },
  { name: "Cz",  x: 210, y: 198, region: "Vertex / Foot Motor Area", desc: "Directly overlies longitudinal fissure foot motor cortex — key for Both Feet." },
  { name: "C2",  x: 254, y: 198, region: "Medial-Right M1", desc: "Captures right medial sensorimotor rhythms." },
  { name: "C4",  x: 298, y: 198, region: "Right Primary Motor (M1)", desc: "Primary contralateral hub for Left Fist motor imagery ERD/ERS." },
  { name: "C6",  x: 340, y: 198, region: "Right Lateral M1", desc: "Lateral right primary motor cortex." },

  { name: "Cp5", x: 92,  y: 266, region: "Left Somatosensory", desc: "Left sensorimotor feedback and proprioceptive imagery." },
  { name: "Cp3", x: 128, y: 268, region: "Left Centroparietal", desc: "Tracks post-movement beta rebound (ERS) for Right Fist." },
  { name: "Cp1", x: 168, y: 270, region: "Medial-Left Centroparietal", desc: "Parietal sensorimotor integration." },
  { name: "Cpz", x: 210, y: 272, region: "Midline Centroparietal", desc: "Supports Both Feet and Both Fists rhythm separation." },
  { name: "Cp2", x: 252, y: 270, region: "Medial-Right Centroparietal", desc: "Parietal sensorimotor integration." },
  { name: "Cp4", x: 292, y: 268, region: "Right Centroparietal", desc: "Tracks post-movement beta rebound (ERS) for Left Fist." },
  { name: "Cp6", x: 328, y: 266, region: "Right Somatosensory", desc: "Right sensorimotor feedback and spatial imagery." },
];

let benchmarksData = null;
let currentTrials = [];
let activeTab = "8020";
let pipeTimer = null;
let scrollYVal = 0;

let realSignalData = null;
let realSelectedClass = "Left Fist";
let realSelectedBand = "mu";

/* ---------------- Scroll Progress, Nav Active Pill & Reveal ---------------- */
window.addEventListener("scroll", () => {
  scrollYVal = window.scrollY;
  const docH = document.documentElement.scrollHeight - window.innerHeight;
  const pct = docH > 0 ? (scrollYVal / docH) * 100 : 0;
  document.getElementById("scrollProgress").style.width = `${Math.min(100, pct)}%`;

  const sections = ["hero", "decoder", "comparison", "explore", "about"];
  let current = "hero";
  for (const id of sections) {
    const el = document.getElementById(id);
    if (el && scrollYVal >= el.offsetTop - 240) current = id;
  }
  document.querySelectorAll("#navLinks a").forEach((a) => {
    a.classList.toggle("active", a.getAttribute("href") === `#${current}`);
  });
});

const revealObserver = new IntersectionObserver(
  (entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        entry.target.classList.add("visible");
        const exploreSec = entry.target.closest("#explore");
        if (exploreSec) exploreSec.classList.add("in-view");
      }
    });
  },
  { threshold: 0.08 }
);
document.querySelectorAll(".reveal").forEach((el) => revealObserver.observe(el));

/* ---------------- 360° Rotatable & Movable 3D Brain Microscopy Model ---------------- */
function initBrainSignalModel() {
  const canvas = document.getElementById("heroBrainCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  const MODE_META = [
    { label: "C4 CONTRALATERAL ERD · LEFT FIST", target: (p) => p.hemi === 1 && p.motor },
    { label: "C3 CONTRALATERAL ERD · RIGHT FIST", target: (p) => p.hemi === -1 && p.motor },
    { label: "BILATERAL C3+C4 ERD · BOTH FISTS", target: (p) => Math.abs(p.x) > 0.28 && p.motor },
    { label: "Cz VERTEX MIDLINE ERD · BOTH FEET", target: (p) => Math.abs(p.x) < 0.26 && p.motor },
  ];

  let activeMode = 0;
  let autoCycle = true;
  const readout = document.getElementById("brainLobeReadout");
  const modeBtns = document.querySelectorAll("#brainModePills .mode-btn");

  function setMode(idx) {
    activeMode = idx;
    modeBtns.forEach((b, i) => b.classList.toggle("active", i === idx));
    if (readout) readout.textContent = MODE_META[idx].label;
  }

  modeBtns.forEach((btn) => {
    btn.onclick = () => {
      autoCycle = false;
      setMode(Number(btn.dataset.mode));
    };
  });

  setInterval(() => {
    if (autoCycle) setMode((activeMode + 1) % 4);
  }, 3400);

  // Build 3D Dual-Hemisphere Cerebral Cortex + Cerebellum Point Cloud
  const points = [];
  const golden = Math.PI * (3 - Math.sqrt(5));
  const CORTEX_N = 1650;
  for (let i = 0; i < CORTEX_N; i++) {
    const hemi = i % 2 === 0 ? -1 : 1;
    const u = (i / CORTEX_N) * 2 - 1;
    const r0 = Math.sqrt(Math.max(0, 1 - u * u));
    const phi = golden * i;

    let hx = Math.cos(phi) * r0;
    if (hemi === -1) hx = -Math.abs(hx) * 0.85 - 0.065;
    else hx = Math.abs(hx) * 0.85 + 0.065;

    let hy = u * 0.8;
    let hz = Math.sin(phi) * r0 * 1.26;

    if (hz > 0.25) {
      hx *= 0.88;
      hy *= 0.92;
    }
    if (hy < -0.15) {
      hy = -0.15 + (hy + 0.15) * 0.42;
      if (Math.abs(hz) < 0.55) hx *= 1.08;
    }

    const fold = 1 + 0.048 * Math.sin(hx * 11 + hz * 8) * Math.cos(hy * 10);
    hx *= fold;
    hy *= fold;
    hz *= fold;

    const isMotorStrip = Math.abs(hz - 0.05) < 0.34 && hy > 0.18;
    points.push({
      x: hx,
      y: hy,
      z: hz,
      hemi,
      motor: isMotorStrip,
      phase: (i * 0.17) % (Math.PI * 2),
      size: isMotorStrip ? 2.0 : 1.35,
    });
  }

  for (let i = 0; i < 260; i++) {
    const hemi = i % 2 === 0 ? -1 : 1;
    const u = (i / 260) * 2 - 1;
    const r0 = Math.sqrt(Math.max(0, 1 - u * u));
    const phi = golden * i * 2.1;
    points.push({
      x: hemi * (0.24 + Math.abs(Math.cos(phi) * r0) * 0.26),
      y: -0.35 + u * 0.2,
      z: -0.62 + Math.sin(phi) * r0 * 0.28,
      hemi,
      motor: false,
      phase: i * 0.25,
      size: 1.1,
    });
  }

  const motorNodes3D = [
    { name: "C3", x: -0.52, y: 0.58, z: 0.05, hemi: -1 },
    { name: "Cz", x: 0.0,   y: 0.78, z: 0.05, hemi: 0 },
    { name: "C4", x: 0.52,  y: 0.58, z: 0.05, hemi: 1 },
    { name: "Fc3", x: -0.46, y: 0.54, z: 0.36, hemi: -1 },
    { name: "Fcz", x: 0.0,   y: 0.72, z: 0.36, hemi: 0 },
    { name: "Fc4", x: 0.46,  y: 0.54, z: 0.36, hemi: 1 },
    { name: "Cp3", x: -0.48, y: 0.55, z: -0.26, hemi: -1 },
    { name: "Cpz", x: 0.0,   y: 0.73, z: -0.26, hemi: 0 },
    { name: "Cp4", x: 0.48,  y: 0.55, z: -0.26, hemi: 1 },
  ];

  const tracts = [
    [0, 1], [1, 2], [3, 4], [4, 5], [6, 7], [7, 8],
    [0, 3], [0, 6], [1, 4], [1, 7], [2, 5], [2, 8],
  ];

  // Full 360-degree interactive orbit + pan + zoom state
  let yaw = -0.55;
  let pitch = 0.30;
  let velYaw = 0.0045;
  let velPitch = 0;
  let panX = 0;
  let panY = 0;
  let zoom = 1.08;

  let dragging = false;
  let isPanning = false;
  let lastX = 0;
  let lastY = 0;

  canvas.addEventListener("pointerdown", (e) => {
    dragging = true;
    isPanning = e.shiftKey || e.button === 2;
    lastX = e.clientX;
    lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });

  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  canvas.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;

    if (isPanning) {
      panX = Math.max(-140, Math.min(140, panX + dx));
      panY = Math.max(-110, Math.min(110, panY + dy));
    } else {
      velYaw = dx * 0.008;
      velPitch = dy * 0.006;
      yaw += velYaw;
      pitch += velPitch; // Full 360-degree pitch + yaw freedom
    }
  });

  canvas.addEventListener("pointerup", () => {
    dragging = false;
  });

  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    zoom = Math.max(0.65, Math.min(1.85, zoom - e.deltaY * 0.0008));
  }, { passive: false });

  document.getElementById("zoomInBtn")?.addEventListener("click", () => {
    zoom = Math.min(1.85, zoom + 0.14);
  });
  document.getElementById("zoomOutBtn")?.addEventListener("click", () => {
    zoom = Math.max(0.65, zoom - 0.14);
  });
  document.getElementById("resetBrainBtn")?.addEventListener("click", () => {
    yaw = -0.55;
    pitch = 0.30;
    velYaw = 0.0045;
    velPitch = 0;
    panX = 0;
    panY = 0;
    zoom = 1.08;
  });

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = canvas.clientWidth * dpr;
    canvas.height = canvas.clientHeight * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  resize();
  window.addEventListener("resize", resize);

  let time = 0;

  function project(px, py, pz, cx, cy, scale, cosY, sinY, cosX, sinX) {
    const x1 = px * cosY - pz * sinY;
    const z1 = pz * cosY + px * sinY;
    const y2 = py * cosX - z1 * sinX;
    const z2 = z1 * cosX + py * sinX;
    const persp = 2.9 / (2.9 - z2);
    return { sx: cx + x1 * scale * persp, sy: cy - y2 * scale * persp, z: z2, persp };
  }

  function render() {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    ctx.clearRect(0, 0, w, h);

    if (!dragging) {
      yaw += velYaw;
      pitch += velPitch;
      velYaw = velYaw * 0.96 + 0.0038 * 0.04;
      velPitch *= 0.94;
    }

    const cx = w * 0.5 + panX;
    const cy = h * 0.47 + panY;
    const scale = Math.min(w, h) * 0.33 * zoom;

    const rotY = yaw + scrollYVal * 0.0012;
    const cosY = Math.cos(rotY);
    const sinY = Math.sin(rotY);
    const cosX = Math.cos(pitch);
    const sinX = Math.sin(pitch);
    const modeMatcher = MODE_META[activeMode].target;

    for (let i = 0; i < points.length; i++) {
      const p = points[i];
      const activeSignal = modeMatcher(p);
      const pulse = activeSignal ? 1 + 0.05 * Math.sin(time * 4.5 + p.phase) : 1;
      const proj = project(p.x * pulse, p.y * pulse, p.z * pulse, cx, cy, scale, cosY, sinY, cosX, sinX);
      const alpha = Math.max(0.12, Math.min(0.95, (proj.z + 1.2) * 0.42));

      if (activeSignal) {
        const spark = 0.5 + 0.5 * Math.sin(time * 5 + p.phase * 2);
        ctx.fillStyle = spark > 0.45
          ? `rgba(206, 247, 158, ${(alpha * 0.95).toFixed(3)})`
          : `rgba(255, 255, 255, ${(alpha * 0.78).toFixed(3)})`;
      } else if (i % 10 === 0 && proj.z > 0) {
        ctx.fillStyle = `rgba(201, 203, 190, ${(alpha * 0.65).toFixed(3)})`;
      } else {
        ctx.fillStyle = `rgba(77, 87, 87, ${(alpha * 0.85).toFixed(3)})`;
      }

      const r = p.size * proj.persp * (activeSignal ? 0.95 : 0.75);
      ctx.beginPath();
      ctx.arc(proj.sx, proj.sy, r, 0, Math.PI * 2);
      ctx.fill();
    }

    const projNodes = motorNodes3D.map((n) => ({
      ...n,
      ...project(n.x, n.y, n.z, cx, cy, scale, cosY, sinY, cosX, sinX),
    }));

    tracts.forEach(([aIdx, bIdx], tIdx) => {
      const a = projNodes[aIdx];
      const b = projNodes[bIdx];
      ctx.beginPath();
      ctx.strokeStyle = "rgba(77, 87, 87, 0.55)";
      ctx.lineWidth = 1;
      ctx.moveTo(a.sx, a.sy);
      ctx.lineTo(b.sx, b.sy);
      ctx.stroke();

      const prog = (time * 0.7 + tIdx * 0.21) % 1;
      const px = a.sx + (b.sx - a.sx) * prog;
      const py = a.sy + (b.sy - a.sy) * prog;
      ctx.fillStyle = "#cef79e";
      ctx.beginPath();
      ctx.arc(px, py, 2.2, 0, Math.PI * 2);
      ctx.fill();
    });

    projNodes.forEach((n) => {
      const isActiveNode =
        (activeMode === 0 && n.hemi === 1) ||
        (activeMode === 1 && n.hemi === -1) ||
        (activeMode === 2 && n.hemi !== 0) ||
        (activeMode === 3 && n.hemi === 0);

      ctx.beginPath();
      ctx.arc(n.sx, n.sy, isActiveNode ? 4.4 : 2.8, 0, Math.PI * 2);
      ctx.fillStyle = isActiveNode ? "#cef79e" : "#c9cbbe";
      ctx.fill();

      if (isActiveNode && n.z > -0.25) {
        const ringR = 6 + ((time * 12) % 10);
        const ringA = Math.max(0, 1 - (ringR - 6) / 10) * 0.65;
        ctx.beginPath();
        ctx.arc(n.sx, n.sy, ringR, 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(206, 247, 158, ${ringA.toFixed(2)})`;
        ctx.lineWidth = 1.1;
        ctx.stroke();
      }
    });

    const waveY = h * 0.89;
    ctx.beginPath();
    ctx.strokeStyle = "rgba(206, 247, 158, 0.65)";
    ctx.lineWidth = 1.25;
    for (let x = 20; x <= w - 20; x += 4) {
      const norm = (x - 20) / Math.max(1, w - 40);
      const env = Math.sin(norm * Math.PI);
      const sig =
        Math.sin(x * 0.045 - time * 4.5) * 8 +
        Math.cos(x * 0.095 - time * 6.5 + activeMode) * 4;
      const y = waveY + sig * env;
      if (x === 20) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    time += 0.022;
    requestAnimationFrame(render);
  }
  render();
}

/* ---------------- Number Count-Up ---------------- */
function animateNumber(el, target, suffix = "", decimals = 2) {
  if (!el || target === null || target === undefined) return;
  const start = performance.now();
  const dur = 900;
  function tick(now) {
    const p = Math.min(1, (now - start) / dur);
    const eased = 1 - Math.pow(1 - p, 3);
    const val = (target * eased).toFixed(decimals);
    el.textContent = `${val}${suffix}`;
    if (p < 1) requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

/* ---------------- Load API Status, Samples, Benchmarks & Real EEG ---------------- */
async function initDashboard() {
  try {
    const [modelsRes, benchRes] = await Promise.all([
      fetch(`${API_BASE}/api/models`),
      fetch(`${API_BASE}/api/benchmarks`),
    ]);

    if (modelsRes.ok) {
      const mData = await modelsRes.json();
      const dot = document.getElementById("statusDot");
      const txt = document.getElementById("statusText");
      const totalModels = mData.total_count ?? (mData.models ? mData.models.length : 0);
      if (totalModels > 0) {
        dot.classList.remove("offline");
        txt.textContent = `${totalModels} MODELS ONLINE`;
      } else {
        dot.classList.add("offline");
        txt.textContent = "NO MODELS";
      }
    }

    if (benchRes.ok) {
      benchmarksData = await benchRes.json();
      populateBenchmarkKPIs(benchmarksData);
      renderBenchmarkTab(activeTab);
    }
  } catch {
    document.getElementById("statusDot").classList.add("offline");
    document.getElementById("statusText").textContent = "API OFFLINE";
  }

  document.querySelectorAll("#edfModePills button").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll("#edfModePills button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      selectedEdfMode = btn.dataset.edfmode || "compare";
      const fileInputEl = document.getElementById("edfFile");
      if (fileInputEl) {
        fileInputEl.accept = selectedEdfMode === "5finger" ? ".mat,.edf" : ".edf,.mat";
      }
    };
  });
}

function populateBenchmarkKPIs(b) {
  const mrTrain = b.minirocket_80_20.mean_train_acc;
  const mr80 = b.minirocket_80_20.mean_test_acc;
  const mr10 = b.minirocket_10fold.mean_test_acc;
  const cnnTrain = b.cnn_lstm_80_20.mean_train_acc;
  const cnn = b.cnn_lstm_80_20.mean_test_acc;
  const fb = b.fbcsp_lda;
  const f5 = b.cnn_transformer_5f;

  animateNumber(document.getElementById("kpiMr8020"), mr80, "%");
  animateNumber(document.getElementById("kpiFbcsp"), fb.mean_test_acc, "%");
  animateNumber(document.getElementById("kpiCnn"), cnn, "%");
  animateNumber(document.getElementById("kpi5F"), f5.mean_test_acc, "%");

  const s1 = document.getElementById("kpiMr8020Sub");
  const s2 = document.getElementById("kpiFbcspSub");
  const s3 = document.getElementById("kpiCnnSub");
  const s4 = document.getElementById("kpi5FSub");
  if (s1) s1.textContent = `MiniRocket 80/20 (Train ${mrTrain.toFixed(1)}%)`;
  if (s2) s2.textContent = `FBCSP+LDA Test (Peak ${fb.best_subject.test_acc.toFixed(1)}%)`;
  if (s3) s3.textContent = `CNN-LSTM Test (Basepaper)`;
  if (s4) s4.textContent = `5-Finger CV (Peak ${f5.best_subject.test_acc.toFixed(1)}%)`;

  const mrTrEl = document.getElementById("cmpMrTrain");
  if (mrTrEl) mrTrEl.textContent = `${mrTrain.toFixed(2)}%`;
  document.getElementById("cmpMr8020").textContent = `${mr80.toFixed(2)}%`;
  document.getElementById("cmpMr10Fold").textContent = `${mr10.toFixed(2)}%`;

  document.getElementById("cmpCnnTrain").textContent = `${cnnTrain.toFixed(2)}%`;
  document.getElementById("cmpCnnTest").textContent = `${cnn.toFixed(2)}%`;
  document.getElementById("cmpCnnLat").textContent = `${b.cnn_lstm_80_20.mean_latency_ms.toFixed(2)} ms`;

  const fbTr = document.getElementById("cmpFbTrain");
  if (fbTr) fbTr.textContent = `${fb.mean_train_acc.toFixed(2)}%`;
  const fbTe = document.getElementById("cmpFbTest");
  if (fbTe) fbTe.textContent = `${fb.mean_test_acc.toFixed(2)}%`;
  const fbLa = document.getElementById("cmpFbLat");
  if (fbLa) fbLa.textContent = `${fb.mean_latency_ms.toFixed(2)} ms`;

  const f5Tr = document.getElementById("cmp5fTrain");
  if (f5Tr) f5Tr.textContent = `${f5.mean_train_acc.toFixed(2)}%`;
  const f5Te = document.getElementById("cmp5fTest");
  if (f5Te) f5Te.textContent = `${f5.mean_test_acc.toFixed(2)}%`;
  const f5La = document.getElementById("cmp5fLat");
  if (f5La) f5La.textContent = `${f5.mean_latency_ms.toFixed(2)} ms`;
}

// Quick-test sample bar removed per user request

/* ---------------- Probability Bars ---------------- */
function renderProbabilityBars(probMap, countsMap = null, classList = CLASS_NAMES) {
  const container = document.getElementById("overallProbList");
  container.innerHTML = "";
  const sorted = [...classList].sort((a, b) => (probMap[b] || 0) - (probMap[a] || 0));
  sorted.forEach((cls, idx) => {
    const p = (probMap[cls] || 0) * 100;
    const votes = countsMap ? ` · ${countsMap[cls] || 0}tr` : "";
    const barColor = idx === 0 ? "#222f30" : idx === 1 ? "#4d5757" : "#8b948f";
    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `
      <div class="prob-name">
        <span class="pub-dot" style="background:${idx === 0 ? "var(--lime)" : "var(--lichen)"}; border:1px solid var(--abyssal);"></span>
        <span>${cls}</span>
      </div>
      <div class="prob-track">
        <div class="prob-fill" style="width:0%; background:${barColor};"></div>
      </div>
      <div class="prob-pct">${p.toFixed(1)}%<span style="color:var(--graphite); font-size:11px;">${votes}</span></div>
    `;
    container.appendChild(row);
    requestAnimationFrame(() => {
      row.querySelector(".prob-fill").style.width = `${Math.max(2, p).toFixed(1)}%`;
    });
  });
}

renderProbabilityBars({ "Left Fist": 0, "Right Fist": 0, "Both Fists": 0, "Both Feet": 0 });

/* ---------------- Pipeline Animation & Prediction ---------------- */
function startPipelineAnimation() {
  const steps = document.querySelectorAll("#pipeProgress .pipe-step");
  steps.forEach((s) => s.classList.remove("active", "done"));
  let idx = 0;
  steps[0].classList.add("active");
  clearInterval(pipeTimer);
  pipeTimer = setInterval(() => {
    if (idx < steps.length - 1) {
      steps[idx].classList.remove("active");
      steps[idx].classList.add("done");
      idx++;
      steps[idx].classList.add("active");
    }
  }, 450);
}

function finishPipelineAnimation(ok = true) {
  clearInterval(pipeTimer);
  const steps = document.querySelectorAll("#pipeProgress .pipe-step");
  steps.forEach((s) => {
    s.classList.remove("active");
    if (ok) s.classList.add("done");
  });
}

async function handlePredictionResponse(data) {
  finishPipelineAnimation(true);
  const is5F = data.file_type === "mat" || data.mode === "5finger";
  const classList = is5F ? CLASSES_5F : CLASS_NAMES;

  const probTitle = document.getElementById("probDistTitle");
  if (probTitle) {
    probTitle.textContent = is5F ? "5-FINGER PROBABILITY DISTRIBUTION" : "4-CLASS PROBABILITY DISTRIBUTION";
  }
  const probColHdr = document.getElementById("probColHeader");
  if (probColHdr) {
    probColHdr.textContent = is5F
      ? "5-Finger Probabilities (Th · In · Mi · Ri · Pi)"
      : "4-Class Probabilities (LF · RF · BF · BtF)";
  }

  const overall = data.overall_result || {
    predicted_class: data.trials[0]?.predicted_class || "N/A",
    confidence_pct: data.trials[0]?.confidence_pct || 0,
    probabilities: data.trials[0]?.probabilities || {},
    class_counts: {},
  };

  document.getElementById("resultMeta").textContent =
    `${data.branch || "DECODER"} · FILE: ${data.filename}`;
  document.getElementById("overallClassName").textContent = overall.predicted_class;
  document.getElementById("overallConf").textContent = `${(overall.confidence_pct || 0).toFixed(1)}%`;
  document.getElementById("voteSummary").textContent = `${data.total_trials} TRIALS`;

  renderProbabilityBars(overall.probabilities, overall.class_counts, classList);

  document.getElementById("mTrials").textContent = data.total_trials;
  document.getElementById("mAcc").textContent =
    data.accuracy_pct !== null && data.accuracy_pct !== undefined ? `${data.accuracy_pct.toFixed(1)}%` : "Unlabeled";
  document.getElementById("mLat").textContent = `${(data.latency_ms_per_sample || 0).toFixed(2)} ms`;
  document.getElementById("mPre").textContent = `${(data.preprocess_sec || 0).toFixed(2)} s`;

  const callout = document.getElementById("subjectBenchmarkCallout");
  if (data.mode === "compare" && data.minirocket && data.fbcsp_lda) {
    callout.style.display = "block";
    const mrAcc = data.minirocket.accuracy_pct !== null ? `${data.minirocket.accuracy_pct.toFixed(1)}%` : "N/A";
    const fbAcc = data.fbcsp_lda.accuracy_pct !== null ? `${data.fbcsp_lda.accuracy_pct.toFixed(1)}%` : "N/A";
    callout.innerHTML = `
      <span class="mono" style="font-size:12px; color:var(--graphite);">SIDE-BY-SIDE .EDF COMPARISON · AGREEMENT: ${data.agreement_pct ?? "--"}%</span><br />
      MiniRocket+Ridge: <span class="mono">${mrAcc}</span> (${data.minirocket.latency_ms_per_sample.toFixed(2)} ms) ·
      FBCSP+LDA: <span class="mono">${fbAcc}</span> (${data.fbcsp_lda.latency_ms_per_sample.toFixed(2)} ms)
    `;
  } else if (data.subject_benchmarks) {
    const sb = data.subject_benchmarks;
    callout.style.display = "block";
    callout.innerHTML = `
      <span class="mono" style="font-size:12px; color:var(--graphite);">SUBJECT BENCHMARKS (${sb.subject})</span><br />
      MiniRocket 80/20: <span class="mono">${sb.minirocket_80_20_test.toFixed(2)}%</span> ·
      FBCSP+LDA: <span class="mono">${sb.fbcsp_lda_test ? sb.fbcsp_lda_test.toFixed(2) + "%" : "N/A"}</span> ·
      CNN-LSTM: <span class="mono">${sb.cnn_lstm_test.toFixed(2)}%</span>
    `;
  } else {
    callout.style.display = "none";
  }

  currentTrials = data.trials || [];
  trialsPage = 0;
  renderTrialsTable(currentTrials, classList);
  syncSimulationWithTrials(currentTrials, data.filename);

  const compGrid = document.getElementById("uploadedCompGrid");
  const compSub = document.getElementById("uploadedCompSub");
  const compTitle = document.getElementById("uploadedCompTitle");
  if (compGrid) {
    if (is5F) {
      if (compTitle) compTitle.textContent = `5-Finger CNN + Transformer (${data.filename})`;
      if (compSub) compSub.textContent = `${data.total_trials} Kaya .MAT Trials · 5-Shift TTA`;
      const fAcc = data.accuracy_pct !== null ? `${data.accuracy_pct.toFixed(1)}%` : "N/A";
      compGrid.innerHTML = `
        <div style="background:var(--abyssal); color:var(--paper); border-radius:16px; padding:24px; border:1px solid var(--graphite);">
          <div class="pub-tag" style="margin-bottom:8px; color:var(--lichen);"><span class="pub-dot"></span>5-FINGER CNN + TRANSFORMER (NOVELTY)</div>
          <div style="font-size:34px; line-height:1; letter-spacing:-0.02em; color:var(--lime); margin-bottom:10px;">
            Live Acc: ${fAcc}
          </div>
          <div class="mono" style="font-size:12px; color:var(--lichen); line-height:1.6;">
            Weights: ${data.model_used} · Dominant Finger: ${overall.predicted_class}<br />
            19-Session Mean CV: ${benchmarksData?.cnn_transformer_5f?.mean_test_acc?.toFixed(2) ?? "50.76"}% (vs 20% Chance)<br />
            CPU Latency: ${(data.latency_ms_per_sample || 0).toFixed(2)} ms/sample
          </div>
        </div>
      `;
    } else if (data.mode === "compare" && data.minirocket && data.fbcsp_lda) {
      const mr = data.minirocket;
      const fb = data.fbcsp_lda;
      const sb = data.subject_benchmarks;
      const subjLabel = sb ? sb.subject : (data.subject_detected || "Subject");
      const mrAcc = mr.accuracy_pct !== null ? `${mr.accuracy_pct.toFixed(1)}%` : "Unlabeled";
      const fbAcc = fb.accuracy_pct !== null ? `${fb.accuracy_pct.toFixed(1)}%` : "Unlabeled";
      const cnnAcc = sb ? `${sb.cnn_lstm_test.toFixed(2)}%` : "68.33%";

      if (compTitle) compTitle.textContent = `Basepaper vs. Novelty on ${data.filename}`;
      if (compSub) compSub.textContent = `Subject ${subjLabel} · Trial Agreement: ${data.agreement_pct ?? "--"}%`;

      compGrid.innerHTML = `
        <div style="background:var(--abyssal); color:var(--paper); border-radius:16px; padding:24px; border:1px solid var(--graphite);">
          <div class="pub-tag" style="margin-bottom:8px; color:var(--lichen);"><span class="pub-dot"></span>MINIROCKET + RIDGE (BASEPAPER)</div>
          <div style="font-size:32px; line-height:1; letter-spacing:-0.02em; color:var(--lime); margin-bottom:10px;">
            File Acc: ${mrAcc}
          </div>
          <div class="mono" style="font-size:12px; color:var(--lichen); line-height:1.6;">
            Dominant: ${mr.overall_result?.predicted_class || "N/A"} (${(mr.overall_result?.confidence_pct || 0).toFixed(1)}%)<br />
            Model: ${mr.model_used} · Latency: ${mr.latency_ms_per_sample.toFixed(2)} ms/sample
          </div>
        </div>

        <div style="background:var(--abyssal); color:var(--paper); border-radius:16px; padding:24px; border:1px solid var(--lime);">
          <div class="pub-tag" style="margin-bottom:8px; color:var(--lime);"><span class="pub-dot"></span>FBCSP + SHRINKAGE LDA (NOVELTY)</div>
          <div style="font-size:32px; line-height:1; letter-spacing:-0.02em; color:var(--lime); margin-bottom:10px;">
            File Acc: ${fbAcc}
          </div>
          <div class="mono" style="font-size:12px; color:var(--lichen); line-height:1.6;">
            Dominant: ${fb.overall_result?.predicted_class || "N/A"} (${(fb.overall_result?.confidence_pct || 0).toFixed(1)}%)<br />
            Model: ${fb.model_used} · Latency: ${fb.latency_ms_per_sample.toFixed(2)} ms/sample
          </div>
        </div>

        <div style="background:var(--bone); color:var(--abyssal); border-radius:16px; padding:24px; border:1px solid var(--lichen);">
          <div class="pub-tag" style="margin-bottom:8px; color:var(--graphite);"><span class="pub-dot" style="background:var(--graphite);"></span>CNN + LSTM BASELINE (BENCHMARK)</div>
          <div style="font-size:32px; line-height:1; letter-spacing:-0.02em; color:var(--abyssal); margin-bottom:10px;">
            Held-Out: ${cnnAcc}
          </div>
          <div class="mono" style="font-size:12px; color:var(--graphite); line-height:1.6;">
            ${subjLabel} Held-Out Test: ${cnnAcc} (10-Subj Mean: 68.33%)<br />
            CPU Inference Latency: 8.89 ms/sample
          </div>
        </div>
      `;
    } else {
      const sb = data.subject_benchmarks;
      const subjLabel = sb ? sb.subject : (data.subject_detected || "Subject");
      const fileAccText = data.accuracy_pct !== null ? `${data.accuracy_pct.toFixed(1)}%` : "Unlabeled EDF";
      const cnnAcc = sb ? `${sb.cnn_lstm_test.toFixed(2)}%` : "68.33% (Mean)";
      if (compTitle) compTitle.textContent = `${data.branch} (${data.filename})`;
      if (compSub) compSub.textContent = `Subject ${subjLabel} · ${data.total_trials} Decoded Trials`;

      compGrid.innerHTML = `
        <div style="background:var(--abyssal); color:var(--paper); border-radius:16px; padding:24px; border:1px solid var(--graphite);">
          <div class="pub-tag" style="margin-bottom:8px; color:var(--lichen);"><span class="pub-dot"></span>${data.branch.toUpperCase()}</div>
          <div style="font-size:34px; line-height:1; letter-spacing:-0.02em; color:var(--lime); margin-bottom:10px;">
            File Acc: ${fileAccText}
          </div>
          <div class="mono" style="font-size:12px; color:var(--lichen); line-height:1.6;">
            Model: ${data.model_used} · Latency: ${data.latency_ms_per_sample.toFixed(2)} ms/sample
          </div>
        </div>

        <div style="background:var(--bone); color:var(--abyssal); border-radius:16px; padding:24px; border:1px solid var(--lichen);">
          <div class="pub-tag" style="margin-bottom:8px; color:var(--graphite);"><span class="pub-dot" style="background:var(--graphite);"></span>CNN + LSTM BASELINE (BENCHMARK)</div>
          <div style="font-size:34px; line-height:1; letter-spacing:-0.02em; color:var(--abyssal); margin-bottom:10px;">
            Held-Out: ${cnnAcc}
          </div>
          <div class="mono" style="font-size:12px; color:var(--graphite); line-height:1.6;">
            ${subjLabel} Held-Out Test Acc: ${cnnAcc} (10-Subj Mean: 68.33%)<br />
            CPU Inference Latency: 8.89 ms/sample
          </div>
        </div>
      `;
    }
  }

  if (currentTrials.length > 0) {
    document.getElementById("resultsDetailWrap").style.display = "grid";
    selectTrialForPlot(0);
  }
}

let trialsPage = 0;
const TRIALS_PER_PAGE = 25;

function renderTrialsTable(trials, classList = CLASS_NAMES) {
  const tbody = document.getElementById("trialsTbody");
  const pagBox = document.getElementById("trialsPagination");
  tbody.innerHTML = "";
  const is5F = classList.length === 5;
  const totalPages = Math.max(1, Math.ceil(trials.length / TRIALS_PER_PAGE));
  if (trialsPage >= totalPages) trialsPage = totalPages - 1;
  const start = trialsPage * TRIALS_PER_PAGE;
  const slice = trials.slice(start, start + TRIALS_PER_PAGE);

  if (pagBox) {
    if (trials.length > TRIALS_PER_PAGE) {
      pagBox.innerHTML = `
        <button type="button" class="eeg-cls-btn" id="trialsPrevBtn" ${trialsPage === 0 ? "disabled" : ""}>&larr; Prev</button>
        <span class="mono" style="font-size:12px; color:var(--graphite);">Page ${trialsPage + 1}/${totalPages} (${trials.length} trials)</span>
        <button type="button" class="eeg-cls-btn" id="trialsNextBtn" ${trialsPage >= totalPages - 1 ? "disabled" : ""}>Next &rarr;</button>
      `;
      document.getElementById("trialsPrevBtn").onclick = () => {
        if (trialsPage > 0) {
          trialsPage--;
          renderTrialsTable(trials, classList);
        }
      };
      document.getElementById("trialsNextBtn").onclick = () => {
        if (trialsPage < totalPages - 1) {
          trialsPage++;
          renderTrialsTable(trials, classList);
        }
      };
    } else {
      pagBox.innerHTML = `<span class="mono" style="font-size:12px; color:var(--graphite);">${trials.length} TRIALS</span>`;
    }
  }

  slice.forEach((t, localIdx) => {
    const idx = start + localIdx;
    const tr = document.createElement("tr");
    if (localIdx === 0) tr.classList.add("selected-row");

    const matchHtml =
      t.true_class === "Unknown"
        ? '<span class="mono" style="font-size:12px; color:var(--graphite);">UNLABELED</span>'
        : t.predicted_class === t.true_class
        ? '<span class="badge-ok">CORRECT</span>'
        : '<span class="badge-bad">MISMATCH</span>';

    const probs = t.probabilities || {};
    const shortLabels = is5F
      ? [
          ["Th", probs["Thumb"] ?? 0, "Thumb"],
          ["In", probs["Index"] ?? 0, "Index"],
          ["Mi", probs["Middle"] ?? 0, "Middle"],
          ["Ri", probs["Ring"] ?? 0, "Ring"],
          ["Pi", probs["Pinkie"] ?? 0, "Pinkie"],
        ]
      : [
          ["LF", probs["Left Fist"] ?? 0, "Left Fist"],
          ["RF", probs["Right Fist"] ?? 0, "Right Fist"],
          ["BF", probs["Both Fists"] ?? 0, "Both Fists"],
          ["BtF", probs["Both Feet"] ?? 0, "Both Feet"],
        ];
    const probChips = shortLabels
      .map(
        ([abbr, val, full]) =>
          `<span class="mini-prob-chip ${full === t.predicted_class ? "top" : ""}">${abbr}: ${(val * 100).toFixed(1)}%</span>`
      )
      .join("");

    tr.innerHTML = `
      <td class="mono" style="color:var(--abyssal);">#${t.trial_index}</td>
      <td class="mono" style="color:var(--graphite);">${t.onset_sec}s</td>
      <td style="color:var(--graphite);">${t.true_class}</td>
      <td style="color:var(--abyssal);">${t.predicted_class}</td>
      <td class="mono" style="color:var(--abyssal);">${(t.confidence_pct ?? 0).toFixed(1)}%</td>
      <td><div class="inline-probs">${probChips}</div></td>
      <td>${matchHtml}</td>
    `;
    tr.onclick = () => {
      document.querySelectorAll("#trialsTbody tr").forEach((r) => r.classList.remove("selected-row"));
      tr.classList.add("selected-row");
      selectTrialForPlot(idx);
      triggerSimulationForTrial(t);
    };
    tbody.appendChild(tr);
  });
}

function selectTrialForPlot(idx) {
  const t = currentTrials[idx];
  if (!t) return;
  document.getElementById("waveTrialLabel").textContent =
    `PREPROCESSED μ-BAND WAVEFORM · TRIAL #${t.trial_index} · ${t.predicted_class} (${(t.confidence_pct ?? 0).toFixed(1)}%)`;

  if (t.eeg_preview) {
    drawMultiChannelEeg(document.getElementById("decodedEegCanvas"), t.eeg_preview, [
      { key: "C3", color: "#cef79e", yFrac: 0.16 },
      { key: "Cz", color: "#ffffff", yFrac: 0.34 },
      { key: "C4", color: "#c9cbbe", yFrac: 0.52 },
      { key: "Fc3", color: "#7f9191", yFrac: 0.70 },
      { key: "Fc4", color: "#9db49d", yFrac: 0.87 },
    ]);
  }
}

function drawMultiChannelEeg(canvas, preview, traces) {
  if (!canvas || !preview) return;
  const ctx = canvas.getContext("2d");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = canvas.clientWidth * dpr;
  canvas.height = canvas.clientHeight * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = "rgba(77, 87, 87, 0.32)";
  ctx.lineWidth = 1;
  for (let x = 0; x < w; x += w / 6) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.stroke();
  }

  traces.forEach((tr) => {
    const arr = preview[tr.key] || [];
    if (!arr.length) return;
    const maxAbs = Math.max(4, ...arr.map((v) => Math.abs(v)));
    const scale = (h * 0.085) / maxAbs;
    const yBase = h * tr.yFrac;

    ctx.beginPath();
    ctx.strokeStyle = tr.color;
    ctx.lineWidth = 1.45;
    arr.forEach((v, i) => {
      const x = (i / (arr.length - 1)) * w;
      const y = yBase - v * scale;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.fillStyle = tr.color;
    ctx.font = '11px "Roboto Mono", monospace';
    ctx.fillText(tr.key, 8, yBase - 8);
  });
}

/* ---------------- Upload Form & Sample Handlers ---------------- */
const fileInput = document.getElementById("edfFile");
const dropzone = document.getElementById("dropzone");

fileInput.addEventListener("change", () => {
  const f = fileInput.files[0];
  const badge = document.getElementById("selectedFileBadge");
  if (f) {
    badge.style.display = "inline-block";
    badge.textContent = `${f.name} (${(f.size / (1024 * 1024)).toFixed(2)} MB)`;
    if (f.name.toLowerCase().endsWith(".mat")) {
      document.querySelectorAll("#edfModePills button").forEach((b) => {
        b.classList.toggle("active", b.dataset.edfmode === "5finger");
      });
      selectedEdfMode = "5finger";
    } else if (f.name.toLowerCase().endsWith(".edf") && selectedEdfMode === "5finger") {
      document.querySelectorAll("#edfModePills button").forEach((b) => {
        b.classList.toggle("active", b.dataset.edfmode === "compare");
      });
      selectedEdfMode = "compare";
    }
  }
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) {
    fileInput.files = e.dataTransfer.files;
    fileInput.dispatchEvent(new Event("change"));
  }
});

document.getElementById("uploadForm").onsubmit = async (e) => {
  e.preventDefault();
  const file = fileInput.files[0];
  if (!file) {
    document.getElementById("decodeStatus").textContent = "Please choose an .edf file first or select a sample run.";
    return;
  }

  const btn = document.getElementById("submitBtn");
  const status = document.getElementById("decodeStatus");
  btn.disabled = true;
  status.textContent = `Preprocessing CAR + FastICA + μ/β @ 128 Hz on ${file.name}...`;
  startPipelineAnimation();

  try {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch(`${API_BASE}/api/predict?model_mode=${encodeURIComponent(selectedEdfMode)}`, {
      method: "POST",
      body: fd,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Inference failed");
    status.textContent = `Decoded ${data.total_trials} trials from ${data.filename}.`;
    await handlePredictionResponse(data);
  } catch (err) {
    finishPipelineAnimation(false);
    status.textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
};

async function runSamplePrediction(filename) {
  const btn = document.getElementById("submitBtn");
  const status = document.getElementById("decodeStatus");
  btn.disabled = true;
  status.textContent = `Running live pipeline on sample ${filename}...`;
  startPipelineAnimation();

  try {
    const res = await fetch(
      `${API_BASE}/api/predict-sample?filename=${encodeURIComponent(filename)}&model_mode=${encodeURIComponent(selectedEdfMode)}`,
      { method: "POST" }
    );
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Sample inference failed");
    status.textContent = `Decoded ${data.filename} (${data.total_trials} trials).`;
    await handlePredictionResponse(data);
  } catch (err) {
    finishPipelineAnimation(false);
    status.textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

/* ---------------- Model Comparison Studio ---------------- */
document.querySelectorAll("#benchmarkTabs .tab-btn").forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll("#benchmarkTabs .tab-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeTab = btn.dataset.tab;
    if (benchmarksData) renderBenchmarkTab(activeTab);
  };
});

function renderBenchmarkTab(tab) {
  if (!benchmarksData) return;
  const chartBox = document.getElementById("subjectChartContainer");
  const heading = document.getElementById("chartHeading");
  const legend = document.getElementById("chartLegend");
  const rightHead = document.getElementById("rightPanelHeading");
  const rightSub = document.getElementById("rightPanelSub");
  const cmBox = document.getElementById("confusionMatrixContainer");
  const clsBox = document.getElementById("perClassMetricsContainer");

  chartBox.innerHTML = "";

  if (tab === "8020") {
    heading.textContent = "80/20 Split: MiniRocket vs CNN-LSTM (Train & Test)";
    legend.innerHTML = `
      <span style="color:#cef79e;">&#9632; MiniRocket Train ${benchmarksData.minirocket_80_20.mean_train_acc.toFixed(2)}% / Test ${benchmarksData.minirocket_80_20.mean_test_acc.toFixed(2)}%</span>
      <span style="color:#c9cbbe;">&#9632; CNN-LSTM Train ${benchmarksData.cnn_lstm_80_20.mean_train_acc.toFixed(2)}% / Test ${benchmarksData.cnn_lstm_80_20.mean_test_acc.toFixed(2)}%</span>
    `;
    const mrSubs = benchmarksData.minirocket_80_20.per_subject;
    const cnnMap = Object.fromEntries(benchmarksData.cnn_lstm_80_20.per_subject.map((s) => [s.subject, s]));
    mrSubs.forEach((s) => {
      const c = cnnMap[s.subject];
      const row = document.createElement("div");
      row.className = "subj-row";
      row.innerHTML = `
        <div class="subj-id">${s.subject}</div>
        <div class="dual-bars">
          <div class="bar-track"><div class="bar-fill bar-mr" style="width:0%"></div></div>
          <div class="bar-track"><div class="bar-fill bar-cnn" style="width:0%"></div></div>
        </div>
        <div class="subj-vals">
          <span style="color:var(--lime);">${s.test_acc.toFixed(2)}%</span> /
          <span style="color:var(--lichen);">${c.test_acc.toFixed(2)}%</span>
        </div>
      `;
      chartBox.appendChild(row);
      requestAnimationFrame(() => {
        row.querySelector(".bar-mr").style.width = `${s.test_acc}%`;
        row.querySelector(".bar-cnn").style.width = `${c.test_acc}%`;
      });
    });

    rightHead.textContent = "80/20 Confusion Matrix (MiniRocket)";
    rightSub.textContent = "180 held-out test trials across 10 subjects (86.67%).";
    renderConfusionMatrix(cmBox, benchmarksData.minirocket_80_20.confusion_matrix);
    renderPerClassReport(clsBox, benchmarksData.minirocket_80_20.per_class);
  } else if (tab === "fbcsp") {
    const fb = benchmarksData.fbcsp_lda;
    heading.textContent = "Novelty: 9-Band FBCSP + Shrinkage LDA (10 PhysioNet Subjects)";
    legend.innerHTML = `<span style="color:#cef79e;">&#9632; Test: ${fb.mean_test_acc.toFixed(2)}% · Macro F1: ${fb.mean_macro_f1.toFixed(2)}% · Latency: ${fb.mean_latency_ms.toFixed(3)} ms</span>`;
    fb.per_subject.forEach((s) => {
      const row = document.createElement("div");
      row.className = "subj-row";
      row.innerHTML = `
        <div class="subj-id">${s.subject}</div>
        <div class="dual-bars">
          <div class="bar-track"><div class="bar-fill bar-mr" style="width:0%"></div></div>
        </div>
        <div class="subj-vals">
          <span style="color:var(--lime);">${s.test_acc.toFixed(2)}%</span>
          <span style="color:var(--lichen);">AUC ${(s.macro_auc || 0).toFixed(3)}</span>
        </div>
      `;
      chartBox.appendChild(row);
      requestAnimationFrame(() => {
        row.querySelector(".bar-mr").style.width = `${s.test_acc}%`;
      });
    });

    rightHead.textContent = "FBCSP + Shrinkage LDA Summary";
    rightSub.textContent = "Euclidean-aligned, zero-leakage trial-grouped CV.";
    cmBox.innerHTML = `
      <div class="metrics-4" style="grid-template-columns:repeat(2,1fr);">
        <div class="mini-stat"><div class="val">${fb.mean_train_acc.toFixed(2)}%</div><div class="lbl">Mean Train</div></div>
        <div class="mini-stat"><div class="val" style="color:var(--lime);">${fb.mean_test_acc.toFixed(2)}%</div><div class="lbl">Mean Test</div></div>
        <div class="mini-stat"><div class="val">${fb.best_subject.subject} (${fb.best_subject.test_acc.toFixed(1)}%)</div><div class="lbl">Peak Subject</div></div>
        <div class="mini-stat"><div class="val">${fb.mean_latency_ms.toFixed(2)} ms</div><div class="lbl">CPU Latency</div></div>
      </div>
    `;
    clsBox.innerHTML = `<p class="mono" style="font-size:13px; color:var(--lichen); margin:12px 0 0;">Outperforms MiniRocket 10-Fold CV (${benchmarksData.minirocket_10fold.mean_test_acc.toFixed(2)}%) and CNN-LSTM (${benchmarksData.cnn_lstm_80_20.mean_test_acc.toFixed(2)}%).</p>`;
  } else if (tab === "5finger") {
    const f5 = benchmarksData.cnn_transformer_5f;
    heading.textContent = "Novelty: 5-Finger CNN + Transformer (Kaya 2018 .MAT)";
    legend.innerHTML = `<span style="color:#cef79e;">&#9632; Mean 5-Fold CV: ${f5.mean_test_acc.toFixed(2)}% (vs 20% Chance) · Peak: ${f5.best_subject.test_acc.toFixed(2)}%</span>`;
    f5.per_subject.slice(0, 12).forEach((s) => {
      const row = document.createElement("div");
      row.className = "subj-row";
      row.innerHTML = `
        <div class="subj-id" style="width:130px; font-size:11px;">${s.subject}</div>
        <div class="dual-bars">
          <div class="bar-track"><div class="bar-fill bar-mr" style="width:0%"></div></div>
        </div>
        <div class="subj-vals">
          <span style="color:var(--lime);">${s.test_acc.toFixed(1)}%</span>
          <span style="color:var(--lichen);">F1 ${s.macro_f1.toFixed(1)}%</span>
        </div>
      `;
      chartBox.appendChild(row);
      requestAnimationFrame(() => {
        row.querySelector(".bar-mr").style.width = `${s.test_acc}%`;
      });
    });

    rightHead.textContent = "5-Finger Somatotopy Summary";
    rightSub.textContent = "Thumb, Index, Middle, Ring, Pinkie (19 Kaya .mat sessions).";
    cmBox.innerHTML = `
      <div class="metrics-4" style="grid-template-columns:repeat(2,1fr);">
        <div class="mini-stat"><div class="val">${f5.mean_train_acc.toFixed(2)}%</div><div class="lbl">Mean Train</div></div>
        <div class="mini-stat"><div class="val" style="color:var(--lime);">${f5.mean_test_acc.toFixed(2)}%</div><div class="lbl">Mean 5-Fold CV</div></div>
        <div class="mini-stat"><div class="val">${f5.best_subject.test_acc.toFixed(2)}%</div><div class="lbl">Peak Session</div></div>
        <div class="mini-stat"><div class="val">${f5.mean_latency_ms.toFixed(2)} ms</div><div class="lbl">CPU Latency</div></div>
      </div>
    `;
    clsBox.innerHTML = `<p class="mono" style="font-size:13px; color:var(--lichen); margin:12px 0 0;">2.54x above 5-class random chance (20.0%) using Multi-Scale Conv1d + 2-Layer Transformer + 5-Shift TTA.</p>`;
  } else if (tab === "10fold") {
    heading.textContent = "10-Fold Trial-Wise CV (MiniRocket + Ridge)";
    legend.innerHTML = `<span style="color:#cef79e;">&#9632; Test: ${benchmarksData.minirocket_10fold.mean_test_acc.toFixed(2)}% (Train: ${benchmarksData.minirocket_10fold.mean_train_acc.toFixed(2)}%)</span>`;
    benchmarksData.minirocket_10fold.per_subject.forEach((s) => {
      const row = document.createElement("div");
      row.className = "subj-row";
      row.innerHTML = `
        <div class="subj-id">${s.subject}</div>
        <div class="dual-bars">
          <div class="bar-track"><div class="bar-fill bar-mr" style="width:0%"></div></div>
        </div>
        <div class="subj-vals">
          <span style="color:var(--lime);">${s.test_acc.toFixed(2)}%</span>
          <span style="color:var(--lichen);">(${s.latency_ms.toFixed(2)}ms)</span>
        </div>
      `;
      chartBox.appendChild(row);
      requestAnimationFrame(() => {
        row.querySelector(".bar-mr").style.width = `${s.test_acc}%`;
      });
    });

    rightHead.textContent = "10-Fold Confusion Matrix (900 Trials)";
    rightSub.textContent = "Out-of-fold predictions across 900 trials (81.89%).";
    renderConfusionMatrix(cmBox, benchmarksData.minirocket_10fold.confusion_matrix);
    renderPerClassReport(clsBox, benchmarksData.minirocket_10fold.per_class);
  } else if (tab === "523") {
    heading.textContent = "5:2:3 Train / Validation / Test + ROC-AUC";
    legend.innerHTML = `<span style="color:#cef79e;">&#9632; Test: ${benchmarksData.minirocket_5_2_3.mean_test_acc.toFixed(2)}% · Macro AUC: ${benchmarksData.minirocket_5_2_3.mean_auc.toFixed(3)}</span>`;
    benchmarksData.minirocket_5_2_3.per_subject.forEach((s) => {
      const row = document.createElement("div");
      row.className = "subj-row";
      row.innerHTML = `
        <div class="subj-id">${s.subject}</div>
        <div class="dual-bars">
          <div class="bar-track"><div class="bar-fill bar-mr" style="width:0%"></div></div>
        </div>
        <div class="subj-vals">
          <span style="color:var(--lime);">${s.test_acc.toFixed(2)}%</span>
          <span style="color:var(--lichen);">AUC ${s.auc.toFixed(3)}</span>
        </div>
      `;
      chartBox.appendChild(row);
      requestAnimationFrame(() => {
        row.querySelector(".bar-mr").style.width = `${s.test_acc}%`;
      });
    });

    rightHead.textContent = "5:2:3 Leakage-Free Split";
    rightSub.textContent = "50% Train / 20% Val / 30% Test per subject.";
    cmBox.innerHTML = `
      <div class="metrics-4" style="grid-template-columns:repeat(2,1fr);">
        <div class="mini-stat"><div class="val">${benchmarksData.minirocket_5_2_3.mean_train_acc.toFixed(2)}%</div><div class="lbl">Train Acc</div></div>
        <div class="mini-stat"><div class="val">${benchmarksData.minirocket_5_2_3.mean_val_acc.toFixed(2)}%</div><div class="lbl">Val Acc</div></div>
        <div class="mini-stat"><div class="val" style="color:var(--lime);">${benchmarksData.minirocket_5_2_3.mean_test_acc.toFixed(2)}%</div><div class="lbl">Test Acc</div></div>
        <div class="mini-stat"><div class="val">${benchmarksData.minirocket_5_2_3.mean_auc.toFixed(3)}</div><div class="lbl">ROC-AUC</div></div>
      </div>
    `;
    clsBox.innerHTML = `<p class="mono" style="font-size:13px; color:var(--lichen); margin:12px 0 0;">Test latency: ${benchmarksData.minirocket_5_2_3.mean_latency_ms.toFixed(2)} ms/sample</p>`;
  } else {
    heading.textContent = "All 4 Models: Architecture & Speed Matrix";
    legend.innerHTML = "";
    const mr = benchmarksData.minirocket_80_20;
    const mr10 = benchmarksData.minirocket_10fold;
    const cnn = benchmarksData.cnn_lstm_80_20;
    const fb = benchmarksData.fbcsp_lda;
    const f5 = benchmarksData.cnn_transformer_5f;
    chartBox.innerHTML = `
      <div class="table-scroll">
        <table>
          <thead><tr><th>Model</th><th>Task</th><th>Test Acc</th><th>Train Acc</th><th>Peak Subject</th><th>Latency</th></tr></thead>
          <tbody>
            <tr><td>MiniRocket + Ridge (Base)</td><td>4-Class .EDF</td><td style="color:var(--lime);">${mr.mean_test_acc.toFixed(2)}% (80/20) / ${mr10.mean_test_acc.toFixed(2)}% (10F)</td><td>${mr.mean_train_acc.toFixed(2)}%</td><td>${mr.best_subject.subject} (${mr.best_subject.test_acc.toFixed(1)}%)</td><td>${mr10.mean_latency_ms.toFixed(2)} ms</td></tr>
            <tr><td>CNN-LSTM (Base)</td><td>4-Class .EDF</td><td style="color:var(--lichen);">${cnn.mean_test_acc.toFixed(2)}%</td><td>${cnn.mean_train_acc.toFixed(2)}%</td><td>${cnn.best_subject.subject} (${cnn.best_subject.test_acc.toFixed(1)}%)</td><td>${cnn.mean_latency_ms.toFixed(2)} ms</td></tr>
            <tr><td>FBCSP + LDA (Novelty)</td><td>4-Class .EDF</td><td style="color:var(--lime);">${fb.mean_test_acc.toFixed(2)}%</td><td>${fb.mean_train_acc.toFixed(2)}%</td><td>${fb.best_subject.subject} (${fb.best_subject.test_acc.toFixed(1)}%)</td><td>${fb.mean_latency_ms.toFixed(2)} ms</td></tr>
            <tr><td>CNN + Transformer (Novelty)</td><td>5-Finger .MAT</td><td style="color:var(--lime);">${f5.mean_test_acc.toFixed(2)}% (5-Fold)</td><td>${f5.mean_train_acc.toFixed(2)}%</td><td>${f5.best_subject.test_acc.toFixed(1)}%</td><td>${f5.mean_latency_ms.toFixed(2)} ms</td></tr>
          </tbody>
        </table>
      </div>
    `;
    rightHead.textContent = "Unified Architecture";
    rightSub.textContent = "Basepaper + Novelty combined in one FastAPI prototype.";
    cmBox.innerHTML = `
      <div style="padding:20px; border-radius:12px; border:1px solid var(--graphite); background:var(--abyssal-deep);">
        <div style="font-size:32px; line-height:1.1; letter-spacing:-0.02em; color:var(--lime); margin-bottom:10px;">4 Models · 2 Modalities</div>
        <p style="margin:0; font-size:15px; color:var(--lichen);">
          Upload any PhysioNet .edf to compare MiniRocket+Ridge and FBCSP+LDA side-by-side, or upload any Kaya .mat to decode 5 fingers with CNN+Transformer.
        </p>
      </div>
    `;
    clsBox.innerHTML = "";
  }
}

function renderConfusionMatrix(container, matrix) {
  const short = ["LF", "RF", "BF", "BtF"];
  const maxVal = Math.max(...matrix.flat());
  let html = `<div class="cm-grid"><div></div>`;
  short.forEach((lbl) => (html += `<div class="cm-head">P:${lbl}</div>`));

  matrix.forEach((row, r) => {
    html += `<div class="cm-row-lbl">T:${short[r]}</div>`;
    row.forEach((val, c) => {
      const intensity = maxVal > 0 ? val / maxVal : 0;
      const bg =
        r === c
          ? `rgba(206, 247, 158, ${(0.18 + intensity * 0.72).toFixed(2)})`
          : `rgba(77, 87, 87, ${(0.12 + intensity * 0.45).toFixed(2)})`;
      const txt = r === c && intensity > 0.45 ? "#222f30" : "#ffffff";
      html += `<div class="cm-cell" style="background:${bg}; color:${txt};">${val}</div>`;
    });
  });
  html += `</div>`;
  container.innerHTML = html;
}

function renderPerClassReport(container, perClass) {
  if (!perClass) {
    container.innerHTML = "";
    return;
  }
  let html = `<div style="display:flex; flex-direction:column; gap:6px;">`;
  CLASS_NAMES.forEach((cls) => {
    const m = perClass[cls];
    if (!m) return;
    html += `
      <div style="display:flex; justify-content:space-between; align-items:center; font-size:13px; padding:8px 10px; border-radius:8px; border:1px solid var(--graphite); background:var(--abyssal-deep);">
        <span style="color:var(--paper);">${cls}</span>
        <span class="mono" style="font-size:12px; color:var(--lichen);">P ${(m.precision * 100).toFixed(1)}% · R ${(m.recall * 100).toFixed(1)}% · F1 ${(m.f1 * 100).toFixed(1)}%</span>
      </div>
    `;
  });
  html += `</div>`;
  container.innerHTML = html;
}

/* ---------------- 03/04 Live Brain Stimulation & Motor Execution Demo ---------------- */
const SIM_PROFILES = {
  "Left Fist": {
    hotspots: ["C4", "Fc4", "Cp4"],
    limbs: ["limbLeftHand"],
    finger: null,
    desc: "Right Primary Motor Cortex (C4 / Fc4) contralateral μ/β desynchronization → Left Hand execution.",
  },
  "Right Fist": {
    hotspots: ["C3", "Fc3", "Cp3"],
    limbs: ["limbRightHand"],
    finger: null,
    desc: "Left Primary Motor Cortex (C3 / Fc3) contralateral μ/β desynchronization → Right Hand execution.",
  },
  "Both Fists": {
    hotspots: ["C3", "C4", "Fcz", "Fc3", "Fc4"],
    limbs: ["limbLeftHand", "limbRightHand"],
    finger: null,
    desc: "Bilateral Sensorimotor Cortex (C3 + C4 + SMA Fcz) synchronization → Both Hands execution.",
  },
  "Both Feet": {
    hotspots: ["Cz", "Fcz", "Cpz", "C1", "C2"],
    limbs: ["limbBothFeet"],
    finger: null,
    desc: "Midline Longitudinal Fissure (Cz / Fcz / Cpz) foot motor area stimulation → Both Feet execution.",
  },
  Thumb: {
    hotspots: ["C3", "Fc3", "C5"],
    limbs: ["limbRightHand"],
    finger: "Thumb",
    desc: "Lateral Hand Knob (C3 / C5) fine somatotopy stimulation → Thumb flexion.",
  },
  Index: {
    hotspots: ["C3", "Fc3", "Cp3"],
    limbs: ["limbRightHand"],
    finger: "Index",
    desc: "Primary Hand M1 (C3 / Fc3) somatotopy stimulation → Index finger flexion.",
  },
  Middle: {
    hotspots: ["C3", "C1", "Cp3"],
    limbs: ["limbRightHand"],
    finger: "Middle",
    desc: "Central Hand M1 (C3 / C1) somatotopy stimulation → Middle finger flexion.",
  },
  Ring: {
    hotspots: ["C3", "Fc1", "Cp1"],
    limbs: ["limbRightHand"],
    finger: "Ring",
    desc: "Medial Hand M1 (C3 / Fc1) somatotopy stimulation → Ring finger flexion.",
  },
  Pinkie: {
    hotspots: ["C3", "C1", "Fc1"],
    limbs: ["limbRightHand"],
    finger: "Pinkie",
    desc: "Upper-Medial Hand M1 (C3 / C1) somatotopy stimulation → Pinkie flexion.",
  },
};

const DEFAULT_DEMO_SEQUENCE = [
  { trial_index: 1, predicted_class: "Left Fist", true_class: "Left Fist", confidence_pct: 94.2 },
  { trial_index: 2, predicted_class: "Right Fist", true_class: "Right Fist", confidence_pct: 91.8 },
  { trial_index: 3, predicted_class: "Both Fists", true_class: "Both Fists", confidence_pct: 88.5 },
  { trial_index: 4, predicted_class: "Both Feet", true_class: "Both Feet", confidence_pct: 92.1 },
  { trial_index: 5, predicted_class: "Thumb", true_class: "Thumb", confidence_pct: 78.4 },
  { trial_index: 6, predicted_class: "Index", true_class: "Index", confidence_pct: 74.9 },
  { trial_index: 7, predicted_class: "Middle", true_class: "Middle", confidence_pct: 71.2 },
  { trial_index: 8, predicted_class: "Ring", true_class: "Ring", confidence_pct: 69.8 },
  { trial_index: 9, predicted_class: "Pinkie", true_class: "Pinkie", confidence_pct: 72.5 },
];

let simQueue = [...DEFAULT_DEMO_SEQUENCE];
let simSourceLabel = "DEMO STREAM";
let simIdx = 0;
let simPlaying = true;
let simTimer = null;

function initLiveStimulationDemo() {
  const elLayer = document.getElementById("simElectrodeLayer");
  if (!elLayer) return;
  elLayer.innerHTML = "";

  MOTOR_ELECTRODES.forEach((el) => {
    const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
    g.setAttribute("class", "electrode-node");
    g.setAttribute("data-sim-ch", el.name);

    const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    circle.setAttribute("cx", el.x);
    circle.setAttribute("cy", el.y);
    circle.setAttribute("r", "12");
    circle.setAttribute("fill", "#222f30");
    circle.setAttribute("stroke", "#c9cbbe");
    circle.setAttribute("stroke-width", "1.1");

    const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
    text.setAttribute("x", el.x);
    text.setAttribute("y", el.y + 3.5);
    text.setAttribute("text-anchor", "middle");
    text.setAttribute("fill", "#ffffff");
    text.setAttribute("font-size", "9");
    text.setAttribute("font-family", "Roboto Mono, monospace");
    text.textContent = el.name;

    g.appendChild(circle);
    g.appendChild(text);
    elLayer.appendChild(g);
  });

  document.getElementById("simPlayPauseBtn")?.addEventListener("click", () => {
    simPlaying = !simPlaying;
    document.getElementById("simPlayPauseBtn").textContent = simPlaying ? "Pause Demo" : "Play Demo";
    if (simPlaying) startSimLoop();
    else clearInterval(simTimer);
  });

  document.getElementById("simPrevBtn")?.addEventListener("click", () => {
    simIdx = (simIdx - 1 + simQueue.length) % simQueue.length;
    renderSimFrame(simQueue[simIdx]);
  });

  document.getElementById("simNextBtn")?.addEventListener("click", () => {
    simIdx = (simIdx + 1) % simQueue.length;
    renderSimFrame(simQueue[simIdx]);
  });

  document.querySelectorAll("#simTriggerPills button").forEach((btn) => {
    btn.onclick = () => {
      const cls = btn.dataset.sim;
      triggerSimulationForTrial({
        trial_index: 1,
        predicted_class: cls,
        true_class: cls,
        confidence_pct: 95.0,
      });
    };
  });

  renderSimFrame(simQueue[0]);
  startSimLoop();
}

function startSimLoop() {
  clearInterval(simTimer);
  simTimer = setInterval(() => {
    if (!simPlaying || !simQueue.length) return;
    simIdx = (simIdx + 1) % simQueue.length;
    renderSimFrame(simQueue[simIdx]);
  }, 1500);
}

function syncSimulationWithTrials(trials, filename = "UPLOADED") {
  if (!trials || !trials.length) return;
  simQueue = trials;
  simSourceLabel = filename;
  simIdx = 0;
  renderSimFrame(simQueue[0]);
}

function triggerSimulationForTrial(trial) {
  if (!trial) return;
  renderSimFrame(trial);
}

function renderSimFrame(trial) {
  if (!trial) return;
  const cls = trial.predicted_class || "Left Fist";
  const profile = SIM_PROFILES[cls] || SIM_PROFILES["Left Fist"];

  const badge = document.getElementById("simActiveBadge");
  if (badge) badge.textContent = cls.toUpperCase();

  const counter = document.getElementById("simTrialCounter");
  if (counter) counter.textContent = `${simSourceLabel} · TRIAL #${trial.trial_index} (${simIdx + 1}/${simQueue.length})`;

  const confBadge = document.getElementById("simConfBadge");
  if (confBadge) confBadge.textContent = `CONF: ${(trial.confidence_pct ?? 0).toFixed(1)}%`;

  const desc = document.getElementById("simCortexDesc");
  if (desc) desc.textContent = profile.desc;

  // Update trigger pills
  document.querySelectorAll("#simTriggerPills button").forEach((b) => {
    b.classList.toggle("active", b.dataset.sim === cls);
  });

  // Update Brain Stimulation Electrodes + Pulse Rings
  const pulseLayer = document.getElementById("simPulseLayer");
  if (pulseLayer) pulseLayer.innerHTML = "";
  document.querySelectorAll("#simElectrodeLayer .electrode-node").forEach((g) => {
    const ch = g.getAttribute("data-sim-ch");
    const circle = g.querySelector("circle");
    const text = g.querySelector("text");
    const active = profile.hotspots.includes(ch);
    circle.setAttribute("r", active ? "15.5" : "11.5");
    circle.setAttribute("fill", active ? "#cef79e" : "#222f30");
    circle.setAttribute("stroke", active ? "#cef79e" : "#687373");
    text.setAttribute("fill", active ? "#222f30" : "#ffffff");
    if (active && pulseLayer) {
      const ring = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      ring.setAttribute("cx", circle.getAttribute("cx"));
      ring.setAttribute("cy", circle.getAttribute("cy"));
      ring.setAttribute("r", "16");
      ring.setAttribute("class", "ch-pulse-ring");
      pulseLayer.appendChild(ring);
    }
  });

  // Update Graphical Limbs (Left Hand, Right Hand, Both Feet)
  ["limbLeftHand", "limbRightHand", "limbBothFeet"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.classList.toggle("active", profile.limbs.includes(id));
  });

  // Update 5-Finger Somatotopy Pills
  document.querySelectorAll("#simFingerStrip .sim-finger-pill").forEach((p) => {
    p.classList.toggle("active", profile.finger === p.dataset.finger);
  });

  const readoutMeta = document.getElementById("simReadoutMeta");
  const readoutText = document.getElementById("simReadoutText");
  if (readoutMeta) {
    readoutMeta.textContent = `TRIAL #${trial.trial_index} · GROUND TRUTH: ${trial.true_class || "Unknown"} · CONF: ${(trial.confidence_pct ?? 0).toFixed(1)}%`;
  }
  if (readoutText) {
    readoutText.innerHTML = `Stimulating <strong>${cls}</strong> via <strong>${profile.hotspots.join(", ")}</strong>`;
  }
}

/* ---------------- Boot ---------------- */
initBrainSignalModel();
initLiveStimulationDemo();
initDashboard();
