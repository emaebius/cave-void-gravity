// app.js
// ---------------------------------------------------------------------------
// User interface only. All physics lives in the Python package (gravsim/),
// which runs inside worker.js. This file:
//   1. keeps the list of caves and the slider values,
//   2. sends parameters to the worker and receives results,
//   3. draws the results with Plotly,
//   4. lets the user draw polygon-shaped caves by clicking the cross-section.
// ---------------------------------------------------------------------------

// ----- State ---------------------------------------------------------------
const state = {
  caves: [{ type: "circle", x: 0, z: 30, r: 8 }], // start with one cave
  selected: 0,         // index of the cave the sliders edit
  drawing: false,      // true while the user is clicking polygon points
  drawPoints: [],      // polygon vertices collected so far, [x, z] in m
  busy: false,         // a solve is running in the worker
  pending: false,      // parameters changed while busy, run again when done
  runId: 0,
  last: null,          // last result from Python
};

const $ = (id) => document.getElementById(id);

// ----- Worker --------------------------------------------------------------
const worker = new Worker("worker.js");

function setStatus(text, kind) {
  const el = $("status");
  el.textContent = text;
  el.className = "status " + kind;
}

worker.onmessage = (e) => {
  const msg = e.data;
  if (msg.type === "status") setStatus(msg.text, "loading");
  if (msg.type === "ready") {
    $("versions").textContent =
      `Python in the browser: Pyodide ${msg.versions.pyodide}, numpy ${msg.versions.numpy}, scipy ${msg.versions.scipy}`;
    setStatus("Ready", "ready");
  }
  if (msg.type === "result") {
    state.busy = false;
    state.last = msg.result;
    const r = msg.result;
    setStatus(`Solved ${r.n_unknowns.toLocaleString()} unknowns in ${(r.total_seconds).toFixed(2)} s`, "ready");
    drawAll(r);
    if (state.pending) { state.pending = false; run(); }
  }
  if (msg.type === "error") {
    state.busy = false;
    setStatus("Error (see console)", "error");
    console.error(msg.message);
  }
};

// ----- Collect parameters from the controls ---------------------------------
function readParams() {
  return {
    rho_rock: +$("rho_rock").value,
    fill: $("fill").value,
    caves: state.caves,
    station_spacing: +$("station_spacing").value,
    profile_length: +$("profile_length").value,
    noise_ugal: +$("noise_ugal").value,
    dx: +$("dx").value,
    bc: $("bc").value,
    topo: $("topo_type").value === "flat"
      ? { type: "flat" }
      : { type: $("topo_type").value, height: +$("topo_height").value, width: +$("topo_width").value, x0: 0 },
    invert: $("invert").checked,
  };
}

function run() {
  if (state.caves.length === 0) { setStatus("Add a cave first", "error"); return; }
  if (state.busy) { state.pending = true; return; }   // queue the newest request
  state.busy = true;
  setStatus("Solving...", "busy");
  worker.postMessage({ type: "run", id: ++state.runId, params: readParams() });
}

// Re-run shortly after the user stops moving a slider
let timer = null;
function scheduleRun() {
  if (!$("auto_run").checked) return;
  clearTimeout(timer);
  timer = setTimeout(run, 250);
}

// ----- Cave helpers ---------------------------------------------------------
function centroid(cave) {
  if (cave.type === "circle") return [cave.x, cave.z];
  // Simple vertex average is enough for moving a polygon around
  const n = cave.points.length;
  return [cave.points.reduce((s, p) => s + p[0], 0) / n,
          cave.points.reduce((s, p) => s + p[1], 0) / n];
}

// Outline of a cave as arrays for plotting
function outline(cave) {
  if (cave.type === "circle") {
    const t = [...Array(61).keys()].map((i) => (2 * Math.PI * i) / 60);
    return { x: t.map((a) => cave.x + cave.r * Math.cos(a)), z: t.map((a) => cave.z + cave.r * Math.sin(a)) };
  }
  const pts = [...cave.points, cave.points[0]];
  return { x: pts.map((p) => p[0]), z: pts.map((p) => p[1]) };
}

function refreshCaveList() {
  const sel = $("cave_select");
  sel.innerHTML = "";
  state.caves.forEach((c, i) => {
    const o = document.createElement("option");
    o.value = i;
    o.textContent = c.type === "circle" ? `Cave ${i + 1}: circle` : `Cave ${i + 1}: polygon (${c.points.length} pts)`;
    sel.appendChild(o);
  });
  sel.value = state.selected;
  syncSlidersToCave();
}

// Put the selected cave's values on the sliders
function syncSlidersToCave() {
  const c = state.caves[state.selected];
  if (!c) return;
  const [cx, cz] = centroid(c);
  $("cave_x").value = cx;
  $("cave_z").value = cz;
  const isCircle = c.type === "circle";
  $("cave_r").disabled = !isCircle;
  $("cave_r_label").classList.toggle("disabled", !isCircle);
  if (isCircle) $("cave_r").value = c.r;
  updateLabels();
}

// Apply slider changes to the selected cave
function sliderToCave() {
  const c = state.caves[state.selected];
  if (!c) return;
  const nx = +$("cave_x").value, nz = +$("cave_z").value;
  if (c.type === "circle") {
    c.x = nx; c.z = nz; c.r = +$("cave_r").value;
  } else {
    // Shift every vertex so the centroid lands on the slider position
    const [cx, cz] = centroid(c);
    c.points = c.points.map((p) => [p[0] + nx - cx, p[1] + nz - cz]);
  }
}

// ----- Polygon drawing -----------------------------------------------------
function startDrawing() {
  state.drawing = true;
  state.drawPoints = [];
  $("draw_poly").textContent = "✔ Finish polygon";
  $("draw_poly").classList.add("active");
  $("draw_hint").classList.remove("hidden");
}

function stopDrawing(keep) {
  if (keep && state.drawPoints.length >= 3) {
    state.caves.push({ type: "polygon", points: state.drawPoints });
    state.selected = state.caves.length - 1;
  }
  state.drawing = false;
  state.drawPoints = [];
  $("draw_poly").textContent = "✎ Draw polygon";
  $("draw_poly").classList.remove("active");
  $("draw_hint").classList.add("hidden");
  refreshCaveList();
  if (state.last) drawModel(state.last);
  if (keep) run();
}

// ----- Plotting --------------------------------------------------------------
const AXIS = { gridcolor: "#eee", zeroline: false };
const BLUE = "#2f6fb0", ORANGE = "#d9822b", DARK = "#1f2a2e";

function drawAll(r) {
  drawSummary(r);
  drawModel(r);
  drawProfile(r);
  drawDetect(r);
  drawMisfit(r);
}

function card(label, value, cls = "") {
  return `<div class="card ${cls}"><div class="k">${label}</div><div class="v">${value}</div></div>`;
}

function drawSummary(r) {
  const p = r.params;
  let html =
    card("Peak cave anomaly", `${r.peak_void_ugal.toFixed(1)} µGal`) +
    card("Noise σ", `${p.noise_ugal.toFixed(1)} µGal`) +
    card("Signal / noise", isFinite(r.snr) && r.snr !== null ? r.snr.toFixed(1) : "∞") +
    card("Detectable (peak ≥ 3σ)?", r.detectable ? "Yes" : "No", r.detectable ? "good" : "bad");
  if (p.topo.type !== "flat") html += card("Peak terrain effect", `${r.peak_terrain_ugal.toFixed(0)} µGal`);
  if (r.inversion) {
    const inv = r.inversion;
    html += card("Inverted cylinder",
      `x₀ ${inv.x0.toFixed(1)} m · z₀ ${inv.z0.toFixed(1)} m · R ${inv.R.toFixed(1)} m`);
  }
  html += card("Grid", `${r.grid_shape[1]} × ${r.grid_shape[0]} nodes`);
  $("summary").innerHTML = html;
}

function drawModel(r) {
  // Which field to show in the background
  const view = $("field_view").value;
  let field, title, colorscale, zmax;
  if (view === "density") {
    field = r.drho_total; title = "Δρ (kg/m³)"; colorscale = "RdBu"; zmax = r.params.rho_rock;
  } else {
    field = view === "gz_void" ? r.gz_void_field_ugal : r.gz_total_field_ugal;
    title = "g_z (µGal)"; colorscale = "RdBu";
    // Largest |value| (a loop instead of Math.max(...) so big grids are safe)
    zmax = field.flat().reduce((m, v) => (v === null ? m : Math.max(m, Math.abs(v))), 0);
  }

  const traces = [
    { type: "heatmap", x: r.x, y: r.z, z: field, colorscale, zmid: 0, zmin: -zmax, zmax,
      colorbar: { title: { text: title, side: "right" }, len: 0.9 },
      hovertemplate: "x %{x} m<br>z %{y} m<br>%{z:.1f}<extra></extra>" },
    { x: r.x, y: r.surface_z, mode: "lines", line: { color: DARK, width: 2 }, name: "Ground surface" },
    { x: r.stations_x, y: r.stations_z, mode: "markers", name: "Gravity stations",
      marker: { symbol: "x-thin", size: 9, line: { width: 2, color: DARK } } },
  ];
  // True cave outlines (from the current state, so they move instantly)
  state.caves.forEach((c, i) => {
    const o = outline(c);
    traces.push({ x: o.x, y: o.z, mode: "lines", name: `Cave ${i + 1}`, showlegend: i === 0,
      legendgroup: "caves", line: { color: i === state.selected ? ORANGE : DARK, width: 2 } });
  });
  // Inverted cylinder, dashed
  if (r.inversion) {
    const o = outline({ type: "circle", x: r.inversion.x0, z: r.inversion.z0, r: r.inversion.R });
    traces.push({ x: o.x, y: o.z, mode: "lines", name: "Inverted cylinder",
      line: { color: BLUE, width: 2, dash: "dash" } });
  }
  // Polygon being drawn
  if (state.drawing && state.drawPoints.length) {
    traces.push({ x: state.drawPoints.map((p) => p[0]), y: state.drawPoints.map((p) => p[1]),
      mode: "lines+markers", name: "New polygon", line: { color: ORANGE, dash: "dot" } });
  }

  const layout = {
    title: { text: "Cross-section (cave passages run into the screen)", font: { size: 15 } },
    margin: { l: 60, r: 20, t: 40, b: 50 }, height: 420,
    xaxis: { ...AXIS, title: "Distance along profile x (m)", range: [r.x[0], r.x[r.x.length - 1]] },
    yaxis: { ...AXIS, title: "Depth z (m)", autorange: "reversed", scaleanchor: "x", scaleratio: 1 },
    legend: { orientation: "h", y: -0.2 },
  };
  Plotly.react("model_plot", traces, layout, { responsive: true });
}

function drawProfile(r) {
  const p = r.params;
  const sig3 = 3 * p.noise_ugal;
  const xs = r.stations_x;
  const traces = [
    { x: xs, y: r.g_void_ugal, mode: "lines", name: "Cave anomaly (FD solution, no noise)",
      line: { color: DARK, width: 2 } },
    { x: xs, y: r.g_corrected_ugal, mode: "markers", name: "Terrain-corrected data (with noise)",
      marker: { color: ORANGE, size: 7 } },
  ];
  if (sig3 > 0) {
    // Shaded ±3σ band: anything inside it is hard to tell from noise
    traces.push({ x: [xs[0], xs[xs.length - 1], xs[xs.length - 1], xs[0]], y: [sig3, sig3, -sig3, -sig3],
      fill: "toself", fillcolor: "rgba(120,120,120,0.15)", line: { width: 0 }, name: "±3σ noise band",
      hoverinfo: "skip" });
  }
  if (r.inversion) {
    traces.push({ x: xs, y: r.inversion.g_fit_ugal, mode: "lines", name: "Inverted cylinder fit",
      line: { color: BLUE, dash: "dash", width: 2 } });
  }
  const layout = {
    title: { text: "Gravity profile at the surface stations", font: { size: 15 } },
    margin: { l: 60, r: 60, t: 40, b: 50 }, height: 380,
    xaxis: { ...AXIS, title: "Distance along profile x (m)" },
    yaxis: { ...AXIS, title: "Vertical gravity anomaly g_z (µGal)" },
    legend: { orientation: "h", y: -0.25 },
  };
  if (p.topo.type !== "flat") {
    // Raw observations including terrain are much bigger, so give them their own axis
    traces.push({ x: xs, y: r.g_observed_ugal, mode: "lines+markers", yaxis: "y2",
      name: "Raw observed (cave + terrain), right axis", line: { color: "#8a8a8a" }, marker: { size: 4 } });
    layout.yaxis2 = { title: "Raw observed g_z (µGal)", overlaying: "y", side: "right", showgrid: false };
  }
  Plotly.react("profile_plot", traces, layout, { responsive: true });
}

function drawDetect(r) {
  const p = r.params;
  // log10 of the peak anomaly so small and large targets both show up
  const logPeak = r.detect_peak_ugal.map((row) => row.map((v) => (v && v > 0 ? Math.log10(v) : null)));
  const traces = [
    { type: "contour", x: r.detect_radii, y: r.detect_depths, z: logPeak, colorscale: "Viridis",
      contours: { coloring: "heatmap", showlines: false },
      colorbar: { title: { text: "log₁₀ peak (µGal)", side: "right" } },
      hovertemplate: "R %{x:.1f} m<br>depth %{y:.0f} m<br>log₁₀ peak %{z:.2f}<extra></extra>" },
    { x: r.caves_summary.map((c) => c.r_equiv), y: r.caves_summary.map((c) => c.z), mode: "markers+text",
      text: r.caves_summary.map((c, i) => `Cave ${i + 1}`), textposition: "top center",
      marker: { color: ORANGE, size: 11, line: { color: DARK, width: 1 } }, name: "Your caves" },
  ];
  if (p.noise_ugal > 0) {
    const t = Math.log10(3 * p.noise_ugal);
    traces.push({ type: "contour", x: r.detect_radii, y: r.detect_depths, z: logPeak, showscale: false,
      contours: { coloring: "none", start: t, end: t, size: 1, showlabels: false },
      line: { color: "white", width: 3, dash: "dash" }, name: `3σ = ${(3 * p.noise_ugal).toFixed(0)} µGal`,
      showlegend: true, hoverinfo: "skip" });
  }
  const layout = {
    title: { text: "Detectability (analytic cylinder peak)", font: { size: 15 } },
    margin: { l: 60, r: 20, t: 40, b: 50 }, height: 380,
    xaxis: { title: "Cave radius R (m)" },
    yaxis: { title: "Depth to center (m)", autorange: "reversed" },
    legend: { orientation: "h", y: -0.25 },
    annotations: [{ text: "Above (shallower than) the dashed line: peak ≥ 3σ", x: 0.02, y: 0.98,
      xref: "paper", yref: "paper", showarrow: false, font: { color: "white", size: 11 }, xanchor: "left" }],
  };
  Plotly.react("detect_plot", traces, layout, { responsive: true });
}

function drawMisfit(r) {
  if (!r.inversion) {
    Plotly.react("misfit_plot", [], {
      height: 380, xaxis: { visible: false }, yaxis: { visible: false },
      annotations: [{ text: "Turn on the inversion to see the misfit surface", showarrow: false, font: { size: 14 } }],
    });
    return;
  }
  const inv = r.inversion;
  const traces = [
    { type: "heatmap", x: inv.x0_grid, y: inv.z0_grid, z: inv.rms_map_ugal, colorscale: "Cividis", reversescale: true,
      colorbar: { title: { text: "RMS misfit (µGal)", side: "right" } },
      hovertemplate: "x₀ %{x:.1f} m<br>z₀ %{y:.1f} m<br>misfit %{z:.2f} µGal<extra></extra>" },
    { x: [inv.x0], y: [inv.z0], mode: "markers", name: "Best fit",
      marker: { symbol: "star", size: 14, color: ORANGE, line: { color: DARK, width: 1 } } },
  ];
  const layout = {
    title: { text: "Inversion misfit (grid search)", font: { size: 15 } },
    margin: { l: 60, r: 20, t: 40, b: 50 }, height: 380,
    xaxis: { title: "Cylinder position x₀ (m)" },
    yaxis: { title: "Cylinder depth z₀ (m)", autorange: "reversed" },
    legend: { orientation: "h", y: -0.25 },
  };
  Plotly.react("misfit_plot", traces, layout, { responsive: true });
}

// ----- Wire up the controls ---------------------------------------------------
const LABELED = ["rho_rock", "station_spacing", "profile_length", "noise_ugal",
                 "topo_height", "topo_width", "cave_x", "cave_z", "cave_r"];

function updateLabels() {
  LABELED.forEach((id) => { $(id + "_val").textContent = $(id).value; });
  const flat = $("topo_type").value === "flat";
  $("topo_height").disabled = $("topo_width").disabled = flat;
}

// Simple parameters: update label and re-run
["rho_rock", "station_spacing", "profile_length", "noise_ugal", "topo_height", "topo_width"]
  .forEach((id) => $(id).addEventListener("input", () => { updateLabels(); scheduleRun(); }));
["fill", "dx", "bc", "topo_type", "invert"]
  .forEach((id) => $(id).addEventListener("change", () => { updateLabels(); scheduleRun(); }));

// Cave sliders edit the selected cave
["cave_x", "cave_z", "cave_r"].forEach((id) => $(id).addEventListener("input", () => {
  sliderToCave(); updateLabels();
  if (state.last) drawModel(state.last);  // move the outline right away
  scheduleRun();
}));

$("field_view").addEventListener("change", () => state.last && drawModel(state.last));
$("cave_select").addEventListener("change", (e) => {
  state.selected = +e.target.value; syncSlidersToCave(); if (state.last) drawModel(state.last);
});
$("add_circle").addEventListener("click", () => {
  // Place each new cave beside the earlier ones instead of on top of them
  const offsets = [60, -60, 120, -120];
  state.caves.push({ type: "circle", x: offsets[(state.caves.length - 1 + 4) % 4], z: 40, r: 6 });
  state.selected = state.caves.length - 1;
  refreshCaveList(); run();
});
$("delete_cave").addEventListener("click", () => {
  if (!state.caves.length) return;
  state.caves.splice(state.selected, 1);
  state.selected = Math.max(0, state.selected - 1);
  refreshCaveList(); run();
});
$("draw_poly").addEventListener("click", () => (state.drawing ? stopDrawing(true) : startDrawing()));
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && state.drawing) stopDrawing(false); });
$("run").addEventListener("click", run);

// Clicking the cross-section adds a polygon vertex while drawing
function attachClickHandler() {
  $("model_plot").on("plotly_click", (ev) => {
    if (!state.drawing || !ev.points.length) return;
    const pt = ev.points[0];
    state.drawPoints.push([+pt.x, +pt.y]);
    drawModel(state.last);
  });
}

// ----- Start ----------------------------------------------------------------
refreshCaveList();
updateLabels();
// Draw an empty cross-section so the click handler has a plot to attach to
Plotly.newPlot("model_plot", [], { height: 420, title: "Loading Python..." }, { responsive: true })
  .then(attachClickHandler);
run();   // queued in the worker until Pyodide is ready
