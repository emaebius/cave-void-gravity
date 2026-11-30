// worker.js
// ---------------------------------------------------------------------------
// Web Worker that runs the Python simulation with Pyodide.
//
// Running Python in a worker (instead of the main page) keeps the interface
// responsive: sliders and buttons still work while a solve is in progress.
//
// Message protocol
//   page -> worker : { type: "run", id, params }
//   worker -> page : { type: "status", text }
//                    { type: "ready", versions }
//                    { type: "result", id, result }
//                    { type: "error", id, message }
// ---------------------------------------------------------------------------

// Pyodide versions to try, in order. If the first cannot be loaded from the
// CDN, the next one is used. Pyodide 0.27.x ships numpy and scipy.
const PYODIDE_VERSIONS = ["0.27.8", "0.27.7"];

// The simulation package files, copied next to this worker by the deploy
// workflow (see .github/workflows/deploy.yml).
const PY_FILES = [
  "__init__.py", "constants.py", "geometry.py", "solver.py",
  "analytic.py", "inversion.py", "detect.py", "model.py", "api.py",
];

let pyodide = null;

// Load Pyodide from the first version that works
async function loadPyodideAnyVersion() {
  for (const v of PYODIDE_VERSIONS) {
    const base = `https://cdn.jsdelivr.net/pyodide/v${v}/full/`;
    try {
      importScripts(base + "pyodide.js");
      const py = await loadPyodide({ indexURL: base });
      return { py, version: v };
    } catch (err) {
      postMessage({ type: "status", text: `Pyodide ${v} failed to load, trying next...` });
    }
  }
  throw new Error("Could not load any Pyodide version from the CDN.");
}

// One-time setup: Python runtime, numpy/scipy, and the gravsim package
async function init() {
  postMessage({ type: "status", text: "Loading Python (Pyodide)..." });
  const { py, version } = await loadPyodideAnyVersion();
  pyodide = py;

  postMessage({ type: "status", text: "Loading numpy and scipy..." });
  await pyodide.loadPackage(["numpy", "scipy"]);

  // Copy the gravsim .py files into Pyodide's virtual file system so that
  // "import gravsim" works exactly as it does on a normal computer.
  postMessage({ type: "status", text: "Loading the gravity simulation code..." });
  pyodide.FS.mkdirTree("/home/pyodide/gravsim");
  for (const name of PY_FILES) {
    const url = new URL(`gravsim/${name}`, self.location).href;
    const resp = await fetch(url, { cache: "no-cache" });
    if (!resp.ok) throw new Error(`Could not fetch ${url} (${resp.status})`);
    pyodide.FS.writeFile(`/home/pyodide/gravsim/${name}`, await resp.text());
  }
  pyodide.runPython(`
import sys
sys.path.insert(0, "/home/pyodide")
import gravsim.api as api
import numpy, scipy
versions = {"numpy": numpy.__version__, "scipy": scipy.__version__}
`);
  const versions = pyodide.globals.get("versions").toJs({ dict_converter: Object.fromEntries });
  versions.pyodide = version;
  postMessage({ type: "ready", versions });
}

const ready = init().catch((err) => {
  postMessage({ type: "error", id: null, message: String(err) });
});

// Run the model whenever the page asks
self.onmessage = async (event) => {
  const msg = event.data;
  if (msg.type !== "run") return;
  await ready;
  try {
    // Hand the parameters to Python as a JSON string, get JSON back
    pyodide.globals.set("params_json", JSON.stringify(msg.params));
    const out = pyodide.runPython("api.run_json(params_json)");
    postMessage({ type: "result", id: msg.id, result: JSON.parse(out) });
  } catch (err) {
    postMessage({ type: "error", id: msg.id, message: String(err) });
  }
};
