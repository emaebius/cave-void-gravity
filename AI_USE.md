# AI-use statement

**Tool used:** Claude (Anthropic), through claude.ai, acting as a coding agent.

**How it supported development:**

* Turned my design sketch (control sliders for density, station spacing, void size, depth,
  and grid size; a cross-section with stations; an inversion toggle; ideas for topography,
  multiple caves, and polygon drawing) into the web interface and Web Worker code.
* Drafted the Python simulation package (`gravsim/`): the 5-point Poisson solver, boundary
  conditions, density painting, interpolation, and the cylinder inversion.
* Drafted the verification notebook, the tests, the GitHub Actions workflow, and this README.

**What I checked and own:**

* The governing equation, sign conventions (depth positive down, g_z = −∂φ/∂z), and units.
* Agreement with the analytic buried-cylinder solution and the second-order convergence in
  the verification notebook.
* The boundary-condition comparison, including the result that a zero-potential edge stays
  wrong even on a larger grid.
* That the app's default case reproduces the expected example output.

**External code:** none copied. Standard libraries used: numpy, scipy (sparse matrices and
SuperLU), matplotlib (notebook figures), Pyodide (Python in the browser), and Plotly.js (web
figures). The method follows the GPGN 436/536 course modules on finite differences, linear
algebra, elliptic PDEs, interpolation, and regression.
