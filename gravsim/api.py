"""
Bridge between the web app and the simulation.

The browser Web Worker calls run_json() with a JSON string of parameters and
gets a JSON string back. Nothing in here does physics; it only converts
numpy arrays into plain lists (rounded to keep the message small) and
replaces NaN with null so the result is valid JSON.
"""

import json

import numpy as np

from .model import run_model


def _clean(obj, digits=4):
    """Recursively turn numpy types into JSON-friendly Python values."""
    if isinstance(obj, dict):
        return {k: _clean(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v, digits) for v in obj]
    if isinstance(obj, np.ndarray):
        # Round, then swap NaN / inf for None (null in JSON)
        arr = np.round(obj.astype(float), digits)
        out = arr.tolist()
        if not np.all(np.isfinite(arr)):
            out = json.loads(json.dumps(out).replace("NaN", "null")
                             .replace("-Infinity", "null").replace("Infinity", "null"))
        return out
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return round(v, digits + 4) if np.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def run_json(params_json):
    """Run the model from a JSON string and return the result as a JSON string."""
    params = json.loads(params_json)
    result = run_model(params)
    # The density of the void alone is not needed by the app; drop it to
    # keep the message to the browser smaller.
    result.pop("drho_void", None)
    return json.dumps(_clean(result))
