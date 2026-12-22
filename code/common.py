"""Shared I/O and decision arithmetic; no new dependencies."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
from pathlib import Path
import hashlib, json
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
SEED = 20261212
for folder in ["data/raw", "data/processed", "outputs/tables", "outputs/figures", "outputs/logs", "reports"]:
    (ROOT / folder).mkdir(parents=True, exist_ok=True)

def save_json(path, obj):
    p = ROOT / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def cvar(values, alpha=0.9):
    """Exact empirical upper-tail mean, including fractional boundary mass."""
    a = np.sort(np.asarray(values, dtype=float))[::-1]
    assert len(a) and np.isfinite(a).all() and 0 <= alpha < 1
    mass = (1 - alpha) * len(a)
    k = int(np.floor(mass + 1e-12))
    total = a[:k].sum()
    if k < len(a):
        total += max(0, mass-k) * a[k]
    return float(total / mass)

def reserve(future_risk, forward, kappa=0.0):
    if kappa == 0:
        return np.asarray(future_risk > forward, dtype=float)
    return np.clip((np.asarray(future_risk)-forward)/kappa, 0, 1)

