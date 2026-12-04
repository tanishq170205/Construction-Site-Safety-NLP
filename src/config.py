"""Config loading and path helpers."""
import pathlib
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load(path=None):
    p = pathlib.Path(path) if path else ROOT / "config.yaml"
    return yaml.safe_load(p.read_text())


def P(cfg, key_or_rel, *more):
    """Resolve a config key (e.g. 'work_dir') or a relative path against the repo root; create dirs for dir keys."""
    rel = cfg.get(key_or_rel, key_or_rel)
    p = ROOT / rel
    for m in more:
        p = p / m
    if key_or_rel in ("work_dir", "labels_dir", "results_dir"):
        (ROOT / rel).mkdir(parents=True, exist_ok=True)
    return p
