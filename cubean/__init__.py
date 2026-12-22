"""Internal CuBeans evolutionary search engine & GPU worker backend (used by `cubeans.evolve`)."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BEAN_ROOT = REPO_ROOT / "external" / "Bean"
BEAN_SRC = BEAN_ROOT / "src"
SPECS_DIR = REPO_ROOT / "specs"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
