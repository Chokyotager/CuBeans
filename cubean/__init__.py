"""CuBean — Modular Automated GPU Kernel Evolution Suite powered by Upstream Bean."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BEAN_ROOT = REPO_ROOT / "external" / "Bean"
BEAN_SRC = BEAN_ROOT / "src"
REGISTRY_PATH = REPO_ROOT / "registry" / "kernels.json"
SPECS_DIR = REPO_ROOT / "specs"
EXPORT_DIR = REPO_ROOT / "export"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
