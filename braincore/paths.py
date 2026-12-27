"""Filesystem roots shared by the workspace checkout and standalone Brain clone."""
import subprocess
from pathlib import Path


BRAIN_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = (
    BRAIN_ROOT.parents[1]
    if (BRAIN_ROOT.parents[1] / "products").is_dir()
    else BRAIN_ROOT
)
LOCAL_ROOT = WORKSPACE_ROOT / "local" / "brain"


def source_revision(root: Path = BRAIN_ROOT) -> str | None:
    """Return Git HEAD only when Git identifies this project as its root."""
    root = root.resolve()
    top = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], cwd=root,
        capture_output=True, text=True, check=False,
    )
    if top.returncode != 0 or Path(top.stdout.strip()).resolve() != root:
        return None
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root,
        capture_output=True, text=True, check=False,
    )
    return revision.stdout.strip() if revision.returncode == 0 else None
