"""LP_heuristic macro legalizer (see legalize.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from legalize import LP_HEURISTIC, legalize, legalize_graph  # noqa: E402,F401
