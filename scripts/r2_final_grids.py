"""Part 4's final grids, for the later R2 parts (5.1, 5.2, 5.4).

The grid-edge rule ran once, in Part 4. Later parts read the grids it ended
with from Part 4's run_config.json and pass them to get_algorithms(grids=...)
unchanged, without applying the rule again.
"""

import hashlib
import json
from pathlib import Path

PART4_DIR = Path("runs/r2_part4")


def load_final_grids(part4_dir=PART4_DIR):
    """(grids, source): the final grids, and where they came from."""
    path = Path(part4_dir) / "run_config.json"
    rc = json.loads(path.read_text())
    assert "MOCK" not in rc["purpose"], f"{path} is from a mock run"
    assert rc["git"]["dirty"] is False, f"{path}: Part 4 did not run from a clean tree"
    # JSON turned tuples (MLP hidden_layer_sizes) into lists; restore them
    grids = {name: {param: [tuple(v) if isinstance(v, list) else v for v in values]
                    for param, values in space.items()}
             for name, space in rc["final_grids"].items()}
    source = {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "part4_commit": rc["git"]["commit"]}
    return grids, source
