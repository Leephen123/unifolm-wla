"""Point restored Triton cache groups at their node-local copies."""

import json
from pathlib import Path
import sys


def relocate(directory):
    rewritten = incomplete = 0
    for group_path in Path(directory).glob("*/__grp__*.json"):
        group = json.loads(group_path.read_text())
        paths = {name: str(group_path.parent / Path(path).name)
                 for name, path in group["child_paths"].items()}
        if not all(Path(path).is_file() for path in paths.values()):
            # Failed/interrupted compilations must be regenerated locally.
            group_path.unlink()
            incomplete += 1
            continue
        group["child_paths"] = paths
        group_path.write_text(json.dumps(group))
        rewritten += 1
    print(f"Restored Triton cache: {rewritten} groups relocated, {incomplete} incomplete groups invalidated",
          flush=True)


if __name__ == "__main__":
    relocate(sys.argv[1])
