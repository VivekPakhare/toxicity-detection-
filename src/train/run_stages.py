"""Compatibility entry point for the current staged trainer.

Use ``python scripts/run_stage.py --stage stage1``. This module name is retained
for old invocations; the former implementation targeted the removed training API.
"""

import sys

from scripts.run_stage import main


if __name__ == "__main__":
    if "--stage" in sys.argv:
        index = sys.argv.index("--stage") + 1
        if index < len(sys.argv) and sys.argv[index] in {"1", "2", "3"}:
            sys.argv[index] = f"stage{sys.argv[index]}"
    sys.argv[:] = ["--dry_run" if arg == "--dry-run" else arg for arg in sys.argv]
    main()
