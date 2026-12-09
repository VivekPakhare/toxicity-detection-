"""Compatibility entry point for the current model compatibility checker.

Use ``python -m src.train.check_models``. This module name is retained for old
invocations; checks now use the canonical registry in ``configs/models.yaml``.
"""

import sys

from src.train.check_models import main as check_models_main


def main() -> None:
    # Preserve the old config-only intent: the new checker only downloads model
    # weights when --load-weights is explicitly supplied.
    if "--config-only" in sys.argv:
        sys.argv.remove("--config-only")
    elif "--load-weights" not in sys.argv:
        sys.argv.append("--load-weights")
    check_models_main()


if __name__ == "__main__":
    main()
