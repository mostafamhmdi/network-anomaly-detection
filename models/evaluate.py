"""Model evaluation entry point (starter).

Implement metric computation, curve/artifact generation, and MLflow logging here.
"""

from typing import Any


def evaluate_model(model: Any, X, y, prefix: str = "") -> dict:
    """Return classification metrics for ``model`` on ``(X, y)``."""
    raise NotImplementedError("Implement evaluation metrics and artifact logging")


if __name__ == "__main__":
    raise SystemExit("Implement evaluate_model() and a CLI entry point")
