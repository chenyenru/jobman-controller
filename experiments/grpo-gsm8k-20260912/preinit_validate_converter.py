#!/usr/bin/env python3
"""Initialize ordinary multi-controller JAX before importing the validator."""

import jax


jax.distributed.initialize(initialization_timeout=300)

from absl import app  # noqa: E402
from maxtext.integration.vllm.validate_converter import main  # noqa: E402


if __name__ == "__main__":
    app.run(main)
