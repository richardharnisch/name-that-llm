"""Run the shared Part 3 prompt builder from its original script path."""

import sys
from pathlib import Path

# The standalone exporter also runs in the root environment without installing Part 3.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm" / "src"))

from ntl_llm.prompt_variants.make_prompts import *  # noqa: E402,F403

if __name__ == "__main__":
    main()  # noqa: F405
