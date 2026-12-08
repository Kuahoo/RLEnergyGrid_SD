#!/usr/bin/env python3
"""Deprecated: Fontana 2022 path replaced by official Challenge 2023 stack.

Redirects to ``scripts/prepare_citylearn_2023_sdge.py``.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

print(
    "DEPRECATED: use scripts/prepare_citylearn_2023_sdge.py "
    "(CityLearn==2.1b12 + Challenge 2023 dataset).",
    file=sys.stderr,
)
sys.argv[0] = str(Path(__file__).with_name("prepare_citylearn_2023_sdge.py"))
runpy.run_path(str(Path(__file__).with_name("prepare_citylearn_2023_sdge.py")), run_name="__main__")
