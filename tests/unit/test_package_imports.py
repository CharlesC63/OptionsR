"""Package import sanity.

Motivation: the very first commit of this repo accidentally excluded the
entire ``optionsr.data`` submodule because `.gitignore` had an unanchored
``data/`` rule that matched ``src/optionsr/data/``. The existing test
suite did not catch it because no test imports from ``optionsr.data``
directly — the data clients are only exercised via integration tests,
which skip when API keys are absent.

This test pins the public import surface. If any module listed here
vanishes (accidentally git-ignored, accidentally deleted, accidentally
renamed without updating imports), CI fails loudly on every PR.

Keep this list in sync with the module layout: every non-test ``.py``
under ``src/optionsr/`` whose name is not ``__init__`` or a ``cli``
entry point should appear here.
"""

from __future__ import annotations

import importlib

import pytest

# Public-ish modules that must always import cleanly without side effects.
# (CLIs are covered indirectly by importing their parent package; we avoid
# importing them here to keep test startup fast and to not require argparse
# state setup.)
MODULES = [
    "optionsr",
    "optionsr.config",
    "optionsr.config.secrets",
    "optionsr.config.settings",
    "optionsr.data",
    "optionsr.data.polygon",
    "optionsr.data.unusual_whales",
    "optionsr.features",
    "optionsr.features.indicators",
    "optionsr.features.pipeline",
    "optionsr.features.tuple_axes",
    "optionsr.regime",
    "optionsr.regime.baseline",
    "optionsr.risk",
    "optionsr.risk.scalar",
    "optionsr.signals",
    "optionsr.signals.spec",
    "optionsr.utils",
    "optionsr.utils.calendar",
    "optionsr.utils.logging",
]


@pytest.mark.parametrize("modname", MODULES)
def test_module_imports(modname: str) -> None:
    importlib.import_module(modname)
