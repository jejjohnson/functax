"""Shared pytest configuration.

The oracle comparisons run in float64, so JAX's 64-bit mode is enabled for the
whole suite, and jaxtyping checks every annotated array at runtime through its
import hook (`python-style`). The guard keeps the suite importable in a
NumPy-only install, where only the JAX-free modules can be tested.
"""

from __future__ import annotations


try:
    import jax
    from jaxtyping import install_import_hook
except ImportError:  # pragma: no cover - exercised only in a NumPy-only install
    pass
else:
    jax.config.update("jax_enable_x64", True)
    # Installed before pytest imports functax for doctest collection, so every
    # functax module imported afterwards is checked with beartype.
    install_import_hook("functax", "beartype.beartype")


# The unit tier is every test without a tier marker (see "Test tiers" in
# AGENTS.md). The folders mirror the package layout and say where a test goes:
#
# - tests/fast/ and tests/slow/ hold unit tests, and a test over 5 s takes
#   ``@pytest.mark.slow`` where it is;
# - tests/integration/ -> ``integration``: subprocesses, other libraries'
#   pinned outputs, workflows, the built site. Every module there carries
#   ``pytestmark = pytest.mark.integration``.
#
# A doctest in src/functax is a unit test, unless its name is in SLOW_DOCTESTS,
# which makes it ``slow``.
TIERS = ("integration",)

# Doctests (by their pytest name, the dotted path of the documented object)
# that take over 5 s on CI. Keep the list sorted.
SLOW_DOCTESTS: frozenset[str] = frozenset()


def _tier(item) -> str | None:  # type: ignore[no-untyped-def]
    """The tier marker a collected test must carry, or None for the unit tier."""
    parts = item.path.parts
    if "tests" in parts:
        directory = parts[parts.index("tests") + 1]
        if directory in TIERS:
            return directory
        return None
    return "slow" if item.name in SLOW_DOCTESTS else None


def pytest_collection_modifyitems(config, items):  # type: ignore[no-untyped-def]
    """Mark the slow doctests, and reject a test that is out of its directory's tier."""
    import pytest

    for item in items:
        tier = _tier(item)
        if tier is None:
            continue
        if item.get_closest_marker(tier) is None and item.path.suffix == ".py":
            if "tests" not in item.path.parts:
                item.add_marker(getattr(pytest.mark, tier))
                continue
            msg = (
                f"{item.nodeid} is in tests/{tier} but is not marked {tier!r}; "
                f"add `pytestmark = pytest.mark.{tier}` to its module"
            )
            raise pytest.UsageError(msg)
