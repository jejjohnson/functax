---
paths:
  - "tests/**"
  - "lean/**"
  - "conftest.py"
---

# Tests

## What enforces them

Most rules here are tests, so CI tells you when one breaks. Read a test's docstring before changing what it checks.

| Test | Enforces |
|---|---|
| `tests/fast/test_public_api.py` | `__all__` sorted, unique and importable; `SUBMODULES` and `SUBPACKAGES` are exactly the modules and packages; every module declares a sorted `__all__`; the `py.typed` marker ships; `__version__` is dotted |
| `tests/fast/test_backend.py` | `require_jax` names `functax[jax]` when any distribution of the extra is missing |
| `tests/integration/test_install.py` | The base modules never import JAX and import with JAX blocked (in a subprocess); a module that needs the extra names it |
| The `base-install` job in `environments.yml` | A fresh `pip install .` has no `jax`, and the base modules import there |
| `tests/fast/test_capabilities.py` | `docs/api/capabilities.md` is current; no name is bound to two different objects |
| `tests/fast/test_plugin_skill.py` | The plugin's shelf (`plugins/functax/tree/shelf.toml`): every public name of every public module is in exactly one entry whose file names it; the generated parts of each `SKILL.md` are current; every `functax.module.name` the plugin writes is public |
| `tests/slow/test_plugin_examples.py` | Every `python` block of the plugin runs |
| `--doctest-modules` on `src/functax` (`addopts`) | Every docstring `Examples:` block runs and prints what it says |
| `tests/fast/test_exceptions.py` | The hierarchy: every error is a `FunctaxError` and its stdlib base |
| `tests/fast/test_harness.py` | Each helper in `tests/_harness.py` passes on a correct case and fails, naming the worst index, on one perturbed by 1e-6 |
| `tests/fast/test_build_docs.py` | The two-tool docs pipeline: inventory parsing, anchor repair, link checking, the inventory port and the absolute nav URL in `docs/myst.yml`, the files copied to the site root (`ROOT_FILES`); `tests/integration/test_docs_site.py` reads a built site |
| `tests/proofs/` (tier `proof`) | Lean proofs, by [noether](https://github.com/pmocz/noether): the adjoints of stencils, plans, filters and grid transfer; what binning and restriction conserve; what the interpolation weights and the quadrature rules reproduce exactly; the limits on the slopes of PCHIP and Steffen; the raster and sphere frames; the P1 stiffness; the polynomial recurrences; the derivative identities |
| `[tool.coverage.report] fail_under = 90` | Coverage of `src/functax` in the unit tier's run in CI |
| `strict_markers = true` and the tier hook in `conftest.py` | Every module in `tests/integration` carries its `integration` marker, and a doctest in `SLOW_DOCTESTS` is marked `slow` |
| ruff (`select = E, F, I, UP, B, SIM, RUF`), ty | Lint (the whole repo, notebook code cells included), format, types on `src/functax` and `scripts` |

### Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md).

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for. The doctests in `src/functax` are unit tests, except the ones listed in `SLOW_DOCTESTS` in `conftest.py`.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s. Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(..., marks=pytest.mark.slow)`).
- **`@pytest.mark.integration`:** an end-to-end workflow, an install in a subprocess, or other libraries' pinned outputs.
- **`@pytest.mark.validation`:** compares with a reference outside the repository.
- **`proof`:** a claim in `tests/proofs/`, proved in Lean. The folder's `conftest.py` sets the marker. See "Proofs" below.

The folders mirror the package layout and say where a test goes (`tests/fast/interp/test_plan.py` and `tests/slow/interp/test_plan.py` test the same module). Both hold unit tests: a test over 5 s (`--durations`) takes `@pytest.mark.slow` where it is, and a doctest over the limit is listed in `SLOW_DOCTESTS` in `conftest.py`. A module in `tests/integration/` sets `pytestmark = pytest.mark.integration`, and `conftest.py` raises a collection error for one that does not. A new test goes to `tests/fast/` unless it is a heavier case of a module that has a file in `tests/slow/`. Modules are imported by path (`--import-mode=importlib`), so the tiers can share basenames; shared helpers live in `tests/` itself (`_harness.py`, `_paths.py`, `_geoarray_reference.py`).

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label | slow and integration too |
| Pull request that changes the source, `tests/proofs/`, `lean/` or the dependencies | the proofs whose statement changed (see "Proofs") |
| Pull request with the `ci:proof` label | every proof |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python; the proofs on one |

Coverage of the unit tier is gated by `fail_under` in `pyproject.toml`. A failure on main files an issue labelled `ci-failure`, and the next run that passes the same tests closes it. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here. The NumPy-only base install is checked by `environments.yml`.

### Which tests to run while you work

Run the tests of what you changed, not the suite. For each changed module `src/functax/_src/<area>/_x.py`, run `tests/fast/<area>/test_x.py`, `tests/slow/<area>/test_x.py` and the module's doctests (`src/functax/_src/<area>/_x.py`); add the direct consumers of a shared primitive you changed, the contract test in `tests/integration/contracts/` whose pinned behaviour you touched, and `tests/fast/test_public_api.py tests/fast/test_capabilities.py` after a public API change. `uv run poe test` is the broadest run worth doing by hand; leave the slow and integration tiers and the coverage gate to CI.

```bash
uv run pytest tests/fast/interp/test_plan.py tests/slow/interp/test_plan.py src/functax/_src/interp/_plan.py
```

### Proofs

A proof holds for every value of its arguments for which each division, logarithm and root in it is defined, where a test holds for the ones it tries. It treats numbers as exact, so it says nothing about rounding or underflow: keep the numerical test of the same property.

- `claim` in `tests/proofs/_scalars.py` proves a claim about numbers, or about arrays at the sizes that its `shapes` give (up to 5 nodes, cells or taps). It says nothing about other sizes, so keep them small and say them in the module's docstring.
- The claim traces the library's own function, with what noether 0.3.1 lacks added in `_scalars.py`: constant JAX arrays as indices, `dot_general` with batch axes, `lax.scan`, `jacfwd` and the primitives in `_MORE_PRIMITIVES`. `eqx.error_if` is dropped: assume what it checks.
- Build a plan on a grid once, at the top of the module: its indices must be numbers. The field, the residual and the weights stay symbolic. Take node spacings and targets whose weights are exact in binary (¼, ½), because an identity that holds up to rounding is false for Lean.
- Not proved: whatever goes through an FFT, a Cholesky or tridiagonal solve, a sort or a neighbour search (noether cannot trace them), `arctan2`, and the normalised spherical harmonics and Gauss–Legendre rules, whose constants are rounded roots.
- Beside each group of claims, put one that is false and must fail (`false=True`). It passes whenever Lean cannot prove it, so check with numbers that it is false.
- On a pull request, CI compares each claim's Lean statement before and after the change, which needs no Lean, and proves only the claims that differ. `uv run poe test-proofs --since origin/main` does the same locally.
- `uv run poe test-proofs` needs [elan](https://lean-lang.org/install/) and about 12 GB; the first run downloads Lean's library in about 3 minutes. `uv run poe install` installs noether, so a bare `pytest` then collects the claims too; add `--ignore=tests/proofs` to leave them out.
- When Lean cannot finish a proof alone, noether writes a stub to `lean/Noether/Proofs/`: finish it there and commit it. The `stmt-hash` ties a proof to its statement: when the function changes, the proof fails as stale, so run the proofs again, copy the new statement and hash over, and repair it. Delete the stub of a claim that turned out false.

### Tests that assert on random draws

functax's tests draw random fields, targets and the vectors of the dot-product test; JAX's 64-bit mode is on for the whole suite (`conftest.py`).

- **Incidental randomness** (any draw would do): seed it (`random.Random(0)`, `numpy.random.default_rng(0)`, a fixed key) so a failure reproduces.
- **Sampling behaviour under test** (a Monte Carlo estimate, a statistical property): bound the statistic by its own sampling distribution (a number of standard errors, a test's p-value floor), not by a tolerance tuned on one draw, and say in a comment where the bound comes from.
