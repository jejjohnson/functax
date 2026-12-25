# AGENTS.md

Standing instructions for **every** coding agent working in this repository (Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth: `CLAUDE.md` and `.github/copilot-instructions.md` point here. Rules that matter only for some files are in `.claude/rules/`: see "Rules by path".

## What this repo is

functax is the GeoStack's function-approximation library. It is built around one representation, an expansion f̂(x) = ∑ⱼ cⱼ φⱼ(x; θ) with coefficients c and basis functions φ, and five operations on it: interpolate, differentiate, integrate, project and transform. An interpolation plan exposes its read-out H, the adjoint Hᵀ and its derivative, so one object samples a field at observations and sends residuals back to the grid.

The design lives in the geostack repository, in [`docs/design/libraries/functax.md`](https://github.com/jejjohnson/geostack/blob/main/docs/design/libraries/functax.md) and [`functax_details.md`](https://github.com/jejjohnson/geostack/blob/main/docs/design/libraries/functax_details.md). The backlog is six wave epics, [#8](https://github.com/jejjohnson/functax/issues/8) to [#13](https://github.com/jejjohnson/functax/issues/13), under [geostack#129](https://github.com/jejjohnson/geostack/issues/129). The issues are newer than the design page where the two disagree, so read the live issue before starting work.

People build on this package, so **the package is a library of primitives**: new code composes what is here, and anything genuinely new lands where the next person will find and reuse it.

It is one package, `src/functax/`. Logic lives in `functax._src.<area>`, and each area has one public module that only re-exports it. The top-level `functax.__all__` holds the exceptions and `__version__`; everything else is reached through its area module (`functax.geometry`, `functax.interp`, …). Imports only point down this table, and each area module appears with the first feature issue that needs it:

The module map is in [`.claude/rules/code.md`](.claude/rules/code.md).

### Boundaries

- **Two installs** (decision 17 in the design page, [#48](https://github.com/jejjohnson/functax/issues/48)). The base install depends on NumPy alone; JAX, Equinox, lineax, einx and jaxtyping are the `functax[jax]` extra. `functax`, `functax.geometry` (its `__init__`), `functax.geometry.affine`, `functax.filter`, `functax.transform`, `functax.project`, `functax.interp` and `functax.basis.eigen` (whose JAX names load lazily) must import with JAX absent, so NumPy-only consumers (geoarray, geoops, xrops, diagnostix) can call the affine kernels, the filters, the wavelet transforms, the EOFs and the SciPy gap fill. Every other module calls `require_jax(__name__)` before its first JAX import, which raises `MissingExtraError` naming the extra.
- **Core tier 0.** functax imports only NumPy, JAX, Equinox, lineax, einx and jaxtyping. It never imports pipekit, kernellib, gaussx, finitevolX, geoarray or any other stack library, and it neither imports nor depends on interpax or orthax (decision 14): their outputs appear only as references in tests. A kernel or a structured solver arrives as an argument (a callable or a lineax operator), never as an import.
- **The fit may use the host; the apply must trace** (decision 1). Building a plan may use NumPy (and, once a scheme needs it, SciPy, which needs discussion as a runtime dependency); applying one runs in JAX under `jit`, `vmap` and `grad`.
- **Coordinates are CRS-free.** Geometry takes coordinates already in one CRS; the CRS stays a carrier concern of geoarray and xarray.

Dependencies point one way. The consumers are geotoolz (geoarray, geoops), xrtoolz, geonnax, vardax, kernellib, pyrox, filterax, sesmax, plumax, radtrax, spectraldiffx, finitevolX and gauss_flows (their issues sit under [#13](https://github.com/jejjohnson/functax/issues/13)). Keep their imports working: a rename or removal of a public name goes through a deprecation (the old name keeps working with a `DeprecationWarning` that names the replacement for at least one release).

## Rules by path

Claude Code loads a rule file when it opens a matching file. With any other agent, read the file before you change anything on its paths.

| Before you change… | Read | It holds |
|---|---|---|
| `src/**`, `scripts/**` | [`.claude/rules/code.md`](.claude/rules/code.md) | Module map, What it is built on, Reuse before you write, The contracts, House style: Python, House style: JAX and Equinox |
| `src/**`, `scripts/**`, `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/maths.md`](.claude/rules/maths.md) | Maths notation |
| `tests/**`, `lean/**`, `conftest.py` | [`.claude/rules/tests.md`](.claude/rules/tests.md) | What enforces them, Test tiers, Which tests to run while you work, Proofs, Tests that assert on random draws |
| `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/docs.md`](.claude/rules/docs.md) | Prose and diagrams, Documentation |

## Reuse before you write

Before writing a helper, a validator, a sampler, a basis or a rule, find out whether it exists:

1. **Search the capability index.** [`docs/api/capabilities.md`](docs/api/capabilities.md) lists every public name once, at its public home, grouped by the module that defines it, with a one-line summary, and the top-level API of JAX, Equinox, lineax and einx. It is generated (`uv run poe capabilities`) and checked by `tests/fast/test_capabilities.py`, so it is current.
2. **Search the private helpers** in the table of `.claude/rules/code.md`: several invariants live in exactly one place each.
3. **If it is missing, add it to the area that owns the concept**, at the lowest layer every caller can reach, not inline in the one caller you have today; a helper two areas need goes into `functax._src`.
4. **One object, one name.** A name means one thing across the package and its submodules (`tests/fast/test_capabilities.py`); a deliberate exception is listed with its reason in `ALLOWED_SHARED_NAMES` in `scripts/capabilities.py`.

The table of what to use instead of the usual hand-written code is in [`.claude/rules/code.md`](.claude/rules/code.md), under the same heading.

## Recipes

The step-by-step recipes for the common jobs are the skills in `.claude/skills/<name>/SKILL.md`, plain Markdown that any agent can follow; the read-only reviewers are in `.claude/agents/`.

Downstream projects get the Claude Code plugin in `plugins/functax/` (three skills and a read-only reuse reviewer), published by `.claude-plugin/marketplace.json`: update it when the public API or the headline usage changes. There is no `llms.txt` yet.

## Working in the repo

Always run Python tools through `uv run` (never the system Python); `git`, `ls` and other non-Python commands need no `uv run`.

```bash
uv run poe                  # list every task (they live in [tool.poe.tasks] in pyproject.toml)
uv run poe install          # uv sync --all-groups + pre-commit hooks
uv run poe test             # the unit tier: unmarked tests and doctests, no coverage (the quick loop)
uv run poe test-docs        # the docs tier: tests that read a README, a page or a notebook
uv run poe test-extended    # the slow and integration tiers (CI runs them after the merge)
uv run poe test-all         # every tier but the proofs
uv run poe test-proofs      # the Lean proofs in tests/proofs (needs elan)
uv run poe lint             # ruff check .   (entire repo)
uv run poe format           # ruff format . && ruff check --fix .
uv run poe typecheck        # ty check src/functax scripts (what CI runs)
uv run poe check            # lint + format-check + typecheck + the unit tier
uv run poe capabilities     # regenerate docs/api/capabilities.md
uv run poe skill-shelf      # regenerate the generated parts of the plugin's skills
uv run poe docs             # build both docs halves into public/ and check every link
uv run poe docs-check       # strict validation of both halves, no themed render
uv run poe docs-api         # Zensical API reference only (zensical build --strict)
uv run poe docs-serve       # build, then serve public/ at :8000
uv run poe precommit        # every pre-commit hook on every file
uv run poe build            # wheel + sdist into dist/
```

Extra arguments after a task name are passed to its command (`uv run poe test tests/fast/test_backend.py -k require_jax`).

A partial run never reaches the coverage gate; `ci.py` passes `--no-cov` outside CI, and a plain `pytest` does not measure coverage:

```bash
uv run pytest tests/fast/test_backend.py::test_require_jax_is_silent_when_the_extra_is_installed -v
```

### Before every commit

While you work, run the tests of what you changed, once. Before the pull request, run the checks below once, from the repo root, and fix every failure. While you fix one, re-run only what failed; do not repeat a check that passed on the same files. For a bug that is hard to reproduce or a risky change, check as much as you need to.

1. The targeted tests of "Which tests to run while you work" pass (CI runs every tier).
2. `uv run --group lint ruff check .`: the **entire** repo, which includes `tests/`, `scripts/` and the code cells of `docs/notebooks/*.ipynb`. Never lint a subdirectory: `ruff check src/functax/` misses errors CI catches.
3. `uv run --group lint ruff format --check .`
4. `uv run poe typecheck` (`ty check src/functax scripts`, as CI runs it).
5. After changing a public API: `uv run poe capabilities`, and the `docs/api` page.
6. After changing docs, docstrings, `mkdocs.yml` or `docs/myst.yml`: `uv run poe docs` (or at least `uv run poe docs-api` when only docstrings changed).
7. After changing a dependency: `uv lock`, and commit `uv.lock`.

If a check cannot run where you are, say which one and leave it to CI.

## How to work

- State your assumptions. If a request has several readings, name them; if something is unclear, stop and ask; say so when a simpler approach exists.
- Do what was asked, with the least code that solves it, in the style of the file you are in. If you notice other work worth doing, list it at the end and leave it alone.
- A bug fix or a feature comes with the test that would have caught it.

## Git, commits and pull requests

- **Never** push to or merge into `main` unless explicitly told to ("push to main", "merge to main"). Work on a feature branch and commit locally; never run `git push` unless asked. "Merge the branch" means push the feature branch, not merge into `main`. Confirm before any action that affects a shared branch.
- Commit messages and PR titles follow [Conventional Commits](https://www.conventionalcommits.org/) with a lowercase subject (`feat(interp): add …`); CI validates PR titles (`conventional-commits.yml`). Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`. Breaking changes use `!` and a `BREAKING CHANGE:` footer.
- **No AI attribution.** No `Co-Authored-By:` trailer for an AI on any commit and no "Generated with …" line in a PR description, unless the maintainer asks for one; keep human co-authors' trailers. The one standing request is the PR template's short "Who did the work" section, which names the model and harness when an agent did the work and is deleted otherwise.
- **PR descriptions are for a human who did not watch the work:** why first, a small before/after table, what stays the same, one or two bullets on how it was tested. Label behaviour as "Today (bug): …" and "After this PR: …". Link review comments rather than naming reviewers.
- Write one `Closes #N` line per issue.
- Releases are cut by release-please (`release-please-config.json`): it bumps the version and writes `CHANGELOG.md` from the `feat`, `fix`, `perf` and `revert` commits; don't bump versions by hand.
- **Never replace or remove an existing PR title or description.** An agent called for a small follow-up tends to write a fresh description scoped to its own work and silently discard the rest: read the existing description first and only append checklist items or update their status. Change the title only to fix a Conventional Commits violation.
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md); issues follow the label taxonomy and epic model in [`docs/contributing.md`](docs/contributing.md).
- After you fix a review comment, resolve its thread. Fix it in code and push the fix first; do not post a reply. Don't resolve threads you didn't address. Where GraphQL is refused (Claude's cloud sessions), use the GitHub tools the session offers for review threads.

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never committed); track work in GitHub issues. Draft a whole wave of issues from `docs/templates/wave-backlog.md` (see `docs/contributing.md`).
