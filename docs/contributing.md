# Contributing

This page documents the label taxonomy, epic model, and issue conventions used in this project.

---

## Label Taxonomy

Every issue carries exactly one `type:*`, one or more `area:*`, one `wave:*`, and one `priority:*`.

| Scope | Labels |
|---|---|
| **Type** | `type:epic`, `type:feature`, `type:design`, `type:refactor`, `type:chore`, `type:docs`, `type:bug`, `type:research` |
| **Kind** | `docs:fix`, `docs:tutorial`, `research:survey`, `research:experiment` — the second label on a docs or research issue |
| **Area** | one per public module: `area:geometry`, `area:basis`, `area:diffops`, `area:interp`, `area:quad`, `area:transform`, `area:project`; and `area:engineering`, `area:testing`, `area:docs` |
| **Wave** | `wave:0` … `wave:5`, one per wave epic (#8 to #13), each with a milestone of the same name |
| **Priority** | `priority:p0` (blocker), `priority:p1` (high), `priority:p2` (normal) |

Bootstrap the standard set on a fresh repo:

```bash
uv run poe gh-labels
```

The script lives at `.github/scripts/create-labels.sh`. Edit the hard-coded `create …` entries in the script to change `area:*` or `wave:*`, then re-run — the script is idempotent.

---

## Epics

An epic (`type:epic`) groups issues that ship together. Its children are native sub-issues, and an epic can sit under another epic, so a roadmap is an epic whose children are epics. An epic that owns a release-scoped wave maps one-to-one with a milestone. The body says why the issues ship together, why they run in the order they do, and the gates between steps; it does not list the children, because the Sub-issues panel already does.

A feature that belongs to a larger piece of work attaches to its epic as a sub-issue. If no suitable epic exists, create one first.

---

## Issue Format

Issue templates live in `.github/ISSUE_TEMPLATE/`:

| Template | When to use |
|---|---|
| `Bug` | A wrong result, a crash, a failure under `jit` / `grad` / `vmap`, or a dtype or speed regression |
| `Feature` | One deliverable, such as a function, operator, module or strategy |
| `Design` | Settle one open question about an API, a contract, a dependency or a package boundary |
| `Refactor` | Change how the code is built without changing what it computes |
| `Chore` | Maintenance with no new behaviour, such as a dependency bump, CI, pins or a release |
| `Docs — fix` | An existing page, section or notebook that is wrong, out of date or unclear |
| `Docs — tutorial` | A new tutorial or notebook that teaches one idea end to end |
| `Research — survey` | Map an external library, paper or prior art onto this project |
| `Research — experiment` | Settle an open question by experiment |
| `Epic` | Issues that ship together, with the children as native sub-issues |

Each section carries a one-line hint. Delete a section the hint marks as optional when it does not apply. Every template ends with `## Related`, for issues that give context; parents, children and blockers are native links, not lists in the body.

---

## Creating issues

New issues should use one of the templates in `.github/ISSUE_TEMPLATE/` so that labels, required sections, and title conventions are consistent.

### From the UI

Click **New issue** on the repo's Issues tab and pick a template. The body is pre-filled with the section scaffolding — fill in, apply labels and milestone, submit.

### From the CLI

For drafted content, write the body to a file (minus the template's YAML frontmatter), then:

```bash
gh issue create \
  --title "feat(interp): Keys cubic convolution" \
  --body-file /tmp/issue-body.md \
  --label "type:feature,area:interp,wave:2,priority:p1" \
  --milestone "Wave 2: local interpolation"
```

To open the UI in a browser with a template pre-selected:

```bash
gh issue create --web
```

The web flow opens `/issues/new/choose` so you can pick the template in the UI. `gh issue create` does not support pre-selecting a template for the web path; the `--template` flag is only used as starting body text in the non-web flow.

After the issue is created, apply native parent / blocked-by links via the poe tasks documented below in the Relationships section (or `uv run poe gh-sub` / `uv run poe gh-block`).

### From Claude Code

The maintainer's personal `report` skill writes the body, following these templates, and the `gh-issue` skill files it over REST and applies the native sub-issue and blocked-by links. The `link-gh-issues` skill in this repo applies links in bulk.

Example prompts:

- "Open a feature issue for the diagonal BLR update step, under epic #27"
- "File a design issue for the per-parameter prior question"
- "Open a research survey comparing pof with this project, based on my notes in `<path>`"

---

## Drafting a wave backlog

For large planning exercises (new wave, new release, large refactor), draft the whole backlog as one markdown file **before** opening GitHub issues. A template lives at [`docs/templates/wave-backlog.md`](https://github.com/jejjohnson/functax/blob/main/docs/templates/wave-backlog.md).

Why:

- **Review the whole wave in one scroll** instead of clicking through 15 half-drafted issues
- **Share context once** at the top (Shared Context · Design Snapshot · Intended Package Layout · Runtime Boundary) rather than duplicating across every child issue
- **Stable draft IDs** (`<PREFIX>-01`, `<PREFIX>-02`, …) let child issues reference each other before GitHub issue numbers exist

Workflow:

1. Copy `docs/templates/wave-backlog.md` into your project's `.plans/` directory (gitignored). Rename to describe the wave — e.g. `.plans/wave-1-backlog.md`.
2. Pick a short project prefix (e.g. `PYX` for pyrox, `OBX` for optax_bayes). Number drafts sequentially.
3. Fill in shared context at the top, then draft each issue body.
4. When the file is ready, open each draft as a real GitHub issue using the matching `.github/ISSUE_TEMPLATE/`. Copy the body verbatim.
5. Record GitHub issue numbers next to draft IDs in the backlog file, or replace draft IDs throughout. Update cross-references.
6. Either delete the backlog file or archive it in `.plans/archive/`.

---

## Relationships

Parents, children and blockers are GitHub's **native** links, applied after the issue is opened; the body does not repeat them as lists. The body keeps one block at the bottom, for issues that give context but are not part of the work:

```markdown
## Related
- #12 (the same pool, a different bug)
```

| Relationship | Native feature | REST endpoint |
|---|---|---|
| Parent / child | Sub-issues | `POST …/sub_issues` / `DELETE …/sub_issue` |
| Blocked by | Typed dependency | `POST …/dependencies/blocked_by` |
| Blocks | The same link, applied on the blocked issue | `POST …/dependencies/blocked_by` |
| Related | None | the `## Related` block |

#### From the UI

- **Sub-issues** — open the parent issue, side-panel → *Sub-issues* → *Create sub-issue* or *Add existing sub-issue*.
- **Blocked by** — open the blocked issue, side-panel → *Development* → *Mark as blocked by*.

#### From the CLI (poe tasks)

For scripted work, the repo ships a helper script wrapped by three `poe` tasks (defined in `pyproject.toml`):

```bash
# Link children as sub-issues under a parent
uv run poe gh-sub 7 42 43 44

# Mark issue 44 as blocked by 43
uv run poe gh-block 44 43

# Inspect parent / sub-issues / blocking / blocked-by for an issue
uv run poe gh-show 44
```

Direct script usage (same functionality plus unlink commands):

```bash
bash .github/scripts/link-issues.sh sub     <parent> <child> [<child> ...]
bash .github/scripts/link-issues.sh block   <issue> <blocker>
bash .github/scripts/link-issues.sh unsub   <parent> <child>
bash .github/scripts/link-issues.sh unblock <issue> <blocker>
bash .github/scripts/link-issues.sh show    <issue>
```

The script calls the REST API, resolves issue numbers to the numeric issue ids the link endpoints take, and treats "already linked" as a no-op so re-runs are safe. Set `GH_REPO=owner/repo` to act on another repository.

#### From Claude Code

The `link-gh-issues` skill (at `.claude/skills/link-gh-issues/SKILL.md`) guides Claude through the same operations — useful for bulk-applying relationships from a drafted backlog, or checking an epic's sub-issues and blockers.

Example prompts:

- "Apply the relationships from epic #29"
- "Link #42, #43, #44 as sub-issues of #7"
- "Mark #44 as blocked by #43"
- "What's blocking #44?" (Claude runs `uv run poe gh-show 44`)

#### Raw REST calls (for reference)

Under the hood the helper runs these (both link endpoints take the issue's numeric `id`, not its number):

```bash
gh api repos/{owner}/{repo}/issues/<parent>/sub_issues -F sub_issue_id=<child id>
gh api repos/{owner}/{repo}/issues/<issue>/dependencies/blocked_by -F issue_id=<blocker id>
```

An issue's id comes from `gh api repos/{owner}/{repo}/issues/<N> --jq .id`. The script uses REST rather than GraphQL because GraphQL is blocked in Claude sessions.

---

## Testing a scheme

Every scheme, basis, rule and transform is checked the same way, with the helpers in `tests/_harness.py`. Import them in a test file with `from _harness import assert_adjoint, …` (pytest puts `tests/` on the import path). Each helper raises `AssertionError` with the worst index and the values there.

| Helper | Checks |
|---|---|
| `assert_matches_oracle(actual, expected, *, rtol, atol=0.0, where=None)` | the values against a reference (SciPy, a closed form), on an optional mask such as the interior targets; NaN matches only NaN |
| `assert_adjoint(apply, apply_adjoint, n_source, n_target, *, key)` | the dot-product test $\lvert \langle Hx, r\rangle - \langle x, Gr\rangle\rvert \le \text{rtol} \cdot \max(\lVert Hx\rVert \lVert r\rVert, \lVert x\rVert \lVert Gr\rVert)$ on random $x$ and $r$ |
angle - \langle x, Gr
angle
vert \le 	ext{rtol} \cdot \max(\lVert Hx
Vert \lVert r
Vert, \lVert x
Vert \lVert Gr
Vert)$ on random $x$ and $r$ |
| `assert_transpose_matches(apply, apply_adjoint, x_example)` | the hand-written adjoint against `jax.linear_transpose` of $H$ |
| `assert_traces(fn, *batched_args)` | `jit(fn)`, `vmap(fn)` and `jit(vmap(fn))` against an eager loop over a leading batch axis |
| `assert_grad_matches_fd(fn, x, *, eps=1e-6, rtol=1e-6)` | `jax.jacrev(fn)` against central finite differences, relative to the largest Jacobian entry |

The tolerance policy is 1e-12 relative in float64 for exact schemes, the default of every helper but the gradient check. A scheme with a solve, or an oracle that is itself approximate, states its own tolerance in the test with a comment saying where it comes from. The helpers refuse to run without `jax_enable_x64`, which `conftest.py` turns on for the suite.

The reference libraries (SciPy for now) are in the `test` dependency group only, never in the runtime dependencies. A scheme's tests live in `tests/fast/<area>/test_<name>.py`, and any that take over a second, such as an oracle sweep across every boundary mode and order, in `tests/slow/<area>/test_<name>.py` ("Test tiers" in `AGENTS.md`). The tier comes from the directory, so no test carries a `slow` or `integration` marker by hand. CI runs the fast tier on every supported Python and every tier with coverage.

## Pre-commit checklist

Run these locally before opening a PR:

```bash
uv run poe format       # ruff format . + ruff check --fix .   (applies changes)
uv run poe lint         # ruff check .                         (CI-style check)
uv run poe typecheck    # ty check
uv run poe test         # pytest
```

Note that `uv run poe format` **mutates files** — it formats and applies autofixes. `uv run poe lint` is the CI-parity read-only check. Run `uv run poe format` first, commit the result, then run `uv run poe lint` / `uv run poe test` to verify.

Pre-commit hooks run ruff on every commit. Run `uv run poe precommit` to apply them to all files manually.

Commit messages follow the [Conventional Commits](https://www.conventionalcommits.org/) specification — enforced on PR titles by `.github/workflows/conventional-commits.yml`.
