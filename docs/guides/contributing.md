---
title: Contributing
description: Branch and merge request workflow, decoupled GitLab CI, docs-only skip rules, and documentation maintenance.
---

Barista uses a three-repository workspace (`barista`, `coffea4bees/`, `bbreww/`) with protected `master` branches and decoupled GitLab CI/CD pipelines.

---

## Repository trio and scope

| Repository | GitLab path | Responsibility |
|---|---|---|
| `barista` | `cms-cmu/barista` | Analysis-agnostic base classes (`src/`), `runner.py`, `run_container`, `bin/roast`, docs site (`docs/`, `docs-site/`). |
| `coffea4bees/` | `cms-cmu/coffea4bees` | HH$\to$4b and $t\bar{t}H(b\bar{b})$ analyses, Snakemake workflows, configs, and datasets. |
| `bbreww/` | `cms-cmu/bbreww` | $b\bar{b}WW$ analysis. |

`coffea4bees/` and `bbreww/` are independent git repositories cloned inside `barista/` (and untracked by `barista`'s git). Changes inside a subproject do not appear in `barista`'s `git diff`; commit and push from inside each repository separately. Never add analysis-specific logic to `barista`'s `src/`.

---

## Branch and merge request workflow

`master` is protected in all repositories. Develop on feature branches and open GitLab Merge Requests (MRs):

```bash
# Create a feature branch from origin/master
git fetch origin
git checkout -b <feature-branch> origin/master
```

For parallel feature work without disrupting your main checkout, use side-by-side Git worktrees:

```bash
git fetch origin && git -C coffea4bees fetch origin
git worktree add ../barista-<feature> origin/master -b <feature>
git -C coffea4bees worktree add ../barista-<feature>/coffea4bees origin/master -b <feature>
```

> **Agents:** **Selective staging only:** Never use `git commit -a`, `git commit -am`, `git add .`, or `git add -A`. Stage only the specific files you modified (`git add <file1> <file2>`). Never commit tokens, passwords, or `proxy/x509_proxy`.

---

## Decoupled GitLab CI/CD

The root pipeline in [.gitlab-ci.yml](../../.gitlab-ci.yml) defines seven stages (`build`, `setup`, `code`, `workflows`, `deploy`, `validation`, `pages`) and decouples `barista` core tests from subproject pipelines:

1. **Barista code & container tests** ([src/workflows/gitlab-CI/stages_code.yml](../../src/workflows/gitlab-CI/stages_code.yml)):
   * `code_roast_barista`: runs `python3 src/tests/roast.py` (stdlib-only, no container build needed).
   * `code_eos_error_barista`: runs `python3 src/tests/eos_error.py` (pickle safety, no container build needed).
   * `unit_tests_barista`: runs `python3 src/tests/run_unit_tests.py`.
   * `code_stat_analysis_combine`: runs `python3 src/tests/stat_analysis.py` in the CMS Combine container.
   * `code_snakemake_dryrun_combine`: dry-runs `src/stat_analysis/combine.smk`.
2. **Dynamic subproject child pipelines** (`generate_subprojects_ci` via [src/tools/generate_subprojects_ci.py](../../src/tools/generate_subprojects_ci.py)):
   * Generates `coffea4bees-ci.yml` and `bbreww-ci.yml` and triggers `coffea4bees_pipeline` and `bbreww_pipeline` in stage `workflows`.
   * Resolves the matching branch name (`$CI_MERGE_REQUEST_SOURCE_BRANCH_NAME` or `$CI_COMMIT_REF_NAME`) on each subproject's GitLab remote, falling back to `master` if that branch does not exist in the subproject.
3. **Documentation validation & publishing** (`.docs_build_base` in [.gitlab-ci.yml](../../.gitlab-ci.yml)):
   * `validation` (on `merge_request_event`, `needs: []`): clones `coffea4bees` and `bbreww` (matching branch or `master`) and builds `docs-site` with `npm ci && npm run build`.
   * `pages` (on pushes to `master`/`main`, or manually with `RUN_PAGES=true`, `needs: []`): builds `docs-site` and publishes `public/` to GitLab Pages independently of analysis jobs.

---

## CI skip rules (docs-only MRs and pushes)

To avoid running heavy container and analysis pipelines for documentation or manifest updates:

* **Tags & `test` branches:** Pipelines never run for git tags (`$CI_COMMIT_TAG`) or branches with `test` in the name (`$CI_COMMIT_BRANCH =~ /test/`).
* **Merge Requests (`.code_mr_rules`):** Code jobs and subproject child pipelines (`generate_subprojects_ci`, `coffea4bees_pipeline`, `bbreww_pipeline`, and `stages_code.yml` jobs) only run on MRs when at least one file matches:
  `bin/**/*`, `pixi.*`, `run_container`, `runner.py`, `software/**/*`, `src/**/*`, `.gitlab-ci.yml`, `.gitmodules`, or `.gitignore`.
  MRs touching only `docs/`, `roasts/`, or markdown/context files skip all code and subproject pipelines and run only `validation`.
* **Feature-branch pushes:** Any push to a non-`master` branch whose changes include `**/*.md` is skipped by the `workflow:rules` markdown rule (`when: never`). (Note that GitLab `changes:` is an OR match: pushing a `.md` file alongside code on a feature branch also skips the push pipeline, so open an MR to run CI.)
* **`master` pushes:** Always run (evaluated before the markdown skip rule) so `pages` publishes every merge to `master`.

---

## Docs-maintenance rule

> **Agents:** Any change to CLI flags, config keys, Snakemake workflows, or module behaviour must update the corresponding `docs/` page or `README.md` in the same MR.

When updating documentation:

1. **Edit source files only:** Write prose in `docs/` or module `README.md` files (`src/**/README.md`, `software/README.md`, `coffea4bees/`, `bbreww/`). Never edit `docs-site/src/content/docs/`—it is generated by `docs-site/scripts/sync-content.mjs` and gitignored.
2. **Include frontmatter:** Every page under `docs/` must start with YAML frontmatter containing `title` and `description`.
3. **Verify commands against code:** Check `argparse` definitions, Snakefiles, and paths before documenting them.
4. **Preview locally before opening an MR:**
   ```bash
   pixi run -e docs docs-build    # sync content + build static site to docs-site/dist/
   pixi run -e docs docs-preview  # serve built site on http://localhost:4321/
   ```
5. **Keep `docs/` clean:** Put temporary scripts, plans, and scratch notes in `agent/scratch/` (gitignored), never inside `docs/`.
