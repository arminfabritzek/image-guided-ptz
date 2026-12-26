# Releasing

`.github/workflows/release.yml` publishes to PyPI by trusted publishing: PyPI accepts uploads from that
file in this repository and environment. No password or token is stored.

## Once, before the first release, in this order

1. GitHub, Settings, Environments, "New environment", name `pypi`:
   - "Required reviewers": on, with yourself. "Prevent self-review": off, or nobody can approve.
   - "Allow administrators to bypass configured protection rules": off.
   - "Deployment branches and tags": "Selected branches and tags", add a rule with the ref type **Tag**
     and the pattern `v*`. (A rule of the type Branch lets no tag through.)
   - "Save protection rules", then open the page again: reviewer and tag rule must be there. A workflow
     that names a missing environment creates it without any protection.
2. GitHub, Settings, Rules, Rulesets, "New tag ruleset": enforcement active, target `v*`, restrict
   creations, updates and deletions, with yourself (repository admin) on the bypass list.
3. PyPI, only now: account sidebar, "Publishing", add a pending publisher for GitHub: project
   `image-guided-ptz`, owner `arminfabritzek`, repository `image-guided-ptz`, workflow `release.yml`,
   environment `pypi`. This does not reserve the name.

## Every release

1. The same version in `pyproject.toml` and `src/image_guided_ptz/__init__.py`, an entry in
   `CHANGELOG.md`, and the measured table in README and roadmap.
2. The campaign, once in full on the final `src/` (`docs/campaign/README.md`, about 40 minutes with 20 processes).
   Commit its table. `python3 tools/campaign.py check` must find nothing; `release.yml` asks the same. Any
   later change in `src/` needs a new table. After the release the table becomes `reference.json`.
3. `python tools/faults.py` (tests/README.md) must end with 0. Then push a branch `ci/...` and open a pull
   request: the tests run there. When `check` is green, squash and wait for green tests on `main`.
   Give the squash its own subject and text (else GitHub takes those of the branch) and the noreply address:
   `gh pr merge NUMBER --squash --match-head-commit SHA --author-email ADDRESS --subject TEXT --body-file FILE`
   The README on PyPI loads its pictures from there.
4. Optional: Actions, "release", "Run workflow" on `main`. It tests and builds and publishes nothing. It
   does **not** test the login at PyPI; a mistake in the publisher shows up only at the real release.
5. Look once more that the environment `pypi` has its reviewer and the tag rule.
6. Push the tag `vX.Y.Z` of the commit on `main`. The merge made a new one, with the same files as the branch:
   compare with `git diff BRANCH origin/main`, and do not tag the commit of the branch. A tag that does not match the version, or whose commit is
   not on `main`, stops the run.
7. Approve the waiting `publish` job. A version on PyPI can never be replaced, only yanked.

If `publish` fails at the login ("invalid-publisher"), nothing was published: correct the publisher on
PyPI and use "Re-run failed jobs".
