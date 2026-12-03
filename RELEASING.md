# Releasing

Releases are automated with
[release-please](https://github.com/googleapis/release-please). It watches
`main`, and keeps a release PR open that accumulates every change since the
last release: the version bump in `pyproject.toml` and `Cargo.toml`, and the
`CHANGELOG.md` entry, all derived from commit messages.

## Cutting a release

1. Merge the open release PR (titled `chore(main): release X.Y.Z`).
2. That's it. release-please tags `vX.Y.Z`, creates the GitHub release, and
   dispatches `ci.yml` at the tag, which lints, tests, builds the wheels and
   sdist, and publishes to PyPI through trusted publishing.

## Commit messages

release-please reads [conventional commits](https://www.conventionalcommits.org)
on `main`, so PR titles (squash merges) or commit subjects must use them:

| prefix | effect |
| --- | --- |
| `fix:` | patch bump, listed in the changelog |
| `feat:` | minor bump, listed in the changelog |
| `feat!:` / `fix!:` (breaking) | minor bump while pre-1.0, major after |
| `docs:`, `build:`, `chore:`, `test:`, `bench:` | no bump, not listed |

A commit with only unlisted prefixes does not open or update a release PR.

## First release (0.1.0)

- `"release-as": "0.1.0"` in `release-please-config.json` pins the first
  version. Remove that line once 0.1.0 has shipped, or every release after it
  will also be 0.1.0.
- PyPI needs a [pending trusted publisher](https://pypi.org/manage/account/publishing/)
  before the publish step can succeed: project `diffsol-jax`, repository
  `jackbmontgomery/diffsol-jax`, workflow `ci.yml`, environment `pypi`.

## Notes

- Everything runs as the `github-actions` bot with the default `GITHUB_TOKEN`;
  no personal access token is involved. Tags created by that token do not
  trigger `on: push: tags:` workflows, which is why the release-please workflow
  dispatches `ci.yml` at the tag explicitly.
- `uv.lock` and `Cargo.lock` record the project version but are not touched by
  the release PR; the next `uv sync` or `cargo build` refreshes them.
