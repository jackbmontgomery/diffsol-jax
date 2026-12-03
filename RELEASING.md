# Releasing

Releases are automated with
[release-please](https://github.com/googleapis/release-please). It watches
`main`, and keeps a release PR open that accumulates every change since the last
release: the version bump in `pyproject.toml` and `Cargo.toml`, and the
`CHANGELOG.md` entry, all derived from commit messages.

## Cutting a Release

1. Merge the open release PR (titled `chore(main): release X.Y.Z`).
2. That's it. release-please tags `vX.Y.Z`, creates the GitHub release, and
   dispatches `ci.yml` at the tag, which lints, tests, builds the wheels and
   sdist, and publishes to PyPI through trusted publishing.

## Commit Messages

release-please reads [conventional commits](https://www.conventionalcommits.org)
on `main`, so PR titles (squash merges) or commit subjects must use them:

| prefix | effect |
| --- | --- |
| `fix:` | patch bump, listed in the changelog |
| `feat:` | minor bump, listed in the changelog |
| `feat!:` / `fix!:` (breaking) | minor bump while pre-1.0, major after |
| `docs:`, `build:`, `chore:`, `test:`, `bench:` | no bump, not listed |
