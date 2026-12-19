# Contributing

## Branches

- `main` is the only long-lived branch. Every commit on it is something that could ship to PyPI.
- Work happens on a short-lived branch cut from `main`, named for what it does (`trace-capture`, `fix-date-parsing`).

`main` does not accept direct pushes or force pushes. Open a pull request from your branch into `main`. CI and the loose-ends check must pass, and review threads must be resolved. Merge it with "Rebase and merge", so the history stays linear.

## Checks

CI runs these on every pull request. Run them locally before you push:

```sh
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
npx loose-ends check --base origin/main
```

[loose-ends](https://github.com/sid732/loose-ends) fails a pull request that adds code nothing reaches, or that leaves replaced code behind. If code is meant to be unused for now, mark it with a `# loose-ends: dormant <reason>` comment.

## Releases

1. In a pull request into `main`, set the new version in `pyproject.toml` and run `uv lock`.
2. After it merges, tag the new commit on `main` with the version (`git tag -a v0.1.1 -m "citation-needed 0.1.1"`) and push the tag.

The tag starts `.github/workflows/release.yml`. It checks that the tag matches the version, runs the tests, builds the package and publishes it to PyPI through trusted publishing, so no token is stored in the repository. The PyPI project needs a trusted publisher for this repository, the workflow `release.yml` and the environment `pypi`.
