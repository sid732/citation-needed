# Contributing

## Branches

- `main` is the release branch. Every commit on it is something that could ship to PyPI.
- `dev` is where work lands between releases.
- Work happens on a short-lived branch cut from `dev`, named for what it does (`trace-capture`, `fix-date-parsing`).

Neither `main` nor `dev` accepts direct pushes or force pushes. Changes reach them through pull requests:

1. Open a pull request from your branch into `dev`. CI and the loose-ends check must pass. Squash merge it.
2. To release, open a pull request from `dev` into `main`. Merge it with a merge commit, so `dev` and `main` keep the same history.

## Checks

CI runs these on every pull request. Run them locally before you push:

```sh
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
npx loose-ends check --base origin/dev
```

[loose-ends](https://github.com/sid732/loose-ends) fails a pull request that adds code nothing reaches, or that leaves replaced code behind. If code is meant to be unused for now, mark it with a `# loose-ends: dormant <reason>` comment.

## Releases

1. In a pull request into `dev`, set the new version in `pyproject.toml` and run `uv lock`.
2. Merge `dev` into `main` as above.
3. Tag the merge commit on `main` with the version (`git tag v0.1.0`) and push the tag.

The tag starts `.github/workflows/release.yml`. It checks that the tag matches the version, runs the tests, builds the package and publishes it to PyPI through trusted publishing, so no token is stored in the repository. The PyPI project needs a trusted publisher for this repository, the workflow `release.yml` and the environment `pypi`.
