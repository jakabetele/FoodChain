# Hybrid Conda + `uv` Guide

Use this workflow when a project depends on non-Python system libraries, compilers, or binary toolchains (e.g., GDAL, CUDA toolkits, C/C++ compilers, `ffmpeg`) while still wanting `uv`'s fast, lockfile-driven Python dependency resolution.

## Core Principle: Clean Division of Responsibility

| Concern | Owner | Source of Truth |
|---|---|---|
| Python interpreter version | Conda | `environment.yml` |
| System / native libraries (GDAL, PROJ, CUDA, compilers, CLI binaries) | Conda (`conda-forge`) | `environment.yml` |
| Native-ABI-coupled Python bindings that link against Conda C/C++ libs (e.g., `gdal`, `pyproj` when built against Conda GDAL) | Conda (`conda-forge`) | `environment.yml` |
| All pure-Python packages, standard PyPI wheels, and dev tools (`pydantic`, `pytest`, `ruff`, `mypy`) | `uv` | `pyproject.toml` + `uv.lock` |

Keep `nodefaults` in `environment.yml` so Conda resolves strictly from `conda-forge` and avoids ABI mismatches between `defaults` and `conda-forge`.

## Day-to-Day Commands

### 1. Initial Setup

```bash
# Create the Conda base environment (or use mamba for faster native solve)
conda env create -f environment.yml
conda activate <env-name>

# Install Python dependencies from pyproject.toml + uv.lock into the active Conda env
uv sync --active
```

### 2. Adding or Updating Dependencies

- **Adding a Python package**:
  ```bash
  uv add --active <package>
  uv add --active --group dev <dev-package>
  ```
- **Adding a native/system dependency**:
  1. Add it to `environment.yml`.
  1. Update the Conda environment:
     ```bash
     conda env update -f environment.yml --prune
     ```
  1. Re-verify Python resolution:
     ```bash
     uv sync --active
     ```

### 3. Running Tests & Tools

With the Conda environment active, run tools directly or via `uv run --active`:

```bash
uv run --active pytest
uv run --active ruff check .
uv run --active mypy src/
```

## Avoiding Common Pitfalls

1. **Accidental `.venv` creation**:
   - Running `uv sync` without `--active` creates a separate `.venv/` that does **not** inherit Conda's `lib/` binaries or Conda-installed bindings.
   - Always pass `--active` (or set `UV_PROJECT_ENVIRONMENT=$CONDA_PREFIX` in your shell/CI) so `uv` targets the active Conda prefix directly.
1. **Do not let `uv` overwrite Conda-managed native bindings**:
   - If a Python package like `gdal` is installed by Conda to match Conda's `libgdal`, do **not** also list `gdal` in `pyproject.toml` dependencies; otherwise `uv` will try to build or overwrite it from PyPI.
   - Document any Conda-provided Python bindings in `README.md` and `environment.yml`.
1. **Lockfile & reproducibility**:
   - Commit both `environment.yml` and `uv.lock` to version control.
   - For production/CI images that require full native pinning, export a platform lock with `conda-lock` or pin exact `major.minor` versions in `environment.yml`.

## GitHub Actions CI Pattern

```yaml
- uses: conda-incubator/setup-miniconda@v3
  with:
    environment-file: environment.yml
    activate-environment: my-package-env
    auto-activate-base: false

- name: Sync Python dependencies with uv
  shell: bash -el {0}
  run: uv sync --active --frozen

- name: Run unit tests
  shell: bash -el {0}
  run: uv run --active pytest tests/unit
```
