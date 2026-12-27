---
name: uv-project-scaffolding
description: >-
  Bootstrap new Python projects with a standardized src/, tests/ and
  .documentation/ layout, using pure uv (pyproject.toml + uv.lock) or a hybrid
  Conda + uv environment for native toolchains such as GDAL, CUDA or
  compilers. Use when starting a new project, tool, or package from scratch.
argument-hint: Project, tool, or package to scaffold
---

# UV Project Scaffolding

Bootstrap new Python projects with a consistent, modular, TDD-ready layout using `uv` for fast, deterministic Python package resolution — either standalone (**Pure `uv`**) or layered on top of a **Conda base environment** when native/system toolchains are required.

## When to Use

- Starting a new Python application, CLI tool, library, geospatial, or ML/AI service from scratch.
- Deciding between a pure `uv` `.venv` setup and a hybrid Conda + `uv` environment.
- Extending an existing root `pyproject.toml` or standardizing a repository to separate `src/`, `tests/`, and `.documentation/`.

## Environment Strategy

Choose the environment mode based on whether the project depends on non-Python system libraries or toolchains:

| Mode | When to Use | Base Runtime & System Deps | Python Package Resolution |
|---|---|---|---|
| **Mode A: Pure `uv`** *(default)* | Fully Python-native projects or packages with standard prebuilt PyPI wheels (APIs, CLIs, LLM/data orchestration). | `uv` manages Python + `.venv/` | `pyproject.toml` + `uv.lock` (`uv sync`) |
| **Mode B: Hybrid Conda + `uv`** | Projects needing compilers or system-level binaries (**GDAL/PROJ/GEOS**, **CUDA/cuDNN**, C/C++/Fortran compilers, `ffmpeg`, `graphviz`, MPI). | Conda (`environment.yml`, `conda-forge`) provisions Python, native binaries, and `uv` | `pyproject.toml` + `uv.lock` resolved into the active Conda env (`uv sync --active`) |

### Hybrid Boundary Rule (Mode B)

- **`environment.yml` owns**: Python interpreter version, OS/native libraries and compilers (e.g., `gdal`, `cuda-toolkit`, `c-compiler`), native-ABI-coupled Python bindings that must match Conda's C/C++ libs, and `uv`.
- **`pyproject.toml` owns**: All pure-Python and standard-wheel application/dev dependencies (`pydantic`, `pyyaml`, `pytest`, `ruff`, `mypy`, etc.).
- **Never duplicate** the same Python package in both files — keep a single source of truth per dependency.

## Standard Project Layout

```text
<project-root>/
├── .venv/                         # Mode A only: uv-managed local virtual environment
├── .documentation/
│   ├── drawio/                    # Draw.io architecture & code-structure .xml/.drawio files
│   └── image/                     # Exported architecture diagrams (.png / .jpg / .svg)
├── src/
│   └── <package_name>/
│       ├── __init__.py            # Empty
│       ├── config/yaml/           # Runtime YAML configs (test configs live under tests/)
│       ├── schema.py              # Pydantic BaseModel contracts (or schema/ subpackage)
│       ├── main.py                # Entry-point orchestrator / CLI
│       └── <submodules>/          # Modular procedural subpackages (e.g., operation/, utils/)
├── tests/
│   ├── conftest.py
│   ├── unit/
│   │   └── conftest.py
│   ├── integration/
│   │   └── conftest.py
│   └── e2e/
│       └── conftest.py
├── .gitignore
├── environment.yml                # Mode B only: Conda base environment (native deps + uv)
├── pyproject.toml
├── uv.lock                        # Committed lockfile for reproducible Python resolution
└── README.md
```

## Bootstrap Procedure

1. **Select the environment mode**:
   - Default to **Mode A (Pure `uv`)** if all dependencies install cleanly from PyPI wheels.
   - Choose **Mode B (Hybrid Conda + `uv`)** if the system needs native toolchains (GDAL, CUDA, system compilers, non-Python CLI binaries).
1. **Create or extend `pyproject.toml`** (and `environment.yml` for Mode B):
   - Start from [pyproject.toml Template](./assets/pyproject_template.toml) for standalone repos.
   - Inside a monorepo with a root `pyproject.toml`, inherit shared `[tool.ruff]` and `[tool.mypy]` settings and keep the project-level `pyproject.toml` minimal (metadata, dependencies, `[tool.pytest.ini_options]`).
   - For Mode B, start from [environment.yml Template](./assets/environment_template.yml) using `conda-forge` with `nodefaults`.
1. **Initialize & sync the environment**:
   - **Mode A (Pure `uv`)**:
     - Run `uv sync` to create `.venv` and install core + dev dependencies.
     - Run tools via `uv run pytest`, or activate `.venv` (`.venv\Scripts\Activate.ps1` / `.venv\Scripts\activate.bat` on Windows; `source .venv/bin/activate` on POSIX).
   - **Mode B (Hybrid Conda + `uv`)**:
     - Create and activate the Conda base environment: `conda env create -f environment.yml` then `conda activate <env-name>`.
     - Resolve and install Python dependencies into the active Conda environment: `uv sync --active` (prevents `uv` from creating a separate `.venv` that would lose access to Conda's native libraries).
     - See [Conda + uv Hybrid Guide](./references/conda-uv-hybrid-guide.md) for ABI-coupled packages, updating environments, and CI usage.
1. **Create empty `__init__.py` files** in `src/<package_name>/` and subpackages.
1. **Seed the first contract & failing test (TDD Gate 0–1)**:
   - Create `schema.py` (or `schema/`) and initial YAML under `config/`.
   - Create the matching unit test under `tests/unit/` (following `testing-standards`) and verify `pytest` runs cleanly from the root.
1. **Document architecture artifacts**:
   - Store Draw.io `.xml`/`.drawio` files in `.documentation/drawio/` and rendered `.png`/`.jpg` visuals in `.documentation/image/`.

## References & Templates

- Hybrid Conda + `uv` workflow, dependency split rules, and CI patterns: [Conda + uv Hybrid Guide](./references/conda-uv-hybrid-guide.md)
- Standalone `pyproject.toml` starter: [pyproject.toml Template](./assets/pyproject_template.toml)
- Conda base `environment.yml` starter (Mode B): [environment.yml Template](./assets/environment_template.yml)
