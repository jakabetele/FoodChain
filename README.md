# FoodChain v2

A modular, Structure-of-Arrays (SoA) vectorized multi-turn food chain ecosystem simulator built with Python 3.12, Pydantic v2, NumPy, Numba, SciPy, Pillow, Matplotlib, and bundled FFmpeg (`imageio-ffmpeg`).

Configure arbitrary species, typed predation/competition matrices, 12-gene heritable genomes with biophysical trade-offs, and multi-channel terrain maps in YAML; run reproducible multi-turn simulations from an activated `.venv`; stream frames asynchronously into an H.264 `.mp4` / `.gif` video; and generate an end-of-run 4-panel Matplotlib analytics dashboard.

*(The original v01 refactor is preserved under `src/foodchain_v01/` and `tests_v01/` for reference.)*

## Architecture Highlights

- **CPU-First, GPU-Ready Compute Backend (`src/foodchain/backend/`)**:
  - Contiguous `PopulationSoA` buffers (`float32` / `int16` / `bool`) with geometric growth and per-turn compaction.
  - Pluggable `ComputeBackend` protocol (`cpu_numba` via Numba `@njit(parallel=True)` today; drop-in ready for PyTorch/JAX GPU kernels).
  - Race-free parallel algorithms: cell-sorted spatial hash queries, two-phase propose-resolve predation & Hawk-Dove competitor contests, and two-pass proportional plant grazing & carcass scavenging.
- **Pluggable Tensor Policy Layer (`src/foodchain/policy/`)**:
  - Fixed 19-feature normalized observation tensor (`ObservationIndex`) and 3-action continuous output (`ActionIndex`: `delta_heading`, `speed_throttle`, `intent`).
  - Ships with Tier-1 **Utility Steering + Correlated Random Walk** (`utility`), ready for v2.1 Neuroevolution MLP or MARL (PPO) policies without changing the physics engine.
- **Genetics, Conservation & Biophysical Trade-Offs (`src/foodchain/operation/genetics.py`)**:
  - 12-gene heritable genome (`body_mass`, `lifespan`, `maturity_age`, `litter_size`, `base_speed`, `vision_range`, `stealth`, `base_combat`, `gregariousness`, `risk_tolerance`, `parental_investment`, `breeding_cooldown`).
  - Proper ecological distributions (Log-Normal, Beta, Poisson) and dual-layer physical units (EU / HU) + normalized `[0, 1]` ratios.
  - Sexual pair-encounter mating with fitness-weighted mate choice, conserved parental energy transfer, breeding cooldowns, and Kleiber ($M^{0.75}$) + vision + superlinear speed metabolic trade-offs.
- **Precomputed Multi-Channel Environment (`src/foodchain/operation/world_builder.py`)**:
  - Supports RGB PNG maps (`data/map_v00.png`–`map_v02.png`) and uniform YAML grids.
  - Precomputes per-species speed & effort tensors, obstacle Signed Distance Field (SDF) wall-sliding normals, shore-dilated drinkable masks, and Numba geodesic water-flow fields navigating around rock mountains.
  - Logistic plant biomass regrowth with seed-dispersal floor and decaying carcass layers.
- **High-Speed Direct Framebuffer + Async FFmpeg + Analytics Dashboard**:
  - Composes biomass-shaded terrain, splatted animals, and live population sparkline HUD directly in `uint8` pixel buffers (`operation/framebuffer.py`) piped to an asynchronous FFmpeg thread (`AsyncVideoWriter`).
  - Emits a 4-panel end-of-run Matplotlib analytics PNG (`operation/dashboard.py`): population & biomass trajectories, genetic trait drift, spatial predation hotspots, and grazing pressure heatmaps.

## Project Structure

```text
FoodChain/
├── data/
│   ├── map_v00.png                         # Uniform grass map (500x500)
│   ├── map_v01.png                         # Grass + river map (500x500)
│   └── map_v02.png                         # Grass + river + rock mountain map (500x500)
├── src/
│   ├── foodchain/                          # Active v2 package
│   │   ├── config/yaml/default.yaml        # Default 5-species v2 ecosystem YAML
│   │   ├── schema/                         # Pure Pydantic v2 data contracts
│   │   │   ├── genetics.py
│   │   │   ├── species.py
│   │   │   ├── terrain.py
│   │   │   ├── population.py
│   │   │   └── simulation.py
│   │   ├── backend/                        # CPU/GPU-swappable SoA compute layer
│   │   │   ├── protocol.py
│   │   │   ├── cpu_kernels.py
│   │   │   └── registry.py
│   │   ├── policy/                         # Pluggable tensor decision policies
│   │   │   ├── protocol.py
│   │   │   ├── utility.py
│   │   │   └── registry.py
│   │   ├── operation/                      # World builder, genetics, engine, rendering
│   │   │   ├── config_loader.py
│   │   │   ├── world_builder.py
│   │   │   ├── genetics.py
│   │   │   ├── engine.py
│   │   │   ├── framebuffer.py
│   │   │   ├── dashboard.py
│   │   │   └── exporter.py
│   │   ├── utils/                          # Custom logging, tracing & RNG samplers
│   │   │   ├── custom_logging.py
│   │   │   ├── custom_tracing.py
│   │   │   ├── rng.py
│   │   │   └── schema.py
│   │   └── main.py                         # `foodchain` CLI entry point
│   └── foodchain_v01/                      # Archived v01 reference implementation
├── tests/                                  # 3-tier unit, integration & E2E v2 tests
├── tests_v01/                              # Archived v01 tests
├── pyproject.toml
└── uv.lock
```

## Setup

Requires Python `>=3.12` and [`uv`](https://docs.astral.sh/uv/).

```powershell
# 1. Create/update .venv and install all dependencies + `foodchain` CLI
uv sync

# 2. Activate .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Windows cmd:
.venv\Scripts\activate.bat
# Linux / macOS:
source .venv/bin/activate
```

## Running a Simulation

With `.venv` activated, run `foodchain` from the repository root:

```powershell
# Default 80-turn simulation on data/map_v02.png -> outputs/simulation.mp4 + dashboard PNG
foodchain

# Custom 60-turn reproducible run with GIF, CSV trait metrics, and compact NPZ replay
foodchain --map data/map_v02.png --steps 60 --seed 42 --gif --csv --replay --output-dir outputs/run_01

# Long 400-turn evolutionary run rendering every 4th frame
foodchain --steps 400 --render-stride 4 --seed 42 --csv

# Custom YAML configuration file
foodchain --config path/to/custom.yaml
```

### CLI Options

| Flag | Description |
|---|---|
| `--config PATH` | Path to a v2 YAML configuration file (defaults to bundled `default.yaml`). |
| `--map PATH` | Override terrain map with an RGB PNG image (e.g., `data/map_v02.png`). |
| `--output-dir PATH` | Output directory for video, analytics PNG, and exports (default: `outputs`). |
| `--steps INT` | Maximum number of simulation epochs to execute. |
| `--mode {limited,endless}` | Termination policy: fixed step limit or stop on species collapse. |
| `--seed INT` | Fixed integer RNG seed for reproducible trajectories. |
| `--backend {cpu_numba}` | Compute backend implementation (default: `cpu_numba`). |
| `--policy {utility}` | Movement/decision policy backend (default: `utility`). |
| `--format {mp4,gif}` | Primary output video format (default: `mp4`). |
| `--gif` | Also export an animated `.gif` alongside primary `.mp4`. |
| `--render-stride INT` | Render one video frame every N epochs (default: `1`). |
| `--no-video` | Skip video encoding for fast parameter sweeps. |
| `--no-dashboard` | Skip generating the end-of-run Matplotlib analytics PNG. |
| `--csv` | Export per-epoch population counts, events, and mean evolved traits CSV. |
| `--replay` | Export compact compressed `.npz` replay archive. |
| `--log-level {DEBUG,INFO,WARNING,ERROR}` | Control stdout and `logs/` file logging verbosity (default: `INFO`). |

## Verification

Run the full 3-tier test suite, coverage gate, linter, and static type checker inside `.venv`:

```powershell
pytest --cov
ruff check src/foodchain/ tests/
mypy src/foodchain/ tests/
```
