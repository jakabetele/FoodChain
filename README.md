# FoodChain

A config-driven, multi-turn food chain ecosystem simulator built with Python 3.12, Pydantic v2, NumPy, Matplotlib, and bundled FFmpeg (`imageio-ffmpeg`).

Configure arbitrary species, food webs, and multi-terrain maps in YAML, run reproducible multi-turn simulations from the terminal inside an activated `.venv`, and generate two-panel MP4/GIF simulation videos (spatial ecosystem map + live population curves) with optional CSV history exports.

## Features

- **YAML + Pydantic Configuration**: All species traits, food web relationships, terrain palettes, stopping rules, and rendering options live in validated YAML files ([default.yaml](src/foodchain/config/yaml/default.yaml)).
- **Multi-Terrain Maps**: Load maps directly from RGB PNG images (`data/map_v00.png`–`map_v02.png`) or generate uniform grids in YAML, with enforced terrain mobility (`rock` impassable, `water` slows movement, `grass` grazed & regenerating).
- **Multi-Turn Ecosystem Dynamics**: Seeded, reproducible turns covering bounded movement, nearest-first spatial predator-prey hunting, non-negative sequential grazing, terrain regeneration, aging, natural mortality, and energy-bounded female reproduction.
- **Headless Video & Data Output**: Generates H.264 `.mp4` videos out of the box (no system `ffmpeg` install required), with optional `--gif` animated GIF and `--csv` population/animal coordinate exports.
- **TDD & Quality Gates**: 3-tier `unit`, `integration`, and `e2e` pytest suite with ≥90% coverage enforcement, Ruff linting, and Mypy static type checking.

## Project Structure

```text
FoodChain/
├── data/
│   ├── map_v00.png                     # Uniform grass map (500x500)
│   ├── map_v01.png                     # Grass + water river map (500x500)
│   └── map_v02.png                     # Grass + water + impassable rock map (500x500)
├── src/
│   └── foodchain/
│       ├── config/yaml/default.yaml    # Default 5-species ecosystem configuration
│       ├── schema/                     # Pydantic BaseModel contracts & StrEnums
│       │   ├── animal.py
│       │   ├── terrain.py
│       │   └── simulation.py
│       ├── operation/                  # Procedural simulation & I/O pipeline
│       │   ├── config_loader.py
│       │   ├── map_builder.py
│       │   ├── biology.py
│       │   ├── engine.py
│       │   ├── renderer.py
│       │   └── exporter.py
│       ├── utils/                      # Custom file/stdout logging, tracing & RNG helpers
│       │   ├── custom_logging.py
│       │   ├── custom_tracing.py
│       │   ├── rng.py
│       │   └── schema.py
│       └── main.py                     # `foodchain` CLI entry point
├── tests/
│   ├── config/yaml/                    # Test-scoped YAML fixtures
│   ├── unit/                           # Isolated unit tests per module
│   ├── integration/                    # Multi-component & real PNG map tests
│   └── e2e/                            # Installed CLI subprocess verification
├── pyproject.toml
└── uv.lock
```

## Setup

Requires Python `>=3.12` and [`uv`](https://docs.astral.sh/uv/).

```powershell
# 1. Create .venv and install all dependencies + the `foodchain` CLI
uv sync

# 2. Activate the virtual environment
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Windows cmd:
.venv\Scripts\activate.bat
# Linux / macOS:
source .venv/bin/activate
```

## Running a Simulation

With `.venv` activated, run `foodchain` directly from the repository root:

```powershell
# Run default 50-turn simulation on data/map_v02.png -> outputs/simulation.mp4
foodchain

# Run a 30-turn reproducible simulation with MP4, GIF, and CSV exports
foodchain --map data/map_v02.png --steps 30 --seed 42 --gif --csv --output-dir outputs/run_01

# Run in endless mode until fewer than min_species survive (capped by --steps)
foodchain --mode endless --steps 150 --seed 7

# Run with a custom YAML configuration file
foodchain --config path/to/my_ecosystem.yaml
```

### CLI Options

| Flag | Description |
|---|---|
| `--config PATH` | Path to a YAML configuration file (defaults to bundled `default.yaml`). |
| `--map PATH` | Override terrain map with a PNG image file (e.g., `data/map_v01.png`). |
| `--output-dir PATH` | Directory for video and optional CSV artifacts (default: `outputs`). |
| `--steps INT` | Maximum number of simulation turns to execute. |
| `--mode {limited,endless}` | Termination policy: fixed step limit or stop on species collapse. |
| `--seed INT` | Fixed RNG seed for reproducible trajectories. |
| `--format {mp4,gif}` | Primary output video format (default: `mp4`). |
| `--gif` | Also export an animated `.gif` alongside the primary `.mp4`. |
| `--csv` | Export `<stem>_population.csv` and `<stem>_animals.csv`. |
| `--no-video` | Run simulation without encoding a video file. |
| `--log-level {DEBUG,INFO,WARNING,ERROR}` | Control stdout and `logs/` file logging verbosity (default: `INFO`). |

## Configuration

See [src/foodchain/config/yaml/default.yaml](src/foodchain/config/yaml/default.yaml) for a complete example. Key sections:

- **`map`**: Choose `source: "image"` (with `image_path` and RGB-to-terrain `terrains` palette) or `source: "uniform"` (with `width`, `height`, and `default_terrain`). Each terrain defines `initial_nutrition`, `max_nutrition`, `regeneration_rate`, and `mobility_factor` (`0.0` = impassable obstacle).
- **`food_web`**: Maps each species to its edible prey species and/or terrain types. Cross-validated so unknown predators or food targets fail fast at load time.
- **`populations`**: List of initial spawn counts paired with species trait contracts (`initial_energy`, `nutrition_value`, `feed_range`, `life_expectancy`, `maturity`, `fertility`, `min_energy_to_breed`, `breeding_cost_per_offspring`, `mobility`, `unit_energy_consumption`, `fight_stat`, `fight_cost`).
- **`simulation`**: Controls `run_mode`, `max_steps`, `min_species`, `seed`, and `max_move_attempts`.
- **`render`**: Controls `enabled`, `video_format`, `also_export_gif`, `export_csv`, `fps`, `figsize`, `dpi`, `output_dir`, and `filename_stem`.

## Development & Verification

Run the full test suite, coverage gate, linter, and static type checker inside `.venv`:

```powershell
# Run unit, integration, and E2E tests with >=90% coverage enforcement
pytest --cov

# Lint with Ruff
ruff check src/ tests/

# Static type check with Mypy
mypy src/ tests/
```
