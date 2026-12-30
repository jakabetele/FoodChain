"""Unit tests for foodchain.operation.dashboard (end-of-run Matplotlib analytics)."""

from pathlib import Path

from PIL import Image

from foodchain.operation.config_loader import apply_cli_overrides, load_config
from foodchain.operation.dashboard import generate_analytics_dashboard
from foodchain.operation.engine import run_simulation


class TestAnalyticsDashboard:
    """Unit tests for generate_analytics_dashboard."""

    def test_generates_readable_four_panel_png_dashboard(
        self, repo_root: Path, tmp_path: Path
    ) -> None:
        """Dashboard generator should save a valid high-resolution PNG artifact."""
        # GIVEN a completed 4-step simulation with non-zero metrics and world fields
        base = load_config(
            repo_root / "tests" / "config" / "yaml" / "minimal_simulation.yaml"
        )
        cfg = apply_cli_overrides(base, steps=4, seed=42)
        result, world, _ = run_simulation(cfg)
        out_png = tmp_path / "analytics_dashboard.png"

        # WHEN generating the end-of-run analytics dashboard
        written = generate_analytics_dashboard(result, world, out_png)

        # THEN a valid non-empty PNG image is created
        assert written == out_png
        assert out_png.is_file()
        assert out_png.stat().st_size > 1024
        with Image.open(out_png) as img:
            assert img.width >= 800
            assert img.height >= 600
