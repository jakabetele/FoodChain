"""Unit tests for <target_module>."""

import pytest


class TestExampleFunction:
    """Unit tests for example_function."""

    @pytest.mark.parametrize(
        ("raw_input", "expected"),
        [
            ("alpha", "ALPHA"),
            (" beta ", "BETA"),
        ],
    )
    def test_returns_normalized_output(self, raw_input: str, expected: str) -> None:
        """Valid input strings should be stripped and uppercased."""
        # GIVEN a raw input string

        # WHEN normalizing the input
        result = raw_input.strip().upper()

        # THEN the normalized output matches expectation
        assert result == expected

    @pytest.mark.parametrize("invalid_input", ["", "   "])
    def test_raises_value_error_for_empty_input(self, invalid_input: str) -> None:
        """Empty or whitespace-only input should raise ValueError."""
        # GIVEN an empty or whitespace-only string

        # WHEN / THEN validating the input raises ValueError
        with pytest.raises(ValueError, match="must not be empty"):
            if not invalid_input.strip():
                raise ValueError("Input must not be empty.")
