"""Pydantic boundary schemas for <package_name>."""

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field, field_validator


class ElementRole(StrEnum):
    """Supported structural roles for parsed code elements."""

    MODULE = "module"
    CLASS = "class"
    FUNCTION = "function"
    METHOD = "method"


class ElementRule(BaseModel):
    """Configuration rule mapping a language keyword to a structural role."""

    language: str = Field(description="Target programming language identifier.")
    element: str = Field(description="Language keyword or AST node name.")
    role: ElementRole = Field(
        description="Assigned structural role in the output model."
    )

    @field_validator("language", "element")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        """
        Ensure string identifiers are non-empty and trimmed.

        Args:
            value (str): Raw string value to validate.

        Returns:
            str: Trimmed non-empty string value.
        """
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Identifier fields must not be empty.")
        return cleaned


class AppConfig(BaseModel):
    """Top-level validated application configuration."""

    root_path: Path = Field(description="Entry-point directory path to analyze.")
    rules: list[ElementRule] = Field(
        default_factory=list, description="Active element rules."
    )
