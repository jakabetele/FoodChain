---
name: pydantic-yaml-config
description: >-
  Config-driven Python architecture using YAML configuration files,
  pydantic.BaseModel contracts, @field_validator content checks, and StrEnum
  deterministic outputs. Use when designing schemas, YAML config hierarchies,
  runtime and test configs, or structured LLM response models.
argument-hint: Config file, schema module, or Pydantic contract to design
---

# Pydantic & YAML Configuration Standards

All configurable behavior must live in `.yaml` files and be validated at system boundaries through `pydantic.BaseModel` schemas. Zero magic strings, hardcoded URLs, table names, or language-tag mappings belong in procedural code.

## When to Use

- Creating or updating configuration files (`src/<package>/config/yaml/*.yaml`, or test configs under `tests/`).
- Designing `schema.py` or a `schema/` package for boundary data, CLI/service configs, or external payloads.
- Defining deterministic structured outputs for LLMs or evaluation pipelines (`StrEnum` + `Field(description=...)`).

## Core Rules

1. **Strict Schema / Logic Separation**:
   - Place all `pydantic.BaseModel` contracts in `schema.py` (small packages) or a dedicated `schema/` subpackage (larger multilayered packages, mirroring module names).
   - Keep `schema/__init__.py` empty.
   - Procedural modules import schemas and other procedural modules; schemas never import procedural logic.
1. **Environment-Partitioned YAML**:
   - Runtime configs live in `src/<package>/config/yaml/`. Test configs never live under `src/`: a config used by one test sits next to it, and one shared across test levels goes in `tests/config/yaml/` (Development Constitution 7.5).
   - Support composable YAML includes when configs share common sub-blocks (e.g., `load_yaml_with_includes(config_root / "pipeline.yaml")`).
1. **Type + Content Validation at the Boundary**:
   - Use modern Python 3.10+ types (`str | None`, `Path`, `list[str]`, `Literal[...]`).
   - Use `@field_validator("<field>")` + `@classmethod` for semantic/content checks (e.g., enforcing `https://` prefixes, normalizing string `"None"` to `None`, validating non-empty strings or path suffixes).
   - Fail fast with descriptive `ValueError` messages naming the offending field and constraint.
1. **Deterministic `StrEnum` & Rich `Field` Descriptions**:
   - Use `enum.StrEnum` for finite classification/status sets (especially LLM structured outputs and role/element taxonomies).
   - Add clear `Field(description=...)` metadata on boundary and LLM response models.
1. **Test Every Schema Contract**:
   - Pair every schema with unit tests in `tests/unit/.../schema/` covering valid instantiation matrices and invalid-field `pytest.raises(ValidationError)` cases (see `testing-standards`).

## References & Templates

- Detailed validator, `StrEnum`, and YAML-loading patterns: [Validation and Enum Patterns](./references/validation-and-enum-patterns.md)
- Starter Pydantic schema module: [Schema Template](./assets/schema_template.py)
- Starter YAML config file: [Config Template](./assets/config_template.yaml)
