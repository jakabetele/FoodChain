# Strict Google Docstring Specification

Every function must follow this exact structure:

1. **Opening summary**: One-line description, strictly under 95 characters, ending with `.`.
1. **Optional detailed description**: Separated from the summary by a blank line; 2 to 3 lines, each strictly under 95 characters, ending with `.`.
1. **`Args:` section**: List every parameter with its type in parentheses and a sub-95-character description ending with `.` (omit `Args:` only when the function takes zero parameters).
1. **`Returns:` section**: Present the return type and its role in a sub-95-character description ending with `.`, or `None.` when the function returns nothing.
1. **`Raises:` section** *(when applicable)*: Document explicit exceptions raised by the function, ending with `.`.

## Template

```python
def example_function(argument_00: str, argument_01: list[str]) -> dict[str, int]:
    """
    One line short description under 95 characters.

    Optional two to three line detailed explanation describing why this
    operation exists and any important boundary invariants.

    Args:
        argument_00 (str): Description of the first argument under 95 chars.
        argument_01 (list[str]): Description of the second argument under 95 chars.

    Returns:
        dict[str, int]: Mapping returned for downstream aggregation.
    """
    ...
```

## Void Function Example

```python
def save_report(output_path: Path, content: str) -> None:
    """
    Write the rendered report text to the target output file.

    Args:
        output_path (Path): Destination file path for the rendered report.
        content (str): UTF-8 text payload to persist on disk.

    Returns:
        None.
    """
    output_path.write_text(content, encoding="utf-8")
```

## Checklist

- [ ] Every line inside the docstring is `< 95` characters.
- [ ] Summary line ends with `.`.
- [ ] Every `Args:` entry includes `(type)` and ends with `.`.
- [ ] `Returns:` is always present (uses `None.` for void functions) and ends with `.`.
- [ ] Test functions use a concise outcome-oriented one-line docstring ending with `.`.
