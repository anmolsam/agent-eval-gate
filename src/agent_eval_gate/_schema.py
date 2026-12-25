"""A deliberately small JSON Schema subset. Unknown keywords are errors."""

from __future__ import annotations

from collections.abc import Callable

from ._json import Data, array, fields, integer, mapping, number


def json_equal(value: object, expected: object) -> bool:
    """Compare JSON values recursively without equating true with 1."""
    if isinstance(value, bool) or isinstance(expected, bool):
        return value is expected
    if isinstance(value, list) and isinstance(expected, list):
        return len(value) == len(expected) and all(
            json_equal(a, b) for a, b in zip(value, expected, strict=True)
        )
    if isinstance(value, dict) and isinstance(expected, dict):
        return value.keys() == expected.keys() and all(
            json_equal(value[key], expected[key]) for key in value
        )
    return value == expected


_TYPES: dict[str, Callable[[object], bool]] = {
    "object": lambda x: isinstance(x, dict),
    "array": lambda x: isinstance(x, list),
    "null": lambda x: x is None,
    "string": lambda x: isinstance(x, str),
    "boolean": lambda x: isinstance(x, bool),
    "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool),
    "integer": lambda x: (
        (isinstance(x, int) and not isinstance(x, bool))
        or (isinstance(x, float) and x.is_integer())
    ),
}
_KEYWORDS = {
    "type",
    "required",
    "properties",
    "items",
    "enum",
    "minimum",
    "maximum",
    "minLength",
    "maxLength",
    "additionalProperties",
}


def validate_schema(value: object, at: str = "schema") -> None:
    schema = mapping(value, at)
    fields(schema, at, set(), _KEYWORDS)
    if "type" in schema and (
        not isinstance(schema["type"], str) or schema["type"] not in _TYPES
    ):
        raise ValueError(f"{at}.type must be one supported JSON type")
    if "enum" in schema:
        array(schema["enum"], f"{at}.enum", nonempty=True)
    required = array(schema.get("required", []), f"{at}.required")
    if not all(isinstance(key, str) for key in required) or len(set(required)) != len(required):
        raise ValueError(f"{at}.required must contain unique strings")
    for key, child in mapping(schema.get("properties", {}), f"{at}.properties").items():
        validate_schema(child, f"{at}.properties.{key}")
    if "items" in schema:
        validate_schema(schema["items"], f"{at}.items")
    if not isinstance(schema.get("additionalProperties", True), bool):
        validate_schema(schema["additionalProperties"], f"{at}.additionalProperties")
    for key in ("minimum", "maximum"):
        if key in schema:
            number(schema[key], f"{at}.{key}")
    for key in ("minLength", "maxLength"):
        if key in schema:
            integer(schema[key], f"{at}.{key}")
    for low, high in (("minimum", "maximum"), ("minLength", "maxLength")):
        if low in schema and high in schema and schema[low] > schema[high]:
            raise ValueError(f"{at}.{low} exceeds {high}")


def matches_schema(value: object, schema: Data) -> bool:
    if "type" in schema and not _TYPES[schema["type"]](value):
        return False
    if "enum" in schema and not any(json_equal(value, item) for item in schema["enum"]):
        return False
    if isinstance(value, dict):
        if any(key not in value for key in schema.get("required", [])):
            return False
        properties = schema.get("properties", {})
        for key, item in value.items():
            child = properties.get(key, schema.get("additionalProperties", True))
            if child is False or (isinstance(child, dict) and not matches_schema(item, child)):
                return False
    elif isinstance(value, list) and "items" in schema:
        return all(matches_schema(item, schema["items"]) for item in value)
    elif isinstance(value, str):
        return bool(
            schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", len(value))
        )
    elif isinstance(value, (float, int)) and not isinstance(value, bool):
        return bool(schema.get("minimum", value) <= value <= schema.get("maximum", value))
    return True
