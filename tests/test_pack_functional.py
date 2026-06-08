"""Tests for the functional, signature-driven API.

Covers ``pack`` / ``pack_many`` / ``pack_inspect``, the type-mapping layer, and
the docstring parsers. Standard-library ``unittest`` only.
"""

from __future__ import annotations

import dataclasses
import sys
import unittest
import warnings
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Optional, Union

# Make the ``src/`` layout importable when running from a fresh checkout
# (``python -m unittest discover -s tests``) without ``pip install -e .`` first.
_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from agent_tool_spec_pack import (
    Format,
    pack,
    pack_inspect,
    pack_many,
    parse_docstring,
    to_schema,
)
from agent_tool_spec_pack.type_mapping import to_schema as to_schema_direct


class Color(Enum):
    RED = "red"
    GREEN = "green"
    BLUE = "blue"


class Priority(Enum):
    LOW = 1
    HIGH = 2


@dataclasses.dataclass
class Point:
    x: int
    y: int
    label: str = "origin"


def sample(query: str, limit: int = 10) -> list:
    """Search something.

    Args:
        query: The query string.
        limit: Maximum number of results.
    """
    return []


class PackShapeTests(unittest.TestCase):
    def test_anthropic_shape(self):
        out = pack(sample, Format.ANTHROPIC)
        self.assertEqual(out["name"], "sample")
        self.assertEqual(out["description"], "Search something.")
        self.assertIn("input_schema", out)
        self.assertEqual(out["input_schema"]["required"], ["query"])
        self.assertEqual(
            out["input_schema"]["properties"]["query"]["description"],
            "The query string.",
        )

    def test_openai_shape(self):
        out = pack(sample, "openai")
        self.assertEqual(out["type"], "function")
        self.assertEqual(out["function"]["name"], "sample")
        self.assertIn("parameters", out["function"])

    def test_gemini_shape(self):
        out = pack(sample, Format.GEMINI)
        self.assertEqual(out["name"], "sample")
        self.assertIn("parameters", out)

    def test_bedrock_anthropic_matches_anthropic(self):
        self.assertEqual(
            pack(sample, Format.BEDROCK_ANTHROPIC),
            pack(sample, Format.ANTHROPIC),
        )

    def test_bedrock_llama_is_flat(self):
        out = pack(sample, Format.BEDROCK_LLAMA)
        self.assertEqual(out["name"], "sample")
        self.assertIn("parameters", out)
        self.assertNotIn("function", out)

    def test_string_format_is_accepted(self):
        self.assertEqual(pack(sample, "anthropic"), pack(sample, Format.ANTHROPIC))

    def test_default_format_is_anthropic(self):
        self.assertEqual(pack(sample), pack(sample, Format.ANTHROPIC))

    def test_default_value_recorded_in_schema(self):
        out = pack(sample, Format.ANTHROPIC)
        self.assertEqual(out["input_schema"]["properties"]["limit"]["default"], 10)

    def test_pack_many_preserves_order(self):
        def a() -> None:
            """A."""

        def b() -> None:
            """B."""

        names = [t["name"] for t in pack_many([a, b])]
        self.assertEqual(names, ["a", "b"])


class PackInspectTests(unittest.TestCase):
    def test_self_is_skipped(self):
        class C:
            def method(self, value: str) -> None:
                """Do it."""

        result = pack_inspect(C.method)
        self.assertIn("self", result.skipped)
        self.assertEqual([p.name for p in result.params], ["value"])

    def test_var_args_warn_and_skip(self):
        def fn(a: str, *args: int, **kwargs: str) -> None:
            """Variadic."""

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = pack_inspect(fn)
        self.assertEqual([p.name for p in result.params], ["a"])
        self.assertIn("args", result.skipped)
        self.assertIn("kwargs", result.skipped)
        self.assertTrue(any("can't represent" in str(w.message) for w in caught))

    def test_optional_param_not_required(self):
        def fn(name: Optional[str]) -> None:
            """F."""

        result = pack_inspect(fn)
        self.assertNotIn("name", result.required)

    def test_unannotated_param_yields_empty_schema(self):
        def fn(thing) -> None:  # noqa: ANN001 - intentionally unannotated
            """F."""

        result = pack_inspect(fn)
        self.assertEqual(result.params[0].schema, {})

    def test_anonymous_callable_name(self):
        result = pack_inspect(lambda x: x)
        self.assertEqual(result.name, "<lambda>")


class TypeMappingTests(unittest.TestCase):
    def test_primitives(self):
        self.assertEqual(to_schema(int)[0], {"type": "integer"})
        self.assertEqual(to_schema(float)[0], {"type": "number"})
        self.assertEqual(to_schema(str)[0], {"type": "string"})
        self.assertEqual(to_schema(bool)[0], {"type": "boolean"})
        self.assertEqual(to_schema(bytes)[0], {"type": "string", "format": "byte"})

    def test_public_reexport_matches_module(self):
        self.assertIs(to_schema, to_schema_direct)

    def test_list_of_str(self):
        schema, required = to_schema(list[str])
        self.assertEqual(schema, {"type": "array", "items": {"type": "string"}})
        self.assertTrue(required)

    def test_bare_list(self):
        self.assertEqual(to_schema(list)[0], {"type": "array"})

    def test_set_is_unique_array(self):
        schema, _ = to_schema(set[int])
        self.assertTrue(schema["uniqueItems"])
        self.assertEqual(schema["type"], "array")

    def test_dict_value_schema(self):
        schema, _ = to_schema(dict[str, int])
        self.assertEqual(schema["type"], "object")
        self.assertEqual(schema["additionalProperties"], {"type": "integer"})

    def test_optional_lowers_required(self):
        schema, required = to_schema(Optional[int])
        self.assertEqual(schema, {"type": "integer"})
        self.assertFalse(required)

    def test_pipe_optional_lowers_required(self):
        schema, required = to_schema(int | None)
        self.assertEqual(schema, {"type": "integer"})
        self.assertFalse(required)

    def test_multi_member_union_uses_any_of(self):
        schema, required = to_schema(Union[int, str])
        self.assertIn("anyOf", schema)
        self.assertEqual(len(schema["anyOf"]), 2)
        self.assertTrue(required)

    def test_literal_str(self):
        schema, _ = to_schema(Literal["a", "b"])
        self.assertEqual(schema["type"], "string")
        self.assertEqual(schema["enum"], ["a", "b"])

    def test_literal_int(self):
        schema, _ = to_schema(Literal[1, 2])
        self.assertEqual(schema["type"], "integer")

    def test_str_enum(self):
        schema, _ = to_schema(Color)
        self.assertEqual(schema["type"], "string")
        self.assertEqual(schema["enum"], ["red", "green", "blue"])

    def test_int_enum(self):
        schema, _ = to_schema(Priority)
        self.assertEqual(schema["type"], "integer")
        self.assertEqual(schema["enum"], [1, 2])

    def test_dataclass_becomes_object(self):
        schema, _ = to_schema(Point)
        self.assertEqual(schema["type"], "object")
        self.assertIn("x", schema["properties"])
        self.assertIn("y", schema["properties"])
        # ``label`` has a default, so it is not required.
        self.assertEqual(sorted(schema["required"]), ["x", "y"])

    def test_any_is_unconstrained(self):
        self.assertEqual(to_schema(Any)[0], {})

    def test_unknown_type_is_unconstrained(self):
        class Weird:
            pass

        self.assertEqual(to_schema(Weird)[0], {})


class GeminiCamelCaseTests(unittest.TestCase):
    def test_unique_items_becomes_camel_case(self):
        def fn(tags: set[str]) -> None:
            """F."""

        out = pack(fn, Format.GEMINI)
        prop = out["parameters"]["properties"]["tags"]
        self.assertIn("uniqueItems", prop)
        self.assertNotIn("unique_items", prop)

    def test_additional_properties_becomes_camel_case(self):
        def fn(mapping: dict[str, int]) -> None:
            """F."""

        out = pack(fn, Format.GEMINI)
        prop = out["parameters"]["properties"]["mapping"]
        self.assertIn("additionalProperties", prop)


class DocstringParserTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(parse_docstring(None), ("", {}))
        self.assertEqual(parse_docstring(""), ("", {}))

    def test_first_paragraph_only(self):
        desc, params = parse_docstring("Just a summary line.\n\nMore prose here.")
        self.assertEqual(desc, "Just a summary line.")
        self.assertEqual(params, {})

    def test_google_style(self):
        doc = (
            "Summary.\n\n"
            "Args:\n"
            "    name: The name to use.\n"
            "    count (int): How many.\n\n"
            "Returns:\n"
            "    Nothing.\n"
        )
        desc, params = parse_docstring(doc)
        self.assertEqual(desc, "Summary.")
        self.assertEqual(params["name"], "The name to use.")
        self.assertEqual(params["count"], "How many.")

    def test_google_continuation_line(self):
        doc = (
            "Summary.\n\n"
            "Args:\n"
            "    name: The name to use, which can\n"
            "        wrap onto a second line.\n"
        )
        _, params = parse_docstring(doc)
        self.assertEqual(params["name"], "The name to use, which can wrap onto a second line.")

    def test_rest_style(self):
        doc = (
            "Summary.\n\n"
            ":param name: The name.\n"
            ":type name: str\n"
            ":param count: The count.\n"
        )
        desc, params = parse_docstring(doc)
        self.assertEqual(desc, "Summary.")
        self.assertEqual(params["name"], "The name.")
        self.assertEqual(params["count"], "The count.")

    def test_numpy_style(self):
        doc = (
            "Summary.\n\n"
            "Parameters\n"
            "----------\n"
            "name : str\n"
            "    The name.\n"
            "count : int\n"
            "    The count.\n"
        )
        desc, params = parse_docstring(doc)
        self.assertEqual(desc, "Summary.")
        self.assertEqual(params["name"], "The name.")
        self.assertEqual(params["count"], "The count.")


if __name__ == "__main__":
    unittest.main()
