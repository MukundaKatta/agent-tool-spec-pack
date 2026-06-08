"""Tests for the class-based registry API (``ToolSpecPack`` and friends).

These tests use only the Python standard library ``unittest`` so they run with
``python -m unittest discover -s tests`` without any third-party dependencies.
"""

import sys
import unittest
from pathlib import Path

# Make the ``src/`` layout importable when running from a fresh checkout
# (``python -m unittest discover -s tests``) without ``pip install -e .`` first.
_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from agent_tool_spec_pack import (
    ParameterSpec,
    ToolSpec,
    ToolSpecPack,
    spec_from_fn,
)


def search_web(query: str, limit: int = 10) -> list:
    """Search the web and return results."""
    return []


def no_args() -> str:
    """Returns a string."""
    return "ok"


class SpecFromFnTests(unittest.TestCase):
    def test_name(self):
        spec = spec_from_fn(search_web)
        self.assertEqual(spec.name, "search_web")

    def test_description(self):
        spec = spec_from_fn(search_web)
        self.assertIn("Search", spec.description)

    def test_required_param(self):
        spec = spec_from_fn(search_web)
        required = [p for p in spec.parameters if p.name == "query"]
        self.assertEqual(len(required), 1)
        self.assertTrue(required[0].required)
        self.assertEqual(required[0].type, "string")

    def test_optional_param(self):
        spec = spec_from_fn(search_web)
        optional = [p for p in spec.parameters if p.name == "limit"]
        self.assertEqual(len(optional), 1)
        self.assertFalse(optional[0].required)
        self.assertEqual(optional[0].type, "integer")

    def test_no_args(self):
        spec = spec_from_fn(no_args)
        self.assertEqual(spec.parameters, [])

    def test_param_descriptions(self):
        spec = spec_from_fn(search_web, param_descriptions={"query": "The search query"})
        q = next(p for p in spec.parameters if p.name == "query")
        self.assertEqual(q.description, "The search query")

    def test_skip_params(self):
        def fn(self, x: str) -> None:
            pass

        spec = spec_from_fn(fn, skip_params=["self"])
        self.assertTrue(all(p.name != "self" for p in spec.parameters))

    def test_var_args_are_skipped(self):
        def fn(a: str, *args, **kwargs) -> None:
            pass

        spec = spec_from_fn(fn)
        names = [p.name for p in spec.parameters]
        self.assertEqual(names, ["a"])

    def test_explicit_description_overrides_docstring(self):
        spec = spec_from_fn(search_web, description="Custom")
        self.assertEqual(spec.description, "Custom")


class ToolSpecExportTests(unittest.TestCase):
    def test_to_anthropic(self):
        spec = spec_from_fn(search_web)
        ant = spec.to_anthropic()
        self.assertEqual(ant["name"], "search_web")
        self.assertIn("input_schema", ant)
        self.assertEqual(ant["input_schema"]["type"], "object")
        self.assertIn("query", ant["input_schema"]["properties"])

    def test_to_openai(self):
        spec = spec_from_fn(search_web)
        oai = spec.to_openai()
        self.assertEqual(oai["type"], "function")
        self.assertEqual(oai["function"]["name"], "search_web")
        self.assertIn("parameters", oai["function"])

    def test_to_gemini(self):
        spec = spec_from_fn(search_web)
        gem = spec.to_gemini()
        self.assertEqual(gem["name"], "search_web")
        self.assertIn("parameters", gem)

    def test_required_params(self):
        spec = spec_from_fn(search_web)
        self.assertIn("query", spec.required_params)
        self.assertNotIn("limit", spec.required_params)

    def test_to_dict_round_trips_param_metadata(self):
        spec = spec_from_fn(search_web)
        d = spec.to_dict()
        self.assertEqual(d["name"], "search_web")
        names = {p["name"] for p in d["parameters"]}
        self.assertEqual(names, {"query", "limit"})


class ToolSpecPackTests(unittest.TestCase):
    def test_register_decorator(self):
        pack = ToolSpecPack()

        @pack.register
        def do_thing(x: str) -> None:
            """Does a thing."""

        self.assertIn("do_thing", pack)

    def test_register_with_args(self):
        pack = ToolSpecPack()

        @pack.register(description="Custom desc")
        def do_other(x: str) -> None:
            pass

        self.assertEqual(pack.get("do_other").description, "Custom desc")

    def test_add(self):
        pack = ToolSpecPack()
        pack.add(spec_from_fn(search_web))
        self.assertIn("search_web", pack)

    def test_add_is_chainable(self):
        pack = ToolSpecPack()
        returned = pack.add(spec_from_fn(search_web))
        self.assertIs(returned, pack)

    def test_len(self):
        pack = ToolSpecPack()
        pack.add(spec_from_fn(search_web))
        pack.add(spec_from_fn(no_args))
        self.assertEqual(len(pack), 2)

    def test_names(self):
        pack = ToolSpecPack()
        pack.add(spec_from_fn(search_web))
        self.assertIn("search_web", pack.names())

    def test_get_missing_raises(self):
        pack = ToolSpecPack()
        with self.assertRaises(KeyError):
            pack.get("nonexistent")

    def test_get_or_none(self):
        pack = ToolSpecPack()
        self.assertIsNone(pack.get_or_none("missing"))

    def test_to_anthropic(self):
        pack = ToolSpecPack()
        pack.add(spec_from_fn(search_web))
        schemas = pack.to_anthropic()
        self.assertEqual(len(schemas), 1)
        self.assertEqual(schemas[0]["name"], "search_web")

    def test_to_openai(self):
        pack = ToolSpecPack()
        pack.add(spec_from_fn(search_web))
        schemas = pack.to_openai()
        self.assertEqual(schemas[0]["type"], "function")

    def test_to_gemini(self):
        pack = ToolSpecPack()
        pack.add(spec_from_fn(search_web))
        schemas = pack.to_gemini()
        self.assertIn("parameters", schemas[0])

    def test_to_json(self):
        pack = ToolSpecPack()
        pack.add(spec_from_fn(search_web))
        self.assertIn("search_web", pack.to_json())


class ParameterSpecTests(unittest.TestCase):
    def test_to_schema(self):
        p = ParameterSpec(name="x", type="string", description="A value", required=True)
        schema = p.to_json_schema()
        self.assertEqual(schema["type"], "string")
        self.assertEqual(schema["description"], "A value")

    def test_enum(self):
        p = ParameterSpec(name="color", type="string", enum=["red", "green", "blue"], required=True)
        schema = p.to_json_schema()
        self.assertEqual(schema["enum"], ["red", "green", "blue"])

    def test_array_items_only_emitted_for_arrays(self):
        as_array = ParameterSpec(name="xs", type="array", items={"type": "string"})
        self.assertEqual(as_array.to_json_schema()["items"], {"type": "string"})
        as_string = ParameterSpec(name="s", type="string", items={"type": "string"})
        self.assertNotIn("items", as_string.to_json_schema())


class DirectToolSpecTests(unittest.TestCase):
    def test_required_params_property(self):
        spec = ToolSpec(
            name="t",
            description="d",
            parameters=[
                ParameterSpec(name="a", type="string", required=True),
                ParameterSpec(name="b", type="string", required=False),
            ],
        )
        self.assertEqual(spec.required_params, ["a"])


if __name__ == "__main__":
    unittest.main()
