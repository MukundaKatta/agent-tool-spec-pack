# agent-tool-spec-pack

Convert Python function signatures into the tool / function-calling schemas that
Anthropic, OpenAI, Google Gemini, and Amazon Bedrock expect — with **zero runtime
dependencies**.

Write a normal, type-annotated Python function (with a normal docstring) and get
back a ready-to-send tool definition for whichever provider you are calling. Type
hints become JSON Schema types, and `Args:` / `:param:` / numpy-style docstring
sections become per-parameter descriptions.

```python
from agent_tool_spec_pack import pack, Format

def search_web(query: str, limit: int = 10) -> list:
    """Search the web and return matching results.

    Args:
        query: The search query string.
        limit: Maximum number of results to return.
    """
    ...

tool = pack(search_web, Format.ANTHROPIC)
```

```json
{
  "name": "search_web",
  "description": "Search the web and return matching results.",
  "input_schema": {
    "type": "object",
    "properties": {
      "query": {"type": "string", "description": "The search query string."},
      "limit": {"type": "integer", "description": "Maximum number of results to return.", "default": 10}
    },
    "required": ["query"]
  }
}
```

## Install

```bash
pip install agent-tool-spec-pack
```

Or from a checkout:

```bash
pip install -e .
```

Requires Python 3.10+. No third-party runtime dependencies.

## Two APIs

The package ships two complementary entry points. Both produce the same provider
shapes — pick whichever fits your code.

### 1. Functional API — `pack(fn, format)`

Best when you have plain functions and want a one-shot conversion. It reads type
hints, parses the docstring, and emits the provider shape.

```python
from agent_tool_spec_pack import pack, pack_many, Format

anthropic_tool = pack(search_web, Format.ANTHROPIC)
openai_tool    = pack(search_web, Format.OPENAI)
gemini_tool    = pack(search_web, "gemini")          # strings work too

# Convert a whole list in one call (order preserved):
tools = pack_many([search_web, send_email], Format.OPENAI)
```

Supported `Format` values:

| `Format`                  | Provider                                   |
| ------------------------- | ------------------------------------------ |
| `Format.ANTHROPIC`        | Anthropic Messages API (`input_schema`)    |
| `Format.OPENAI`           | OpenAI Chat Completions (`type: function`) |
| `Format.GEMINI`           | Google Gemini (camelCased schema keys)     |
| `Format.BEDROCK_ANTHROPIC`| Anthropic on Amazon Bedrock                |
| `Format.BEDROCK_LLAMA`    | Llama on Amazon Bedrock (flat function)    |

### 2. Registry API — `ToolSpecPack`

Best when you want to accumulate tools (e.g. via a decorator) and export the whole
set at once.

```python
from agent_tool_spec_pack import ToolSpecPack

pack_ = ToolSpecPack()

@pack_.register
def search_web(query: str, limit: int = 10) -> list:
    """Search the web and return results."""
    ...

@pack_.register(description="Send an email")
def send_email(to: str, subject: str, body: str) -> bool:
    ...

# Export every registered tool to any provider:
anthropic_tools = pack_.to_anthropic()
openai_tools    = pack_.to_openai()
gemini_tools    = pack_.to_gemini()
json_blob       = pack_.to_json()        # Anthropic shape, pretty-printed
```

## Type mapping

Annotations are mapped to JSON Schema automatically:

| Python annotation              | JSON Schema                                              |
| ------------------------------ | ------------------------------------------------------- |
| `str`                          | `{"type": "string"}`                                    |
| `int`                          | `{"type": "integer"}`                                   |
| `float`                        | `{"type": "number"}`                                    |
| `bool`                         | `{"type": "boolean"}`                                   |
| `bytes`                        | `{"type": "string", "format": "byte"}`                  |
| `list[str]`                    | `{"type": "array", "items": {"type": "string"}}`        |
| `set[int]` / `frozenset[int]`  | `{"type": "array", "uniqueItems": true, ...}`           |
| `dict[str, int]`               | `{"type": "object", "additionalProperties": {...}}`     |
| `Optional[T]` / `T \| None`    | schema of `T`, and the parameter becomes **not** required |
| `Union[A, B]`                  | `{"anyOf": [schema(A), schema(B)]}`                     |
| `Literal["a", "b"]`            | `{"type": "string", "enum": ["a", "b"]}`                |
| `enum.Enum` subclass           | `{"enum": [...]}` with the inferred element type        |
| `@dataclass`                   | `{"type": "object", "properties": {...}, "required": [...]}` |
| unannotated / `Any` / unknown  | `{}` (the JSON Schema "anything" idiom)                  |

A parameter is **required** unless it has a default value or its annotation admits
`None` (`Optional[T]` / `T | None`).

## Docstrings

`pack` recognizes three docstring styles and uses the first one that yields
structured parameters. The first paragraph always becomes the tool `description`.

- **Google** — `Args:` / `Arguments:` / `Parameters:` sections.
- **reStructuredText** — `:param name:` fields.
- **numpy** — `Parameters` heading underlined with dashes.

## Inspecting without shaping

`pack_inspect` runs only the inspection step and returns an `InspectionResult`
(name, description, parameters, the `required` list, and any `skipped` params such
as `self`, `*args`, `**kwargs`). Useful for debugging or building a custom shape:

```python
from agent_tool_spec_pack import pack_inspect

result = pack_inspect(search_web)
print(result.name)          # "search_web"
print(result.required)      # ["query"]
print(result.skipped)       # []
```

## API reference

| Symbol             | Kind     | Description                                              |
| ------------------ | -------- | ------------------------------------------------------- |
| `pack`             | function | Convert one callable to a provider tool schema.         |
| `pack_many`        | function | Convert an iterable of callables, preserving order.     |
| `pack_inspect`     | function | Inspect a callable; returns an `InspectionResult`.      |
| `to_schema`        | function | Map a single annotation to `(schema, is_required)`.     |
| `parse_docstring`  | function | Parse a docstring into `(description, {param: doc})`.   |
| `Format`           | enum     | Target provider shape.                                  |
| `InspectionResult` | dataclass| Intermediate inspection output.                         |
| `ParamInfo`        | dataclass| One inspected parameter.                                |
| `ToolSpecPack`     | class    | Registry of tools with bulk multi-provider export.      |
| `ToolSpec`         | class    | A single provider-agnostic tool specification.          |
| `ParameterSpec`    | class    | A single parameter within a `ToolSpec`.                 |
| `spec_from_fn`     | function | Build a `ToolSpec` from a function signature.           |

## Development

The package is fully type-annotated and ships a `py.typed` marker (PEP 561).

Run the test suite with the standard library only — no third-party test deps:

```bash
python -m unittest discover -s tests -v
```

A pytest + ruff workflow is also available via the optional `dev` extra:

```bash
pip install -e ".[dev]"
ruff check src/ tests/
```

## License

MIT — see [LICENSE](LICENSE).
