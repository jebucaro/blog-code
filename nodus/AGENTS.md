# Nodus agent guidelines

Nodus extracts knowledge graphs from text with the Gemini API and shows them in a Streamlit app.

## Gemini API guidelines

- Before writing Gemini API code, consult the `geminiDocs` MCP server
  (`gemini_search_docs` / `gemini_get_doc`) or `https://aistudio.google.com/llms.txt`.
  Any docs page is also available as Markdown by adding `.md` to its URL.
- Always use the current Google Gen AI SDK (`google-genai`). Never use the legacy
  `google-generativeai` SDK.
- Use the Interactions API (`client.interactions.create`) unless a specific feature requires
  `generateContent`. Nodus already uses it for extraction (`store=False`) and chat
  (`store=True` with `previous_interaction_id`).
- Use current recommended models (https://aistudio.google.com/docs/models) and avoid
  deprecated ones. Check https://aistudio.google.com/docs/deprecations before adding or
  keeping a model.
- Do not send `temperature`, `top_p` or `top_k` to `gemini-helium`: the server ignores or rejects
  them. `safety_settings` is rejected by the Interactions endpoint on the standard Gemini API.
- Optional: install the official skill with
  `npx skills add google-gemini/gemini-skills --skill gemini-api-dev --global`.

### Models and thinking levels

`src/nodus/settings.py` is the single source of truth: `AVAILABLE_MODELS`, `DEFAULT_MODEL`
and `MODEL_THINKING_LEVELS`. When Google adds, renames or retires a model, or changes the
thinking levels it supports (https://aistudio.google.com/docs/thinking):

1. Update those constants and the comments next to them.
2. Update `tests/test_settings.py` and `tests/test_app_thinking_levels.py`.
3. Update the model tables in `README.md` and the comments in `.env.example`.

The sidebar derives its thinking-level options from `MODEL_THINKING_LEVELS`; do not hard-code
levels in `app.py`.

## Python and dependencies

- Python 3.13. The version is set in `.python-version`, `requires-python` and ruff
  `target-version` in `pyproject.toml`, the `Dockerfile` and `.devcontainer/devcontainer.json`.
  Change all of them together.
- Manage dependencies with `uv`, not by editing `uv.lock` or pip-installing:
  - add or change: `uv add <package>` / `uv add --dev <package>`
  - upgrade everything: `uv lock --upgrade && uv sync --dev`
- Commands:
  - tests: `uv run pytest`
  - lint: `uv run ruff check`
  - types: `uv run mypy src`
  - app: `uv run streamlit run src/nodus/main.py`

## Streamlit

Before changing Streamlit code, use the `developing-with-streamlit` skill. It reads the docs
bundled with the installed Streamlit version. If the discovery script can't find a Python,
run it with the project interpreter:

```
.venv\Scripts\python.exe <skill-dir>\scripts\discover.py --project-dir <project-dir>
```

Use `width="stretch"` instead of `use_container_width`, and prefer native Streamlit elements
over custom HTML.

## Secrets

- Never read, print or commit `.env`. It holds `GEMINI_API_KEY`.
- Document new settings in `.env.example` only, and tell the user to update their own `.env`.
- Tests must not call the real Gemini API. Mock the client, and pin `GEMINI_MODEL` and
  `THINKING_LEVEL` with `monkeypatch.setenv` when a test depends on them, because the app loads
  `.env` on start.
