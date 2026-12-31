# Nodus

Nodus uses Google Gemini to extract entities and relationships from text, and draws them as an
interactive graph.

## Start here

If knowledge graphs are new to you, read these before the app code.

1. [`docs/CONCEPTS.md`](docs/CONCEPTS.md) explains nodes, relationships and the pipeline on one page.
2. [`notebooks/01_knowledge_graph_basics.ipynb`](notebooks/01_knowledge_graph_basics.ipynb) builds a
   graph from text with one Gemini call. It does not import `nodus`. Run `uv sync --dev`, then
   `uv run jupyter lab`. The notebook reads `GEMINI_API_KEY` from your environment or `.env`, and
   asks for it if neither has it.

The notebook's sample texts are in [`examples/`](examples/).

## Features

- Gemini extracts nodes (entities) and relationships from text.
- PyVis draws a graph you can explore.
- Transcript mode turns meetings, videos and podcasts into a graph of who said what, with decisions
  and action items.
- You can choose between Flash-Lite, Helium, Neon and Carbon models.
- You can upload a text file or paste text.
- You can download the graph as HTML or the data as JSON.
- The app counts nodes and relationships by type.
- Nodus removes duplicate relationships.
- The web interface is a Streamlit app that shows results in tabs.

## Prerequisites

- Python 3.13 or higher
- [uv](https://docs.astral.sh/uv/getting-started/installation/), a Python package manager
- A [Google Gemini API key](https://ai.google.dev/)

## Installation

### 1. Install dependencies with uv

```bash
# Install all dependencies. uv creates the virtual environment.
uv sync
```

This command creates a virtual environment in `.venv/`, installs the dependencies listed in
`pyproject.toml` and records their versions in `uv.lock`.

### 2. Configure environment variables

Create a `.env` file in the project root:

```bash
# Required
GEMINI_API_KEY=your_gemini_api_key_here

# Optional. These are the defaults.
GEMINI_MODEL=gemini-helium
THINKING_LEVEL=default
INPUT_TYPE=document
VIZ_THEME=dark
```

You can also enter the API key in the app's sidebar.

## Usage

### Run the web app

```bash
uv run streamlit run src/nodus/main.py
```

Streamlit starts a server and opens `http://localhost:8501` in your browser.

### Use the web interface

1. Enter your Gemini API key in the sidebar if it is not in `.env`.
2. Select a model:
   - `gemini-3.5-flash-lite` is the fastest and cheapest.
   - `gemini-helium` is the default. It is fast, uses few tokens and suits everyday texts.
   - `gemini-4-neon` is a frontier model that responds fast. It needs the paid tier.
   - `gemini-4-carbon` is the most capable and reasons the most. It needs the paid tier.
3. Choose an input type, either `Document` (default) or `Transcript (meeting, video, podcast)`.
   See [Transcripts](#transcripts). Transcript mode disables the "Use executive summary to build
   knowledge graph" checkbox, because a summary drops who said what. The app still shows the summary.
4. Pick a thinking level if you want one. "Model default" uses the model's built-in level, which is
   High on `gemini-helium` and `gemini-4-neon`, Medium on `gemini-4-carbon` and Minimal on
   `gemini-3.5-flash-lite`.
   - A higher level takes longer and can extract better. Extra high can overthink a simple text, so
     prefer High or lower.
   - The sidebar lists the levels the selected model supports. See the table under
     [Available models](#available-models). If you switch to a model that lacks the selected level,
     the level resets to "Model default".
   - The level applies to graph extraction. The executive summary and chat use the built-in level.
   - Low or Medium on the default model makes graph extraction cheaper.

   The "Use executive summary to build knowledge graph" checkbox is off by default. Nodus then builds
   the graph from your full text, which keeps the dates, numbers and reasons that fill each `context`.
   If you turn it on, Nodus builds a higher-level graph from the summary and loses most fine detail.
5. Upload a `.txt` or `.md` file, or paste text into the text area.
6. Click "Extract" to generate the graph.
7. View the results in four tabs:
   - Summary shows the document summary.
   - Graph shows the interactive graph. You can drag, zoom and hover for details. The filter at the
     bottom left shows or hides relationships by type, with "All" and "None" shortcuts. Filtering
     does not move the nodes.
   - Raw data shows tables of nodes and relationships, plus the full JSON. Relationships are sorted
     by type, then source, then target.
   - Statistics shows counts and distributions.

   Below the tabs, the Chat section answers questions about the document from the original text.
   Each answer ends with an Evidence section. It quotes the document and lists separately any fact
   taken from the relationship list. The model writes the quotes and can get them wrong, so check
   important ones against the source.
8. Download the HTML graph or the JSON data.
9. Click "Clear" to reset and start over.

### Example text

Try this sample text:

```
Alice Johnson is a 34-year-old software engineer living in San Francisco.
She works at TechCorp as a senior developer and specializes in machine learning.
Alice enjoys hiking in her free time and often visits Yosemite National Park on weekends.
She graduated from Stanford University with a degree in Computer Science in 2012.
```

## Project structure

```
Nodus/
├── src/nodus/
│   ├── models.py          # Pydantic models (Node, Relationship, KnowledgeGraph)
│   ├── extractor.py       # Gemini API calls for extraction
│   ├── visualizer.py      # PyVis graph drawing
│   ├── app.py             # Streamlit web application
│   ├── settings.py        # Configuration and settings
│   └── main.py            # Application entry point
├── pyproject.toml         # Project metadata and dependencies
├── uv.lock                # Locked dependency versions
├── .env.example           # Environment variables (rename this to .env)
└── README.md              # This file
```

## Core architecture

### 1. Extraction (`extractor.py`)
- Asks Gemini for JSON that follows a schema.
- Requires lowercase ids and uppercase relationship types.
- Tells the model to use one node for each entity, even when the text names it in several ways.
- Returns a validated `KnowledgeGraph`.

### 2. Data models (`models.py`)
- A `Node` has `id`, `label`, `type` and an optional `context`.
- A `Relationship` has `id`, `type`, `source_node_id`, `target_node_id` and an optional `context`.
- A `KnowledgeGraph` holds the nodes and relationships.
- The models generate missing labels and remove duplicate relationships.
- `context` is a supporting detail of up to 200 characters, such as a date, number or short quote.
  The model fills it when the text has something to add, and it is often empty. Graph tooltips and
  the Raw data tables show it. Chat does not receive it, only the relationship list.

### 3. Drawing (`visualizer.py`)
- Creates interactive HTML graphs with PyVis.
- Gives each node type a fixed color in each theme. A relationship's color comes from a hash of its
  type name.
- Offers dark and light themes and a physics simulation.
- Leaves out self-referencing and invalid relationships.
- Adds a filter that shows or hides relationships by type without moving nodes.

### 4. Web interface (`app.py`)
- A Streamlit app that keeps its state between reruns.
- Accepts uploaded text files.
- Shows the Summary, Graph, Raw data and Statistics tabs, with Chat below them.
- Chat answers from the original text. It also gets the list of extracted relationships, which helps
  it name entities consistently.
- Exports HTML and JSON.

## Configuration

### Available models

Nodus supports four Gemini models, listed from fastest to most capable.

| Model | Best for | Thinking levels | Free tier |
|-------|----------|-----------------|-----------|
| `gemini-3.5-flash-lite` | Quick extractions, small texts, lowest cost | minimal (default), low, medium, high | Yes |
| `gemini-helium` | Everyday texts, balanced speed and quality (default) | minimal, low, medium, high (default), xhigh | Yes |
| `gemini-4-neon` | Complex texts that need frontier-level reasoning, fast | low, medium, high (default), xhigh | No |
| `gemini-4-carbon` | The hardest texts, highest accuracy | low, medium (default), high | No |

If `GEMINI_MODEL` names a model outside this list, such as the retired `gemini-4-hydrogen`, the app
uses `gemini-helium`. The app rejects at startup a `THINKING_LEVEL` that the model does not support.

### Transcripts

Choose `Transcript (meeting, video, podcast)` as the input type, or set `INPUT_TYPE=transcript`,
when the text is a conversation or a talk. The result is an overview, not a record of every sentence.
Nodus aims for about 10 to 30 statements, decisions and action items for an hour of conversation.

The graph contains:

- People, with their role, title and company when the transcript states them. Nodus takes this from
  the transcript alone.
- Important statements, decisions and action items as their own nodes. Each links to its speaker
  (`STATED`, `PROPOSED`, `RAISED`, `ASKED`, `DECIDED`, `COMMITTED_TO` and so on) and, with `ABOUT`,
  to what it concerns.
- Timestamps, when the transcript has them, at the end of a node's `context`.

Nodus works out from the text how speakers are marked. It requires no fixed format.

| Transcript | Who said what | Who a person is |
|---|---|---|
| Any speaker marks (`Maria:`, `[Speaker 2]`, `>> DAN`) | Works | Works when introduced or addressed by name; otherwise the label is kept |
| Timeline only, one speaker | Works; everything belongs to the presenter | Works if they introduce themselves |
| Timeline only, several speakers | Partial; only where the conversation makes it obvious | Works for anyone introduced or named |

Nodus never guesses a speaker. It keeps an important statement with an unknown speaker, links it to
its topic and writes `speaker not identified` in its `context`. It keeps a speaker link only if both
ends match an existing node by id or name. Case, spaces and punctuation are ignored, and there is no
fuzzy matching. Graph repair drops the other speaker links and reports them in its caption as
"dropped N unverifiable speaker link(s)".

Transcript mode adds four node types:

- `topic`: a subject the conversation spends real time on
- `statement`: an important claim, proposal, concern, question or fact
- `decision`: something the group settled
- `action_item`: something someone undertook to do

Document mode never uses these types.

Known limits:

- A misspelled name in the transcript becomes a separate or wrong person.
- With no speaker marks and several speakers, attribution is partial at best.
- Nodus cannot know a name that nobody says in the recording.
- The 100,000-character input limit is about an hour of speech.
- Chat answers from the transcript and does not follow the graph's attribution rule. On transcripts
  without speaker marks, check who said what against the recording.

Sample transcripts to try are in `tests/fixtures/transcript_*.txt`.

### Themes

Set `VIZ_THEME` in `.env`, or change it in code.
- `light` has a white background.
- `dark` has a dark background. It is the default.

### Content safety

Nodus calls Gemini through the Interactions API, which does not support the adjustable
`safety_settings` for harassment, hate speech, sexually explicit and dangerous content. Those filters
default to Off. Only Gemini's always-on core protections, such as child safety, apply. Keep this in
mind if you send it untrusted or user-submitted text.

### Chat data retention

Graph extraction uses `store=False` (see `extractor.py`), so Gemini does not keep your text or graph.

Chat uses `store=True`, so Gemini keeps the conversation on its servers for follow-up questions.
Gemini keeps it for 55 days on the paid tier and 1 day on the free tier.

The first question of a chat session sends the full source text, not only the graph. Gemini keeps
that text for the same period. Earlier versions of this app sent only the graph. Follow-up questions
do not send the document again, but Gemini replays it on its servers, so it counts as input tokens on
every turn. This applies when you use Chat. Extracting again or clicking "Clear" starts a new
conversation.

The current `google-genai` SDK continues a response that reaches the output limit by sending
follow-up requests. This is rare for typical documents. Each follow-up request bills the input again.

## Development

### Project dependencies

- `google-genai` calls the Gemini API.
- `pydantic` validates data.
- `pydantic-settings` reads settings from environment variables.
- `pyvis` draws the interactive graph.
- `streamlit` runs the web app.

## Docker deployment

The Dockerfile uses uv and Python 3.13-slim.

```bash
# 1. Start Docker Desktop, then build the image
docker build -t nodus:latest .

# 2. Run with an environment variable
docker run -p 8501:8501 -e GEMINI_API_KEY=your_key_here nodus:latest

# 3. Or use your .env file
docker run -p 8501:8501 --env-file .env nodus:latest

# 4. Open http://localhost:8501
```

The Docker image leaves out `.env` for security. Pass environment variables at run time with `-e` or
`--env-file`. You do not need to rebuild after changing them.

## Troubleshooting

### API key issues
- Check that your Gemini API key is valid and has quota left.
- Check that the key is in `.env` or entered in the sidebar.

### Model not available
- Check the spelling of the model name.
- Some models are not available in every region.

### File upload errors
- Upload UTF-8 text files.
- If a file fails, convert it to plain text.

### Graph not loading
- Check the browser console for JavaScript errors.
- Disable browser extensions that block scripts.
- Large graphs of 100 or more nodes need more memory.

## License

This is free and unencumbered software released into the public domain.

Anyone is free to copy, modify, publish, use, compile, sell, or
distribute this software, either in source code form or as a compiled
binary, for any purpose, commercial or non-commercial, and by any
means.

In jurisdictions that recognize copyright laws, the author or authors
of this software dedicate any and all copyright interest in the
software to the public domain. We make this dedication for the benefit
of the public at large and to the detriment of our heirs and
successors. We intend this dedication to be an overt act of
relinquishment in perpetuity of all present and future rights to this
software under copyright law.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS BE LIABLE FOR ANY CLAIM, DAMAGES OR
OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
OTHER DEALINGS IN THE SOFTWARE.

For more information, please refer to <https://unlicense.org>

## Author

Jonathan Búcaro

## Acknowledgments

- Powered by [Google Gemini API](https://ai.google.dev/)
- Built with [Streamlit](https://streamlit.io/)
- Visualizations by [PyVis](https://pyvis.readthedocs.io/)
- Package management by [UV](https://docs.astral.sh/uv/)
