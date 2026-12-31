# How Nodus builds a knowledge graph

A knowledge graph has two lists: nodes, which are things, and relationships, which are facts that
connect them. Nodus asks a language model to read text and return both lists as JSON, then draws them.

To see it work, open the notebook
[`notebooks/01_knowledge_graph_basics.ipynb`](../notebooks/01_knowledge_graph_basics.ipynb).
It does not import `nodus`.

## The data

Text: "Alice works at TechCorp."

```json
{
  "nodes": [
    {"id": "alice", "label": "Alice", "type": "person"},
    {"id": "techcorp", "label": "TechCorp", "type": "organization"}
  ],
  "relationships": [
    {"id": "alice_works_at_techcorp", "type": "WORKS_AT",
     "source_node_id": "alice", "target_node_id": "techcorp"}
  ]
}
```

- A node is an entity, such as a person, organization, place, date or concept.
- A relationship goes from a source node to a target node and has a type, such as `WORKS_AT`.
- A relationship names its two nodes by `id`, not by name. If it names an `id` that no node has, it
  is a dangling relationship and cannot be drawn.

## The pipeline

```mermaid
flowchart LR
    T[Text] --> P["Prompt + JSON schema"]
    P --> G[Gemini]
    G --> J[JSON]
    J --> V["Validate (Pydantic)"]
    V --> R["Repair dangling relationships"]
    R --> D[Draw the graph]
```

1. **Write the prompt and schema.** The prompt says what to extract and how to write ids. The schema,
   generated from the Pydantic models, sets the shape of the answer.
2. **Call the model once.** Gemini returns JSON that matches the schema.
3. **Validate.** Pydantic parses the JSON into a `KnowledgeGraph` and raises an error if the shape is
   wrong.
4. **Repair.** A model can write a relationship to an id that is not in `nodes`, such as `dr_alex`
   instead of `alex_johnson`. Repair matches it to a close existing node, or adds a placeholder.
5. **Draw.** Nodes become points and relationships become arrows.

## Why the schema matters

Without a schema, the model can return prose or different JSON keys on each run. With a schema, each
response has the same fields, so code can rely on them. The prompt covers what the schema cannot: how
to choose ids, when two names mean the same entity and what is worth extracting.

## Where each idea lives in the app

| Idea | File |
|---|---|
| `Node`, `Relationship`, `KnowledgeGraph` | `src/nodus/models.py` |
| Prompt and the Gemini call | `src/nodus/extractor.py` |
| Fixing dangling edges | `src/nodus/repair.py` |
| Drawing the graph | `src/nodus/visualizer.py` |
| Streamlit pages and sidebar | `src/nodus/app.py` |
| Chat about the document (source text plus the relationship list) | `src/nodus/chat.py` |

`models.py` and `extractor.py` also hold features that a basic graph does not need: context fields,
transcript mode, executive summaries, caching and error handling. Read the notebook first, then those
files.
