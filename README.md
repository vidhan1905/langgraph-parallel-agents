# LangGraph Parallel Execution — Step by Step

A practical guide to building parallel LangGraph agents, progressing from a simple sequential graph to a fully dynamic parallel architecture using the Send API.

Each file introduces exactly one new concept on top of the previous one.

---

## What you'll build

An agent that answers questions about the iPhone 15 by routing to:
- **PDF node** — reads the iPhone 15 manual
- **Web node** — searches the web via Tavily
- **Synthesizer** — combines both answers when needed

The same agent, built three ways — each more scalable than the last.

---

## The three files

### `01_sequential.py` — The baseline
```
planner → pdf_node → web_node → synthesizer → END
```
When both sources are needed, `web_node` waits for `pdf_node` to finish even though they don't depend on each other.

**Total time = T(pdf) + T(web)**

**Concepts:** StateGraph, nodes, conditional edges, TypedDict state

---

### `02_parallel_reducer.py` — Parallel with Reducer
```
planner → pdf_node ──┐
        ↘ web_node ──┴→ synthesizer → END
```
Both nodes run simultaneously. The **Reducer** prevents one node from overwriting the other's result when they write to the same state field in the same superstep.

**Total time = max(T(pdf), T(web))**

**New concept:** `Annotated[list[dict], add]` reducer — tells LangGraph to append instead of overwrite when multiple nodes write to the same field simultaneously.

**Limitation:** Still needs a separate node function per source. Adding a 3rd source = new node definition + new graph wiring.

---

### `03_parallel_send.py` — Send API (fully dynamic)
```
planner → search_node(source=pdf) ──┐
        ↘ search_node(source=web) ──┴→ synthesizer → END
```
ONE `search_node` handles all sources. The **Send API** gives each invocation its own private state copy, so it knows which source to use.

**Total time = max(T(pdf), T(web))**

**New concept:** `Send("node", private_state)` — schedules a node with its own isolated state. The routing function returns a list of `Send` objects, one per source. Adding a new source = one `elif` in `search_node` + update planner. Zero graph changes.

| | Step 1 | Step 2 | Step 3 |
|---|---|---|---|
| Execution | Sequential | Parallel | Parallel |
| Node per source | Yes | Yes | No — one node |
| Add new source | New node + wiring | New node + wiring | One `elif` |
| Scales to N sources | No | No | Yes |

---

## Setup

### Prerequisites
- Python 3.11+
- OpenAI API key
- Tavily API key (free tier at [tavily.com](https://tavily.com))

### Install dependencies
```bash
pip install langgraph langchain-openai python-dotenv pypdf tavily-python grandalf
```

Or with uv:
```bash
uv sync
```

### Environment variables
Copy the sample env file and fill in your keys:
```bash
cp .env.example .env
```

Then edit `.env`:
```
OPENAI_API_KEY=your_openai_key_here
TAVILY_API_KEY=your_tavily_key_here
```

---

## Run

```bash
# Step 1 — sequential
python 01_sequential.py

# Step 2 — parallel with reducer
python 02_parallel_reducer.py

# Step 3 — parallel with Send API
python 03_parallel_send.py
```

Each script prints an ASCII graph, saves a PNG visualization, then runs a sample question.

To test different routes, uncomment the relevant `ask(...)` call at the bottom of each file:
```python
ask("What is the battery capacity of iPhone 15?")          # → pdf only
ask("Who won the 2024 Cricket World Cup?")                 # → web only
ask("How does iPhone 15 camera compare to Samsung Galaxy?") # → both
```

---

## Key concepts at a glance

**Reducer**
```python
from typing import Annotated
from operator import add

class State(TypedDict):
    answer: Annotated[list[dict], add]  # add = list concatenation
```
When two nodes write `{"answer": [...]}` in the same superstep, LangGraph calls `add` to merge them instead of overwriting.

**Send API**
```python
from langgraph.types import Send

def route(state):
    return [Send("search_node", {"source": s, ...}) for s in state["sources"]]
```
Each `Send` is a task card — same node, different private input. The routing function returns a list of `Send` objects for parallel fan-out.
