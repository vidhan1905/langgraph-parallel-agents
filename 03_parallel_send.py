"""
LangGraph Parallel Execution — Step 3: Send API (fully dynamic)

Graph structure:
  pdf only:   planner → search_node(source=pdf) → END
  web only:   planner → search_node(source=web) → END
  both:       planner → search_node(source=pdf) ──┐
                      → search_node(source=web) ──┴→ synthesizer → END

What's new vs Step 2:
  - ONE search_node handles ALL sources (no separate pdf_node / web_node)
  - Send API gives each invocation its own PRIVATE state copy
  - Adding a new source = add an elif inside search_node + update planner
  - N sources → N parallel search_node runs, zero graph code changes

Key concept — Send API:
  Send("node_name", private_state) schedules a node with its own state.
  The routing function returns a list of Send objects (one per source).
  Each Send runs search_node in parallel with a different "source" value.

  route_after_planner returns:
    [Send("search_node", {"question": "...", "source": "pdf"}),
     Send("search_node", {"question": "...", "source": "web"})]

  LangGraph runs both search_node calls simultaneously, each reading
  their own private state["source"] to decide what to do.

Why route_after_search uses selected_sources length (not answer length):
  Conditional edges run per-node-completion. When the first search_node
  finishes, state["answer"] has only 1 item — we can't tell if a 2nd is
  coming. selected_sources is set once by planner and never changes,
  so it's a reliable signal for how many nodes were dispatched.
"""

import os
import time
from typing import TypedDict, Annotated
from operator import add
from dotenv import load_dotenv
from config import MODEL

from langgraph.graph import StateGraph, END
from langgraph.types import Send
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from pypdf import PdfReader
from tavily import TavilyClient

load_dotenv()


# ── State ─────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    question:         str                        # the user's original question
    selected_sources: list[str]                  # ["pdf"], ["web"], or ["pdf", "web"]
    answer:           Annotated[list[dict], add] # reducer collects all search_node results


# ── Helpers ───────────────────────────────────────────────────────────────────

PDF_PATH = "iphone15_manual.pdf"
_pdf_text: str | None = None

def load_pdf() -> str:
    global _pdf_text
    if _pdf_text is None:
        reader = PdfReader(PDF_PATH)
        _pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    return _pdf_text


def web_search(query: str, max_results: int = 4) -> str:
    client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    response = client.search(query, max_results=max_results)
    results = response.get("results", [])
    if not results:
        return "No web results found."
    return "\n\n".join(f"[{r['title']}]\n{r['content']}" for r in results)


# ── Nodes ─────────────────────────────────────────────────────────────────────

def planner(state: AgentState) -> AgentState:
    print("🧠 [Planner] Deciding sources...")
    llm = ChatOpenAI(model=MODEL, temperature=0)

    system_prompt = """You are a routing agent. Given a user question, decide which source(s) to use.

Rules:
- If the question is ONLY about iPhone 15 hardware specs, camera, battery, charging, ports,
  display, connectivity, iOS 17 features, or safety features → reply with exactly: pdf
- If the question needs BOTH the iPhone 15 manual AND current/external web information
  (e.g. comparing iPhone 15 with another phone, price, availability, real-world reviews) → reply with exactly: both
- For ANY other topic (news, general knowledge, other products, etc.) → reply with exactly: web

Reply with ONLY one word: pdf  or  web  or  both"""

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=state["question"]),
    ])

    route = response.content.strip().lower()
    if route not in ("pdf", "web", "both"):
        route = "web"

    selected_sources = ["pdf", "web"] if route == "both" else [route]
    print(f"   → Sources selected: {selected_sources}")
    return {"selected_sources": selected_sources}


def search_node(state: dict) -> dict:
    """
    ONE node that handles ALL sources.
    Receives its own private state from Send: {"question": ..., "source": "pdf" or "web"}

    To add a new source (e.g. "database", "arxiv"):
      1. Add an elif branch here
      2. Update planner to include it in selected_sources
      That's it — no new node, no graph changes.
    """
    source   = state["source"]
    question = state["question"]

    print(f"{'📄' if source == 'pdf' else '🌐'} [search_node source={source}] START  — {time.strftime('%H:%M:%S')}")

    llm = ChatOpenAI(model=MODEL, temperature=0.3)

    if source == "pdf":
        manual_text = load_pdf()
        response = llm.invoke([
            SystemMessage(content=(
                "You are a technical assistant. Answer the user's question using ONLY the "
                "iPhone 15 manual excerpt below. Be concise and precise.\n\n"
                f"--- MANUAL ---\n{manual_text}\n--- END MANUAL ---"
            )),
            HumanMessage(content=question),
        ])

    elif source == "web":
        results = web_search(question)
        response = llm.invoke([
            SystemMessage(content=(
                "You are a helpful assistant. Answer the user's question using the web search "
                "results below. Be concise.\n\n"
                f"--- SEARCH RESULTS ---\n{results}\n--- END RESULTS ---"
            )),
            HumanMessage(content=question),
        ])

    else:
        # placeholder for future sources: database, arxiv, github, etc.
        response = type("R", (), {"content": f"No handler for source: {source}"})()

    print(f"{'📄' if source == 'pdf' else '🌐'} [search_node source={source}] FINISH — {time.strftime('%H:%M:%S')}")

    # labeled dict → reducer appends to global state["answer"]
    return {"answer": [{"source": source, "content": response.content}]}


def synthesizer(state: AgentState) -> AgentState:
    """
    Loops over state["answer"] — works for 2 sources or 10.
    No hardcoded indexes, no assumptions about order.
    """
    print(f"🔀 [Synthesizer] START  — {time.strftime('%H:%M:%S')}")

    parts = "\n\n".join(
        f"From {item['source'].upper()}:\n{item['content']}"
        for item in state["answer"]
    )

    llm = ChatOpenAI(model=MODEL, temperature=0.3)

    response = llm.invoke([
        SystemMessage(content=(
            "You are a helpful assistant. You have answers from multiple sources below.\n\n"
            f"{parts}\n\n"
            "Combine them into a single, coherent, concise answer."
        )),
        HumanMessage(content=state["question"]),
    ])

    print(f"🔀 [Synthesizer] FINISH — {time.strftime('%H:%M:%S')}")
    return {"answer": [{"source": "synthesizer", "content": response.content}]}


# ── Routing ───────────────────────────────────────────────────────────────────

def route_after_planner(state: AgentState):
    """
    Creates one Send per selected source.
    Each Send gives search_node its own private state with a different "source".

    1 source  → 1 Send  → search_node runs once
    2 sources → 2 Sends → search_node runs twice in parallel
    10 sources → 10 Sends → search_node runs 10 times in parallel
    """
    return [
        Send("search_node", {"question": state["question"], "source": source})
        for source in state["selected_sources"]
    ]


def route_after_search(state: AgentState) -> str:
    """
    Uses selected_sources (set once by planner) instead of len(answer).
    Reason: this edge runs per-node-completion. When the first search_node
    finishes, answer has only 1 item even if 2 nodes were dispatched.
    selected_sources never changes, so it's a reliable count.
    """
    if len(state["selected_sources"]) > 1:
        return "synthesizer"
    return "__end__"


# ── Graph ─────────────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(AgentState)

    g.add_node("planner",     planner)
    g.add_node("search_node", search_node)
    g.add_node("synthesizer", synthesizer)

    g.set_entry_point("planner")

    # routing fn returns Send objects → list declares allowed destination nodes
    g.add_conditional_edges("planner", route_after_planner, ["search_node"])

    g.add_conditional_edges("search_node", route_after_search,
                            {"synthesizer": "synthesizer", "__end__": END})

    g.add_edge("synthesizer", END)

    return g.compile()


# ── Runner ────────────────────────────────────────────────────────────────────

def ask(question: str):
    print(f"\n{'='*60}")
    print(f"❓ Question: {question}")
    print('='*60)

    start = time.time()
    graph = build_graph()
    result = graph.invoke({
        "question":         question,
        "selected_sources": [],
        "answer":           [],
    })
    elapsed = time.time() - start

    final = result["answer"][-1]["content"] if result["answer"] else "No answer."
    print(f"\n✅ Answer:\n{final}")
    print(f"⏱  Total time: {elapsed:.1f}s")
    print('='*60)
    return result


if __name__ == "__main__":
    graph = build_graph()

    print("\n" + "="*60)
    print("📊 GRAPH VISUALIZATION")
    print("="*60)
    print(graph.get_graph().draw_ascii())

    try:
        png = graph.get_graph().draw_mermaid_png()
        with open("03_parallel_send_graph.png", "wb") as f:
            f.write(png)
        print("── PNG saved to 03_parallel_send_graph.png ──\n")
    except Exception as e:
        print(f"── PNG skipped: {e} ──\n")

    # pdf only
    # ask("What is the battery capacity of iPhone 15?")

    # web only
    # ask("Who won the 2024 Cricket World Cup?")

    # both — search_node runs TWICE in parallel with different private states
    ask("How does the iPhone 15 camera compare to the latest Samsung Galaxy?")
