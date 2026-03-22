"""
LangGraph Parallel Execution — Step 2: Parallel with Reducer

Graph structure:
  pdf only:   planner → pdf_node → END
  web only:   planner → web_node → END
  both:       planner → pdf_node ──┐
                      → web_node ──┴→ synthesizer → END

What's new vs Step 1:
  - "both" path fans out: pdf_node and web_node run IN PARALLEL
  - Total time = max(T(pdf), T(web)) instead of T(pdf) + T(web)
  - Reducer on state["answer"] prevents one node overwriting the other

Key concept — Reducer:
  Without a reducer, both nodes write to "answer" in the same superstep
  and the last write wins (data loss). The Annotated[list[dict], add]
  reducer tells LangGraph to APPEND instead of overwrite.

  Each node returns: {"answer": [{"source": "pdf", "content": "..."}]}
  Reducer combines:  state["answer"] = [{"source": "pdf", ...}, {"source": "web", ...}]

Limitation still present:
  pdf_node and web_node are separate functions — adding a 3rd source
  (e.g. database) requires a new node definition. See Step 3 for the fix.
"""

import os
import time
from typing import TypedDict, Annotated
from operator import add
from dotenv import load_dotenv
from config import MODEL

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from pypdf import PdfReader
from tavily import TavilyClient

load_dotenv()


# ── State ─────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    question: str                        # the user's original question
    route:    str                        # "pdf", "web", or "both" — set by planner
    answer:   Annotated[list[dict], add] # reducer: nodes append {"source":..., "content":...}
    #                              ^^^
    #         'add' = list concatenation — LangGraph calls this when two nodes
    #         write to "answer" in the same superstep instead of overwriting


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
    print("🧠 [Planner] Deciding route...")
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

    print(f"   → Route: {route.upper()}")
    return {"route": route}


def pdf_node(state: AgentState) -> AgentState:
    print(f"📄 [PDF Node] START  — {time.strftime('%H:%M:%S')}")
    manual_text = load_pdf()
    llm = ChatOpenAI(model=MODEL, temperature=0.3)

    response = llm.invoke([
        SystemMessage(content=(
            "You are a technical assistant. Answer the user's question using ONLY the "
            "iPhone 15 manual excerpt below. Be concise and precise.\n\n"
            f"--- MANUAL ---\n{manual_text}\n--- END MANUAL ---"
        )),
        HumanMessage(content=state["question"]),
    ])

    print(f"📄 [PDF Node] FINISH — {time.strftime('%H:%M:%S')}")
    # must return a LIST so the 'add' reducer can concatenate it
    return {"answer": [{"source": "pdf", "content": response.content}]}


def web_node(state: AgentState) -> AgentState:
    print(f"🌐 [Web Node] START  — {time.strftime('%H:%M:%S')}")
    results = web_search(state["question"])
    llm = ChatOpenAI(model=MODEL, temperature=0.3)

    response = llm.invoke([
        SystemMessage(content=(
            "You are a helpful assistant. Answer the user's question using the web search "
            "results below. Be concise.\n\n"
            f"--- SEARCH RESULTS ---\n{results}\n--- END RESULTS ---"
        )),
        HumanMessage(content=state["question"]),
    ])

    print(f"🌐 [Web Node] FINISH — {time.strftime('%H:%M:%S')}")
    # must return a LIST so the 'add' reducer can concatenate it
    return {"answer": [{"source": "web", "content": response.content}]}


def synthesizer(state: AgentState) -> AgentState:
    """
    state["answer"] is now a list of dicts — both nodes' results collected by reducer.
    Loop over it instead of hardcoding [0] and [1] — scales to any number of sources.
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

def route_after_planner(state: AgentState) -> list[str] | str:
    """
    Returns a LIST for "both" → LangGraph fans out and runs both nodes in parallel.
    Returns a single string for "pdf" or "web" → normal single-path routing.
    """
    if state["route"] == "both":
        return ["pdf_node", "web_node"]   # fan-out: both run simultaneously
    if state["route"] == "pdf":
        return "pdf_node"
    return "web_node"


# ── Graph ─────────────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(AgentState)

    g.add_node("planner",     planner)
    g.add_node("pdf_node",    pdf_node)
    g.add_node("web_node",    web_node)
    g.add_node("synthesizer", synthesizer)

    g.set_entry_point("planner")

    g.add_conditional_edges("planner", route_after_planner,
                            {"pdf_node": "pdf_node", "web_node": "web_node"})

    # use route (set by planner upfront) not len(answer) — each node completion
    # only sees its own partial answer, not both
    g.add_conditional_edges("pdf_node",
                            lambda s: "synthesizer" if s["route"] == "both" else "__end__",
                            {"synthesizer": "synthesizer", "__end__": END})

    g.add_conditional_edges("web_node",
                            lambda s: "synthesizer" if s["route"] == "both" else "__end__",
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
        "question": question,
        "route":    "",
        "answer":   [],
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
        with open("02_parallel_reducer_graph.png", "wb") as f:
            f.write(png)
        print("── PNG saved to 02_parallel_reducer_graph.png ──\n")
    except Exception as e:
        print(f"── PNG skipped: {e} ──\n")

    # pdf only
    # ask("What is the battery capacity of iPhone 15?")

    # web only
    # ask("Who won the 2024 Cricket World Cup?")

    # both — notice pdf_node and web_node START at the same time now
    ask("How does the iPhone 15 camera compare to the latest Samsung Galaxy?")
