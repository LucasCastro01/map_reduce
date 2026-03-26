from langgraph.graph import StateGraph, END

from state import OverallState, BatchState
from nos import split_into_batches, map_batch, reduce_reasons


def build_graph():
    """
    Monta o grafo Map-Reduce para análise de detratores.

    Fluxo:
        split_batches → [map_batch × N em paralelo] → reduce_reasons → END
    """
    builder = StateGraph(OverallState)

    # ── Nós ──────────────────────────────────────
    builder.add_node("map_batch", map_batch)
    builder.add_node("reduce_reasons", reduce_reasons)

    builder.add_conditional_edges(
        "__start__",
        split_into_batches,
        ["map_batch"],  
    )

    builder.add_edge("map_batch", "reduce_reasons")
    builder.add_edge("reduce_reasons", END)

    return builder.compile()

graph = build_graph()
