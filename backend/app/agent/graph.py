from __future__ import annotations

from typing import Generator

from app.agent.nodes import PlannerState, make_nodes
from app.ml.estimator import TaskEstimatorService
from app.rag.vector_store import SyllabusVectorStore

MAX_RETRIES = 3


def _route_after_validate(state: PlannerState) -> str:
    if state.get("engine") == "baseline_zero":
        return "finalize"
    if state.get("conflicts") and state.get("retry_count", 0) < MAX_RETRIES:
        return "reflect"
    return "finalize"


def build_planner_graph(vector_store: SyllabusVectorStore, estimator: TaskEstimatorService):
    """
    Compiles a real LangGraph StateGraph with the Reflection Self-Correction Loop:
      START -> parser -> rag -> estimator -> planner -> validator
                                                ^           |
                                                +--reflector+ (if conflicts & retry < 3)
                                                            |
                                                        finalizer -> END
    """
    nodes = make_nodes(vector_store, estimator)
    try:
        from langgraph.graph import END, START, StateGraph

        builder = StateGraph(PlannerState)
        builder.add_node("parser", nodes["parse_constraints"])
        builder.add_node("rag", nodes["rag_decompose"])
        builder.add_node("estimator", nodes["estimate_tasks"])
        builder.add_node("planner", nodes["generate_schedule"])
        builder.add_node("validator", nodes["validate_schedule_node"])
        builder.add_node("reflector", nodes["reflect_conflicts"])
        builder.add_node("finalizer", nodes["finalize_schedule"])

        builder.add_edge(START, "parser")
        builder.add_edge("parser", "rag")
        builder.add_edge("rag", "estimator")
        builder.add_edge("estimator", "planner")
        builder.add_edge("planner", "validator")
        builder.add_conditional_edges(
            "validator",
            _route_after_validate,
            {"reflect": "reflector", "finalize": "finalizer"},
        )
        builder.add_edge("reflector", "planner")
        builder.add_edge("finalizer", END)
        return builder.compile(), True
    except ImportError:
        return nodes, False


def stream_planner_events(
    initial_state: PlannerState,
    vector_store: SyllabusVectorStore,
    estimator: TaskEstimatorService,
) -> Generator[tuple[str, PlannerState], None, None]:
    """
    Yields (node_name, merged_state) after each graph step for SSE streaming.
    Works identically with compiled LangGraph or lightweight fallback runner.
    """
    graph, is_langgraph = build_planner_graph(vector_store, estimator)
    state: PlannerState = dict(initial_state)  # type: ignore

    if is_langgraph:
        for update in graph.stream(initial_state, stream_mode="updates"):
            for node_name, patch in update.items():
                state.update(patch)
                yield node_name, dict(state)  # type: ignore
    else:
        nodes = graph
        for name, fn_key in [
            ("parser", "parse_constraints"),
            ("rag", "rag_decompose"),
            ("estimator", "estimate_tasks"),
        ]:
            state.update(nodes[fn_key](state))
            yield name, dict(state)  # type: ignore

        while True:
            state.update(nodes["generate_schedule"](state))
            yield "planner", dict(state)  # type: ignore
            state.update(nodes["validate_schedule_node"](state))
            yield "validator", dict(state)  # type: ignore
            if _route_after_validate(state) == "reflect":
                state.update(nodes["reflect_conflicts"](state))
                yield "reflector", dict(state)  # type: ignore
            else:
                break

        state.update(nodes["finalize_schedule"](state))
        yield "finalizer", dict(state)  # type: ignore
