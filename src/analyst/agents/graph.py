"""How the agents work together."""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from psycopg_pool import AsyncConnectionPool

from analyst.agents import answer_writer, clarifier, executor, schema_linker, sql_writer, verifier
from analyst.agents.state import RunContext, RunState, shown_result


def create_checkpointer(pool: AsyncConnectionPool) -> AsyncPostgresSaver:
    """Saves the state of each run in the app database. Its tables are made by migrate()."""
    # Strict: a checkpoint can only bring back plain values, never objects of any class
    return AsyncPostgresSaver(pool, serde=JsonPlusSerializer(allowed_msgpack_modules=None))


def build_graph(
    checkpointer: BaseCheckpointSaver | None,
    *,
    with_linker: bool = True,
    with_clarifier: bool = True,
    with_verifier: bool = True,
    with_answer: bool = True,
) -> CompiledStateGraph:
    """An evaluation can switch agents off to measure what they add."""
    graph = StateGraph(RunState, context_schema=RunContext)
    graph.add_node(sql_writer.NAME, sql_writer.write_sql)
    graph.add_node(executor.NAME, executor.execute_sql)
    graph.add_edge(sql_writer.NAME, executor.NAME)

    first = START
    if with_linker:
        graph.add_node(schema_linker.NAME, schema_linker.link_schema)
        graph.add_edge(first, schema_linker.NAME)
        first = schema_linker.NAME
    if with_clarifier:
        graph.add_node(clarifier.NAME, clarifier.check_question)
        graph.add_node(clarifier.WAIT, clarifier.wait_for_user)
        graph.add_edge(first, clarifier.NAME)
        graph.add_conditional_edges(
            clarifier.NAME,
            lambda state: clarifier.WAIT if "clarification" in state else sql_writer.NAME,
            [clarifier.WAIT, sql_writer.NAME],
        )
        # Straight to the writer, so a run never asks twice
        graph.add_edge(clarifier.WAIT, sql_writer.NAME)
    else:
        graph.add_edge(first, sql_writer.NAME)

    def after_check(state: RunState, runtime: Runtime[RunContext]) -> str:
        """Once every check has run or one of them found a problem."""
        if _needs_retry(state, runtime.context.max_retries):
            return sql_writer.NAME
        nothing_to_show = shown_result(state)[1] is None
        return END if nothing_to_show or not with_answer else answer_writer.NAME

    def after_executor(state: RunState, runtime: Runtime[RunContext]) -> str:
        if with_verifier and state["problem"] is None:
            return verifier.NAME
        return after_check(state, runtime)

    ends = [sql_writer.NAME, END]
    if with_answer:
        graph.add_node(answer_writer.NAME, answer_writer.write_answer)
        graph.add_edge(answer_writer.NAME, END)
        ends.append(answer_writer.NAME)
    if with_verifier:
        graph.add_node(verifier.NAME, verifier.verify_result)
        graph.add_conditional_edges(verifier.NAME, after_check, ends)
        graph.add_conditional_edges(executor.NAME, after_executor, [*ends, verifier.NAME])
    else:
        graph.add_conditional_edges(executor.NAME, after_executor, ends)
    return graph.compile(checkpointer=checkpointer)


def _needs_retry(state: RunState, max_retries: int) -> bool:
    return (
        state["problem"] is not None
        and len(state["failures"]) <= max_retries
        and not verifier.is_disputed(state)
    )
