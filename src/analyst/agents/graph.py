"""How the agents work together."""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from psycopg_pool import AsyncConnectionPool

from analyst.agents import executor, sql_writer
from analyst.agents.state import RunContext, RunState


def create_checkpointer(pool: AsyncConnectionPool) -> AsyncPostgresSaver:
    """Saves the state of each run in the app database. Its tables are made by migrate()."""
    # Strict: a checkpoint can only bring back plain values, never objects of any class
    return AsyncPostgresSaver(pool, serde=JsonPlusSerializer(allowed_msgpack_modules=None))


def build_graph(checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
    graph = StateGraph(RunState, context_schema=RunContext)
    graph.add_node(sql_writer.NAME, sql_writer.write_sql)
    graph.add_node(executor.NAME, executor.execute_sql)
    graph.add_edge(START, sql_writer.NAME)
    graph.add_edge(sql_writer.NAME, executor.NAME)
    graph.add_conditional_edges(executor.NAME, _after_executor, [sql_writer.NAME, END])
    return graph.compile(checkpointer=checkpointer)


def _after_executor(state: RunState) -> str:
    return sql_writer.NAME if executor.needs_retry(state) else END
