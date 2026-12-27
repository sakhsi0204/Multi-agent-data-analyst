"""Clarifier: asks the user one question if theirs can be understood in several ways."""

import dataclasses

from langgraph.runtime import Runtime
from langgraph.types import interrupt
from pydantic import BaseModel, model_validator

from analyst.agents.sql_writer import visible_schema
from analyst.agents.state import Clarification, RunContext, RunState, Step, failed_step
from analyst.llm.model import InvalidReply, ModelUnavailable
from analyst.prompts import clarifier

NAME = "clarifier"

# A node of its own: LangGraph starts a paused node again from its beginning, so the model would
# be asked a second time
WAIT = "wait_for_user"

MIN_OPTIONS, MAX_OPTIONS = 2, 4
MAX_QUESTION_LENGTH = 300
MAX_ANSWER_LENGTH = 200

NOBODY_THERE = "Use the most likely meaning."


class Clarity(BaseModel):
    clear: bool
    question: str
    options: list[str]

    @model_validator(mode="after")
    def _an_unclear_question_needs_options(self) -> "Clarity":
        if not self.clear and not (self._question() and len(self._options()) >= MIN_OPTIONS):
            raise ValueError("unclear, but without a question and two options")
        return self

    def clarification(self) -> Clarification | None:
        if self.clear:
            return None
        return {"question": self._question(), "options": self._options()}

    def _question(self) -> str:
        return " ".join(self.question.split())[:MAX_QUESTION_LENGTH]

    def _options(self) -> list[str]:
        options = (" ".join(option.split())[:MAX_ANSWER_LENGTH] for option in self.options)
        return list(dict.fromkeys(filter(None, options)))[:MAX_OPTIONS]


async def check_question(state: RunState, runtime: Runtime[RunContext]) -> RunState:
    context = runtime.context
    step = state["steps"] + 1
    tables, values = await visible_schema(state, context)
    try:
        answer = await context.model.ask(
            clarifier.SYSTEM,
            clarifier.prompt(state["question"], tables, values, state.get("earlier", ())),
            Clarity,
            context.sample,
        )
    except InvalidReply as error:
        # The question may well be clear, so the run goes on
        await context.save_step(step, failed_step(NAME, None, error))
        return {"steps": step}
    except ModelUnavailable as error:
        await context.save_step(step, failed_step(NAME, None, error))
        raise

    asked = answer.value.clarification()
    summary = f"Asked: {asked['question']}" if asked else "Clear"
    cost = {"model_calls": answer.calls, "tokens": answer.tokens, "ms": answer.ms}
    await context.save_step(step, Step(NAME, None, summary, **cost))
    return {"steps": step, "clarification": asked} if asked else {"steps": step}


async def wait_for_user(state: RunState, runtime: Runtime[RunContext]) -> RunState:
    """Pause the run. When it is resumed, this starts again and interrupt() returns the answer."""
    context = runtime.context
    asked = state["clarification"]
    if not context.interactive:
        return {"clarification": {**asked, "answer": NOBODY_THERE}}
    answer = interrupt(asked)
    update: RunState = {"clarification": {**asked, "answer": answer}}
    if linked := state.get("linked"):
        # The answer can name stored values too
        found = map(dataclasses.asdict, await context.database.find_values(answer))
        new = [match for match in found if match not in linked["values"]]
        update["linked"] = {**linked, "values": [*linked["values"], *new]}
    return update
