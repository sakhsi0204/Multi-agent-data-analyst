"""Verifier: checks that a result answers the question, or says what is wrong with it."""

from langgraph.runtime import Runtime
from pydantic import BaseModel, model_validator

from analyst.agents.state import Failure, RunContext, RunState, Step, counted, failed_step
from analyst.databases.values import ValueMatch
from analyst.llm.model import InvalidReply, ModelUnavailable
from analyst.prompts import verifier

NAME = "verifier"


class Verdict(BaseModel):
    # The problem comes first, so the model thinks about it before it decides
    problem: str
    passes: bool

    @model_validator(mode="after")
    def _a_refusal_needs_a_reason(self) -> "Verdict":
        if not self.passes and not self.problem.strip():
            raise ValueError("refused without a reason")
        return self


async def verify_result(state: RunState, runtime: Runtime[RunContext]) -> RunState:
    context = runtime.context
    step = state["steps"] + 1
    result = state["result"]
    seen = counted(len(result["rows"]), "row")

    if earlier := _refusal_of(state["sql"], state["failures"]):
        # Asking again would only repeat the verdict. The two agents disagree, so the result is
        # shown with a warning
        await context.save_step(
            step, Step(NAME, seen, "The writer repeated a refused query", error=earlier["reason"])
        )
        return _refuse(state, step, earlier["reason"])

    linked = state.get("linked")
    values = [ValueMatch(**match) for match in linked["values"]] if linked else []
    try:
        answer = await context.model.ask(
            verifier.SYSTEM,
            verifier.prompt(
                state["question"],
                result,
                values,
                state.get("clarification"),
                state.get("earlier", ()),
            ),
            Verdict,
            context.sample,
        )
    except InvalidReply as error:
        # Without a verdict the result counts as good, as it does without a verifier
        await context.save_step(step, failed_step(NAME, seen, error))
        return {"steps": step}
    except ModelUnavailable as error:
        await context.save_step(step, failed_step(NAME, seen, error))
        raise

    problem = None if answer.value.passes else " ".join(answer.value.problem.split())
    summary = "Refused" if problem else "Passed"
    cost = {"model_calls": answer.calls, "tokens": answer.tokens, "ms": answer.ms}
    await context.save_step(step, Step(NAME, seen, summary, error=problem, **cost))
    return _refuse(state, step, problem) if problem else {"steps": step}


def is_disputed(state: RunState) -> bool:
    """Whether the writer repeated a query that the verifier had already refused."""
    if state["problem"] is None:
        return False
    *earlier, last = state["failures"]
    return last["agent"] == NAME and _refusal_of(last["sql"], earlier) is not None


def _refuse(state: RunState, step: int, problem: str) -> RunState:
    failure: Failure = {"sql": state["sql"], "reason": problem, "unsafe": False, "agent": NAME}
    return {"steps": step, "problem": problem, "failures": [*state["failures"], failure]}


def _refusal_of(sql: str, failures: list[Failure]) -> Failure | None:
    refused = (f for f in failures if f["agent"] == NAME and f["sql"] == sql)
    return next(refused, None)
