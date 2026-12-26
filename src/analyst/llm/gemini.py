"""Google's Gemini, through its Interactions API."""

import logging

from google import genai

# The library exports these errors only here; test_gemini.py notices if that changes
from google.genai._interactions import APIConnectionError, APIError, APIStatusError
from google.genai.types import HttpOptions, HttpRetryOptions

from analyst.llm.model import (
    DailyQuotaUsedUp,
    Model,
    ModelReply,
    ModelRequest,
    ModelUnavailable,
    TemporaryModelError,
)

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 30


class GeminiModel(Model):
    def __init__(
        self,
        api_key: str,
        name: str,
        thinking_level: str,
        base_url: str | None = None,
        timeout_seconds: float = TIMEOUT_SECONDS,
    ) -> None:
        self.name = name
        self.settings = {"thinking_level": thinking_level}
        self._client = genai.Client(
            api_key=api_key,
            http_options=HttpOptions(
                base_url=base_url,
                timeout=int(timeout_seconds * 1000),
                # The library would retry 4 times by itself, unseen, and use up the free quota
                retry_options=HttpRetryOptions(attempts=1),
            ),
        )

    async def generate(self, request: ModelRequest) -> ModelReply:
        options = {}
        if request.system is not None:
            options["system_instruction"] = request.system
        if request.schema is not None:
            options["response_format"] = {
                "type": "text",
                "mime_type": "application/json",
                "schema": request.schema,
            }
        try:
            interaction = await self._client.aio.interactions.create(
                model=self.name,
                input=request.prompt,
                generation_config=self.settings,
                store=False,  # Google keeps no copy of the conversation for later turns
                **options,
            )
        except APIConnectionError as error:  # also timeouts
            raise TemporaryModelError(type(error).__name__) from error
        except APIStatusError as error:
            raise _explain(error) from error
        except APIError as error:  # an answer that the library can't read
            raise TemporaryModelError(type(error).__name__) from error
        # A blocked or cut-off reply has no valid text; the client asks again and then gives up
        usage = interaction.usage
        return ModelReply(interaction.output_text or "", (usage and usage.total_tokens) or 0)


def _explain(error: APIStatusError) -> Exception:
    details = error.body.get("error") if isinstance(error.body, dict) else None
    code = str(details.get("code")) if isinstance(details, dict) else "unknown"
    if error.status_code == 429:
        # The older API names the daily limit in the details instead of the code
        if code == "quota_exceeded" or "PerDay" in str(error.body):
            return DailyQuotaUsedUp("The daily quota of the model is used up.")
        return TemporaryModelError(f"429 {code}")
    if error.status_code == 408 or error.status_code >= 500:
        return TemporaryModelError(f"{error.status_code} {code}")
    # A wrong key, an unknown model or a bad request: only a person can fix these
    logger.error("Gemini refused the request: %s %s", error.status_code, code)
    return ModelUnavailable(f"Gemini refused the request ({error.status_code} {code}).")
