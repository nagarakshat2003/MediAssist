import anthropic

from app.config import ANTHROPIC_API_KEY, ANTHROPIC_MODEL_NAME, LLM_TIMEOUT_SECONDS
from app.models.triage import SymptomSubmission
from app.services.llm.base import LLMTriageStrategy, TriageAssessment, build_triage_prompt

# Models that accept fallbacks="default": if the model declines a request, the API
# retries it on a substitute model inside the same call.
_FALLBACK_MODELS = {
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
}


class AnthropicStrategy(LLMTriageStrategy):
    def __init__(self):
        # api_key=None lets the SDK resolve credentials from the environment.
        self._client = anthropic.Anthropic(
            api_key=ANTHROPIC_API_KEY or None, timeout=LLM_TIMEOUT_SECONDS, max_retries=1
        )

    def assess(self, submission: SymptomSubmission) -> TriageAssessment:
        fallback_args = {}
        if ANTHROPIC_MODEL_NAME in _FALLBACK_MODELS:
            fallback_args = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

        response = self._client.beta.messages.parse(
            model=ANTHROPIC_MODEL_NAME,
            max_tokens=16000,
            output_config={"effort": "high"},
            output_format=TriageAssessment,
            messages=[{"role": "user", "content": build_triage_prompt(submission)}],
            **fallback_args,
        )
        # A refusal or truncated reply must not be treated as an assessment.
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            raise RuntimeError(
                f"Claude returned no usable assessment (stop_reason={response.stop_reason})"
            )
        return response.parsed_output
