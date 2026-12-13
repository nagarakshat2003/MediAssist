from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import GEMINI_API_KEY, GEMINI_MODEL_NAME, LLM_TIMEOUT_SECONDS
from app.models.triage import SymptomSubmission
from app.services.llm.base import LLMTriageStrategy, TriageAssessment, build_triage_prompt


class GeminiStrategy(LLMTriageStrategy):
    def __init__(self):
        client = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL_NAME,
            api_key=GEMINI_API_KEY,
            timeout=LLM_TIMEOUT_SECONDS,
            max_retries=1,
        )
        self._structured_client = client.with_structured_output(TriageAssessment)

    def assess(self, submission: SymptomSubmission) -> TriageAssessment:
        prompt = build_triage_prompt(submission)
        return self._structured_client.invoke(prompt)
