from langchain_ollama import ChatOllama

from app.config import LLM_TIMEOUT_SECONDS, MODEL_NAME, OLLAMA_URL
from app.models.triage import SymptomSubmission
from app.services.llm.base import LLMTriageStrategy, TriageAssessment, build_triage_prompt


class OllamaStrategy(LLMTriageStrategy):
    def __init__(self):
        client = ChatOllama(
            base_url=OLLAMA_URL,
            model=MODEL_NAME,
            format="json",
            client_kwargs={"timeout": LLM_TIMEOUT_SECONDS},
        )
        self._structured_client = client.with_structured_output(TriageAssessment)

    def assess(self, submission: SymptomSubmission) -> TriageAssessment:
        prompt = build_triage_prompt(submission)
        return self._structured_client.invoke(prompt)
