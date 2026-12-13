from unittest.mock import MagicMock, patch

import pytest

from app.models.triage import SymptomSubmission
from app.services.llm.base import TriageAssessment, build_triage_prompt


def _submission(**overrides):
    defaults = dict(
        patient_id="P-1",
        symptoms="severe headache and nausea",
        age=42,
        gender="female",
        medical_history="migraines",
    )
    defaults.update(overrides)
    return SymptomSubmission(**defaults)


def test_build_triage_prompt_includes_patient_details():
    prompt = build_triage_prompt(_submission())

    assert "42" in prompt
    assert "female" in prompt
    assert "severe headache and nausea" in prompt
    assert "migraines" in prompt


def test_build_triage_prompt_handles_missing_medical_history():
    prompt = build_triage_prompt(_submission(medical_history=None))

    assert "None provided" in prompt


@patch("app.services.llm.ollama_strategy.ChatOllama")
def test_ollama_strategy_assess_returns_structured_output(mock_chat_ollama_cls):
    from app.services.llm.ollama_strategy import OllamaStrategy

    expected = TriageAssessment(
        triage_level="URGENT", confidence_score=0.75, reasoning="Persistent headache with nausea."
    )
    mock_client = MagicMock()
    mock_chat_ollama_cls.return_value = mock_client
    mock_client.with_structured_output.return_value.invoke.return_value = expected

    strategy = OllamaStrategy()
    result = strategy.assess(_submission())

    assert result == expected
    mock_client.with_structured_output.assert_called_once_with(TriageAssessment)
    mock_client.with_structured_output.return_value.invoke.assert_called_once()


@patch("app.services.llm_triage_service.get_llm_strategy")
def test_assess_symptoms_llm_returns_strategy_result_as_tuple(mock_get_strategy):
    from app.services.llm_triage_service import assess_symptoms_llm

    mock_strategy = MagicMock()
    mock_strategy.assess.return_value = TriageAssessment(
        triage_level="EMERGENCY", confidence_score=0.95, reasoning="Critical presentation."
    )
    mock_get_strategy.return_value = mock_strategy

    result = assess_symptoms_llm(_submission())

    assert result == ("EMERGENCY", 0.95, "Critical presentation.")


@patch("app.services.llm_triage_service.get_llm_strategy")
def test_assess_symptoms_llm_falls_back_to_standard_on_failure(mock_get_strategy):
    from app.services.llm_triage_service import assess_symptoms_llm

    mock_get_strategy.side_effect = RuntimeError("Ollama is not running")

    triage_level, confidence_score, reasoning = assess_symptoms_llm(_submission())

    assert triage_level == "STANDARD"
    assert confidence_score == 0.0
    assert "Ollama is not running" in reasoning


def test_factory_returns_ollama_strategy_by_default():
    from app.services.llm import factory

    factory.get_llm_strategy.cache_clear()
    with patch.object(factory, "LLM_PROVIDER", "ollama"), patch.object(
        factory, "OllamaStrategy"
    ) as mock_ollama_cls:
        strategy = factory.get_llm_strategy()

    assert strategy is mock_ollama_cls.return_value


def test_factory_returns_gemini_strategy_when_configured():
    from app.services.llm import factory

    factory.get_llm_strategy.cache_clear()
    with patch.object(factory, "LLM_PROVIDER", "gemini"), patch.object(
        factory, "GeminiStrategy"
    ) as mock_gemini_cls:
        strategy = factory.get_llm_strategy()

    assert strategy is mock_gemini_cls.return_value


def test_factory_raises_for_unknown_provider():
    from app.services.llm import factory

    factory.get_llm_strategy.cache_clear()
    with patch.object(factory, "LLM_PROVIDER", "not-a-real-provider"):
        with pytest.raises(ValueError, match="not-a-real-provider"):
            factory.get_llm_strategy()


@patch("app.services.llm.gemini_strategy.ChatGoogleGenerativeAI")
def test_gemini_strategy_assess_returns_structured_output(mock_chat_gemini_cls):
    from app.services.llm.gemini_strategy import GeminiStrategy

    expected = TriageAssessment(
        triage_level="SELF_CARE", confidence_score=0.6, reasoning="Mild, self-limiting symptoms."
    )
    mock_client = MagicMock()
    mock_chat_gemini_cls.return_value = mock_client
    mock_client.with_structured_output.return_value.invoke.return_value = expected

    strategy = GeminiStrategy()
    result = strategy.assess(_submission())

    assert result == expected
    mock_client.with_structured_output.assert_called_once_with(TriageAssessment)
    mock_client.with_structured_output.return_value.invoke.assert_called_once()
