from unittest.mock import MagicMock, patch

import anthropic
import httpx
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
def test_assess_symptoms_llm_raises_when_the_model_is_unavailable(mock_get_strategy):
    from app.services.llm_triage_service import LLMUnavailableError, assess_symptoms_llm

    mock_get_strategy.side_effect = RuntimeError("Ollama is not running")

    with pytest.raises(LLMUnavailableError) as excinfo:
        assess_symptoms_llm(_submission())

    assert not excinfo.value.timed_out
    assert isinstance(excinfo.value.__cause__, RuntimeError)


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError(),
        httpx.ReadTimeout("timed out"),
        anthropic.APITimeoutError(request=httpx.Request("POST", "https://api.anthropic.com")),
    ],
)
@patch("app.services.llm_triage_service.get_llm_strategy")
def test_assess_symptoms_llm_marks_timeouts(mock_get_strategy, error):
    from app.services.llm_triage_service import LLMUnavailableError, assess_symptoms_llm

    mock_get_strategy.return_value.assess.side_effect = error

    with pytest.raises(LLMUnavailableError) as excinfo:
        assess_symptoms_llm(_submission())

    assert excinfo.value.timed_out


@patch("app.services.llm_triage_service.get_llm_strategy")
def test_assess_symptoms_llm_finds_a_wrapped_timeout(mock_get_strategy):
    from app.services.llm_triage_service import LLMUnavailableError, assess_symptoms_llm

    def assess(_):
        try:
            raise httpx.ConnectTimeout("timed out")
        except httpx.ConnectTimeout as inner:
            raise RuntimeError("request failed") from inner

    mock_get_strategy.return_value.assess.side_effect = assess

    with pytest.raises(LLMUnavailableError) as excinfo:
        assess_symptoms_llm(_submission())

    assert excinfo.value.timed_out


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


def test_assessment_normalises_level_variants():
    assessment = TriageAssessment(triage_level="self-care", confidence_score=0.5, reasoning="x")

    assert assessment.triage_level == "SELF_CARE"


@pytest.mark.parametrize("level, confidence", [("CRITICAL", 0.5), ("URGENT", 7.0)])
def test_assessment_rejects_invalid_values(level, confidence):
    with pytest.raises(ValueError):
        TriageAssessment(triage_level=level, confidence_score=confidence, reasoning="x")


def test_factory_returns_anthropic_strategy_when_configured():
    from app.services.llm import factory

    factory.get_llm_strategy.cache_clear()
    with patch.object(factory, "LLM_PROVIDER", "anthropic"), patch.object(
        factory, "AnthropicStrategy"
    ) as mock_anthropic_cls:
        strategy = factory.get_llm_strategy()
    factory.get_llm_strategy.cache_clear()

    assert strategy is mock_anthropic_cls.return_value


def _anthropic_assess(model, stop_reason="end_turn", parsed=None):
    from app.services.llm import anthropic_strategy

    with patch.object(anthropic_strategy, "ANTHROPIC_MODEL_NAME", model), patch.object(
        anthropic_strategy.anthropic, "Anthropic"
    ) as mock_cls:
        parse = mock_cls.return_value.beta.messages.parse
        parse.return_value = MagicMock(stop_reason=stop_reason, parsed_output=parsed)
        return anthropic_strategy.AnthropicStrategy().assess(_submission()), parse.call_args.kwargs


def test_anthropic_strategy_requests_structured_output_with_fallbacks():
    expected = TriageAssessment(triage_level="URGENT", confidence_score=0.7, reasoning="x")

    result, request = _anthropic_assess("claude-opus-5-5", parsed=expected)

    assert result == expected
    assert request["model"] == "claude-opus-5-5"
    assert request["output_format"] is TriageAssessment
    assert request["fallbacks"] == "default"
    assert "severe headache and nausea" in request["messages"][0]["content"]


def test_anthropic_strategy_omits_fallbacks_for_models_without_them():
    expected = TriageAssessment(triage_level="URGENT", confidence_score=0.7, reasoning="x")

    _, request = _anthropic_assess("claude-haiku-5-5", parsed=expected)

    assert "fallbacks" not in request and "betas" not in request


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_anthropic_strategy_rejects_unusable_responses(stop_reason):
    with pytest.raises(RuntimeError, match=stop_reason):
        _anthropic_assess("claude-opus-5-5", stop_reason=stop_reason)
