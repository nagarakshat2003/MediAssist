import json

def json_from_llm (response_text: str) -> dict:
    """
    Parse the LLM response text into a JSON dictionary.

    Args:
        response_text: The raw response text from the LLM

    Returns:
        A dictionary parsed from the response text
    """
    # 1. Remove Markdown code blocks if present
    if response_text.startswith("```"):
        # Remove the first line (e.g., ```json) and the last line (```)
        lines = response_text.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        response_text = "\n".join(lines).strip()

    try:
        data = json.loads(response_text)
        return data
    except json.JSONDecodeError:
        # Log the bad response for debugging
        print(f"LLM returned invalid JSON: {response_text}")
        return ("STANDARD", 0.0, "LLM returned malformed JSON response.")