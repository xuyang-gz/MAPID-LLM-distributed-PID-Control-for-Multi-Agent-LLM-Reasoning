import os
import time

import litellm
from beartype import beartype
from beartype.typing import Any, Dict, List, Optional
from litellm.types.utils import Message


def _normalize_litellm_model_name(llm_model: str) -> str:
    if llm_model.startswith(("deepseek-", "deepseek/")):
        return f"openai/{llm_model.split('/', 1)[-1]}"
    return llm_model


@beartype
def model_prompting(
    llm_model: str,
    messages: List[Dict[str, str]],
    return_num: Optional[int] = 1,
    max_token_num: Optional[int] = 512,
    temperature: Optional[float] = 0.0,
    top_p: Optional[float] = None,
    stream: Optional[bool] = None,
    mode: Optional[str] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[str] = None,
    frequency_penalty: Optional[float] = None,
    presence_penalty: Optional[float] = None,
    seed: Optional[int] = None,
) -> List[Message]:
    """
    Select model via LiteLLM with support for function calling.

    On repeated provider failures, return a diagnostic fallback assistant message
    instead of None so experiment runs can complete and log the failure.
    """
    retries = 1 if mode == "TEST" else 5
    last_error = "unknown_error"
    effective_seed = seed
    if effective_seed is None and os.getenv("MARBLE_SEED"):
        try:
            effective_seed = int(os.environ["MARBLE_SEED"])
        except ValueError:
            effective_seed = None
    litellm_model = _normalize_litellm_model_name(llm_model)

    for attempt in range(retries):
        try:
            completion_kwargs = {
                "model": litellm_model,
                "messages": messages,
                "max_tokens": max_token_num,
                "n": return_num,
                "top_p": top_p,
                "temperature": temperature,
                "stream": stream,
                "tools": tools,
                "tool_choice": tool_choice,
                "frequency_penalty": frequency_penalty,
                "presence_penalty": presence_penalty,
                "api_base": os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1"),
                "api_key": os.getenv("OPENAI_API_KEY"),
            }
            if effective_seed is not None:
                completion_kwargs["seed"] = effective_seed
            completion = litellm.completion(**completion_kwargs)
            if completion is None:
                raise RuntimeError("litellm.completion returned None")
            if not completion.choices:
                raise RuntimeError("completion.choices is empty")
            message_0 = completion.choices[0].message
            if message_0 is None:
                raise RuntimeError("completion.choices[0].message is None")
            assert isinstance(message_0, Message)
            return [message_0]
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if effective_seed is not None and "seed" in str(exc).lower():
                effective_seed = None
                last_error += " Retrying without seed."
                continue
            if attempt < retries - 1:
                time.sleep(2**attempt)

    fallback_message = Message(
        role="assistant",
        content=(
            "[model_prompting_fallback] "
            f"Model call failed after {retries} attempt(s). "
            f"llm_model={llm_model}. error={last_error}"
        ),
        tool_calls=None,
    )
    return [fallback_message]
