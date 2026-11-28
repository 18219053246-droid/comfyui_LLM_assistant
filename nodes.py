"""LLM prompt expansion and image reverse-prompt nodes for ComfyUI.

The nodes use an OpenAI-compatible chat-completions request format. The
System prompt and User prompt are intentionally separate inputs so that they
become separate messages in the request sent to the external model.
"""

from __future__ import annotations

import base64
import io
import json
import os
from typing import Any

import numpy as np
import requests
from PIL import Image


DEFAULT_API_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_TEXT_MODEL = "gpt-4o-mini"
DEFAULT_VISION_MODEL = "gpt-4o-mini"
DEFAULT_TIMEOUT = 120
DEFAULT_MAX_TOKENS = 1024
DEFAULT_REASONING_EFFORT = "none"
DEFAULT_THINKING_BUDGET = 0

DEFAULT_TEXT_SYSTEM_PROMPT = "You are an expert prompt writer for image generation models."
DEFAULT_TEXT_USER_PROMPT = "Expand the text prompt into a clear, detailed image-generation prompt."
DEFAULT_ASSISTANT_SYSTEM_PROMPT = "You are an expert image analyst and prompt writer."
DEFAULT_ASSISTANT_USER_PROMPT = (
    "If an image is provided, analyze it and write a detailed image-generation prompt. "
    "Otherwise, expand the text prompt into a clear, detailed image-generation prompt."
)
DEFAULT_IMAGE_SYSTEM_PROMPT = "You are an expert image analyst and prompt writer."
DEFAULT_IMAGE_USER_PROMPT = (
    "Analyze the image and write a detailed image-generation prompt that describes "
    "its subject, composition, lighting, colors, style, camera perspective, and mood."
)


def _text_input(default: str, *, password: bool = False) -> tuple[str, dict[str, Any]]:
    """Return a ComfyUI STRING input definition."""

    options: dict[str, Any] = {
        "default": default,
        "multiline": not password,
        "dynamicPrompts": False,
    }
    if password:
        options["password"] = True
    return ("STRING", options)


def _common_input_types(
    *,
    system_prompt_default: str,
    user_prompt_default: str,
    model_default: str,
) -> dict[str, Any]:
    """Build the shared API and prompt inputs for both nodes."""

    return {
        "required": {
            "system_prompt": _text_input(system_prompt_default),
            "user_prompt": _text_input(user_prompt_default),
            "extra_prompt": _text_input(""),
            "api_format": (
                ["OpenAI Compatible", "Anthropic Messages"],
                {"default": "OpenAI Compatible"},
            ),
            "api_url": (
                "STRING",
                {
                    "default": DEFAULT_API_URL,
                    "multiline": False,
                    "dynamicPrompts": False,
                },
            ),
            "model": (
                "STRING",
                {
                    "default": model_default,
                    "multiline": False,
                    "dynamicPrompts": False,
                },
            ),
            "api_key": _text_input("", password=True),
            "temperature": (
                "FLOAT",
                {
                    "default": 0.7,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.05,
                },
            ),
            "max_tokens": (
                "INT",
                {
                    "default": DEFAULT_MAX_TOKENS,
                    "min": 1,
                    "max": 32768,
                    "step": 1,
                },
            ),
            "seed": (
                "INT",
                {
                    "default": 0,
                    "min": 0,
                    "max": 2147483647,
                    "step": 1,
                },
            ),
            "timeout": (
                "INT",
                {
                    "default": DEFAULT_TIMEOUT,
                    "min": 1,
                    "max": 600,
                    "step": 1,
                },
            ),
            "reasoning_effort": (
                ["none", "low", "medium", "high"],
                {"default": DEFAULT_REASONING_EFFORT},
            ),
            "thinking_budget": (
                "INT",
                {
                    "default": DEFAULT_THINKING_BUDGET,
                    "min": 0,
                    "max": 32768,
                    "step": 1,
                },
            ),
            "extra_body": _text_input(""),
        }
    }


def _resolve_api_key(api_key: str) -> str:
    """Use the node value first, then the environment variable fallback."""

    return (api_key or "").strip() or os.getenv("COMFYUI_LLM_API_KEY", "").strip()


def _build_messages(
    system_prompt: str,
    user_content: Any,
    extra_prompt: str = "",
) -> list[dict[str, Any]]:
    """Create system and user messages with an optional appended system instruction."""

    system_parts = [part.strip() for part in (system_prompt, extra_prompt) if part.strip()]
    messages: list[dict[str, Any]] = []
    if system_parts:
        messages.append({"role": "system", "content": "\n\n".join(system_parts)})
    messages.append({"role": "user", "content": user_content})
    return messages


def _extract_response_text(response_data: dict[str, Any]) -> str:
    """Read common OpenAI-compatible response shapes."""

    choices = response_data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("The LLM response did not contain a non-empty choices list.")

    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        raise RuntimeError("The first LLM response choice has an unexpected format.")

    message = first_choice.get("message")
    content: Any = message.get("content") if isinstance(message, dict) else None
    if content is None:
        content = first_choice.get("text")

    if isinstance(content, str):
        result = content.strip()
    elif isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                text_parts.append(part["text"])
        result = "".join(text_parts).strip()
    else:
        result = ""

    if not result:
        raise RuntimeError("The LLM response did not contain usable text content.")
    return result


def _is_anthropic_format(api_format: str) -> bool:
    return (api_format or "").strip().lower().startswith("anthropic")


def _normalize_anthropic_messages_url(api_url: str) -> str:
    """Convert a base or OpenAI-style URL to an Anthropic Messages URL."""

    url = (api_url or "").strip().rstrip("/")
    if not url:
        raise ValueError("API URL cannot be empty.")

    lower_url = url.lower()
    if lower_url.endswith("/messages"):
        return url
    if lower_url.endswith("/chat/completions"):
        return f"{url[:-len('/chat/completions')]}/messages"
    if lower_url.endswith("/v1"):
        return f"{url}/messages"
    return f"{url}/v1/messages"


def _normalize_anthropic_models_url(api_url: str) -> str:
    """Convert a base or Messages URL to an Anthropic models URL."""

    url = (api_url or "").strip().rstrip("/")
    if not url:
        raise ValueError("API URL cannot be empty.")

    lower_url = url.lower()
    if lower_url.endswith("/models"):
        return url
    if lower_url.endswith("/messages"):
        return f"{url[:-len('/messages')]}/models"
    if lower_url.endswith("/v1"):
        return f"{url}/models"
    return f"{url}/v1/models"


def _build_anthropic_messages(
    system_prompt: str,
    user_content: Any,
    extra_prompt: str,
) -> tuple[str, list[dict[str, Any]]]:
    system_parts = [part.strip() for part in (system_prompt, extra_prompt) if part.strip()]
    system = "\n\n".join(system_parts)
    return system, [{"role": "user", "content": user_content}]


def _image_data_url_to_anthropic_source(data_url: str) -> dict[str, Any]:
    prefix, encoded = data_url.split(",", 1)
    media_type = prefix.split(";", 1)[0].removeprefix("data:")
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": media_type,
            "data": encoded,
        },
    }


def _build_anthropic_payload(
    *,
    model: str,
    system: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    reasoning_effort: str,
    thinking_budget: int,
    extra_body: str,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model.strip(),
        "max_tokens": int(max_tokens),
        "messages": messages,
    }
    if system:
        payload["system"] = system
    if float(temperature) != 0.7:
        payload["temperature"] = float(temperature)

    budget = int(thinking_budget)
    if budget <= 0:
        budget = {"low": 1024, "medium": 4096, "high": 8192}.get(
            (reasoning_effort or "").lower(),
            0,
        )
    if budget > 0:
        payload["thinking"] = {"type": "enabled", "budget_tokens": budget}

    if extra_body.strip():
        try:
            custom_payload = json.loads(extra_body)
        except json.JSONDecodeError as error:
            raise ValueError(f"extra_body must be valid JSON: {error.msg}") from error
        if not isinstance(custom_payload, dict):
            raise ValueError("extra_body must contain a JSON object.")
        payload.update(custom_payload)

    return payload


def _extract_anthropic_response_text(response_data: dict[str, Any]) -> str:
    content = response_data.get("content")
    if not isinstance(content, list):
        raise RuntimeError("The Anthropic response did not contain a content list.")

    text = "".join(
        block.get("text", "")
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    ).strip()
    if not text:
        raise RuntimeError("The Anthropic response did not contain usable text content.")
    return text


def _normalize_models_url(api_url: str) -> str:
    """Convert a base or chat-completions URL to an OpenAI-compatible models URL."""

    url = (api_url or "").strip().rstrip("/")
    if not url:
        raise ValueError("API URL cannot be empty.")

    lower_url = url.lower()
    if lower_url.endswith("/models"):
        return url
    if lower_url.endswith("/chat/completions"):
        return f"{url[:-len('/chat/completions')]}/models"
    if lower_url.endswith("/v1"):
        return f"{url}/models"
    return f"{url}/v1/models"


def _build_request_payload(
    *,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    seed: int,
    reasoning_effort: str,
    thinking_budget: int,
    extra_body: str,
) -> dict[str, Any]:
    """Build the common payload and add optional provider-specific controls."""

    payload: dict[str, Any] = {
        "model": model.strip(),
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "seed": int(seed),
    }

    if reasoning_effort != "none":
        payload["reasoning_effort"] = reasoning_effort
    if int(thinking_budget) > 0:
        payload["thinking"] = {
            "type": "enabled",
            "budget_tokens": int(thinking_budget),
        }

    if extra_body.strip():
        try:
            custom_payload = json.loads(extra_body)
        except json.JSONDecodeError as error:
            raise ValueError(f"extra_body must be valid JSON: {error.msg}") from error
        if not isinstance(custom_payload, dict):
            raise ValueError("extra_body must contain a JSON object.")
        payload.update(custom_payload)

    return payload


def _normalize_chat_completions_url(api_url: str) -> str:
    """Accept a full endpoint, an OpenAI-compatible /v1 URL, or a host URL."""

    url = (api_url or "").strip().rstrip("/")
    if not url:
        raise ValueError("API URL cannot be empty.")

    lower_url = url.lower()
    if lower_url.endswith("/chat/completions"):
        return url
    if lower_url.endswith("/v1"):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def _call_chat_completion(
    *,
    api_format: str,
    api_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    extra_prompt: str,
    user_content: Any,
    temperature: float,
    max_tokens: int,
    seed: int,
    reasoning_effort: str,
    thinking_budget: int,
    extra_body: str,
    timeout: int,
) -> str:
    """Send either an OpenAI-compatible or Anthropic Messages request."""

    if not (model or "").strip():
        raise ValueError("Model cannot be empty.")

    resolved_api_key = (api_key or "").strip()
    if _is_anthropic_format(api_format):
        url = _normalize_anthropic_messages_url(api_url)
        system, messages = _build_anthropic_messages(
            system_prompt, user_content, extra_prompt
        )
        headers = {
            "Content-Type": "application/json",
            "x-api-key": resolved_api_key,
            "anthropic-version": DEFAULT_ANTHROPIC_VERSION,
        }
        payload = _build_anthropic_payload(
            model=model,
            system=system,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            thinking_budget=thinking_budget,
            extra_body=extra_body,
        )
    else:
        url = _normalize_chat_completions_url(api_url)
        headers = {"Content-Type": "application/json"}
        if resolved_api_key:
            headers["Authorization"] = f"Bearer {resolved_api_key}"
        payload = _build_request_payload(
            model=model,
            messages=_build_messages(system_prompt, user_content, extra_prompt),
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            reasoning_effort=reasoning_effort,
            thinking_budget=thinking_budget,
            extra_body=extra_body,
        )

    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=int(timeout),
        )
    except requests.RequestException as error:
        raise RuntimeError(f"LLM request failed: {error}") from error

    if not response.ok:
        response_text = response.text.strip().replace("\n", " ")
        if len(response_text) > 1000:
            response_text = response_text[:1000] + "..."
        raise RuntimeError(
            f"LLM API returned HTTP {response.status_code}: {response_text}"
        )

    try:
        response_data = response.json()
    except ValueError as error:
        raise RuntimeError("The LLM API returned invalid JSON.") from error

    if not isinstance(response_data, dict):
        raise RuntimeError("The LLM API returned an unexpected JSON value.")
    if _is_anthropic_format(api_format):
        return _extract_anthropic_response_text(response_data)
    return _extract_response_text(response_data)


def _image_tensor_to_data_url(image: Any) -> str:
    """Convert the first ComfyUI IMAGE item to a PNG data URL."""

    if image is None or not hasattr(image, "shape"):
        raise ValueError("An IMAGE input is required.")
    if len(image.shape) == 4:
        image = image[0]
    if len(image.shape) != 3:
        raise ValueError("The IMAGE input must have shape [batch, height, width, channels].")

    image_array = image.detach().cpu().float().clamp(0.0, 1.0).numpy()
    image_array = np.round(image_array * 255.0).astype(np.uint8)

    if image_array.shape[-1] == 1:
        pil_image = Image.fromarray(image_array[:, :, 0], mode="L")
    elif image_array.shape[-1] == 4:
        pil_image = Image.fromarray(image_array, mode="RGBA")
    elif image_array.shape[-1] == 3:
        pil_image = Image.fromarray(image_array, mode="RGB")
    else:
        raise ValueError("The IMAGE input must have 1, 3, or 4 channels.")

    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    encoded_image = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded_image}"


class LLMPromptAssistant:
    """Expand text prompts or analyze an optional image with an external LLM."""

    @classmethod
    def INPUT_TYPES(cls):
        inputs = _common_input_types(
            system_prompt_default=DEFAULT_ASSISTANT_SYSTEM_PROMPT,
            user_prompt_default=DEFAULT_ASSISTANT_USER_PROMPT,
            model_default=DEFAULT_VISION_MODEL,
        )
        inputs["optional"] = {"image": ("IMAGE",)}
        return inputs

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "generate"
    CATEGORY = "LLM/Assistant"
    DESCRIPTION = (
        "Expand a text prompt when image is disconnected, or analyze the image "
        "when image is connected."
    )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        extra_prompt: str,
        api_format: str,
        api_url: str,
        model: str,
        api_key: str,
        temperature: float,
        max_tokens: int,
        seed: int,
        reasoning_effort: str,
        thinking_budget: int,
        extra_body: str,
        timeout: int,
        image: Any = None,
    ):
        user_content: Any = user_prompt
        if image is not None:
            image_data_url = _image_tensor_to_data_url(image)
            if _is_anthropic_format(api_format):
                user_content = [
                    {"type": "text", "text": user_prompt},
                    _image_data_url_to_anthropic_source(image_data_url),
                ]
            else:
                user_content = [
                    {"type": "text", "text": user_prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": image_data_url},
                    },
                ]

        result = _call_chat_completion(
            api_format=api_format,
            api_url=api_url,
            api_key=_resolve_api_key(api_key),
            model=model,
            system_prompt=system_prompt,
            extra_prompt=extra_prompt,
            user_content=user_content,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            reasoning_effort=reasoning_effort,
            thinking_budget=thinking_budget,
            extra_body=extra_body,
            timeout=timeout,
        )
        return (result,)


class LLMFetchModelList:
    """Fetch model IDs from an OpenAI-compatible models endpoint."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_format": (
                    ["OpenAI Compatible", "Anthropic Messages"],
                    {"default": "OpenAI Compatible"},
                ),
                "api_url": (
                    "STRING",
                    {
                        "default": DEFAULT_API_URL,
                        "multiline": False,
                        "dynamicPrompts": False,
                    },
                ),
                "api_key": _text_input("", password=True),
                "timeout": (
                    "INT",
                    {
                        "default": DEFAULT_TIMEOUT,
                        "min": 1,
                        "max": 600,
                        "step": 1,
                    },
                ),
            }
        }

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("models", "model_count")
    FUNCTION = "fetch_models"
    CATEGORY = "LLM/Utilities"
    DESCRIPTION = "Fetch the available model IDs from an OpenAI-compatible API."

    def fetch_models(
        self,
        api_format: str,
        api_url: str,
        api_key: str,
        timeout: int,
    ):
        resolved_api_key = _resolve_api_key(api_key)
        if _is_anthropic_format(api_format):
            url = _normalize_anthropic_models_url(api_url)
            headers = {
                "Content-Type": "application/json",
                "x-api-key": resolved_api_key,
                "anthropic-version": DEFAULT_ANTHROPIC_VERSION,
            }
        else:
            url = _normalize_models_url(api_url)
            headers = {"Content-Type": "application/json"}
            if resolved_api_key:
                headers["Authorization"] = f"Bearer {resolved_api_key}"

        try:
            response = requests.get(url, headers=headers, timeout=int(timeout))
        except requests.RequestException as error:
            raise RuntimeError(f"Model list request failed: {error}") from error

        if not response.ok:
            response_text = response.text.strip().replace("\n", " ")
            if len(response_text) > 1000:
                response_text = response_text[:1000] + "..."
            raise RuntimeError(
                f"Model list API returned HTTP {response.status_code}: {response_text}"
            )

        try:
            response_data = response.json()
        except ValueError as error:
            raise RuntimeError("The model list API returned invalid JSON.") from error

        if isinstance(response_data, dict):
            model_items = response_data.get("data", response_data.get("models"))
        else:
            model_items = response_data
        if not isinstance(model_items, list):
            raise RuntimeError("The model list response did not contain a list of models.")

        model_ids = []
        seen = set()
        for item in model_items:
            model_id = item.get("id") if isinstance(item, dict) else item
            if isinstance(model_id, str) and model_id.strip() and model_id not in seen:
                seen.add(model_id)
                model_ids.append(model_id)

        if not model_ids:
            raise RuntimeError("The model list response did not contain usable model IDs.")
        return ("\n".join(model_ids), len(model_ids))
