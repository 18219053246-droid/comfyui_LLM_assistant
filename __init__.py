"""ComfyUI nodes for calling OpenAI-compatible LLM and vision APIs."""

from .nodes import LLMPromptAssistant, LLMFetchModelList

NODE_CLASS_MAPPINGS = {
    "LLMPromptAssistant": LLMPromptAssistant,
    "LLMFetchModelList": LLMFetchModelList,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LLMPromptAssistant": "LLM Prompt Assistant",
    "LLMFetchModelList": "LLM Fetch Model List",
}

WEB_DIRECTORY = "./js"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
