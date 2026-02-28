"""
Substrate LLM Client Adapter

Wraps the existing substrate.LLMClient into the AbstractLLMClient interface
so it can be used with the experiment runner's retry logic and trajectory tracking.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm.llm_client import AbstractLLMClient, LLMConfig, LLMRetryConfig, LLMResponse
from llm.substrate import LLMClient as SubstrateLLM, CHAT_MODELS, get_preferred_endpoint
from typing import Dict, Any, List, Optional


# Models to benchmark — select a diverse set across providers and capabilities
BENCHMARK_MODELS = {
    # GPT-4o (strong baseline)
    "gpt-4o": "dev-gpt-4o-2024-05-13",
    # GPT-4.1 LongCo
    "gpt-4.1": "dev-gpt-41-longco-2025-04-14",
    # GPT-4.5 Preview
    "gpt-4.5-preview": "dev-gpt-45-preview",
    # GPT-5
    "gpt-5": "dev-gpt-5-chat-jj",
    # Claude Sonnet 4.5
    "claude-sonnet-4.5": "dev-anthropic-claude-sonnet-4-5",
    # Claude Haiku 4.5 (smaller/faster)
    "claude-haiku-4.5": "dev-anthropic-claude-haiku-4-5",
}

# Lighter set for quick testing
QUICK_MODELS = {
    "gpt-4o": "dev-gpt-4o-2024-05-13",
    "claude-sonnet-4.5": "dev-anthropic-claude-sonnet-4-5",
}


class SubstrateLLMClient(AbstractLLMClient):
    """
    Wraps the Substrate LLMClient to conform to AbstractLLMClient interface.
    
    Usage:
        client = SubstrateLLMClient()
        response = client.chat(
            messages=[{"role": "user", "content": "Hello"}],
            model="dev-gpt-4o-2024-05-13"
        )
    """
    
    def __init__(self, use_dev_capacity: bool = True, config: LLMConfig = None):
        if config is None:
            config = LLMConfig(
                default_model="dev-gpt-4o-2024-05-13",
                default_max_tokens=4096,
                default_temperature=0.0,
                retry_config=LLMRetryConfig(
                    max_retries=5,
                    retry_delay_seconds=60,
                    exponential_backoff=True,
                    max_delay_seconds=300,
                    verbose=True,
                )
            )
        super().__init__(config)
        
        self._substrate = SubstrateLLM(use_dev_capacity=use_dev_capacity)
    
    def _send_request(
        self,
        request: Dict[str, Any],
        model: str,
        endpoint: str = "chat"
    ) -> Dict[str, Any]:
        """
        Send request via Substrate API.
        """
        # Determine the right endpoint for the model
        preferred_endpoint = get_preferred_endpoint(model)
        
        return self._substrate.send_request(
            model_name=model,
            request=request,
            endpoint=preferred_endpoint,
        )
    
    def _is_rate_limit_error(
        self,
        response: Dict[str, Any] = None,
        exception: Exception = None
    ) -> bool:
        """Check for Substrate-specific rate limit errors"""
        from llm.substrate import SubstrateRateLimitError
        
        if exception and isinstance(exception, SubstrateRateLimitError):
            return True
        
        return super()._is_rate_limit_error(response=response, exception=exception)


def get_client(use_dev: bool = True) -> SubstrateLLMClient:
    """Factory function to create a configured client"""
    return SubstrateLLMClient(use_dev_capacity=use_dev)


def list_available_models():
    """Print all available models"""
    print("=== Benchmark Models ===")
    for friendly, substrate_id in BENCHMARK_MODELS.items():
        print(f"  {friendly:25s} → {substrate_id}")
    
    print(f"\n=== All Chat Models ({len(CHAT_MODELS)}) ===")
    for m in sorted(CHAT_MODELS):
        print(f"  {m}")


if __name__ == "__main__":
    list_available_models()
