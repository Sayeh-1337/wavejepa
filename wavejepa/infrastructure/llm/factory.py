"""Factory for creating LLM providers."""

from typing import Dict, Any, List

from wavejepa.infrastructure.llm.interfaces import LLMProvider
from wavejepa.infrastructure.llm.providers.offline_testing import OfflineTestingProvider
from wavejepa.infrastructure.llm.providers.openai_provider import OpenAIProvider
from wavejepa.infrastructure.llm.providers.replay import ReplayProvider


class ProviderFactory:
    """Factory for creating LLM providers based on configuration."""

    # Mapping of provider names to classes
    PROVIDERS = {
        "offline": OfflineTestingProvider,
        "offline_testing": OfflineTestingProvider,
        "openai": OpenAIProvider,
        "openai_api": OpenAIProvider,
        "replay": ReplayProvider,
    }

    @classmethod
    def create(cls, name: str, **kwargs) -> LLMProvider:
        """Create an LLM provider by name.
        
        Args:
            name: Provider name (e.g., "offline_testing", "openai", "replay")
            **kwargs: Provider-specific configuration parameters
            
        Returns:
            Configured LLM provider instance
            
        Raises:
            ValueError: If provider name is not recognized
        """
        name_lower = name.lower()
        
        if name_lower not in cls.PROVIDERS:
            available = sorted(cls.PROVIDERS.keys())
            raise ValueError(
                f"Unknown LLM provider: {name}. "
                f"Available providers: {available}"
            )
        
        provider_class = cls.PROVIDERS[name_lower]
        
        try:
            return provider_class(**kwargs)
        except Exception as e:
            raise ValueError(
                f"Failed to create {name} provider: {e}"
            ) from e

    @classmethod
    def get_available_providers(cls) -> List[str]:
        """Get list of available provider names.
        
        Returns:
            List of provider names that can be used with create()
        """
        return sorted(cls.PROVIDERS.keys())

    @classmethod
    def get_provider_info(cls) -> Dict[str, Dict[str, Any]]:
        """Get information about available providers.
        
        Returns:
            Dictionary mapping provider names to their characteristics
        """
        return {
            "offline_testing": {
                "description": "Deterministic responses for testing",
                "network": False,
                "deterministic": True,
                "use_case": "CI, unit tests, reproducible results"
            },
            "openai": {
                "description": "OpenAI API for real LLM responses",
                "network": True,
                "deterministic": False,
                "use_case": "Production deployment, real guidance",
                "requirements": ["OPENAI_API_KEY environment variable", "openai package"]
            },
            "replay": {
                "description": "Load recorded responses from disk",
                "network": False,
                "deterministic": True,
                "use_case": "Reproduce integration scenarios, debugging",
                "requirements": ["Replay files directory"]
            }
        }
