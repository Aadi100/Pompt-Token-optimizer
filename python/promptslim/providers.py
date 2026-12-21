"""Model providers and tokenizers. Every SDK import is optional and lazy.

Model strings look like "<provider>:<model>":

  anthropic:claude-opus-5-5      Anthropic SDK (ANTHROPIC_API_KEY or `ant auth login`)
  openai:<model>                 OpenAI SDK (OPENAI_API_KEY)
  gemini:<model>                 Google Gemini via its OpenAI-compatible endpoint (GEMINI_API_KEY)
  mistral:<model>                Mistral via its OpenAI-compatible endpoint (MISTRAL_API_KEY)
  groq:<model> / openrouter:<model> / deepseek:<model> / together:<model>
  ollama:<model>                 local Ollama (http://localhost:11434/v1)
  compat:<model>                 any OpenAI-compatible server (PROMPTSLIM_BASE_URL, PROMPTSLIM_API_KEY)
  litellm:<model>                anything LiteLLM supports (pip install litellm)
  mock                           offline, deterministic (tests and dry runs)

Token counting uses the provider's own tokenizer when one is reachable and
falls back to promptslim's heuristic, which it labels as an estimate.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

from .core import estimate_tokens

DEFAULT_MODEL = os.environ.get("PROMPTSLIM_MODEL", "anthropic:claude-opus-5-5")

# provider -> (base_url, api-key env var)
OPENAI_COMPAT: Dict[str, Tuple[str, str]] = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "deepseek": ("https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "ollama": ("http://localhost:11434/v1", ""),
}


class ProviderError(RuntimeError):
    pass


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    exact_usage: bool = True


class Provider:
    name = "base"
    model = ""

    def complete(self, system: str, user: str, max_tokens: int = 2048) -> Completion:
        raise NotImplementedError

    def count_tokens(self, text: str) -> Tuple[int, bool]:
        """Return (count, exact). Falls back to the heuristic estimate."""
        return estimate_tokens(text), False

    @property
    def id(self) -> str:
        return f"{self.name}:{self.model}" if self.model else self.name


# ---------------------------------------------------------------------------


class MockProvider(Provider):
    """Deterministic offline provider.

    By default it "follows" simple instructions so tests can see the effect
    of a prompt: it answers in JSON if the prompt mentions JSON, keeps to one
    word if asked for one category, and otherwise echoes a short summary.
    Pass `responder(system, user) -> str` to script it.
    """

    name = "mock"

    def __init__(self, responder: Optional[Callable[[str, str], str]] = None, model: str = ""):
        self.model = model
        self.responder = responder

    def complete(self, system: str, user: str, max_tokens: int = 2048) -> Completion:
        if self.responder:
            text = self.responder(system, user)
        elif "<optimized_prompt>" in system or "Rewrite the prompt" in system:
            from .core import optimize

            body = re.search(r"<prompt>\n?([\s\S]*?)\n?</prompt>", user)
            text = f"<optimized_prompt>{optimize(body.group(1) if body else user, 'aggressive').optimized}</optimized_prompt>"
        elif '"winner"' in system:
            text = json.dumps({"winner": "tie", "reason": "mock judge"})
        else:
            low = (system + "\n" + user).lower()
            h = hashlib.sha256((system + user).encode()).hexdigest()[:6]
            if "json" in low:
                text = json.dumps({"answer": user[:40], "id": h})
            elif "one of" in low or "category" in low:
                text = "other"
            else:
                text = f"Answer to: {user[:60]}"
        return Completion(text, estimate_tokens(system + user), estimate_tokens(text), exact_usage=False)


class AnthropicProvider(Provider):
    name = "anthropic"
    # Models that accept the server-side refusal fallback parameter.
    _FALLBACK_MODELS = ("claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5")

    def __init__(self, model: str):
        try:
            import anthropic  # noqa: F401
        except ImportError as e:  # pragma: no cover
            raise ProviderError("pip install anthropic") from e
        import anthropic

        self.model = model
        self.client = anthropic.Anthropic()  # env key or `ant auth login` profile

    def complete(self, system: str, user: str, max_tokens: int = 2048) -> Completion:
        kwargs = dict(model=self.model, max_tokens=max_tokens, messages=[{"role": "user", "content": user}])
        if system:
            kwargs["system"] = system
        if self.model in self._FALLBACK_MODELS:
            resp = self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
            )
        else:
            resp = self.client.messages.create(**kwargs)
        if resp.stop_reason == "refusal":
            raise ProviderError("model declined the request (refusal)")
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return Completion(text, resp.usage.input_tokens, resp.usage.output_tokens)

    def count_tokens(self, text: str) -> Tuple[int, bool]:
        try:
            r = self.client.messages.count_tokens(
                model=self.model, messages=[{"role": "user", "content": text or " "}]
            )
            return r.input_tokens, True
        except Exception:
            return estimate_tokens(text), False


class OpenAICompatProvider(Provider):
    """OpenAI, and any server that speaks the OpenAI chat-completions API."""

    def __init__(self, name: str, model: str, base_url: Optional[str] = None, api_key: Optional[str] = None):
        try:
            import openai
        except ImportError as e:  # pragma: no cover
            raise ProviderError("pip install openai") from e
        self.name = name
        self.model = model
        kw = {}
        if base_url:
            kw["base_url"] = base_url
        kw["api_key"] = api_key or os.environ.get("OPENAI_API_KEY") or "not-needed"
        self.client = openai.OpenAI(**kw)
        self._enc = None

    def complete(self, system: str, user: str, max_tokens: int = 2048) -> Completion:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        try:
            resp = self.client.chat.completions.create(model=self.model, messages=msgs, max_completion_tokens=max_tokens)
        except TypeError:  # older SDKs / servers
            resp = self.client.chat.completions.create(model=self.model, messages=msgs, max_tokens=max_tokens)
        text = resp.choices[0].message.content or ""
        u = getattr(resp, "usage", None)
        if u and getattr(u, "prompt_tokens", None) is not None:
            return Completion(text, u.prompt_tokens, u.completion_tokens or 0)
        return Completion(text, estimate_tokens(system + user), estimate_tokens(text), exact_usage=False)

    def count_tokens(self, text: str) -> Tuple[int, bool]:
        if self.name == "openai":
            try:
                import tiktoken

                if self._enc is None:
                    try:
                        self._enc = tiktoken.encoding_for_model(self.model)
                    except KeyError:
                        self._enc = tiktoken.get_encoding("o200k_base")
                return len(self._enc.encode(text)), True
            except Exception:
                pass
        if self.name == "gemini":
            n = _gemini_count(self.model, text)
            if n is not None:
                return n, True
        if self.name == "mistral":
            n = _mistral_count(self.model, text)
            if n is not None:
                return n, True
        return estimate_tokens(text), False


class LiteLLMProvider(Provider):
    name = "litellm"

    def __init__(self, model: str):
        try:
            import litellm  # noqa: F401
        except ImportError as e:  # pragma: no cover
            raise ProviderError("pip install litellm") from e
        self.model = model

    def complete(self, system: str, user: str, max_tokens: int = 2048) -> Completion:
        import litellm

        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        resp = litellm.completion(model=self.model, messages=msgs, max_tokens=max_tokens)
        text = resp.choices[0].message.content or ""
        u = resp.usage
        return Completion(text, u.prompt_tokens, u.completion_tokens)

    def count_tokens(self, text: str) -> Tuple[int, bool]:
        try:
            import litellm

            return litellm.token_counter(model=self.model, text=text), True
        except Exception:
            return estimate_tokens(text), False


class HFTokenizer(Provider):
    """Count-only provider for local Hugging Face models: hf:<model-id>."""

    name = "hf"

    def __init__(self, model: str):
        self.model = model
        self._tok = None

    def complete(self, system: str, user: str, max_tokens: int = 2048) -> Completion:
        raise ProviderError("hf: is for token counting only; use ollama:, compat: or litellm: to run a local model")

    def count_tokens(self, text: str) -> Tuple[int, bool]:
        try:
            if self._tok is None:
                from transformers import AutoTokenizer

                self._tok = AutoTokenizer.from_pretrained(self.model)
            return len(self._tok.encode(text, add_special_tokens=False)), True
        except Exception:
            return estimate_tokens(text), False


def _gemini_count(model: str, text: str) -> Optional[int]:
    try:
        from google import genai

        client = genai.Client()
        return client.models.count_tokens(model=model, contents=text).total_tokens
    except Exception:
        return None


def _mistral_count(model: str, text: str) -> Optional[int]:
    try:
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        tok = MistralTokenizer.from_model(model)
        return len(tok.instruct_tokenizer.tokenizer.encode(text, bos=False, eos=False))
    except Exception:
        return None


# ---------------------------------------------------------------------------


def get_provider(spec: Optional[str] = None) -> Provider:
    """Build a provider from "<provider>:<model>" (see module docstring)."""
    spec = spec or DEFAULT_MODEL
    if spec == "mock" or spec.startswith("mock:"):
        return MockProvider(model=spec.split(":", 1)[1] if ":" in spec else "")
    if ":" not in spec:
        raise ProviderError(f"model must look like 'provider:model', got {spec!r}")
    name, model = spec.split(":", 1)
    if name == "anthropic":
        return AnthropicProvider(model)
    if name == "openai":
        return OpenAICompatProvider("openai", model, os.environ.get("OPENAI_BASE_URL"))
    if name in OPENAI_COMPAT:
        base, env = OPENAI_COMPAT[name]
        base = os.environ.get(f"PROMPTSLIM_{name.upper()}_BASE_URL", base)
        key = os.environ.get(env) if env else "ollama"
        if env and not key:
            raise ProviderError(f"set {env} to use {name}:")
        return OpenAICompatProvider(name, model, base, key)
    if name == "compat":
        base = os.environ.get("PROMPTSLIM_BASE_URL")
        if not base:
            raise ProviderError("set PROMPTSLIM_BASE_URL for compat: models")
        return OpenAICompatProvider("compat", model, base, os.environ.get("PROMPTSLIM_API_KEY"))
    if name == "litellm":
        return LiteLLMProvider(model)
    if name == "hf":
        return HFTokenizer(model)
    raise ProviderError(f"unknown provider {name!r}")


def count_tokens(text: str, model: Optional[str] = None) -> Tuple[int, bool]:
    """Count with the model's own tokenizer when reachable; else estimate."""
    if not model or model == "estimate":
        return estimate_tokens(text), False
    try:
        return get_provider(model).count_tokens(text)
    except Exception:
        return estimate_tokens(text), False
