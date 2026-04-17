"""
Generation logic (LLM and Static fallbacks).
"""

import logging
import json
import re
from typing import Optional
from abc import ABC, abstractmethod
from app.domain.grounding import compose_grounded_description, synchronize_attributes_used
from app.domain.policies import normalize_text
from app.core import sanitize_user_text
from app.domain.validator import DraftValidator
from app.schemas import GenerationContext, GenerationDraft

logger = logging.getLogger(__name__)


class GeneratorInterface(ABC):
    """Standard interface so we can swap LLMs or use mocks easily."""
    @abstractmethod
    def generate(self, context: GenerationContext) -> GenerationDraft:
        pass


class StaticGenerator(GeneratorInterface):
    """
    Fallback generator that just stitches together input facts.
    Useful for testing or when the LLM service is down/misbehaving.
    """

    def generate(self, context: GenerationContext) -> GenerationDraft:
        attrs = context.allowed_attributes
        assumptions: list[str] = []
        
        # We use grounding rules here to make sure we don't invent anything manually either
        content, used = compose_grounded_description(context)
        used = synchronize_attributes_used(
            description=content,
            context=context,
            current=used,
        )

        # Log why we ended up with this specific draft
        if not attrs:
            assumptions.append("No structured facts found; description based on title keywords.")
        if context.tone == "neutral":
            assumptions.append("Neutral tone used by default.")
        if context.strategy == "title_only":
            assumptions.append("Title was the only reliable source available.")

        return GenerationDraft(
            description=content,
            attributes_used=list(dict.fromkeys(used)),
            assumptions_made=assumptions,
            response_source="mock",
        )


class LLMGenerator(GeneratorInterface):
    """
    LiteLLM implementation. LiteLLM is nice because it lets us switch providers 
    (OpenAI, Anthropic, etc.) without changing code.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "",
        temperature: float = 0.2,
        max_tokens: int = 512,
        timeout_seconds: int = 30,
        extra_headers: Optional[dict[str, str]] = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.strip()
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout_seconds = timeout_seconds
        self._extra_headers = extra_headers or {}
        self._fallback = StaticGenerator() # Always have a plan B

    def generate(self, context: GenerationContext) -> GenerationDraft:
        try:
            return self._run_completion(context)
        except Exception as e:
            # If the LLM throws, don't crash the whole pipeline. 
            # Just fall back to standard text stitching.
            logger.error("LLM call failed: %s. Falling back to static gen.", e)
            return self._fallback.generate(context)

    def _run_completion(self, context: GenerationContext) -> GenerationDraft:
        # Import here to avoid overhead if we're just using StaticGenerator
        from litellm import completion

        # Sanitize everything. Don't trust LLM outputs or user inputs for prompt injection.
        title = sanitize_user_text(context.product_title, preserve_newlines=False, max_length=200)
        
        attr_lines = []
        for k, vals in context.allowed_attributes.items():
            # Limiting to 8 values so we don't blow the context window on weird data
            clean_vals = [sanitize_user_text(str(v), preserve_newlines=False, max_length=100) for v in vals[:8] if v]
            if clean_vals:
                attr_lines.append(f"{k}: {', '.join(clean_vals)}")
        
        attrs_block = "\n".join(attr_lines) if attr_lines else "No specific attributes."

        # Map internal tone names to something the LLM understands
        tone_guide = {
            "neutral": "Direct and factual.",
            "descriptive": "Natural retail style, 2-3 sentences.",
            "feature-led": "Engaging retail copy, 3-4 sentences. Lead with benefits from supplier claims."
        }.get(context.tone, "Concise and factual.")

        sys_msg = (
            "You are a retail copywriter. Write a product description based ONLY on the facts provided. "
            "Do not invent specs or benefits. If using supplier claims, you can paraphrase for better flow. "
            "Return valid JSON ONLY."
        )

        user_msg = (
            f"Title: {title}\n"
            f"Facts:\n{attrs_block}\n\n"
            f"Tone: {tone_guide}\n"
            f"Max sentences: {context.max_sentences}\n\n"
            "Format:\n"
            "{\n"
            '  "description": "...",\n'
            '  "attributes_used": ["attr1", "attr2"],\n'
            '  "assumptions_made": ["note1"]\n'
            "}"
        )

        call_params: dict[str, object] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "timeout": self._timeout_seconds,
        }
        
        if self._api_key:
            call_params["api_key"] = self._api_key
        if self._base_url:
            call_params["api_base"] = self._base_url
            
        headers = dict(self._extra_headers)
        # OpenRouter usually wants a specific header format
        if (self._model.startswith("openrouter/") or "openrouter.ai" in self._base_url) and self._api_key:
            headers.setdefault("Authorization", f"Bearer {self._api_key}")
        
        if headers:
            call_params["extra_headers"] = headers

        res = completion(**call_params)
        
        # The LLM sometimes wraps JSON in markdown blocks. Strip them.
        raw_text = (res.choices[0].message.content or "").strip()
        clean_json = re.sub(r"```[a-z]*\n?", "", raw_text).strip()
        data = json.loads(clean_json)
        
        desc = str(data.get("description", ""))
        used = data.get("attributes_used", [])
        notes = data.get("assumptions_made", [])

        # Sync used attributes with our internal keys so we don't return random LLM labels
        valid_keys = set(context.allowed_attributes.keys()) | {"product_title"}
        final_used: list[str] = []
        for u in used:
            key = normalize_text(str(u)).lower().split(":")[0].strip()
            if key in valid_keys and key not in final_used:
                final_used.append(key)

        if not final_used and desc:
            final_used.append("product_title")

        # Double check grounding before returning to the pipeline
        final_used = synchronize_attributes_used(desc, context, final_used)

        draft = GenerationDraft(
            description=sanitize_user_text(normalize_text(desc), preserve_newlines=False, max_length=1200),
            attributes_used=final_used,
            assumptions_made=[str(a) for a in notes],
            response_source="llm",
        )

        # One last heuristic check: if the LLM hallucinated, just revert to the static engine
        # rather than wasting refinement cycles on a bad start.
        if context.allowed_attributes.get("supplier_claim"):
            val_res = DraftValidator().validate(draft, context)
            if any("hallucination" in viol.lower() for viol in val_res.violations):
                logger.info("LLM hallucinated in first pass; using grounded fallback.")
                grounded_desc, grounded_used = compose_grounded_description(context)
                draft.description = grounded_desc
                draft.attributes_used = synchronize_attributes_used(grounded_desc, context, grounded_used)

        return draft


