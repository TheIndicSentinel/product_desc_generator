"""
Logic for checking if a generated description is valid.
Ensures no hallucinations or unsupported specs.
"""

import re
from app.domain.policies import normalize_text
from app.schemas import GenerationContext, GenerationDraft, ValidationResult


class DraftValidator:
    """
    Validates a description draft against the provided context evidence.
    """

    # Matches things like '64GB', '1080p', '120Hz', '45W'. 
    # Numeric values with units are high-risk for hallucinations.
    _SPEC_PATTERN = re.compile(
        r"\b\d[\d,]*\.?\d*\s?(?:gb|tb|mb|hz|w|mah|kg|g|mm|cm|ml|l|inch|rpm|pc|pcs|\")\b",
        re.IGNORECASE,
    )
    # Catching specific size mentions (XL, Medium, etc.)
    _SIZE_PATTERN = re.compile(
        r"\b(?:size|sized)\s*[:\-]?\s*(xs|s|m|l|xl|xxl|small|medium|large|mini|plus|pro|max|lite|compact|portable|oversized|oversize)\b",
        re.IGNORECASE,
    )
    _TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
    _SENTENCE_SPLIT = re.compile(r"[.!?]+")
    # Words that flag a sentence as an 'assumption' or 'inference'
    _ASSUMPTION_PAT = re.compile(
        r"\b(may|might|could|typically|generally|assume|assumed|likely|approximately|about)\b",
        re.IGNORECASE,
    )
    
    _STOPWORDS = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
        "it", "its", "of", "on", "or", "that", "the", "this", "to", "with", "your",
    }
    
    # These are common retail words we allow even if they weren't in the input.
    # Without this list, the validator would be too aggressive and flag every 'the' or 'ideal'.
    _SAFE_TERMS = {
        "it", "this", "also", "offers", "additionally", "made", "designed", "built",
        "comes", "provides", "delivers", "ensures", "perfect", "ideal", "suitable",
        "featuring", "equipped", "offering", "has", "have", "so", "all", "through",
        "both", "while", "when", "who", "what", "than", "more", "most", "every", 
        "each", "any", "no", "yet", "then", "not", "description", "based", 
        "provided", "input", "inputs", "title", "product", "features", "feature", 
        "details", "model", "spec", "specs", "specification", "specifications", 
        "colour", "color", "material", "size", "only", "key", "include", 
        "includes", "available", "using", "listed", "from", "cushioning", 
        "support", "traction", "comfort", "comfortable", "performance",
        "lightweight", "durable", "breathable", "flexible", "adjustable", 
        "rechargeable", "wireless", "premium", "quality", "stylish", 
        "innovative", "efficient", "professional", "advanced", "high", "low", 
        "ultra", "super", "smart", "energy", "returning", "foam", "plush", 
        "mid", "top", "sneaker", "shoe", "basketball", "court", "essential", 
        "design", "experience", "deep", "rich", "fresh", "keep", "help", 
        "feel", "look", "need", "use", "wear", "fit"
    }

    def _get_tokens(self, text: str) -> set[str]:
        """Simple tokenizer to break text into lowercase words."""
        tokens = self._TOKEN_PATTERN.findall(normalize_text(text).lower())
        return {t for t in tokens if len(t) >= 2 and t not in self._STOPWORDS}

    def _get_evidence_tokens(self, ctx: GenerationContext) -> set[str]:
        """Collects every single word from the input title and supplier text."""
        parts = [ctx.product_title, ctx.supplier_text]
        for vals in ctx.allowed_attributes.values():
            parts.extend(vals)
        
        tokens = self._get_tokens(" ".join(parts))
        # Also include the keys (like 'material', 'colour') so the LLM can use them
        tokens.update(self._get_tokens(" ".join(ctx.allowed_attributes.keys())))
        return tokens

    def _check_invented_claims(self, draft: GenerationDraft, ctx: GenerationContext) -> list[str]:
        """
        The core hallucination check. Compares every word in the description 
        against the evidence tokens and a list of safe retail words.
        """
        violations = []
        evidence = self._get_evidence_tokens(ctx)
        
        content = normalize_text(draft.description)
        sentences = [s.strip() for s in self._SENTENCE_SPLIT.split(content) if s.strip()]

        for s in sentences:
            tokens = self._get_tokens(s)
            unsupported = {t for t in tokens if t not in evidence and t not in self._SAFE_TERMS}
            
            if unsupported:
                # We return the whole sentence so the refiner can target it
                violations.append(f"Potential hallucination in: '{s}' (unsupported: {sorted(unsupported)})")

        return violations

    def validate(self, draft: GenerationDraft, context: GenerationContext) -> ValidationResult:
        """Runs the full suite of checks on a draft."""
        errors = []

        # 1. Sanity check: is it empty?
        if not draft.description or len(draft.description.strip()) < 10:
            errors.append("Empty/Too short description")

        # 2. Key matching: did the LLM invent a category?
        allowed_keys = set(context.allowed_attributes.keys()) | {"product_title"}
        for attr in draft.attributes_used:
            if attr not in allowed_keys:
                errors.append(f"Used attribute '{attr}' not in input facts")

        # 3. Numeric spec check (high precision = high risk)
        allowed_specs = {
            normalize_text(s).lower().replace(" ", "").replace(",", "")
            for s in context.allowed_attributes.get("specs", [])
        }
        found_specs = self._SPEC_PATTERN.findall(normalize_text(draft.description).lower())
        for spec in found_specs:
            if spec.replace(" ", "").replace(",", "") not in allowed_specs:
                errors.append(f"Found spec '{spec}' in text but not in input")

        # 4. Deep word-level grounding
        errors.extend(self._check_invented_claims(draft, context))

        # 5. Assumption flagging: if it sounds like a guess, the LLM must admit it
        if self._ASSUMPTION_PAT.search(draft.description) and not draft.assumptions_made:
            errors.append("Uses uncertain language but assumptions_made is empty")

        # 6. Sizing safety: don't let the LLM guess XL vs M
        if "size" not in context.allowed_attributes:
            if self._SIZE_PATTERN.search(draft.description):
                errors.append("Mentions sizing but no size was provided")

        # 7. Traceability: ensure something was marked as used
        if draft.description.strip() and not draft.attributes_used:
            errors.append("No attributes marked as used")

        # 8. Cross-consistency check
        desc_lower = normalize_text(draft.description).lower()
        for key in ("colour", "material", "model", "size", "supplier_claim"):
            vals = context.allowed_attributes.get(key, [])
            if not vals:
                continue
            
            # If the text clearly mentions a factual value, it should be in the 'used' list
            if any(normalize_text(v).lower() in desc_lower for v in vals):
                if key not in draft.attributes_used:
                    errors.append(f"Text mentions {key} but it's missing from attributes_used")

        return ValidationResult(passed=len(errors) == 0, violations=errors)

