"""
Strategy selection logic for product description generation.
Determines tone and length based on how much info we have.
"""

import re
import unicodedata
from dataclasses import dataclass
from enum import Enum


class GenerationStrategy(str, Enum):
    TITLE_ONLY = "title_only"
    TITLE_WITH_HINTS = "title_with_hints"
    TITLE_WITH_CONTEXT = "title_with_context"


@dataclass(frozen=True)
class StrategyDecision:
    strategy: GenerationStrategy
    reason: str
    tone: str          # neutral, descriptive, or feature-led
    max_sentences: int


# Basic lookups for fact extraction. We keep it simple rather than 
# importing a massive Spacy/NLTK model just for colour names.
_COLOURS = [
    "black", "white", "silver", "grey", "gray", "red", "blue", "green",
    "yellow", "gold", "rose", "pink", "navy", "beige", "brown", "orange",
]

_SIZES = [
    "xs", "xl", "xxl", "small", "medium", "large",
    "mini", "plus", "pro", "max", "lite", "compact", "portable"
]

_MATERIALS = [
    "leather", "cotton", "wool", "steel", "aluminium", "aluminum",
    "plastic", "glass", "rubber", "silicone", "ceramic", "wood",
    "nylon", "polyester", "mesh", "canvas"
]


def normalize_text(text: str) -> str:
    """
    Standardize text to handle weird unicode (like bold/italic homoglyphs from social media)
    and strip zero-width characters that mess up regex.
    """
    if not text:
        return ""
    # NFKC decomposes combined chars and maps looking-alike symbols to standard ASCII/Unicode
    normalized = unicodedata.normalize("NFKC", text)
    return normalized.replace("\u200b", "")


def extract_attributes_from_text(text: str) -> dict[str, list[str]]:
    """
    Scans text for specific product facts using regular expressions.
    This is faster than an LLM call for high-confidence entities like specs and models.
    """
    normalized = normalize_text(text)
    lower = normalized.lower()
    found: dict[str, list[str]] = {}

    # Model number heuristic: Usually uppercase letters followed by digits
    models = re.findall(r"\b([A-Z]{1,5}[-\s]?\d{2,6}[A-Z0-9]*)\b", normalized)
    if models:
        found["model"] = list(dict.fromkeys(models))

    # Pattern for tech/retail specs (e.g. 500ml, 64GB, 220V). 
    # This list of units covers most retail cases.
    specs = re.findall(
        r"\b\d[\d,]*\.?\d*\s?(?:ml|l|gb|tb|mb|hz|w|mah|kg|g|mm|cm|m|inch|rpm|pc|pcs|\")\b",
        lower,
    )
    if specs:
        # We strip commas here because '1,000mah' and '1000mah' are the same fact
        found["specs"] = list(dict.fromkeys([s.replace(",", "") for s in specs]))

    # Keyword matching for simple categories
    found_cols = [c for c in _COLOURS if re.search(rf"\b{c}\b", lower)]
    if found_cols:
        found["colour"] = found_cols

    found_sizes = [s for s in _SIZES if re.search(rf"\b{s}\b", lower)]
    if found_sizes:
        found["size"] = found_sizes

    found_mats = [m for m in _MATERIALS if re.search(rf"\b{m}\b", lower)]
    if found_mats:
        found["material"] = found_mats

    return found


def extract_supplier_claims(supplier_text: str) -> list[str]:
    """
    Splits the messy supplier text into 'claims' (usually bullet points or sentences).
    These are used by the LLM as the primary narrative source.
    """
    normalized = normalize_text(supplier_text)
    if not normalized.strip():
        return []

    # Split on newlines and clean up each fragment
    lines = re.split(r"[\n\r]+", normalized.strip())
    claims: list[str] = []
    for line in lines:
        # Strip leading dashes/bullets
        cleaned = re.sub(r"^\s*[-*•]+\s*", "", line).strip()
        if not cleaned:
            continue
        
        # We ignore single words to avoid using 'Features:' or 'Price:' as a claim
        if len(cleaned.split()) < 2:
            continue
            
        claims.append(cleaned.rstrip(".") + ".")

    return list(dict.fromkeys(claims))


def decide_strategy(title: str, supplier_text: str) -> StrategyDecision:
    """
    Main logic to determine how we should approach the generation.
    - Title only: Just facts from title, neutral tone.
    - Sparse: descriptive tone, short.
    - Rich: feature-led tone, longer description.
    """
    title_norm = normalize_text(title)
    text_norm = normalize_text(supplier_text)
    
    combined = f"{title_norm} {text_norm}".strip()
    words = text_norm.split()
    word_count = len(words)
    
    attrs = extract_attributes_from_text(combined)
    attr_count = sum(len(v) for v in attrs.values())
    
    claims = extract_supplier_claims(text_norm)
    claim_count = len(claims)
    
    # Richness index: more claims and specs = more 'permission' to write longer copy
    richness = attr_count + claim_count

    if word_count == 0:
        return StrategyDecision(
            strategy=GenerationStrategy.TITLE_ONLY,
            reason="No supplier info to use",
            tone="neutral",
            max_sentences=2,
        )

    # Threshold for 'sparse' input
    if word_count < 15 and richness < 2:
        return StrategyDecision(
            strategy=GenerationStrategy.TITLE_WITH_HINTS,
            reason=f"Sparse input ({word_count} words, {richness} facts)",
            tone="descriptive",
            max_sentences=3,
        )

    # Threshold for 'rich' input
    if richness >= 2:
        return StrategyDecision(
            strategy=GenerationStrategy.TITLE_WITH_CONTEXT,
            reason="Rich context detected",
            tone="feature-led",
            max_sentences=4,
        )

    # Standard fallback
    return StrategyDecision(
        strategy=GenerationStrategy.TITLE_WITH_HINTS,
        reason="Limited content",
        tone="descriptive",
        max_sentences=3,
    )


