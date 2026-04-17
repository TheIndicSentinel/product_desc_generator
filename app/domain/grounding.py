import re

from app.schemas import GenerationContext


_SPEC_PATTERN = re.compile(
    r"\b\d[\d,]*\.?\d*\s?(?:gb|tb|mb|hz|w|mah|kg|g|mm|cm|ml|l|inch|rpm|pc|pcs|\")\b",
    re.IGNORECASE,
)
_LEADING_LABEL_RE = re.compile(r"^\s*\[(.+?)\]\s*")
_MULTISPACE_RE = re.compile(r"\s{2,}")


def _normalize_claim(claim: str) -> str:
    text = claim.strip().rstrip(".")
    if not text:
        return ""

    m = _LEADING_LABEL_RE.match(text)
    if m:
        label = m.group(1).strip().rstrip(".")
        rest = _LEADING_LABEL_RE.sub("", text).strip()
        if label and rest:
            text = f"{label}: {rest}"

    if ":" in text:
        label, value = text.split(":", 1)
        label_norm = label.strip().lower()
        value_clean = _MULTISPACE_RE.sub(" ", value.strip())
        value_clean = re.sub(r"\boversize\s+size\b", "oversized", value_clean, flags=re.IGNORECASE)
        value_clean = re.sub(r"\bpack\s+contains\b", "", value_clean, flags=re.IGNORECASE).strip(" .:-")

        if label_norm in {"pack contains", "in the box", "box contents"}:
            return f"Includes {value_clean}"
        if label_norm in {"fit type", "fit"}:
            return f"Fit: {value_clean}"
        if label_norm in {"material", "fabric"}:
            return f"Material: {value_clean}"
        if label_norm in {"color", "colour"}:
            return f"Colour: {value_clean}"
        if label_norm:
            return f"{label.strip()}: {value_clean}"

    return _MULTISPACE_RE.sub(" ", text)


def compose_grounded_description(context: GenerationContext) -> tuple[str, list[str]]:
    """
    Build a deterministic, evidence-grounded description from context only.
    Produces natural retail-style prose — not mechanical key-value fragments.
    """
    attrs = context.allowed_attributes
    title = context.product_title
    parts: list[str] = [f"{title}."]
    used: list[str] = ["product_title"]

    claims = attrs.get("supplier_claim", [])
    if claims:
        cleaned_claims: list[str] = []
        for raw_claim in claims:
            claim = _normalize_claim(raw_claim)
            if not claim:
                continue
            cleaned_claims.append(claim.rstrip("."))

        cleaned_claims = list(dict.fromkeys(cleaned_claims))
        remaining = max(0, context.max_sentences - 1)

        # Build natural connector sentences from claims
        connectors = ["It features", "Additionally,", "It also offers"]
        for i, claim in enumerate(cleaned_claims):
            if remaining <= 0:
                break
            connector = connectors[i] if i < len(connectors) else "Also,"
            parts.append(f"{connector} {claim[0].lower()}{claim[1:]}.")
            remaining -= 1

        used.append("supplier_claim")
    else:
        # No supplier claims: use structured attributes with natural language
        spec_parts: list[str] = []
        if attrs.get("material"):
            val = attrs["material"][0]
            spec_parts.append(f"made from {val}")
            used.append("material")
        if attrs.get("colour"):
            val = attrs["colour"][0]
            spec_parts.append(f"available in {val}")
            used.append("colour")
        if attrs.get("size"):
            val = attrs["size"][0]
            spec_parts.append(f"offered in {val} sizing")
            used.append("size")
        if attrs.get("specs"):
            spec_str = ", ".join(attrs["specs"][:3])
            spec_parts.append(f"with key specifications of {spec_str}")
            used.append("specs")
        if attrs.get("model"):
            val = attrs["model"][0]
            spec_parts.append(f"model {val}")
            used.append("model")

        if spec_parts:
            connector_sentence = f"This product is {', '.join(spec_parts)}."
            parts.append(connector_sentence)

    return " ".join(parts[: context.max_sentences]).strip(), list(dict.fromkeys(used))


def synchronize_attributes_used(
    description: str,
    context: GenerationContext,
    current: list[str],
) -> list[str]:
    """
    Keep attributes_used consistent with claims/values present in description.
    """
    normalized_desc = description.lower()
    allowed = set(context.allowed_attributes.keys()) | {"product_title"}
    used = [item for item in current if item in allowed]

    if description.strip() and "product_title" not in used:
        used.append("product_title")

    for key in ("colour", "material", "model", "size"):
        values = context.allowed_attributes.get(key, [])
        if not values:
            continue
        if any(str(value).lower() in normalized_desc for value in values) and key not in used:
            used.append(key)

    claims = context.allowed_attributes.get("supplier_claim", [])
    if claims:
        if any(str(claim).lower() in normalized_desc for claim in claims):
            if "supplier_claim" not in used:
                used.append("supplier_claim")

    specs = context.allowed_attributes.get("specs", [])
    if specs:
        found_specs = _SPEC_PATTERN.findall(normalized_desc)
        normalized_allowed_specs = {
            str(spec).lower().replace(" ", "").replace(",", "")
            for spec in specs
        }
        for spec in found_specs:
            normalized_spec = spec.replace(" ", "").replace(",", "")
            if normalized_spec in normalized_allowed_specs:
                if "specs" not in used:
                    used.append("specs")
                break

    return list(dict.fromkeys(used))
