from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.domain.policies import extract_attributes_from_text, extract_supplier_claims
from app.domain.generator import StaticGenerator
from app.domain.validator import DraftValidator
from app.domain.refiner import DraftRefiner
from app.schemas import DescriptionRequest, GenerationContext, GenerationDraft
from main import app

client = TestClient(app)


def test_api_uptime_and_response_format():
    """Basic check to ensure the API returns the expected keys."""
    req = {
        "product_title": "Sony WH-1000XM5 Headphones",
        "supplier_text": "",
    }
    res = client.post("/api/generate-description", json=req)
    assert res.status_code == 200
    data = res.json()

    assert "description" in data
    assert "attributes_used" in data
    assert data["response_source"] in {"llm", "mock"}


def test_schema_prevents_garbage_fields():
    """Ensure extra fields in the JSON body cause a 422."""
    payload = {
        "product_title": "Valid title",
        "supplier_text": "",
        "garbage": "data"
    }
    res = client.post("/api/generate-description", json=payload)
    assert res.status_code == 422


def test_validator_blocks_hallucinated_size():
    """Check that we don't allow sizing claims if they weren't in the input."""
    ctx = GenerationContext(
        product_title="Camera",
        supplier_text="Reliable lens.",
        allowed_attributes={"supplier_claim": ["Reliable lens."]},
        strategy="title_with_hints",
        tone="descriptive",
        max_sentences=3,
    )
    draft = GenerationDraft(
        description="A large sized camera.",
        attributes_used=["product_title"],
        assumptions_made=[],
        response_source="mock",
    )
    res = DraftValidator().validate(draft, ctx)
    assert not res.passed
    assert any("size" in v.lower() for v in res.violations)


def test_extraction_handles_strange_unicode():
    """Test that our text cleaner handles bold/weird unicode formatting."""
    text = "Battery: 1500𝐦𝐚𝐡 with 22,000𝐫𝐩𝐦 speed"
    attrs = extract_attributes_from_text(text)
    specs = attrs.get("specs", [])
    assert "1500mah" in specs
    assert "22000rpm" in specs


def test_validator_detects_hallucinations():
    """The validator should flag words not present in the evidence or safe list."""
    ctx = GenerationContext(
        product_title="Running Shoes",
        supplier_text="",
        allowed_attributes={},
        strategy="title_only",
        tone="neutral",
        max_sentences=2,
    )
    draft = GenerationDraft(
        description="Running Shoes with rocket boosters and laser beams.",
        attributes_used=["product_title"],
        assumptions_made=[],
        response_source="mock",
    )
    res = DraftValidator().validate(draft, ctx)
    assert not res.passed
    # Check for hallucination/invented claim violation
    assert any("hallucination" in v.lower() or "invented" in v.lower() for v in res.violations)


def test_full_pipeline_grounding_case():
    """Integration test for a complex product input."""
    payload = {
        "product_title": "OnePlus Bullets Wireless Z3",
        "supplier_text": "10 minutes charge gives 20 hours. 12.4mm drivers."
    }
    res = client.post("/api/generate-description", json=payload)
    assert res.status_code == 200
    data = res.json()

    assert data["validation_passed"] is True
    assert "12.4mm" in data["description"]
    assert "specs" in data["attributes_used"]


def test_refiner_rebuilds_on_failure():
    """If there are too many errors, the refiner should just rebuild using grounded facts."""
    ctx = GenerationContext(
        product_title="Chair",
        supplier_text="Soft seat.",
        allowed_attributes={"supplier_claim": ["Soft seat."]},
        strategy="title_with_context",
        tone="feature-led",
        max_sentences=4,
    )
    draft = GenerationDraft(
        description="Hallucinated sentence 1. Hallucinated sentence 2.",
        attributes_used=["product_title"],
        assumptions_made=[],
        response_source="llm",
    )
    # Simulate violations
    violations = [
        "Potential hallucination in: 'Hallucinated sentence 1.' (unsupported)",
        "Potential hallucination in: 'Hallucinated sentence 2.' (unsupported)"
    ]

    res = DraftRefiner().refine(draft, ctx, violations)
    assert any("rebuilt" in s.lower() for s in res.steps_taken)
    assert "supplier_claim" in res.draft.attributes_used


def test_extraction_detects_model_numbers():
    """Ensure our regex picks up common model number formats."""
    text = "Sony Headphones WH-1000XM5 and Bose QC45"
    attrs = extract_attributes_from_text(text)
    models = attrs.get("model", [])
    assert "WH-1000XM5" in models
    assert "QC45" in models


def test_extraction_ignores_price_like_tokens():
    """The spec regex shouldn't pick up currency ($ or ₹) as measurements."""
    text = "Costs $500 or 50000 rupees. Weight 500g."
    attrs = extract_attributes_from_text(text)
    specs = attrs.get("specs", [])
    assert "500g" in specs
    # Should not pick up '500' or '50000' as they lack units
    assert "500" not in specs


def test_strategy_decision_logic():
    """Verify the richness heuristic triggers the correct strategy."""
    from app.domain.policies import decide_strategy, GenerationStrategy
    
    # Cases 1: Empty supplier -> Title Only
    d1 = decide_strategy("Sample Product", "")
    assert d1.strategy == GenerationStrategy.TITLE_ONLY
    
    # Case 2: Broad text but no facts -> Title With Hints (Descriptive)
    d2 = decide_strategy("Sample Product", "This is a very long text that describes a lot of things but doesn't mention weight, size, or specific tech specs.")
    assert d2.strategy == GenerationStrategy.TITLE_WITH_HINTS
    
    # Case 3: Fact dense -> Title With Context (Feature-led)
    d3 = decide_strategy("Sample Product", "10kg weight. 500ml capacity. Stainless steel.")
    assert d3.strategy == GenerationStrategy.TITLE_WITH_CONTEXT


def test_input_sanitization():
    """Ensure the schema strips out zero-width chars and weird control codes."""
    payload = {
        "product_title": "Portable\u200b Blender\x00",
        "supplier_text": "Line 1\x07\nLine 2"
    }
    req = DescriptionRequest(**payload)
    assert req.product_title == "Portable Blender"
    assert req.supplier_text == "Line 1\nLine 2"

