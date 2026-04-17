"""
Pipeline orchestration for product description generation.
"""

import logging

from app.core import get_settings
from app.domain.generator import StaticGenerator, LLMGenerator, GeneratorInterface
from app.domain.policies import (
    decide_strategy,
    extract_attributes_from_text,
    extract_supplier_claims,
)
from app.domain.validator import DraftValidator
from app.domain.refiner import DraftRefiner
from app.schemas import (
    DescriptionRequest,
    DescriptionResponse,
    GenerationContext,
    GenerationDraft,
)

logger = logging.getLogger(__name__)


def get_generator() -> GeneratorInterface:
    """Choose between LLM and Static based on environment setup."""
    settings = get_settings()
    resolved_base_url = settings.resolved_llm_api_url
    resolved_model = settings.resolved_llm_model

    if settings.llm_api_key:
        logger.info(
            "Using %s via %s",
            resolved_model,
            resolved_base_url or "default-endpoint",
        )
        return LLMGenerator(
            api_key=settings.llm_api_key,
            model=resolved_model,
            base_url=resolved_base_url,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout_seconds=settings.llm_timeout_seconds,
            extra_headers=settings.llm_extra_headers,
        )

    # Fallback if no key is provided
    if settings.llm_provider:
        logger.warning(
            "LLM provider '%s' set but key is missing. Falling back to Static engine.",
            settings.llm_provider,
        )
    return StaticGenerator()


# In-memory cache for production-lite usage
_GLOBAL_CACHE = {}

def generate_description(request: DescriptionRequest) -> DescriptionResponse:
    """
    Main entry point for the pipeline. 
    It runs an iterative loop: Generate -> Validate -> Refine.
    """
    settings = get_settings()
    
    # 0. Cache Lookup
    cache_key = f"{request.product_title}:{request.supplier_text}"
    if cache_key in _GLOBAL_CACHE:
        logger.info("Cache hit for product: %s", request.product_title)
        return _GLOBAL_CACHE[cache_key]

    generator = get_generator()
    validator = DraftValidator()
    refiner = DraftRefiner()

    # Step 1: Fact extraction. We combine title and supplier text into one block.
    combined = f"{request.product_title} {request.supplier_text}".strip()
    allowed_attributes = extract_attributes_from_text(combined)
    supplier_claims = extract_supplier_claims(request.supplier_text)
    
    if supplier_claims:
        allowed_attributes["supplier_claim"] = supplier_claims
    
    logger.info("Extracted attributes: %s", list(allowed_attributes.keys()))

    # Step 2: Policy decision. Determines tone and max sentence count.
    decision = decide_strategy(request.product_title, request.supplier_text)
    logger.info("Decision: %s (reason: %s)", decision.strategy, decision.reason)

    context = GenerationContext(
        product_title=request.product_title,
        supplier_text=request.supplier_text,
        allowed_attributes=allowed_attributes,
        strategy=decision.strategy.value,
        tone=decision.tone,
        max_sentences=decision.max_sentences,
    )

    # Step 3: Iterative loop.
    draft: GenerationDraft | None = None
    validation_passed = False
    refinement_steps: list[str] = []
    stop_reason = "max_iterations"

    # We try a few times. Usually 2-3 iterations are enough to fix basic hallucinations.
    for i in range(1, settings.max_pipeline_iterations + 1):
        logger.info("Pipeline loop iteration %d", i)

        # 1. Generate the initial or next draft
        draft = generator.generate(context)

        # 2. Check if it's actually valid
        result = validator.validate(draft, context)
        if result.passed:
            validation_passed = True
            stop_reason = f"passed_iter_{i}"
            break

        # 3. If failed, attempt deterministic refinement (stripping bad sentences)
        # print(f"DEBUG: iteration {i} failed validation with {len(result.violations)} violations")
        refinement = refiner.refine(draft, context, result.violations)
        refinement_steps.extend(refinement.steps_taken)
        draft = refinement.draft

        # Immediate re-check after refinement to see if we're done
        recheck = validator.validate(draft, context)
        if recheck.passed:
            validation_passed = True
            stop_reason = f"passed_after_refinement_iter_{i}"
            break

    # Step 4: Safety Fallback. 
    # If we still can't get a valid description after iterations, 
    # we force-synthesize a description using only grounded facts.
    if draft is not None and not validation_passed:
        fallback_draft = refiner.synthesize_grounded_fallback(draft=draft, context=context)
        fallback_result = validator.validate(fallback_draft, context)
        draft = fallback_draft
        refinement_steps.append("Used grounded fallback synthesis")
        
        if fallback_result.passed:
            validation_passed = True
            stop_reason = "fallback_success"
        else:
            # This shouldn't happen unless ground rules are inconsistent with validator
            refinement_steps.extend([f"Fallback issue: {v}" for v in fallback_result.violations])

    # Clean up duplicate refinement log entries for the final response
    refinement_steps = list(dict.fromkeys(refinement_steps))

    # Step 5: Cache the final response
    response = DescriptionResponse(
        product_title=request.product_title,
        description=draft.description,
        attributes_used=draft.attributes_used,
        assumptions_made=draft.assumptions_made,
        decision_trace={
            "strategy": decision.strategy.value,
            "reason": decision.reason,
            "tone": decision.tone,
            "max_sentences": decision.max_sentences,
            "attr_count": len(allowed_attributes),
            "claims_count": len(supplier_claims),
        },
        validation_passed=validation_passed,
        refinement_steps=refinement_steps,
        stop_reason=stop_reason,
        response_source=draft.response_source,
    )
    
    # Simple cache size management for production-lite
    if len(_GLOBAL_CACHE) > 1000:
        _GLOBAL_CACHE.clear()
    _GLOBAL_CACHE[cache_key] = response

    return response


