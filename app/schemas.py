from __future__ import annotations
from typing import Literal, Dict, Union
from pydantic import BaseModel, Field, ConfigDict, field_validator

from app.core import is_meaningful_text, sanitize_user_text


# ---------------------------------------------------------------------------
# API request / response
# ---------------------------------------------------------------------------

class DescriptionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    product_title: str = Field(
        ...,
        min_length=1,
        max_length=220,
        description="Product title to generate from.",
    )
    supplier_text: str = Field(
        default="",
        max_length=5000,
        description="Optional supplier notes or bullet points.",
    )

    @field_validator("product_title", mode="before")
    @classmethod
    def sanitize_title(cls, value: object) -> str:
        return sanitize_user_text(
            str(value or ""),
            preserve_newlines=False,
            max_length=220,
        )

    @field_validator("supplier_text", mode="before")
    @classmethod
    def sanitize_supplier(cls, value: object) -> str:
        return sanitize_user_text(
            str(value or ""),
            preserve_newlines=True,
            max_length=5000,
        )

    @field_validator("product_title")
    @classmethod
    def validate_title_quality(cls, value: str) -> str:
        if not is_meaningful_text(value, min_alnum_chars=3):
            raise ValueError("product_title is not meaningful after sanitization.")
        return value


class DescriptionResponse(BaseModel):
    product_title: str
    description: str
    attributes_used: list[str]
    assumptions_made: list[str]
    decision_trace: Dict[str, Union[str, int]]
    validation_passed: bool
    refinement_steps: list[str]
    stop_reason: str
    response_source: Literal["llm", "mock"]


# ---------------------------------------------------------------------------
# Internal pipeline models
# ---------------------------------------------------------------------------

class GenerationContext(BaseModel):
    """Immutable context passed into a generator. Defines what is allowed."""
    product_title: str
    supplier_text: str
    allowed_attributes: dict[str, list[str]]   # extracted from input only
    strategy: str                               # GenerationStrategy value
    tone: str
    max_sentences: int


class GenerationDraft(BaseModel):
    """Raw output from a generator — not yet validated."""
    description: str
    attributes_used: list[str]
    assumptions_made: list[str]
    response_source: Literal["llm", "mock"]


class ValidationResult(BaseModel):
    passed: bool
    violations: list[str]   # empty when passed


class RefinementResult(BaseModel):
    draft: GenerationDraft
    steps_taken: list[str]
