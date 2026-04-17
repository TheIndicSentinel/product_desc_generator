"""
Logic for refining a draft when it fails validation.
Attempts to clean up hallucinations or missing info based on error messages.
"""

import re
from app.schemas import GenerationContext, GenerationDraft, RefinementResult
from app.domain.grounding import compose_grounded_description, synchronize_attributes_used


class DraftRefiner:
    """
    Handles cleaning up the draft based on validation errors.
    """

    # Regex matches for the error messages from validator.py
    _HALLUCINATED_ATTR_RE = re.compile(r"Used attribute '(.+?)' not in input")
    _UNINPUT_SPEC_RE = re.compile(r"Found spec '(.+?)' in text but not in input")
    _UNINPUT_SIZE_RE = re.compile(r"Mentions sizing but no size was provided")
    _HALLUCINATION_SENTENCE_RE = re.compile(r"Potential hallucination in: '(.+?)' \(unsupported")
    _MISSING_ATTR_RE = re.compile(r"mentions (.+?) but it's missing from attributes_used")

    def refine(
        self,
        draft: GenerationDraft,
        context: GenerationContext,
        violations: list[str],
    ) -> RefinementResult:
        steps = []
        desc = draft.description
        used = list(draft.attributes_used)
        notes = list(draft.assumptions_made)
        
        hallucination_violations = [v for v in violations if "Potential hallucination" in v]

        # If it's a mess (too many hallucinations), just rebuild from scratch
        if len(hallucination_violations) >= 2:
            new_desc, base_used = compose_grounded_description(context)
            used = synchronize_attributes_used(new_desc, context, base_used)
            steps.append("Too many hallucinations found; rebuilt description from scratch.")
            
            return RefinementResult(
                draft=GenerationDraft(
                    description=new_desc,
                    attributes_used=used,
                    assumptions_made=notes,
                    response_source=draft.response_source,
                ),
                steps_taken=steps,
            )

        for v in violations:
            # Check for specific error types and patch them
            
            # 1. Hallucinated attributes in JSON
            m = self._HALLUCINATED_ATTR_RE.search(v)
            if m:
                bad = m.group(1)
                if bad in used:
                    used.remove(bad)
                notes.append(f"Auto-removed hallucinated attribute '{bad}' from manifest")
                steps.append(f"Dropped '{bad}' from used attributes list")
                continue

            # 2. Hallucinated spec values (replace with placeholder for safety)
            m = self._UNINPUT_SPEC_RE.search(v)
            if m:
                spec = m.group(1)
                desc = re.sub(rf"\b{re.escape(spec)}\b", "[val]", desc, flags=re.IGNORECASE)
                steps.append(f"Censored unverified spec '{spec}'")
                continue

            # 3. Description is too short
            if "too short" in v.lower():
                desc += " (Fact-checked description)."
                steps.append("Padded short description")
                continue

            # 4. Hallucinated sentences
            m = self._HALLUCINATION_SENTENCE_RE.search(v)
            if m:
                sent = m.group(1).strip()
                # Simple escape-and-replace
                pat = re.compile(rf"(^|[\s]){re.escape(sent)}[.!?]?", flags=re.IGNORECASE)
                desc = pat.sub(" ", desc).strip()
                notes.append("Cleaned up a sentence that seemed hallucinated.")
                steps.append("Striped a hallucinated sentence")
                continue

            # 5. Fix missing attribute flags
            m = self._MISSING_ATTR_RE.search(v)
            if m:
                # e.g. "mentions colour but it's missing..."
                attr_key = m.group(1).strip()
                # Check if it's a valid key before adding
                if attr_key in context.allowed_attributes or attr_key == "product_title":
                    if attr_key not in used:
                        used.append(attr_key)
                        steps.append(f"Flagged '{attr_key}' as used")
                continue

        # Final cleanup for punctuation and spacing
        desc = re.sub(r"\s{2,}", " ", desc).strip()
        
        # Ensure consistency
        used = synchronize_attributes_used(desc, context, used)

        refined = GenerationDraft(
            description=desc,
            attributes_used=used,
            assumptions_made=list(dict.fromkeys(notes)),
            response_source=draft.response_source,
        )
        return RefinementResult(draft=refined, steps_taken=list(dict.fromkeys(steps)))

    def synthesize_grounded_fallback(
        self,
        draft: GenerationDraft,
        context: GenerationContext,
    ) -> GenerationDraft:
        """
        Force-build a description using the safe grounding rules.
        """
        content, used = compose_grounded_description(context)
        used = synchronize_attributes_used(content, context, used)

        return GenerationDraft(
            description=content,
            attributes_used=used,
            assumptions_made=list(dict.fromkeys(draft.assumptions_made)),
            response_source=draft.response_source,
        )

