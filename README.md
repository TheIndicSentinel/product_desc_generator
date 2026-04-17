# Product Description Generator

A simple Python service to generate retail-ready product descriptions from sparse input facts. It uses a Gen-Validate-Refine loop to make sure the output stays grounded in reality and doesn't hallucinate specs.

## How it works

The pipeline follows these steps:
1. **Analyze:** Parse the product title and supplier text for key facts (specs, material, colour).
2. **Strategy:** Decide on tone/length based on how much info we have.
3. **Draft:** Hit the LLM (or use a local static engine) to write the first pass.
4. **Clean:** Run a validator to scan for "invented" facts.
5. **Repair:** If it failed, try to strip out the bad sentences and try again.

## Setup

1. **Venv & Deps:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Config:**
   Copy `.env.example` to `.env`. Mostly you just need an `LLM_API_KEY`.
   We use LiteLLM, so `LLM_MODEL` can be anything like `openai/gpt-4o-mini`, `anthropic/claude-3-haiku`, etc.

3. **Run:**
   ```bash
   uvicorn main:app --reload
   ```
   Open `http://localhost:8000` to play with the UI.

## API Usage

**POST `/api/generate-description`**

```json
{
  "product_title": "Sony WH-1000XM5 Headphones",
  "supplier_text": "30 hour battery. Noise canceling."
}
```

## Running Tests

We use `pytest`. The tests cover basic API uptime and the grounding logic (checking if the generator invents facts).

```bash
pytest
```

## Internal Notes
- The "decision logic" for strategy is kept in `app/domain/policies.py` so we don't have to keep tweaking the prompt.
- If the LLM is down or no key is provided, it falls back to a `StaticGenerator` that just stitches facts together into sentences.
- Validation is pretty strict—it flags any words that weren't in the input text (aside from a list of safe retail terms).

## Production Readiness

This service is equipped with several features for real-world deployment:
- **Security:** Optional API Key authentication via `X-API-Key` header.
- **Resilience:** Multi-stage validation loop with deterministic fallbacks to ensure grounded output.
- **Efficiency:** Built-in in-memory caching to reduce LLM costs and latency for identical queries.
- **Observability:** Structured JSON logging and a `/health` endpoint for monitoring and K8s orchestration.
- **Sanitization:** Comprehensive text-cleaning pipeline (NFKC normalization, control-char stripping) to handle messy real-world data.
