# Domain terms

- **Checkpoint**: the pinned official ModelOpt safetensors export, including tokenizer, template, preprocessing configuration, and quantization specification
- **NVFP4**: E2M1 packed weights with one E4M3 scale per 16 values and an FP32 tensor scale
- **W4A4**: NVFP4 weights and activations, used by text MLPs
- **W4A16**: NVFP4 weights with BF16 activations, used by text attention, embeddings, output head, and vision fc1
- **MXFP8**: E4M3 vision weights with one E8M0 scale per 32 values
- **SWA**: causal sliding-window attention over 2,048 tokens, with rotary positions
- **Global attention**: causal attention over the full request, without rotary positions
- **Prefill**: processing prompt tokens to populate the KV cache
- **Prefill chunk**: a run of consecutive prompt tokens processed in one batched pass through every layer
- **Decode**: generating one new token from the populated KV cache
- **Messages**: the Anthropic-compatible HTTP request and streaming response contract
- **Media features**: normalized vision encoder output replacing image/video placeholder embeddings

- **Prefix reuse**: skipping prefill for leading prompt tokens that match the previous text request still held in the KV cache
- **Cold request**: a benchmark request whose prompt shares only the chat template header with the previous request
- **Warm request**: a benchmark request that repeats a primed document, so most of its prompt is reused
- **Public TTFT**: time from sending a request to its first streamed public text; it includes prefill and any private reasoning
- **Baseline and candidate**: the reference commit and the commit being judged against it by `tests/benchmark.py compare`
- **Optimization ledger**: `docs/optimization-ledger.md`, the record of every attempted optimization and its verdict
