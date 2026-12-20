# Domain terms

- **Checkpoint**: the pinned official ModelOpt safetensors export, including tokenizer, template, preprocessing configuration, and quantization specification
- **NVFP4**: E2M1 packed weights with one E4M3 scale per 16 values and an FP32 tensor scale
- **W4A4**: NVFP4 weights and activations, used by text MLPs
- **W4A16**: NVFP4 weights with BF16 activations, used by text attention, embeddings, output head, and vision fc1
- **MXFP8**: E4M3 vision weights with one E8M0 scale per 32 values
- **SWA**: causal sliding-window attention over 2,048 tokens, with rotary positions
- **Global attention**: causal attention over the full request, without rotary positions
- **Split-KV**: CUDA blocks process disjoint ranges of keys and values for the same query, then combine their partial softmax results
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
- **DFlash2 draft**: the Muse Glimmer assistant checkpoint that proposes a block of 15 tokens after an anchor token from target hidden taps
- **Taps**: post-residual outputs of target decoder layers 1, 13, 25, 37 and 49 for each row of the last batched forward pass, laid out `[rows, 5, hidden]`
- **Verify**: one batched target pass over the anchor and drafted tokens that returns the target's greedy next token after each
- **Rollback**: keeping the accepted prefix of a verify pass and restoring the sliding-window KV slots its rejected rows overwrote
- **Speculative decode**: greedy (`temperature: 0`) decoding where the target verifies a drafted block in one pass; the server starts each speculative request with a fresh cache
- **Anchor**: the last emitted token, not yet in the KV cache, that a drafted block continues from
- **Accepted drafts**: the leading drafts that match the target's greedy choices; the target's prediction after the last of them is the bonus token, which becomes the next anchor
- **Observe**: feeding the draft the target's hidden features for rows kept in the KV cache
