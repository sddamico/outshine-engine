# Design

By default the official ModelOpt checkpoint stays packed in GPU memory. Text MLPs use custom SM120a NVFP4 Tensor Core kernels for single-token decode, for 16, 32 and 48 rows, and for more than 1,024. Gate and up share one activation quantization pass. Single-token decode and the passes of 16 to 48 rows share an extra 775 MiB of five-bit scale deltas. Outliers use the original E4M3 scale, preserving all scale values exactly. Other batched MLP products use cuBLASLt. Attention projections and the output head use packed NVFP4/BF16 matrix-vector kernels. The vision encoder expands one matrix of its mixed NVFP4/MXFP8 weights at a time for BF16 GEMM. Its layers go to the GPU as long as 1.75 GiB stay free, enough for the largest image, and every pass reads the others from pinned host memory. The KV cache holds signed bytes of every key and value. The sliding layers and the latest tokens of the global ones also have them in BF16.

The default is one conversation with a context of 8,192 tokens; [several](serving.md#several-conversations-at-once) can run at once. Single-token decode uses split-KV attention and a single warp-level CUDA launch for query, gate, key and value projections. A second kernel normalizes and rotates the heads and writes the new cache entries while computing attention. Greedy decoding selects the next token on the GPU.

## Prefill

Prefill runs in chunks of 1,536 prompt tokens. Each chunk does one batched pass per layer. Attention quantizes the BF16 keys and values it reads to signed bytes and multiplies them on INT8 Tensor Cores. It keeps these bytes for the next pass. The global layers keep nothing else of older tokens, 1.7 GiB for 262,144 of them, so every pass reads the bytes there. In the sliding layers single-token decode reads BF16, as do passes of up to 16 rows after fewer than 4,096 tokens. Up to 16 rows, the query, gate, key, value and output projections read packed W4A16 weights directly into Tensor Core tiles. Longer passes split the BF16 input of these projections into two NVFP4 terms, and one W4A4 kernel multiplies both and adds their products. With `OUTSHINE_LOW_VRAM=1` cuBLAS multiplies BF16 instead, and one matrix is expanded at a time. Image and video embeddings are placed in their chunk rows. In every chunk but the last of a prompt, the last layer only computes and stores its keys and values, as nothing reads its output. `OUTSHINE_PREFILL_CHUNK` sets the chunk size; `OUTSHINE_PREFILL_CHUNK=1` restores token-by-token prefill through the decode path. See [Prompt cache](serving.md#prompt-cache) for what a request can skip.

The size of a chunk decides how its sums are rounded, and with it the reply where two tokens are about as likely. Read in chunks of 128, 256, 512 or 1,024 instead of 1,536 tokens, the mean negative log-likelihood of 4,096 tokens of code moves by 0.001 to 0.005, no more than chance, and the likeliest token changes at 2%.

## Long conversations on the host

A client sends its whole conversation with every turn, 4 MB of text for a million tokens. Most of it repeats the request before, so the server keeps the beginning of each body, up to its last reply, and the prompt it became. A [follow-up](../GLOSSARY.md) whose body starts with the same bytes is parsed, translated and rendered from there on. The reply itself is read again, as is the message after it: Claude Code marks the last message of each request for the cache, which changes its bytes in the next one. From the first image, video or PDF on, every request is read again. All of it is read if its system prompt, tools or effort changed, or if the rest is refused.

The kept text is the same whatever comes after it. The template writes each message on its own, with the reasoning of all turns, and only the end of a call depends on whose message is next, so the text never ends with a message of the assistant. The calls in it stay as fresh in the store of the arguments that the model wrote as if they were read again. The beginnings of 32 conversations are kept, in 128 MiB at most.

Threads share what has to be read, rendered and encoded:

- One thread looks for the places of the messages in the body, and all threads read them, unless the body is shorter than 64 KB or has more than 65,536 of them. If anything is wrong with the body, one thread reads it again from the start, so that a refusal names the first problem
- Threads render 48 messages each. The template writes a message without regard to the others, except for the role of the next one, for which each part ends with an empty message
- Text without known tokens is encoded in pieces of 32 KB on all threads. A piece ends with a line whose next one starts with a visible ASCII character other than a slash, since the tokenizer joins nothing there

The whole prompt is still compared with the conversations that the engine holds, and only what is new is encoded:

- Known and new tokens are compared in blocks of 512
- The index that finds [copies](#speculative-decoding) keeps each place in the text with 32 bits of a hash and looks the tokens up in the text

## Speculative decoding

The assistant supports greedy decoding and sampling with `top_k` up to 64. For
higher values, sampling runs on the target alone. The five-layer drafter scores
16 candidates for each of the next 15 tokens and every pair of neighbors among
them, and the host grows the 31 likeliest paths into a tree of drafts. The drafter runs on copies of its
weights with 3 bits in the MLP and 4 elsewhere, fitted when it loads: they draft
0.7% fewer accepted tokens and take 0.5 ms off a round. The candidates are the
best of the 256 tokens that a 1-bit copy of the vocabulary head scores highest,
by their exact logits. The target verifies the anchor and the tree in one
32-row pass: a row reads the context, its ancestors and itself, at the position
of its depth.

The target's own tokens need the best 64 logits of each row at most. A 3-bit copy
of the head scores every token, and the best 512 get their exact logits, which
takes 0.3 ms less than the whole head for 32 rows. The copy's scores also bound
what any other token's logit can be: in 5.4 billion scores of recorded replies
they missed by at most 0.075 of the hidden state's length, and the engine allows
for 0.08. Where a token beyond the 512 could change the draw, the whole head
scores the row and decides. That is 0.3% of the rows in chats and 1.9% in code
when sampling, and none when greedy.

The 1-bit copy takes 200 MiB and the 3-bit one 521 MiB. Each is fitted if 4.3 GiB
stay free after everything else is loaded, as at the default context; otherwise
the head scores every token. The memory-saving modes never fit them. The host
applies the model's soft cap, temperature and top-p to the requested top-k,
breaking ties by ascending token ID, and walks the tree by its draws: a draw that
was drafted after the current row moves to that row, and the first one that was
not becomes the next anchor. The walked rows' keys and values then move to the
front of the pass. Every token is therefore
drawn by the target's sampler from the target's logits after the tokens emitted
before it, one random draw per token, whatever was drafted. A draw takes the
token of the nucleus whose logit plus Gumbel noise is largest, which is a draw
from the nucleus's probabilities. The noise is fixed by the seed, the number of
the draw and the token, so the host adds it to the drafter's scores and the
tree leans to the tokens the next draws favor. In coding sessions trees of 16
rows yielded 4.0 tokens per pass where their greedy path alone yielded 3.1, and
4.3 with the noise. Trees of 32 rows yield 7% to 11% more than those. Where
conversations share a pass, that is less than the time of the additional rows,
so each gets a tree of 16.

When the drafter is sure of all its 15 tokens, the tree is a single chain, and
the round ends with it even if the text beyond is as predictable. Where the request's text and that chain
end in 8 tokens that occurred before, the 16 tokens that followed them there
are drafted after the chain, and the target verifies all of it as a chunk of
up to 32 rows. Of the latest 8 such places the one that shares most text is
copied. Tool calls repeat their wrapping, paths and the lines they edit:
replayed on the drafts of 19 recorded replies, copies save 8% of the rounds of
their tool calls, which makes those 1.06 times as fast. A chunk of 32 rows
takes 0.2 ms longer than one of 16 after 8K tokens and 0.5 ms after 64K. In
reasoning 1 round in 134 copies, and the replay takes the same time.
Where 64 tokens agree, as in a file written anew, the copy is 48 tokens long
and the chunk has 64 rows, which take 2 ms longer than 32 after 8K tokens and
2.5 ms after 64K.

The logits of a verify pass come from the checkpoint's weights. They can differ from single-token decode in the last bit, but round to the wrong BF16 value less often.

## Schemas

A request's JSON schema is compiled to a [grammar](../GLOSSARY.md), which reads the reply byte by byte and knows after each one what can follow. A token fits if the grammar can read all its bytes. The drafter knows nothing of it: a draft that does not fit is never drawn, so the walk ends there, as at any other wrong draft.

The guard asks about the likeliest tokens of a row first, one, two, four and so on, until no other token could change the draw. The first one nearly always fits, as the prompt has the schema too. If the best 64 leave it open, the whole head scores the row, and then every token of the vocabulary is tried, which takes 0.3 to 1.2 ms where few fit. No greedy reply needed that in our tests. At temperature 1 up to 4% of the tokens did, mostly in numbers.

Without a schema the guard costs nothing. With one, a request takes 0.07 ms more to copy the vocabulary's bytes, and each question about a token 50 ns.

## Decoding without a drafter

The ordinary text server builds optional GPU caches for single-token decode in this order, each if 1 GiB stays free for CUDA allocations. DFlash2 needs none of them, and mapped-memory modes skip them all. The first media request releases them before loading the vision encoder.

| Cache | Extra VRAM on this checkpoint |
| --- | ---: |
| Radix-15 tiled down weights | 3.17 GiB |
| Four-bit gate and up scales | 428 MiB |
| Compressed vocabulary head scales | 49.5 MiB |
| Radix-15 gate and up weights | 6.34 GiB |

The model keeps its original weights for prefill. During loading, the radix-15 packer decodes every word and compares it with the checkpoint. If the checkpoint uses both zero codes, down falls back to the 3.22 GiB tiled layout and gate and up can use the original weights. Each cache is validated independently.

## References

- [Official checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4), pinned to `10be8b0abc62ea899ac715f7d9ad29517b203604`
- [Quantization specification](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/blob/10be8b0abc62ea899ac715f7d9ad29517b203604/qat_quantization_spec.json)
- [Transformers reference architecture](https://github.com/huggingface/transformers/blob/be298fb8854d068d0f0eeeba29bbeedafb02b909/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py)
- [cuBLASLt scale layout](https://docs.nvidia.com/cuda/cublas/index.html#d-block-scaling-factors-layout)
- [Messages streaming protocol](https://platform.claude.com/docs/en/build-with-claude/streaming)

Model weights and downloaded reference code are stored outside version control. The engine follows the architecture and preprocessing behavior in the Apache-2.0 Transformers reference. Model licensing remains with the checkpoint distribution.
