# Optimization ledger

One row per attempted optimization, accepted or not. Measure with the procedure in [benchmarking.md](benchmarking.md); the artifacts stay in `artifacts/bench/` on the measuring machine.

| ID | Commit | Hypothesis | Baseline | Verdict | Key changes (median) | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `5974ff0` | Reference point: sequential prefill, single-request decode | — | baseline, not yet measured with this harness | — | PROOF.md smoke timings: 662-token prefill in 27.50 s, decode 15.3–26.4 tok/s including private tokens |
| 1 | `e2e1bed` + scale pointer fix | Cache cuBLASLt plans | 0 | dropped | 25.2 → 25.3 tok/s at 152 tokens, 16.8 → 17.4 at 536 | No consistent gain. First version failed heuristic selection |
| 2 | `cc0c922` | Parallelize attention over KV splits | 0 | kept | 31.8 tok/s at both lengths | Passed Torch comparisons including 32K and sliding wrap |
| 3 | `e3ab048` | Batch prefill across 512 tokens | 0 | kept | Tool prefill 27.44 → 0.14 s | Single observation, 632 uncached tokens |
| 4 | `e12a241` | Combine 2 and 3 | 0 | kept | Tool request 33.03 → 2.88 s | Six live checks passed with matching public answers |
| 5 | `bda6be9` | Increase chunk to 1024 | 4 | kept | Prefill +35.8% at 768, +15.7% at 2304 | Three trials, 96 generated tokens. 2048-row runs showed variable decode, dropped |
| 6 | `e21a609` | GPU greedy selection | 5 | kept | 33.3 tok/s at 536 | Skips full logits transfer and CPU softcap after first token |
| 7 | `7f810d9` | Stage packed GEMV data in shared memory | 6 | kept | 56.3 tok/s at 536 | Opus microbenchmark reported bitwise agreement on head and all projection shapes |
| 8 | `8babbdc` | Vectorize draft weight stores | 7 with DFlash2 | kept | 62 → 111 tok/s at 536 | Draft time fell from 47 to 6 ms per verification |
| 9 | `2452396` | Reuse draft GEMM for short target projections | 8 | dropped | 111 → 97 tok/s at 536 | Faster target passes, but 16 instead of 11 passes for the same budget |
| 10 | `7119329` | Expand eight NVFP4 weights per aligned store | 8 | kept | 69 → 97 at 152, 111 → 152 at 536 | Exact BF16 comparison with Torch |
| 11 | `5544fff` | Share verification activations across four vocabulary rows | 10 | kept | 97 → 112 at 152, 152 → 174 at 536 | Same reduction order as decode |
| 12 | local | Third cuBLASLt heuristic for gate/up | 11 | dropped | 176 at 536 | Too little gain to depend on heuristic order |
| 13 | local | Keep expanded attention weights resident | 11 | dropped | 171 at 536 | Consumed roughly 8 GiB more VRAM |
| 14 | local | One token per attention block | 11 | dropped | 171 at 536 | More blocks but little work per warp |
| 15 | local | Draft GEMM for large attention projections only | 11 | dropped | 133 at 536 | Needed 14 verifies instead of 11 |
| 16 | local | Split short queries over 128 keys per block | 11 | dropped | 112 at 152, 153 at 536 | Faster verification, lower acceptance |
| 17 | local | Split over 32 keys per block | 11 | dropped | 139 at 152, 157 at 536 | Natural exponent combine gave 138 at 536 |
| 18 | `b41b6ac` | Split over roughly 64 keys, capped at 32 splits | 11 | kept | 308 at 152, 157 at 536 | Faster per pass, different greedy sequences. See full answers in PROOF.md |
| 19 | local | 16-output SM120a MLP tile | 18, ordinary | superseded | 57.6 → 66.7 at 152 | 2 warps for gate/up and 4 for down |
| 20 | `400287c` | Prepack weights and fuse gate/up | 18 | dropped | 143.5 µs per MLP | An extra 11.66 GB for the second layout would crowd out media and KV |
| 21 | `fb9caee` | 8-output SM120a MLP tile and vectorized activation packing | 19 | kept | 67.6 at 152, 67.3 at 536 | 12 warps for gate/up and 4 for down. Batched projections stay on cuBLASLt |
| 22 | `7a1e86d` | Feed 16 real activations into the SM120a tile for verification | 21 | kept | 1.020 → 0.994 s and 1.092 → 1.068 s for complete counts | 8 warps for gate/up. Down stayed on cuBLASLt |
| 23 | local | Vary verification head rows and inner loop unrolling | 22 | dropped | Existing 4 rows and unroll 2 fastest at 2.74 ms | 9 configurations matched all 16 × 202048 BF16 logits |
| 24 | local | Route a one-token prompt suffix through decode | 22 | dropped | Streaming replay took 44 tokens after 26 initially | Same answer but inconsistent generation length |
| 25 | `8e7a68e` | Retain first-token logits for the last text prompt | 22 | kept | About 1 ms prefill on exact repeats | Three prompts had matching public answers and lengths across all replays |
| 26 | `4959b90` | Stream 8 adjacent columns per lane for large projections | 25 | kept | Q/gate 15.9 → 10.8 µs, O 16.7 → 10.8 µs, head 583 → 449 µs | Adapted Neon `5667110`. Retained staged K/V because splitting took 3.85 vs 2.93 µs |
| 27 | `76bd4cf` | Separate specialized output head | 26 | dropped | 449 µs | Neon candidate tied the shared implementation |
| 28 | `c7a2399` | Reuse transposed activations across warp pairs in verification | 26 | kept | 16-token head 2.70 → 2.00 ms | Adapted Neon `0787d90` with paired barriers, including between passes. All tested logits matched |
| 29 | local | Pairwise FP4 conversion alone | 28 | dropped | 1.409 → 1.412 ms | No gain with the original shared stride |
| 30 | `00302b0` | Pad draft WMMA rows and use paired conversions | 28 | kept | Head 1.42 → 0.99 ms, 6656-square 16-row 56.6 → 30.8 µs | Strides 72, 80 and 88 tested. Used 88 for short batches and 72 for four tiles. Matched FP32 output exactly on four random shapes |
| 31 | `afe259f` | Keep each thread's best draft logits in registers | 30 | kept | 44.4 → 30.8 µs including merge | Opus `1d278fd`, 15 × 202048, bit-identical indices and values. Combined with 30, full counts took 0.919 and 0.986 s |
| 32 | `d48402d` | Reuse padded draft kernel in short target projections | 31 | dropped | 536-token fixed run fell from 177 to 144 tok/s | Smoke passed, complete count failed |
| 33 | `0058257` | Neon direct W4A16 attention projections | 31 | dropped | Full 16-row blocks took 0.950 and 1.018 s for the counts | K/V exceeded numerical tolerance on 7 and 16 rows |
| 34 | `59ed4a8` | Restrict direct 16-row projection to Q/gate and O | 31 | dropped | 32.3 → 15.6 µs and 31.9 → 14.3 µs in isolation | Full count failed, CSV took 0.975 s |
| 35 | `ce0fe46` | Keep hidden values live through the RMS reduction | 31 | kept | Ordinary decode 71.2 → 86.4 at 152 and 70.7 → 85.9 at 536 | CUPTI identified 3 ms of normalization per token. Specialized the 6656-wide case and retained the 256-thread sum order |
| 36 | `9dd26e9` | Fuse Q/K RMS, rotary embedding and decode cache writes | 35 | kept | 88.3 and 87.8 tok/s | Matched separate operations through ring wraparound |
| 37 | `1043cf2` | Add the residual after rounding in the post-norm kernel | 36 | kept | 88.8 and 88.1 tok/s | Full counts 0.826 and 0.891 s |
| 38 | `c464a1e` | Share gate and up activation quantization | 37 | kept | 89.3 and 88.8 tok/s | Checked the two input scales match in every layer |
| 39 | `ae3ffe2` | Schedule Q, gate, K and V in one decode grid | 38 | kept | 92.2 and 91.5 tok/s | All four projections matched the prior BF16 outputs |
| 40 | `f37fa96` | Repack the MLP weights at load | 39 | dropped | 143 → 138 µs per layer for one row, 153 → 164 for 16 | Neon. Reconstructing prefill weights doubled projection time and the 16-row down projection changed rounding |
| 41 | `f267925` | Let verification queries share widened FP32 values | 39 | kept | Cold attention at 536 fell from 1.38 to 0.85 ms per pass | Opus `3569f95`, 53 cases matched exactly. Fixed unsplit benchmark workspace handling in `653923d` |
| 42 | `831a333` | Preserve cuBLAS partitioning and the three-accumulator Q/gate sum order in W4A16 WMMA | 41 | kept | Q/gate 32.3 → 25.1 µs, output 31.8 → 25.8 µs | Based on Neon `0058257`. All 172032 BF16 outputs matched. Kept K/V and partial blocks on cuBLAS |
| 43 | `76165c4` | Cap short attention blocks at two subdivisions and skip ring backups until eviction | 42 | kept | 536-token attention 11.1 → 9.8 µs per layer with hot cache | Ring backup and restore use the same first evicted slot |
| 44 | `e48071b` | Load each 16-row activation tile once across four warps | 43 | kept | Q/gate 16.9 µs and output 21.6 µs | Every tested BF16 output matched the CUDA 13.5 baseline |
| 45 | `730b806` | Fuse residual addition and the next RMS normalization | 44 | kept | Ordinary 92.73 and 92.07 tok/s | Matched both BF16 outputs |
| 46 | `9bdfef0` | Apply the sigmoid gate during attention reduction | 45 | kept | Ordinary 93.05 and 92.73 | Matched separate gate through ring wrap |
| 47 | `955dc94` | Pack rounded SwiGLU directly into NVFP4 | 46 | kept | Ordinary 93.88 and 93.24 | Packed bytes and E4M3 scales matched. Isolated 536-row pack slowed by 5 µs, complete counts improved |
| 48 | `b218db1` | Partition greedy token selection | 47 | kept | 8.77 → 3.43 µs | Preserved highest token ID on ties. Server change within noise |
| 49 | `7ec10f2` | Reuse MLP activation fragments across output tiles | 44 | dropped | 51.4 → 65.2–69.7 µs | All 319488 elements matched |
| 50 | `65bcb5d` | Prefetch GEMV weights with dependent launches | 44 | dropped | Attention with norms 26.5 → 88.7 µs | All outputs exact |
| 51 | local | Direct register MMA for 16-row Q/gate and O | 48 | dropped | 25.3 and 24.7 µs | BF16 lookup tables also regressed at 23.5 and 25.1 µs |
| 52 | `74f7555` | Match eight K/V accumulators per cuBLAS partition, tune O to two warps | 48 | kept | DFlash2 462.42 and 229.42 tok/s | 16 partitions. All 176128 BF16 outputs matched |
| 53 | `2710e81` | Pipeline verification logits over persistent warps | 52 | kept | 16-row head 1.96 → 1.10 ms | Opus. Eight warps, 13 K blocks per stage, two stages. All logits matched for 2–16 rows |
| 54 | `912292d` | Register MMA for short draft projections | 53 | kept | Draft head 982 → 468 µs, down 122 → 55 µs | Neon. Four groups of four warps for large matrices. All benchmark BF16 and FP32 outputs matched |
| 55 | `f05a8e4` | Fuse single-token MLP with activation packing | 44 | dropped | Full MLP 151 → 146 µs | Slower than compressed scales plus fused SwiGLU |
| 56 | `028b63d` | Pack five-bit scale deltas for decode, overlap gate and up in one grid | 54 | kept | Ordinary 99.98 and 99.37 tok/s | Neon. Retains full scales for outliers and prefill. Adds 812 MB |
| 57 | local | Combine four K partitions in one warp, vary pipeline depth | 56 | dropped | Down 46.8 → 49.3 µs or more | The best alternate pipeline took 47.2 µs |
| 58 | `8226879` | Start MLP weight reads while activations are being packed | 56 | kept | Ordinary 100.88 and 99.85 tok/s | CUDA programmatic dependent launch waits before reading activation data |
| 59 | `8fb1923` | Start attention projection weight reads during RMS normalization and KV reduction | 58 | kept | Ordinary 101.83 and 101.18 tok/s | Kept the original GEMV grid and omitted explicit L2 prefetch |
| 60 | `0da6b24` | Combine attention splits in one block | 53 | isolated only | Cold attention 10.24 → 8.19 µs at 152, unchanged at 536 | Neon. All 684 checks passed. Compared with the kernel before dependent launches |
| 61 | `b7b962f` | Vectorize residual RMS and fuse pre-FFN quantization | 53 | dropped | Best fused variant 9.33 µs vs 5.52 µs separate | Neon. Standalone two-value preload was promising at 2.10 vs 2.85 µs |
| 62 | `01e283e` | Sweep projection register loads and warp grouping | 53 | isolated only | Best Q/gate/K/V 21.13 µs and O 10.61 µs | Neon. Compared with the kernel before dependent launches |
| 63 | `949126f` | Spread draft queries over more blocks and unroll four independent key dots | 59 | kept | Draft attention 59.2 → 32.2 µs at 152 and 59.7 → 33.4 µs at 536 | Exact through ring wrap. Both 32 and 128 threads were slower than 64 |
| 64 | `a11f67f` | Preload pairs for residual RMS and use eight lanes per activation scale | 63 | kept | Norm plus quantization 3.90 → 2.64 µs | Opus. Preserves the 256-lane reduction order |
| 65 | `4e0f611` | Fuse Q/K preparation and cache update with attention | 64 | kept | Projection through O at 152 dropped from 39.0 to 37.9 µs | Opus. All 1,046 bitwise checks passed |
| 66 | `a0db200` | Use packed scales in a single gate/up grid at 16 rows | 65 | kept | 104.27 → 91.52 µs | Neon. Five blocks per SM, streaming reads. All 24 variants matched across four scale distributions |
| 67 | `fe937f2` | Replace cuBLASLt down projection with packed scales and split K | 59 | dropped | 45.31 → 83.38 µs | Opus. Slower even before resolving 54 mismatches |
| 68 | `837d7fb` | Use 16-row W4A16 projections for matching short batches | 66 | kept | DFlash2 559 → 572 and 277 → 280 tok/s | Matched server cuBLAS for K/V at 1–16 rows and Q, gate and O at 9–16 rows |
| 69 | `1fdbf5f` | Use paired BF16 multiplies for the O projection | 68 | kept | O 20.38 → 18.03 µs | Kept scalar Q/gate after a 32-variant sweep |
| 70 | `775ad2f` | Reuse paired RMS and eight-lane scale quantization at 16 rows | 69 | kept | Residual RMS plus quantization 5.57 → 3.28 µs | Packed bytes, scales, residual and normalized rows matched |
| 71 | `21d8b56`, `5aa496f` | Combine verification Q, gate, K and V and reduce within the last split | 70 | kept | All five projections 61.81 → 50.34 µs with two-warp O | Opus. Q/gate first. Four-warp O won separately at 15.15 vs 16.34 µs |
| 72 | `a0172bb` | Pack four-bit scales and store outliers in an exception table | 69 | dropped | Best combination across 54 variants 137.23 vs 133.19 µs | Opus. All variants matched eight checkpoint layers and three synthetic distributions |
| 73 | `f3d9a9a` | Decode buffered response text at block boundaries | 71 | kept | Avoids repeated decoding of growing prefixes | Streaming and stop sequences retain per-token handling |
| 74 | `1fb6ad3` | Group draft K/V projections across five observed layers and proposal pairs | 73 | kept | Preliminary count times 535 and 591 ms | 1 MiB extra scratch, exact two- and ten-output checks |
| 75 | `3863138` | Append K/V during rotary preparation before ring wrap | 74 | kept | Six-request count medians 533.6 and 589.0 ms | Retain post-attention append at wrap. All 5,373 token IDs matched the baseline |
| 76 | local | Disable early launch at one to three splits and remove attention prefetch | 75 | dropped | 104.16 and 102.44 tok/s | No consistent improvement across ordinary decode lengths |
| 77 | local | Packed BF16 products in ordinary projections | 75 | dropped | 38.65 and 40.76 µs vs 37.72 and 39.90 µs | Normalization through O with 16 rotating weight sets |
| 78 | `23f4874` | Convert pairs of E2M1 weights to FP16 and multiply by the E4M3 scale before FP32 global scaling | 75 | kept | Same chain 36.15 and 38.50 µs at 152 and 536 | Tested 12 conversion, prefetch and occupancy combinations. The output head retains the original two-row path |
| 79 | `4a6f012` | Start residual normalization during O and down projection | 78 | dropped | 104.82 and 103.53 vs 104.81 and 103.31 tok/s | Insufficient evidence of a consistent gain across six samples per length |
| 80 | `e92e6b8` | Load two MLP weight tiles before waiting on activations | 78 | dropped | 104.67 and 103.23 tok/s | No gain |
| 81 | `0325e59` | Duplicate down weights using 64 interleaved eight-row groups | 78 | dropped | 46.37 → 45.15 µs, preliminary 105.93 and 104.40 tok/s | Adds 3.46 GB and prevents native context allocation. All 14 layouts matched in isolation |
| 82 | local | Reorder down CTAs with the original row-major layout | 78 | dropped | Best of three sweeps saved 0.07 µs | All 32 permutations matched in each trial |
| 83 | `8dc7ef1` | Save target and draft sliding rings at the last reusable prompt chunk | 78 | kept | 99.39 → 22.08 s for 34 fixed coding requests | Reused 88.9% of prompt tokens. All 2,168 generated IDs matched |
| 84 | local | Coalesce weight reads with 12 alternative layouts | 83 | rejected | Best 46.50 vs 46.42 µs | Exact, no improvement |
| 85 | `2febae4` | Map input embeddings and draft codebooks and skip duplicate scales | 83 | opt-in | 47,057 input at native capacity with 512-token chunks | The 1,024-token run ran out of VRAM saving the snapshot |
| 86 | `065a01f` | Store the sliding-window snapshot in pinned RAM | 85 | opt-in | 47,057 input in 9.88 s with 1,024-token chunks, follow-up in 0.53 s | Active K/V stays BF16 on the GPU |
| 87 | `9f552b6` | Map only the input embeddings on a dedicated GPU | 86 | opt-in | 47,057 input in 9.97 s and follow-up in 0.53 s | 236 MiB free after snapshot with native capacity |
| 88 | `be9a396` | Expand five-bit scales in two pairs and drop the final shuffle clamp | 87 | dropped | MLP 135.13 → 134.08 and 134.72 → 134.33 µs | Two passes per build in ABBA order. Ordinary medians 104.03 → 104.15 and 102.85 → 102.56 tok/s |
| 89 | `177f92e` | Split each verification row across 128 vocabulary partitions before merging winners | 87 | kept | 16-row selection 8.95 → 6.29–6.36 µs | 202,048 logits per row, 1,000 iterations and forced ties. Full-request differences are small relative to noise |
| 90 | local | Assign each query or key normalization to one warp with four independent sums | 89 | dropped | Attention chain 35.93 → 35.91 µs at 152 and 38.35 → 38.40 µs at 536 | All 1,046 bitwise checks passed. No consistent gain at 152, 200, 536 or 600 |
| 91 | `1364f87` | Specialize contiguous verification and unroll split reductions | 89 | kept | Hot attention 9.88 → 8.46 µs at 536, count completion 593.41 → 589.54 ms | All 121 CUDA comparisons and 5,373 token IDs matched |
| 92 | `4b84a69` | Group adjacent down-projection blocks by 64-column slice | 91 | kept | Paired ordinary decode 104.31 → 104.95 and 102.68 → 103.60 tok/s | Overlap with SwiGLU failed HTTP and exactness. Serial launch passed both. Requires 3.22 GiB spare plus 1 GiB headroom |
| 93 | `6108293` | Overlap tiled weight reads with SwiGLU and enforce activation load ordering | 92 | kept | Ordinary decode 104.99 → 105.43 and 103.42 → 103.95 tok/s | 851,968 BF16 comparisons and 5,373 generated IDs matched. The original overlapping loads failed the new test |
| 94 | `5181a0b` | Score all predecessor choices in parallel for resident codebooks | 93 | kept | 56.5–61.9 → 7.9–8.9 µs per block | Same choices on 1,024 randomized blocks |
| 95 | `85e060e` | Use warp reductions for top-k scores and indices | 94 | kept | 30.79 → 24.84 µs | Identical segment and merged picks |
| 96 | `c6e9fe0` | Specialize the two-tap convolution and fuse the residual | 95 | kept | Output pair 4.57–5.24 → 2.00–2.42 µs | Combined count at 536 reached 588.74 ms. All 5,373 IDs matched |
| 97 | `098e6ab` | Read the whole output projection row before attention completes | 96 | rejected | Apparent 35.94 → 32.73 µs at 152 | Failed dependent-launch equivalence at 536 and 1,000. Kept the regression test |
| 98 | `9bcc886`, `bf7f326` | Unroll short contiguous attention streams and rotate benchmark weights | 96 | kept | Paired 105.35 → 105.56 and 103.82 → 103.92 tok/s | 1,046 checks and 5,373 generated IDs matched |
| 99 | `559bf03` | Overlap rotary angles with projections and reduce paired rotary halves | 98 | rejected | Paired ordinary medians 105.45 → 105.64 and 104.25 → 104.02 tok/s | All 1,046 attention checks passed. The isolated gain did not carry through at 536 |
| 100 | `2f7df70`, `cae3d15` | Load full sectors across paired gate/up rows and restore MMA operands with a warp shuffle | 98 | kept | Paired ordinary medians 105.62 → 105.88 and 104.22 → 104.52 tok/s | All 5,373 IDs matched. Timing the tiled down kernel separately ruled out a layout change there |
| 101 | local | Overlap gate projection with attention using a separate launch, varying gate size, preloads and block size | 100 | rejected | 9 variants. Last 1,024 rows split out at 536 took 37.84 vs 37.82 µs | Added projection time absorbed the overlap |
| 102 | local | Signal Q/K/V readiness per head before waiting on the gate in one grid | 100 | rejected | 2, 4, 8 and 16 warps per block. Best chain 35.79 and 38.50 vs 35.62 and 37.82 µs | Standalone checks passed. No end-to-end exactness claim |
| 103 | `fa12281` | Prefetch 52 MiB each of up and gate during the output projection | 100 | kept | Paired ordinary medians 105.81 → 107.22 and 104.43 → 105.95 tok/s | 5,373 IDs matched, six-request medians in PROOF.md |
| 104 | `63bddba` | Fuse SwiGLU packing into gate/up with a per-group completion counter | 100 | rejected | Layer 10, 12 rotating weight sets, seven rounds. Median 134.26–134.37 vs 132.98 µs, down prefetch 135.86–139.91 µs | Packed outputs, counters and down results exact |
| 105 | `5faabe5` | Prefetch 6 MiB of the next query matrix during the tiled down reduction | 103 | kept | Paired ordinary 107.18 → 107.74 and 105.93 → 106.30 tok/s | 5,373 IDs and draft counts matched |
| 106 | local | Compress 13 attention scales into nine bytes per lane and eight output scales into six | 105 | rejected | Best full layer with both and raw fallback 169.49 vs 167.46 µs at 152 and 171.00 vs 169.59 µs at 536 | The output projection alone saved 0.16–0.18 µs. The query path cost more |
| 107 | local | Look up rounded BF16 magnitudes for each FP4 and E4M3 pair using a 2 KiB table and byte permutation | 105 | rejected | Best table 167.71 vs 167.40 µs at 152 and 169.76 vs 169.63 µs at 536 | Exact layer buffers. All four attention input projections share one global scale per layer |
| 108 | `9ef5070`, `273c367` | Encode gate/up scales in four-bit windows with per-block exception records | 105 | kept | Gate/up 87.59 → 87.03 µs, paired server 107.62 → 108.09 and 106.34 → 106.76 tok/s | GPU and host packers and gate/up outputs matched on all 52 layers. Down stayed at 44.76 µs and keeps five-bit scales |
| 109 | local | Start SwiGLU early during gate/up and prefetch slices of down | 105 | rejected | Layer 167.39 and 169.71 µs vs 168.28 and 170.31 early, 167.84 and 169.90 late | No improvement at either length |
| 110 | local | Reissue hints for 4 MiB of query weights inside the attention projection | 105 | rejected | Layer 167.71 → 165.63 and 169.82 → 168.54 µs, paired server 107.45 → 106.65 and 106.06 → 105.94 tok/s | A randomized in-process sweep of 12 variants failed to reproduce the isolated gain |
| 111 | local | Capture layers in a CUDA graph and update attention arguments each token | 105 | rejected | Eight-layer replay saved 0.85 and 0.79 µs per layer, paired server 107.74 → 107.10 and 105.96 → 105.90 tok/s | Included all 52 attention updates in the server measurement |
| 112 | local | Preload whole output rows with ordered activation loads after the dependency wait | 105 | rejected | At 536 the best of 28 variants took 170.32 vs 169.85 µs | Exact layer buffers. Revisited the invalid early read in 97 |
| 113 | `36cc176` | Prefetch three 512 KiB chunks per tiled down group from SwiGLU | 105 | kept | Within one server 107.74 → 108.01 and 106.14 → 106.51 tok/s over 16 requests per mode and length | All 12,544 IDs matched across six modes. Together with 108 all 5,373 reference IDs matched |
| 114 | `b8df1bb`, `a4c2d45` | Start output projection prefetches at 4 MiB and refresh up weights at 48–50 MiB during residual normalization | 113 | kept | Paired ordinary decode 108.22 → 108.45 and 107.00 → 107.46 tok/s | Selected after a 48-variant sweep and ten requests per length per finalist. Raw weights still serve prefill |
| 115 | `a093182`, `68f3a26` | Encode 13 head scales per lane with four-bit deltas and an exception table | 113 | kept | Head 453.89 → 429.50 µs. Paired server 108.02 → 108.54 and 106.82 → 107.20 tok/s | All 202,048 logits matched with both normal and heavy-tailed activations. 10,784 lanes used the table |
| 116 | local | Revisit compressed attention scales with five-bit codes and the head layout | 114 | rejected | The best head layout gave 166.31 → 165.97 and 168.77 → 168.83 µs per layer at 152 and 536 | Across 27 five-bit variants and 36 head variants, no repeatable gain at both lengths |
| 117 | `3be6fb3`, `dadc1d9` | Encode 16 up or gate FP4 values in 63 bits using radix 15 | 114 | kept | Prototype server 108.67 → 109.10 and 107.30 → 107.69 tok/s. Combined layer 165.69 → 164.99 and 168.11 → 167.57 µs | 29 packing and tile choices screened on 12 checkpoint layers. Production packs only if all codes round-trip, with 6.34 GiB free plus headroom |
| 118 | local | Read the position from a device variable in a captured layer graph | 117 | rejected | Ordinary decode 109.44 → 109.07 and 108.10 → 108.07 tok/s | Four starts in ABBA order. Replacing 52 graph updates with one device write did not improve either length |
| 119 | `c310ec9` | Pack down weights into 63-bit groups and prefetch 9 MiB of the next query before the final six MMAs | 117 | kept | Layer 164.75 → 164.09 and 167.47 → 166.48 µs. Paired server 109.34 → 109.68 and 107.92 → 108.33 tok/s | 9,472 IDs matched in a randomized nine-mode sweep. All 5,373 reference IDs matched in the replay |
| 120 | `92fc141` | Stream contiguous groups of Q, gate, K, V and O weights through a shared-memory ring | 117 | rejected | Best of fourteen alternatives 170.66 and 171.96 µs vs 167.16 and 169.31 µs | Opus. All rows and layer snapshots matched. Static and dynamic work assignment both lost time |
| 121 | `c7bb6fd` | Stage the first 4 MiB of up at the previous residual normalization | 119 | kept | Ordinary 110.62 → 111.04 and 109.37 → 109.52 tok/s | Eight starts in ABBA BAAB order. All 11,776 IDs matched in a separate nine-mode sweep |
| 122 | `e7cd38e` | Pack DFlash2 head weights in lane order and prefetch the following 13 steps with TMA | 119 | kept | 16-row head with argmax 1.134 → 0.854 ms. DFlash2 616.74 → 631.08 and 300.20 → 304.59 tok/s | Opus prototype. 801.6 MiB extra VRAM when available. All logits matched for 13–16 rows |
| 123 | `f85aab7` | Use the previous device ID as the next embedding index while the host reads the prior result | 121 | kept | Ordinary 110.97 → 111.26 and 109.67 → 109.93 tok/s | Eight starts in ABBA BAAB order. Checkpoint test covers interruption and exact hidden states |
| 124 | local | Change E2M1 pair conversion, BF16 rounding and E4M3 duplication in ordinary projections | 121 | dropped | Best of 24 variants 163.01 → 162.90 and 166.06 → 165.73 µs | Small effect confined to the output projection |
| 125 | local | Evaluate the sigmoid gate before query normalization and vary KV prefetch | 121 | dropped | Best of 16 variants 163.05 → 162.86 and 166.03 → 165.74 µs | No server measurement |
| 126 | `065ea2d` | Alternate 64 KiB hints for the first 56 MiB of up and gate | 123 | kept | Ordinary 111.20 → 111.47 and 109.84 → 110.44 tok/s | Two layer sweeps followed by eight requests per mode and length. All 9,472 IDs matched |
| 127 | local | Store one scale bit in each lane’s 64-bit radix-15 weight word to align down, gate and up loads | 121 | dropped | Best mean layer saving 0.22 µs for down and 0.18 µs for gate and up | 26 down variants and 24 gate and up variants. No server measurement |
| 128 | local | Interleave gate and up compute blocks and change the radix-15 weight tile grouping | 126 | dropped | Best 162.45 → 162.13 and 165.03 → 165.06 µs | Interleaving the compute blocks failed to improve both lengths |
| 129 | `11586b2` | Run both prompt attention products on BF16 Tensor Cores, 16 tokens and one KV head per block | 128 | kept | Cold 32K 5.32 → 3.80 s, 131K 43.47 → 22.59 s | Offline bench. NLL −0.0023 ± 0.0038 |
| 130 | `f3f98b2` | Match prompts with whole conversations, replies included, and keep displaced ones in host memory | 129 | kept | A Claude Code follow-up at 146K tokens prefills in 31 ms. A 39.7K conversation returns in 0.16 s after a side request | Earlier reasoning stays in the prompt through signed `thinking` blocks |
| 131 | local | Attention on INT8 Tensor Cores, quantizing each 64-key tile in the block that reads it | 129 | dropped | Global layer at 131K, 1,024 rows: 11.88 → 13.33 ms | 408 bytes of spills, two barriers per tile, and every block quantizes the same history |
| 132 | `43f3ca1` | Split the BF16 input of attention projections into two NVFP4 terms | 129 | kept | Projections 46.2 → 23.6 ms per 1,024 rows | Takes 276 MB for swizzled scales |
| 133 | `43f3ca1` | Quantize SwiGLU with one thread per 16-value scale above 16 rows | 129 | kept | `down` with SwiGLU 18.8 → 14.1 ms per 1,024 rows | Bitwise equal |
| 134 | `43f3ca1` | Quantize the history once per call and give an SM eight warps with 255 registers and 128-key tiles | 129 | kept | Global layer at 131K, 1,024 rows: 11.86 → 4.51 ms. Cold 32K 3.80 → 2.42 s, 131K 22.59 → 12.48 s | With 132 and 133. NLL −0.0017 ± 0.0040 against 128, top-1 agreement 97.3% |
| 135 | `43f3ca1` | Use 134 for verify passes once the history has 4,096 tokens | 134 | kept | Global layer, 16 rows: 0.270 → 0.097 ms at 65K, 0.532 → 0.210 ms at 131K. Verify passes in coding sessions 16.1 → 13.8 ms at 60–80K, 17.1 → 14.1 ms at 80–100K | BF16 stays faster below that. Two coding tasks, two runs each |
| 136 | `1010e65` | Let rows take turns when their sums do not fit the scratch memory | 134 | kept | A cold 1,048,065-token prompt reads in 391 s and a follow-up in 61 ms | Fixes writes past the scratch memory after 888,832 tokens. Unchanged at 131K |
| 137 | `d8d4586` | Break up only strings that spell a control token, not every `<\|`, `<image>` and `<video>` | `9fc3c0a` | kept | Exact edits in code with such text: 11 of 80 → 78 of 80. Without such text 8 of 8 with both | Ten files, eight samples each at temperature 1. The other two samples read the file again first. `GLIMMER_ESCAPES=template` restores the old form |
| 138 | `d5878dd` | Decode the first NVFP4 term with the conversion instruction instead of a table in local memory | 135 | kept | `quant4_terms`, 1,024 rows: 63 → 6.1 µs, 104 calls per chunk | Same codes |
| 139 | `d5878dd` | Multiply both terms with q, k, v and gate, or o, in one TMA kernel that adds them in its accumulators and picks tiles that fill the SMs | 138 | kept | 1,024 rows: q, k, v and gate 226 → 162 µs, o 95 → 71 µs. 64 rows: 44.5 → 27.9 and 19.2 → 16.7 µs | Isolated, rotating weights. Slower than cuBLASLt only for o at 96–128 rows, by 2–4 µs |
| 140 | `d634b23` | Fill a ring of key and value tiles with bulk copies, so that warps skip the block barrier at every tile | 135 | kept | Global layer, 1,024 rows: 4.66 → 4.10 ms at 131K, 1.20 → 1.07 ms at 32K. 64 rows at 131K: 0.42 → 0.39 ms | The ring alone is bitwise equal. Scaling scores after the maximum moves outputs by 3e-4 RMS |
| 141 | `7f9a325` | Take cuBLASLt's 256 × 128 tiles for gate and up over 400 rows, which its heuristic ranks third | 135 | kept | Per product in the engine, 1,024 rows: 220 → 202 µs | With 138–140: 1,024 rows at 4K 71.2 → 59.6 ms, at 131K 129.9 → 111.6 ms. 400 rows at 32K 38.5 → 32.8 ms. Cold 32K 2.42 → 2.04 s, 131K 12.48 → 10.65 s. NLL −0.0020 ± 0.0037 against 135, top-1 agreement 97.6% |
| 142 | local | Fuse gate, up, SwiGLU and its encoding in one TMA kernel with tiles of 128 tokens × 160 + 160 rows | 141 | dropped | 1,024 rows: 384 µs vs 386 µs for 141 with `quant_swiglu_rows`. 400 rows: 187 vs 192 µs | Codes and scales equal. No gain for 100 more lines |
| 143 | local | TMA kernel for down with 128 × 320 tiles, one round of 168 blocks | 141 | dropped | 1,024 rows: 189 → 192 µs, 184 µs with four row warps. 400 rows: 107 → 125 µs | L2 delivers 6.4 TB/s to the SMs, and these tiles need nearly all of it at the peak rate |
| 144 | local | Load attention fragments one step ahead, delay half of the warps, or hold five stages | 140 | dropped | Global layer at 131K: 4.10 → 4.28–4.33 ms with loads ahead, 4.09–4.14 ms delayed, 4.33 ms with five stages | One warp per sub-partition already saturates the INT8 Tensor Cores in isolation |
| 145 | local | Chunks of 2,048 rows | 141 | dropped | Cold 32K 2.04 → 2.00 s, 4K unchanged | Doubles the chunk scratch |
| 146 | `bef3994` | Verify the 15 likeliest paths of the draft lattice as a tree in the same 16 rows, walked by the target's own draws | 135 | kept | Tokens per verify 3.10 → 4.02 over 19,341 recorded session tokens replayed offline (reasoning 2.69 → 3.54, other 10.03 → 10.66). Served, two reasoning-only turns of 1,100 tokens: 3.32 → 4.17 tokens per verify, 217 → 270 tok/s. Draft 2.33–2.50 → 2.42–2.65 ms, verify unchanged | Outputs change with pass layout as before: at 196,608 context a tree-decoded sequence is 0.043 total variation per token from its chain passes, and chain passes of 5 are 0.046 from passes of 16. Served arms sampled different text. Over 60 uncapped replies to five coding prompts 179 → 234 tok/s and 3.02 → 3.98 tokens per verify, with no difference in reply length (rank test, p = 0.68). `GLIMMER_DRAFT_TREE=0` restores the chain |
| 147 | `6196925` | Draw by Gumbel-max with noise fixed by seed, draw number and token, and add 0.5 × that noise to the lattice scores when growing the tree | 146 | kept | Tokens per verify 4.02 → 4.32 over the same 19,341 recorded tokens offline; the first draft matches the draw 0.74 → 0.80. Served, six requests on two reasoning turns: 3.84 → 4.39 tokens per verify, and the replies that ran to 1,100 tokens took 4.89 → 4.44 s. Draft 2.46 → 2.49 ms | The arms sampled different text, and three coupled replies against one ended early in a tool call. At 196,608 context 43 of 648 draws differ from the same draws on chain passes, where chain passes of 5 differ from passes of 16 in 51. Per-step weights fitted by likelihood gave 4.30; a top-p cut on the candidates changed nothing. Over 30 uncapped replies to the prompts of 146: 234 → 254 tok/s, 3.98 → 4.42 tokens per verify, reply lengths no different (p = 0.26) |
| 148 | local | Discount a draft's path probability by 0.7 to 0.95 for each step of depth | 147 | dropped | 4.32 → 4.22 to 4.30 tokens per verify offline | The lattice's 16 candidates hold the drawn token 98% of the time at step 1 and 64% at step 5, but the likeliest paths already account for it |
| 149 | local | Draft 7 or 3 positions instead of 15 | 147 | dropped | Draft 2.56 → 2.45 and 2.31 ms served, while reasoning loses 3.82 → 3.75 and 3.23 tokens per verify offline | The drafter is bound by its weights: of 2.48 ms, gate, up and down take 0.91, the head 0.49, attention 0.32. A verify of 8 rows also takes 15.66 ms against 13.06 for 16, without the cached head |
| 150 | local | Trees of 31 drafts in passes of 32 rows | 147 | dropped | Not built: 4.32 → 4.69 tokens per verify offline, but at 20K context the pass body takes 12.14 ms for 16 rows, 13.88 for 20, 14.02 for 32, 13.06 for 48 and 13.51 for 64, and the cached head takes 16 rows a call at about 0.9 ms with the top 64 | Would gain about 3% with a 32-row body near 12.6 ms and a head that takes 32 rows in one pass over its weights |
| 151 | `fb88c22` | Store the 16 rows of gate/up activations as whole MMA operands of 512 bytes | 147 | kept | 16-row pass 12.80 → 12.58 ms at 8K, 13.78 → 13.55 at 64K | The L1 looks up one cache line a cycle, and each MMA read its operand from 16 of them. Bits unchanged |
| 152 | local | Bring gate/up weights to L2 ahead of the kernel with bulk prefetches or cache hints | 151 | dropped | About 0.05 ms a pass | Prefetches of 64 KiB hold up the kernel that issues them. The old kernel waited for the L1, not for DRAM |
| 153 | `baaa149` | Verify all row counts through one BF16 Tensor Core head | 151 | kept | Head for 16 rows 811–874 → 490 µs, pass 12.58 → 12.38 ms at 8K, 13.55 → 13.30 at 64K. Frees the 802 MB head cache | Kahan sums over pairs of MMAs. 10–226 of 3.2 million logits misrounded against 21–395 for the cached head, by an FP64 reference |
| 154 | local | The same head with one FP32 accumulator, or a new one every four MMAs | 153 | dropped | 422–455 µs | 796–4,086 and 38–454 misrounded logits, more than the cached head |
| 155 | `95600d3` | Multiply Q, gate, K, V and O for up to 16 rows on the head's tile instead of split-K kernels and dense cuBLAS | 153 | kept | O 19.4 → 13.6 µs, Q, gate, K and V 31.5 → 31.3 µs. Together with 156, passes of 1/4/8/16 rows 14.46/14.77/14.94/12.38 → 10.85/11.10/11.27/11.64 ms at 8K | 8 of 106,496 and 9 of 139,264 outputs misrounded, 63 and 33 for the old kernels on other random inputs. Verify passes no longer repeat cuBLAS bits, so 2.4% of top-1 choices differ over 4,096 scored tokens: NLL −0.002 ± 0.003 |
| 156 | `3246d43` | Multiply 16-row down projections in one kernel of 832 blocks instead of cuBLASLt | 153 with 158 | kept | 16-row pass 12.29 → 12.00 ms at 8K, 13.26 → 13.04 at 64K | cuBLASLt splits K and adds the parts in a second kernel. 15 of 106,496 outputs misrounded, 113 before |
| 157 | `ab9ab5a` | Run the drafter's attention on the target's 16-row kernel as a tree whose rows all read each other | 156 | kept | Draft 2.41 → 2.23 ms at 64K | The old kernel multiplied in scalar FP32. 151 to 157 together: round 15.37 → 13.96 ms at 8K, 16.31 → 14.95 at 64K |
| 158 | local | Split-K register tiles for the attention projections, with 5 to 13 splits, two block orders and evict-first loads | 153 | superseded by 155 | Q, gate, K and V 31.5 → 30.5–35.1 µs, O 19.4 → 16.4 µs | The order of blocks alone moves the time by up to 3 µs |
| 159 | local | Tiles of 158 for the drafter's gate, up and down | 157 | dropped | Gate or up 53 → 60–79 µs, down 64 → 67–86 µs | Down's 104 blocks leave 66 SMs idle and take 22 µs longer than its weights need from DRAM |
| 160 | `7ac95bd` | Read whole prompt chunks into the drafter as two NVFP4 terms instead of tiles of 64 rows | 157 | kept | Drafter 13.68 → 0.90 ms per 1,024 rows. Served cold 4K 0.289 → 0.245 s, 32K 2.14 → 2.09 s, turns of 391 tokens at 4K 36.4 → 32.5 ms | Context K/V move by 0.6–1.2% RMS. Tokens per verify in the first four rounds: −0.004 ± 0.016 over 400 prompts. Up to 16 rows take the old path |
| 161 | `c73768e` | Pin host pages while the GPU reads the prompt | 160 | kept | Cold 4K that displaces a conversation 0.316 → 0.298 s, measured without 160 | Pinning during the last pass cost short turns 6 ms, so only passes that another one follows pin. With pages ready, the idle copy began at once and held the next turn up (43 → 62 ms at 32K, 63 → 119 at 131K), so it now waits for 200 ms without a request |
| 162 | `ae74423` | Chunks of 1,536 rows | 161 | kept | Cold 4K 0.298 → 0.289 s, 32K 2.20 → 2.14 s, measured without 160. Model alone at 131K: 11.9 → 10.9 s, one run each | 122 MiB more VRAM together with 160. Least free: 9,270 MiB at 196K, 1,162 MiB in low-VRAM mode at 1M with the desktop off the GPU |
| 163 | local | Read a short tail with the last full chunk, up to 1,280 or 1,536 rows | 160 | dropped | 4,107 tokens: 246 → 241 ms, and 241 ms for plain chunks of 1,280 | Larger chunks gain as much without moving the chunk borders that resumed prompts rely on |
| 164 | local | Let the drafter read the prompt after the first token | 160 | dropped | Not built | After 160 only 0.9 ms per 1,024 rows are left to defer |
| 165 | local | Copy a displaced conversation on a second CUDA stream, next to the first pass | 162 | kept | Cold 4K after 131K 316 → 254 ms, 4K after 4K unchanged at 248 ms | Rows that the first pass overwrites are copied before it, and the second pass waits for the rest. One GPU test fails without the first rule, another without the second |
| 166 | `8cdc6aa` | Run the paired norms at 2 to 64 rows, not only at 1 and 16 | 157 | kept | 104 norms of a 32-row pass 0.55 → 0.27 ms | Bits unchanged |
| 167 | `cf7f804` | Score up to 32 rows for each read of the head's weights | 166 | kept | Head for 32 rows 1,020 → 650 µs | Bits of the 16-row head. One block an SM, as the sums of 32 rows take twice the registers. More warps, fewer warps and deeper weight prefetch took 654–1,450 µs |
| 168 | `ed0e495` | Multiply up to 48 rows for each read of the MLP weights, in blocks of 16 weight rows | 167 | kept | Gate and up for 32 rows 122.9 → 90.1 µs, down 64.4 → 51.2 (88.1 and 49.5 for 16). With 166 and 167, passes of 32 rows 14.82 → 12.72 ms at 8K and 16.09 → 13.96 at 64K, of 48 rows 14.37 → 13.90 and 15.97 → 15.45; 16 rows 11.60 → 11.56 and 12.62 → 12.56 | Rows have the bits of 16-row passes. By an FP64 reference 36 of 958,464 outputs of up are misrounded, 101 with cuBLASLt. NLL of 32-row passes against 16-row ones +0.0004 ± 0.0027 |
| 169 | local | The kernels of 168 with eight weight rows a block, or for 64 rows | 168 | dropped | Down for 32 rows 67–80 µs; gate and up for 64 rows 182 µs against 98 for cuBLASLt | Blocks of eight rows read the activations from L2 twice as often |
| 170 | local | Two-term products for the attention projections of 16 rows, and exact ones for 32 | 168 | dropped | 16 rows: 45.7 µs a layer against 42.3. 32 rows: 57.7 µs against 46.9 | Two terms leave a relative error of 0.0086, exact products 0.0017 |
| 171 | `be25074` | Read the draft tree from constant memory and give chunk attention an instance without its masks | 168 | kept | 131,072-token prompt 11.11 → 10.70 s, global attention of a 1,024-token chunk 58.3 → 54.7 ms, rotary embedding 2.6 → 1.4 ms | Undoes a slowdown from row 146: the kernels copied the tree to every thread's stack. 10.65 s before row 146. Bits unchanged. 32-row pass 12.72 → 12.60 ms at 8K |
| 172 | `4a47b05` | Keep the byte codes of the history between batched passes and encode only new positions | 171 | kept | 16-row pass 11.48 → 11.37 ms at 8K, 12.50 → 11.77 at 64K, 13.83 → 12.33 at 131K; 32 rows 12.42 → 12.20, 13.69 → 12.83, 15.27 → 13.76. Round at 131K 16.11 → 14.65 ms. Cold 131K prompt 10.42 and 10.51 → 10.45 and 10.49 s | Bits unchanged: 8,192 scores at 131K are equal. 0.9 GiB at 131K, 1.3 GiB at 196K. With no codes to start from, the first pass at 131K takes 13.77 ms for 16 rows and 15.32 for 32, as every pass did before. The GPU test fails without the invalidation of a pass, a single token, a tree walk or either part of a restore |
| 173 | local | Encode the whole history again before passes of more than 256 rows, to have it in L2 | 172 | dropped | 13 global layers at 131K, 1,536 rows: 83.2 ms with kept codes, 83.9 encoded again | Kept codes were as fast or faster in nearly every case from 32 to 1,536 rows at 4K, 32K and 131K |
| 174 | local | Read the history codes in single-token decode | 172 | measured, not built | 13 global layers, one row: 0.38 → 0.22 ms at 8K, 2.59 → 0.50 at 64K, 5.12 → 0.87 at 131K | Random keys, kernels alone, through chunk attention with one row. Decode would then round as batched passes do, so it needs an NLL check, and the codes need room next to the decode caches |

The first four experiments used the same RTX 5090 and one server at a time.
Decode numbers use server logs for 64 output tokens, including private tokens.
After a warmup at 152 input tokens, three requests per length asked
`Count from 1 to 100 in English words.` with zero or 384 copies of `apple `
prepended, temperature zero and low effort. Reported rates are medians.
Tool timings come from the sequential HTTP smoke suite. Local logs are
`artifacts/{baseline,plans,attn,batch,combined}.log`. These are manual
functional decisions. Parallel reductions and batched projections change
rounding, so private token counts and greedy completions can vary.
Use the strict comparison below for changes expected to preserve outputs.

The chunk sweep and final runs used `--lengths 256,768,2304 --warm-tokens 512 --trials 3 --max-tokens 96`.
The 96-token runs spent their budget on private reasoning. They measure
throughput only. The smoke and retrieval suites separately check public
answers. The final runs use labels `finalnormal` and `finaldraft`.

The 5090 follow-up used the same workloads. Local logs include `unpack`,
`head4`, `splitpa`, `split32`, `splitexp` and `full64`. With DFlash2, the
three-trial 96-token medians changed from 274 to 468 tok/s at 256, 87 to 137
at 768, 76 to 129 at 2304 and 122 to 163 at 512 with a repeated prefix.
Speculative requests reprocess the prefix. These runs include private
reasoning only. The fixed 536-token run lost 10% against step 11 as draft
acceptance changed, while still gaining 41% over step 8. These measurements
use the server's full output count. The comparison script excludes the
prefill token to match llama.cpp.

Rows 146 and 147 found that a pass's layout changes its logits. The engine
repeats itself from run to run, but the same context scored in a different pass
does not give the same logits. At 196,608 context a sequence's rows are 0.046
total variation per token apart between chain passes of 5 and of 16 rows, and
0.043 between tree and chain passes of 16. Passes of 12 to 16 rows agree bit
for bit; passes of 7 differ from them by 0.3 to 0.7 nats on the runner-up
logit. A request resumed from a checkpoint differs from a fresh one by a median
of 0.29 in the gap between its two best logits. Requests with the same seed
therefore part within about 15 tokens, so a fixed seed does not pair two
builds, and greedy text shifts with the cache's state. The kernels and tiles
chosen by row count and history cause it, not randomness. It costs no speed and
is not fixed. Since row 155, passes of up to 16 rows agree bit for bit.

## Recording an entry

- **Hypothesis**: what should get faster and why, in one line
- **Baseline**: the ledger ID or commit the candidate was compared against
- **Verdict**: the `compare` result, plus `smoke failed` if `tests/http_smoke.py` did not pass
- **Key changes**: the primary metrics that moved, e.g. `cold:2048 prefill +210%`, and any rejection reasons
- **Notes**: artifact labels and anything that limits the measurement, such as warnings from the run
