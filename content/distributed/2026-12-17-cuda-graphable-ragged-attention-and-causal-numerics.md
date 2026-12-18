---
title: "CUDA-Graphable Ragged Attention and Causal Numerics in TorchTitan"
date: 2026-12-17
author: "Driss Guessous (@drisspg), Angel Li (@liangel-02), Chien-Chin Huang (@fegin), Aya Ibrahim (@Aya-ZIbra)"
tags: [torchtitan, attention, cuda-graphs, flashattention, flex-attention, linear-attention, mxfp8, numerics]
---

## TL;DR

- [Attention Gym](https://github.com/meta-pytorch/attention-gym) is our proving ground for hybrid-model attention primitives (KDA, GDN, and fine-grained sparsity) that evolve faster than core `pytorch/pytorch` APIs. Everything is dogfooded directly in TorchTitan with Blackwell kernels, context parallelism, inference implementations, and full CUDA Graph support.
- Flattening ragged chunks into device-built `chunk_offsets` and dispatching bounded persistent workers removes worst-case `max_seqlen` launch overhead. Relative to an exact-shape graph, KDA stays within **1.00–1.15×** across sequence fragmentation (*M* = 1..256) and **1.04–1.09×** across token overcapture (6.25%–100% fill). Across those same two sweeps (fragmentation / overcapture), rectangular FA2 sees slowdowns up to **9.8× / 38.8×**, and static FA4 sees slowdowns up to **3.3× / 3.7×** (**2.7× / 3.0×** slowdown with persistent forward).
- On GB300 (SM100, causal GQA BF16), CUDA-graphed FA4 `varlen_attn` beats compiled `flex_attention` (`BACKEND="FLASH"`) across the realistic document-packing regime (*M* = 1..64, *T* = 8K–32K) by **1.20×–1.68×** on uniform docs and **2.05×–2.36×** on realistic unaligned docs, while keeping over-provisioned *N* = 256 within **0.97×–1.17×** of exact *N* = *M*. Although `create_block_mask` is now CUDA-graphable, it scales as *O*(*T*<sup>2</sup>) (**1.56 ms** at 16K, **6.02 ms** at 32K) versus **3 µs** for GPU `cu_seqlens` prep; Flex only overtakes `varlen_attn` at extreme fragmentation (*s<sub>i</sub>* ≤ 64) where per-document backward CTAs underfill.
- In a full CUDA Graph, halving active tokens cuts `chunk_kda` core time by **38%** (1.23 ms to 0.77 ms) but cuts total module time by only **15%** (3.43 ms to 2.91 ms) because surrounding projections still scan all *T*<sub>max</sub> rows.
- Across both dense low-precision attention (MXFP8) and linear attention (KDA/GDN), hardware-friendly tiling requires extra care to avoid causal breaks where future tokens alter earlier outputs. In dense MXFP8 attention, current cuDNN kernels quantize values with shared 32-token scales along the key reduction axis (coupling past and future tokens across the causal boundary), so we reported this to NVIDIA and are building a leak-free causal MXFP8 implementation in FA4 using a BF16 diagonal band ([PR #3022](https://github.com/Dao-AILab/flash-attention/pull/3022), with the full training stack through [PR #3204](https://github.com/Dao-AILab/flash-attention/pull/3204)).
- In KDA, we analyze and test an analogous trade-off in exponential gate rebasing: a midpoint reference doubles safe `tcgen05` tile width (**1.92×** on B200) via a BF16 rounding path. Paired TorchTitan runs on GB300 (520M across 3 seeds and 1.45B on C4) found **no detectable autoregressive penalty**. Out of caution, causal rebasing stays the default, and since this work we have landed a fused CuTeDSL backend in Attention Gym (`warpdrive`, following the FROST-style fused chunk algorithm) as the new default, which we will cover in a dedicated post.

## Context: Attention Gym and Hybrid Models in TorchTitan

Recent frontier architectures have moved beyond pure global causal attention to hybrid stacks mixing global causal attention (GCA), linear attention such as Kimi Delta Attention (KDA) and Gated DeltaNet (GDN), and optional sparse layers.

Stabilizing fast-moving primitives inside `pytorch/pytorch` is intentionally slow, and `flex_attention` works best when sparse block granularity is 128×128 or larger. [Attention Gym](https://github.com/meta-pytorch/attention-gym) gives us a nimble place to iterate on Blackwell-specialized kernels, cuDNN style mega-kernels, context parallelism, and CUDA-graphability while dogfooding everything in TorchTitan's training and RL stacks (see the [end-to-end KDA/GDN training example](https://github.com/meta-pytorch/attention-gym/blob/main/examples/linear/delta_rule_training.py)).

Bringing these variants into TorchTitan exposed two recurring systems problems across both dense softmax and linear attention: running variable-length (ragged) sequences inside static CUDA Graphs without worst-case launch, compute, or memory penalties, and mapping attention onto wide Blackwell tensor-core tiles without creating a silent future-token leak between parallel training and autoregressive decode. Below we walk through the **shared ragged CUDA-Graph foundations** first (Part 1), then cover **dense attention** (Part 2: FlashAttention ragged graphs, FA4 varlen vs. FlexAttention FLASH, and MXFP8 causality) and **linear attention / KDA** (Part 3: persistent scheduling, module Amdahl's law, and gate rebasing numerics) separately.

## Part 1: Common Foundations — Ragged CUDA Graphs and Data Packing

### 1. Ragged tensors meet static CUDA Graphs

Training batches of documents, conversations, or videos rarely share one exact length. Instead of padding every sequence to \[*B*, max\_*T*, *D*\], ragged (varlen or packed) tensors pack only real tokens into a contiguous \[*L*, *D*\] buffer alongside cumulative boundaries `cu_seqlens` of length *M* + 1.

Sequence *i* occupies `tokens[cu_seqlens[i]:cu_seqlens[i+1]]`. Attention reads `cu_seqlens` to block cross-document mixing, while token-parallel projections run directly over the packed rows.

CUDA Graphs remove Python and dispatcher launch gaps by recording GPU work once on a side stream and replaying it in one launch. Because replay freezes tensor shapes and virtual addresses, running ragged inputs requires separating **physical capture capacity** from **logical per-replay work**:

| Symbol | Name | Role in a Captured Ragged Graph |
| --- | --- | --- |
| *T* (or *T*<sub>max</sub>) | Max Tokens | Physical row capacity of static \[*T*, *D*\] buffers frozen at capture time. |
| *L* | Active Tokens | Real token count on replay, read on device as `cu_seqlens[-1]`; satisfies *L* ≤ *T*. |
| *N* | Max Sequences | Static sequence-slot capacity fixing `cu_seqlens` to shape \[*N* + 1\]. |
| *M* | Active Sequences | Real nonempty sequences on replay (*M* ≤ *N*). Unused tail slots repeat *L*: \[0, ..., *L*, *L*, *L*\], giving zero length. |

In a captured training loop, each step copies batch inputs and `cu_seqlens` into static buffers, replays the forward-plus-backward graph, and hands explicit gradient outputs from `torch.autograd.grad` to the optimizer. Calling `optimizer.zero_grad(set_to_none=True)` drops only the `parameter.grad` references while the output tuple keeps the graph-pool addresses alive.

Intermediate tensors do not need live Python objects: during capture, the caching allocator places them in a graph-private pool, and CUDA replays kernels directly against those fixed addresses. TorchTitan wraps this input-copy flow in its [CUDA Graph utilities](https://github.com/pytorch/torchtitan/blob/2807d3f550fe27db18bd9395ba63176364eaed6d/torchtitan/distributed/cudagraph.py#L189).

### 2. Observability inside replayed graphs

Stock PyTorch profiling renders a replayed CUDA Graph as a flat wall of kernel names because Python never re-enters `record_function` regions on replay.

Using [`mark_kernels`](https://docs.pytorch.org/docs/main/generated/torch.cuda.graph_annotations.mark_kernels.html) with `enable_annotations=True` records region metadata onto graph nodes at capture time. Post-processing with [transformer-nuggets](https://github.com/drisspg/transformer_nuggets/blob/742466ecdfe9e616210cb32f415f95b3c213cc53/transformer_nuggets/utils/perfetto.py#L98-L167) joins that metadata back onto replayed kernels, restoring tracks like `embedding`, `attention`, `loss`, and `backward`. (Blackwell's CUPTI Hardware Event System can also lower timestamp overhead, though Figure 1 uses the standard profiler on both sides.)

![Same CUDA Graph replay with stock profiling (left) versus mark_kernels and enable_annotations=True (right), restoring per-region tracks on the timeline](/devlogs/images/distributed/ragged_attention_graph_annotations.png)

*Figure 1: Same CUDA Graph replay with stock profiling (left) versus mark\_kernels and enable\_annotations=True (right), restoring per-region tracks on the timeline.*

### 3. Scheduling ragged kernels without `max_seqlen`

A simple ragged kernel launches a 2D rectangular grid over (sequence, chunk) sized to the longest sequence *S*<sub>max</sub>, launching *G*<sub>rect</sub> = *N* ⌈*S*<sub>max</sub> / *C*⌉ CTAs when the minimal covering is only *G*<sub>active</sub> = ∑*<sub>i</sub>* ⌈*s<sub>i</sub>* / *C*⌉.

Under CUDA Graphs, `max_seqlen` must be fixed to its worst-case bound (*T*). Shorter sequences and unused slots then spawn waves of early-exiting CTAs, which is the core bottleneck in rectangular varlen launches.

To avoid `max_seqlen`-sized grids, both dense attention (FA3's `prepare_varlen_num_blocks_kernel` / `tile_idx_to_work_tile` and FA4's `_compute_tile_cumsum` / `VarlenDecoder.decode`) and linear attention ([`chunk_kda`](https://github.com/meta-pytorch/attention-gym/blob/b286b35ffab089bc24f6513e6effb9d29ece89e7/attn_gym/linear/kda/api.py#L29-L42)) rely on the same flat tile-prefix pattern: a tiny device kernel computes a monotonic chunk prefix sum once per step:

*chunk\_offsets*\[0\] = 0,   *chunk\_offsets*\[*i* + 1\] = *chunk\_offsets*\[*i*\] + ⌈*s<sub>i</sub>* / *C*⌉,   *chunk\_offsets*\[−1\] = *G*<sub>active</sub>.

Applying `ceil_div` directly to `cu_seqlens` gives wrong boundaries. For example, when `cu_seqlens` is \[0, 65, 128\] with *C* = 64, the two sequences have lengths 65 and 63 (requiring 2 and 1 chunks, so `chunk_offsets` is \[0, 2, 3\]), whereas elementwise ceiling division yields \[0, 2, 2\] and collapses the second sequence. With valid `chunk_offsets`, each CTA decodes its sequence and token offset via binary search:

```python
sequence = search_first_greater(chunk_offsets, flat_chunk) - 1
local_chunk = flat_chunk - chunk_offsets[sequence]
token_start = cu_seqlens[sequence] + local_chunk * C
```

To pick a static host launch bound without `max_seqlen`, let *M*<sub>max</sub> = min(*T*, *N*). Since ⌈*s<sub>i</sub>* / *C*⌉ = 1 + ⌊(*s<sub>i</sub>* − 1) / *C*⌋, the active chunk count is tightly bounded by:

*G*<sub>active</sub> = *M* + ∑*<sub>i</sub>* ⌊(*s<sub>i</sub>* − 1) / *C*⌋ ≤ *G*<sub>cap</sub>(*T*, *N*, *C*) = *M*<sub>max</sub> + ⌊(*T* − *M*<sub>max</sub>) / *C*⌋.

This tightens worst-case sequence launches, but a graph captured at *T*<sub>max</sub> still overlaunches when active tokens *L* ≪ *T*<sub>max</sub>. Switching to a **bounded persistent grid** caps the static launch at resident SM workers while each worker reads `chunk_offsets[-1]` on device and strides only over active tasks:

```python
capacity_tasks = chunk_capacity(T_max, N, chunk) * subtasks
num_workers = min(capacity_tasks, num_sms * ctas_per_sm)
# Static CUDA Graph launch grid(num_workers)
def kernel(worker):
    active_tasks = chunk_offsets[-1] * subtasks
    for task in range(worker, active_tasks, num_workers):
        process(task)
```

### 4. Masking padded rows for correctness

In any full attention module running over ragged buffers, padded suffix rows create an easy correctness trap. Because ragged kernels skip inactive suffix rows, those outputs and input gradients can be undefined or `NaN`, and floating-point arithmetic satisfies `NaN` × 0 = `NaN`.

Even a token-parallel projection *Y* = *XW* reduces across every physical row during backward (*∇W* = ∑*<sub>t</sub>* *X<sub>t</sub>*<sup>T</sup> *∇Y<sub>t</sub>*). Pure tokenwise ops with defined padded behavior do not need masks everywhere; place value masks and gradient barriers only where inactive rows first mix, reduce, or become undefined:

```python
# Rebuild one device mask inside capture without any host sync.
active_mask = active_token_mask(hidden_states, cu_seqlens)
# Zero inactive rows before ops that save or reduce across physical rows.
hidden_states = mask_inactive_tokens(hidden_states, active_mask)
hidden_states_compute, qkv = self.qkv_projection(hidden_states)
# Stop undefined short-conv dInput suffix from reaching qkv_proj dW.
qkv = mask_inactive_token_gradients(qkv, active_mask)
```

### 5. Shared-pool capacity buckets and measuring the data first

Because surrounding dense projections still scan all *T*<sub>max</sub> rows, cutting the fixed-shape floor without rewriting PyTorch means capturing a small list of physical token capacities and picking the smallest bucket covering the host-known token count *L*<sub>host</sub> (avoiding `cu_seqlens[-1].item()`, which forces a D2H sync).

Capturing each bucket in its own pool fragments memory because the default allocator cannot borrow inactive private blocks. Capturing non-overlapping buckets sequentially on one side stream with a single shared `graph_pool_handle()` and slicing static buffers from shared max-sized tensors eliminates that bloat:

```python
static_input = torch.empty((T_max, D), device="cuda")
static_output = torch.empty_like(static_input)
pool = torch.cuda.graph_pool_handle()

for capacity in capacities:
    with torch.cuda.graph(graphs[capacity], pool=pool):
        static_output[:capacity].copy_(model(static_input[:capacity]))
```

| Pool Strategy (B200, T<sub>max</sub>=1024, D=4096) | Final Allocated | Final Reserved | Private Pool Reserved |
| --- | --- | --- | --- |
| 1 max-capacity graph | 144 MiB | 168 MiB | 52 MiB |
| 4 separate-pool graphs | 168 MiB | 228 MiB | **112 MiB (+60 MiB)** |
| 4 shared-pool graphs | **144 MiB** | **168 MiB** | **52 MiB (0 bloat)** |

Shared pools also share lifetimes: the next graph using that pool can overwrite a prior graph's outputs across boundaries like `fwd_bwd` to optimizer. Under Inductor, [CUDA Graph Trees](https://docs.pytorch.org/docs/stable/torch.compiler_cudagraph_trees.html) manage those lifetimes automatically. In manual training loops, [PyTorch PR #178215](https://github.com/pytorch/pytorch/pull/178215) adds allocator-aware `storage._resize_with_addr_` paired with `resize_(0)` so gradient storage can be released and reclaimed at its captured address without duplicating buffers.

Before adding graph buckets, however, **look at the dataset**. We sampled 20,000 rows from Dolma 3 (OLMo 3 tokenizer, split into 8K-capped segments) and packed them using a lookahead candidate buffer of size 32.

That policy guarantees *M* ≤ 32 by construction and fills the token budget to **99.80%** at 8K and **99.75%** at 16K (only 0.20%–0.25% padding), meaning a single graph suffices. By contrast, FineWeb `sample-10BT` (`o200k_base`) has **8.8%** underfill at 16K with buffer 32 and needs buffer 64 to reach **99.3%** fill (0.7% underfill):

![Lookahead candidate-buffer packing efficiency across 8K–32K budgets on Dolma 3 (left) and FineWeb sample-10BT (right)](/devlogs/images/distributed/ragged_attention_packing_efficiency.png)

*Figure 2: Lookahead candidate-buffer packing efficiency across 8K–32K budgets on Dolma 3 (left) and FineWeb sample-10BT (right).*

| Dolma 3 Local T (buffer = 32) | Median M | p99 M | Mean Fill | Mean Padding |
| --- | --- | --- | --- | --- |
| **8,192** | 1 | 13 | **99.80%** | 16 tokens (0.20%) |
| **16,384** | 4 | 32 | **99.75%** | 40 tokens (0.25%) |

> **Practical recipe for ragged CUDA Graphs:** Measure the dataset and pack away padding in the dataloader first; start with one graph and add shared-pool capacity buckets only when measured underfill justifies them; keep sequence-aware kernels dynamically reading real work on GPU and mask whatever padding remains.

## Part 2: Dense Attention — FlashAttention Ragged Graphs, Varlen vs. Flex FLASH, and MXFP8 Causality

### 6. Worst-case CUDA-Graph slowdown in FlashAttention (FA2 and FA4)

To measure how different schedulers handle over-provisioned CUDA Graphs, we compared worst-case captured graphs against exact-shape graphs (forward plus first-order backward) across three regimes:

- Sequence fragmentation on B200: hold *L* = 8,192 tokens fixed with *N* = 256 captured slots and sweep active sequences *M* from 1 to 256.
- Token overcapture on B200: capture *T*<sub>max</sub> = 16,384 tokens with *M* = 64 active sequences and sweep active fill *L* / *T*<sub>max</sub> from 6.25% to 100%.
- Constant sequence length on GB200: fix 128 tokens per active sequence and scale *M*/*N* = *L*/*T* in lockstep (using `max_seqlen_q` = 8,192 for FA2/FA4).

In dense softmax attention, FA2's 2D rectangular launch pays severe early-exit penalties whenever `max_seqlen` is pinned to *T*<sub>max</sub>, slowing down up to **9.78×** under fragmentation and **38.83×** under token overcapture. FA4's flat tile-prefix scheduler cuts that penalty substantially, though static capacity-sized launches still slow down up to **3.28× / 3.68×** (dropping to **2.68× / 2.99×** when persistent forward scheduling is enabled, while backward still uses static grids). Figure 3 and the table below include KDA's flat-plus-persistent curve alongside FA2 and FA4 for reference; we examine KDA's scheduling and module-level behavior in Part 3.

![Slowdown of a worst-case captured CUDA Graph relative to an exact-shape graph (B200, fwd + bwd)](/devlogs/images/distributed/ragged_attention_cuda_graph_slowdown.png)

*Figure 3: Slowdown of a worst-case captured CUDA Graph relative to an exact-shape graph (B200, fwd + bwd). Static FA2 and FA4 suffer up to 38.8× and 3.7× slowdown, whereas flat plus bounded persistent scheduling (shown for KDA, analyzed in Part 3) stays within 1.00–1.15×.*

| Kernel / Scheduler<br>(slowdown vs. exact-shape graph, ↓) | Fragmentation (B200)<br>L=8192, N=256, M=1..256 | Token Overcapture (B200)<br>T<sub>max</sub>=16384, M=64, 6.25–100% | Const Seqlen 128 (GB200)<br>Fill 6.25% → 100% |
| --- | --- | --- | --- |
| **FA2** (rect grid) | 1.59× – **9.78×** | 8.42× – **38.83×** | **12.66×** → 2.85× |
| **FA4** (static) | 1.20× – **3.28×** | 2.17× – **3.68×** | **3.32×** → 1.15× |
| **FA4 + persistent fwd** | 1.02× – **2.68×** | 1.81× – **2.99×** | n/a |
| **KDA** (flat + persistent) | **1.00× – 1.15×** | **1.04× – 1.09×** | **1.97×** → 1.00× |

### 7. CUDA-graphable varlen (FA4) vs. FlexAttention (FLASH backend)

In TorchTitan, packed causal dense attention has two natural Blackwell paths: calling FA4 directly through `torch.nn.attention.varlen.varlen_attn` (with `sdpa_kernel(FLASH_ATTENTION)`), or expressing document boundaries as a `BlockMask` in compiled `flex_attention(..., kernel_options={"BACKEND": "FLASH"})`. Both dispatch to FA4's SM100 CuTeDSL kernels, so any gap comes from scheduling, backward GQA packing, and block-mask granularity rather than a different GEMM backend.

We benchmarked both under warm CUDA Graph replay on an exclusive **NVIDIA GB300** (`torch 2.17.0.dev20261207+cu132`, `flash-attention` commit `0fe4615f`, causal GQA BF16 with *H<sub>q</sub>* = 32, *H<sub>kv</sub>* = 8, *D* = 128; median of 30 interleaved replays across 3 rounds). On SM100, default `BLOCK_SIZE=(128, 128)` is rejected by FA4 forward (`q_stage × tile_m = 256`), so we measured both valid Flex block sizes: `(256, 128)` and `(256, 256)`. Correctness matched within BF16 tolerance across forward and backward (`O`/`dQ`/`dK`/`dV`), and profiler checks confirmed zero fallback to Triton or cuDNN.

![GB300 CUDA-graphed FA4 varlen_attn vs. compiled FlexAttention with the FLASH backend](/devlogs/images/distributed/ragged_attention_varlen_vs_flex.png)

*Figure 4: GB300 CUDA-graphed FA4 varlen\_attn vs. compiled FlexAttention (BACKEND=FLASH). Left: fwd+bwd slowdown relative to exact-shape varlen\_attn across document count M (diamonds show realistic nonuniform docs at 16K; shaded region marks s<sub>i</sub> ≤ 64 crossover). Right: fwd+bwd latency vs. packed sequence length T for M = 1, 16, 64 alongside O(T<sup>2</sup>) create\_block\_mask cost.*

| *T* | *M* (dist, mean *s*) | `varlen` exact<br>F / B / FB (µs) | `varlen` *N*=256<br>F / B / FB (µs) | Flex 256×128<br>F / B / FB (µs) | Flex 256×256<br>F / B / FB (µs) | Best Flex /<br>`varlen` (↓) |
| --- | --- | --- | --- | --- | --- | --- |
| 8,192 | 1 (unif, 8192) | 384 / 1170 / **1559** | 360 / 1193 / **1553** | 505 / 1450 / **1960** | 546 / 1468 / **2020** | 1.26× |
| 8,192 | 4 (unif, 2048) | 130 / 413 / **550** | 105 / 418 / **534** | 207 / 612 / **827** | 235 / 564 / **809** | 1.47× |
| 8,192 | 16 (unif, 512) | 79 / 228 / **313** | 55 / 275 / **338** | 135 / 426 / **569** | 145 / 352 / **505** | 1.62× |
| 8,192 | 64 (unif, 128) | 74 / 257 / **338** | 45 / 326 / **382** | 101 / 394 / **505** | 102 / 319 / **429** | 1.27× |
| 8,192 | 256 (unif, 32) | 46 / 630 / **677** | 66 / 630 / **705** | 101 / 394 / **505** | 102 / 319 / **429** | **0.63×** |
| 16,384 | 1 (unif, 16384) | 1433 / 4335 / **5790** | 1453 / 4251 / **5748** | 1722 / 5154 / **6950** | 1871 / 5275 / **7161** | 1.20× |
| 16,384 | 4 (unif, 4096) | 433 / 1266 / **1693** | 444 / 1263 / **1719** | 573 / 1717 / **2290** | 635 / 1674 / **2307** | 1.35× |
| 16,384 | 16 (unif, 1024) | 176 / 522 / **699** | 193 / 552 / **749** | 304 / 935 / **1246** | 348 / 807 / **1164** | **1.66×** |
| 16,384 | 64 (unif, 256) | 138 / 401 / **548** | 159 / 471 / **640** | 185 / 763 / **958** | 192 / 609 / **811** | **1.48×** |
| 16,384 | 256 (unif, 64) | 69 / 789 / **860** | 197 / 789 / **994** | 185 / 764 / **958** | 192 / 610 / **811** | **0.94×** |
| 16,384 | 16 (**nonunif**) | 231 / 721 / **960** | 244 / 722 / **977** | 612 / 1606 / **2226** | 688 / 1269 / **1968** | **2.05×** |
| 16,384 | 64 (**nonunif**) | 165 / 478 / **649** | 184 / 530 / **719** | 372 / 1149 / **1529** | 443 / 897 / **1351** | **2.08×** |

Sweeping sequence length *T* from 2K to 32K also shows how **document packing compares against fixed-length single-document batches** (*M* = 1 vs. *M* = 16 or 64 at the same token budget) alongside per-step metadata prep cost:

| *T* | *M*=1 (single doc)<br>v\_ex / v\_256 / f256 (µs) | *M*=16 (packed)<br>v\_ex / v\_256 / f256 (µs) | *M*=64 (fragmented)<br>v\_ex / v\_256 / f256 (µs) | `create_block_mask`<br>CG / eager (µs) | `cu_seqlens`<br>CG (µs) |
| --- | --- | --- | --- | --- | --- |
| 2,048 | 200 / 204 / 266 | 99 / 158 / 137 | 160 / 244 / 137 | 99 / 1,146 | 2.9 |
| 4,096 | 488 / 495 / 656 | 156 / 209 / 237 | 209 / 286 / 238 | 175 / 1,214 | 2.9 |
| 8,192 | 1,559 / 1,553 / 2,020 | 313 / 338 / 505 | 338 / 382 / 429 | 454 / 1,164 | 3.0 |
| 16,384 | 5,790 / 5,748 / 7,161 | 699 / 749 / 1,164 | 548 / 640 / 811 | 1,560 / 2,231 | 3.0 |
| 32,768 | 22,221 / 21,904 / 27,009 | 1,995 / 1,993 / 2,994 | 1,109 / 1,199 / 1,864 | 6,015 / 6,728 | 2.9 |

Four kernel-level takeaways explain the numbers:

- **FA4 `varlen_attn` wins across realistic LLM packing (*M* = 1..64, mean doc length ≥ 128):** On power-of-two uniform docs, `varlen_attn` is **1.20×–1.68×** faster than the best Flex `FLASH` config (up to **1.82×** vs. 256×128). On realistic log-normal nonuniform docs at 16K, unaligned boundaries straddle Flex's 256-token blocks and widen the gap to **2.05×–2.36×**. At the same token budget, packing 16 documents cuts attention time by **8.28×** at 16K and **11.14×** at 32K under `varlen_attn` (vs. 6.15× / 9.02× under Flex).
- **Backward GQA packing and SM100 2-CTA rules drive the replay gap:** FA4 `varlen_attn` backward packs all 4 query heads per KV head into one tile (`pack_factor = 4`, direct `dK`/`dV` store, 1× `Postprocess`). Block-sparse Flex `FLASH` backward currently forces `pack_factor = 1`, falling back to FP32 atomic `dK`/`dV` accumulation and 3× `Postprocess`. Meanwhile, Flex `(256, 128)` disables 2-CTA backward; `(256, 256)` restores 2-CTA backward and beats `(256, 128)` for *M* ≥ 16, at 2× coarser KV granularity.
- **Over-provisioned *N* = 256 and the *s<sub>i</sub>* ≤ 64 crossover:** Static *N* = 256 stays within **0.97×–1.17×** of exact *N* = *M* across *M* = 1..64. On forward, FA4's dynamic varlen router (`N × 256 > 4 × T`) handles padded slots cleanly at *T* ≤ 8K (actually beating exact *N* = *M* at 8K/*M* = 64: 45 vs. 74 µs), though the strict `>` misses *T* = 16K, *N* = 256 by one. On backward, `SingleTileVarlenScheduler` still uses a static capacity grid, adding \~40–70 µs at moderate *M* and launching one 256-row 2-CTA cluster per document; once *s<sub>i</sub>* ≤ 64 (*M* = 256 at 8K/16K), per-document backward CTAs underfill and Flex `(256, 256)` overtakes `varlen_attn` (429 vs. 677 µs at 8K; 811 vs. 860 µs at 16K).
- **Mask-build cost still favors `cu_seqlens` at long context:** On PyTorch 2.17 dev, `create_block_mask(..., _compile=True)` **is** CUDA-graphable (verified by mutating `doc_ids` in place and replaying the graph), but it still scales as ***O*(*T*<sup>2</sup>)** — **1.56 ms** at 16K and **6.02 ms** at 32K versus a flat **2.9–3.0 µs** for GPU `cu_seqlens` prep. Built once per microbatch and amortized over a 32-layer model, that adds 49 µs/layer at 16K (188 µs/layer at 32K) on top of Flex's replay gap. Use `varlen_attn` for pure packed causal documents, and reach for Flex `FLASH` when you need arbitrary custom masks (sliding windows, prefix-LM, or block sparsity) beyond document boundaries.

### 8. Causal numerics in low-precision dense attention (MXFP8)

Breaking causality during training is a specific form of **training–inference mismatch**: token *i* receives information from a future token *j* > *i* during parallel forward passes that does not exist during one-token-at-a-time decode. Training loss looks deceptively healthy, and the regression surfaces only at inference.

Beyond obvious bugs like forgetting `is_causal=True`, leakage can travel through subtle numerical side channels. MatX's [*Future leakage in block-quantized attention*](https://matx.com/research/leaky_quantization) showed that sharing one MX quantization scale across 32 KV tokens along the *PV* reduction axis lets a future outlier raise the block scale and round an earlier value to zero, a signal models can learn to exploit.

This causal-boundary issue affects low-precision dense attention directly today. In native MXFP8 attention, the second GEMM (*PV*) reduces across key positions, and current cuDNN MXFP8 kernels quantize values with shared 32-token scales along that key axis. On causal diagonal blocks, a future token can shift the shared scale and perturb earlier outputs (the same mechanism MatX highlighted). We reported this to NVIDIA, who are working on a non-leaky cuDNN path, and we are building a leak-free causal MXFP8 implementation directly in FA4: [flash-attention PR #3022](https://github.com/Dao-AILab/flash-attention/pull/3022) (merged) keeps E4M3 *P* and MXFP8 *V* on fully visible earlier blocks while running BF16 *P* and original BF16 *V* on the KV band intersecting each query tile's causal boundary, and our open training stack ([#3123](https://github.com/Dao-AILab/flash-attention/pull/3123), [#3202](https://github.com/Dao-AILab/flash-attention/pull/3202), [#3204](https://github.com/Dao-AILab/flash-attention/pull/3204)) extends this causal BF16 band to `hd256`, mirrors it in backward, and exposes `mxfp8_attn_func`.

## Part 3: Linear Attention (KDA) — Persistent Scheduling, Module Amdahl's Law, and Rebasing Numerics

### 9. Persistent `chunk_kda` scheduling and end-to-end Amdahl's law

Unlike FlashAttention's API, Attention Gym's [`chunk_kda`](https://github.com/meta-pytorch/attention-gym/blob/b286b35ffab089bc24f6513e6effb9d29ece89e7/attn_gym/linear/kda/api.py#L29-L42) does not accept `max_seqlen` at all. Combining device-built `chunk_offsets` with bounded persistent workers keeps KDA within **1.00–1.15×** of an exact-shape graph across sequence fragmentation and **1.04–1.09×** across token overcapture (Figure 3).

Putting a full Kimi-style `DeltaRuleAttention` module together (QKV and output projections, norms, short convolution, masking, and KDA core; *T*<sub>max</sub> = 4,096, *N* = 32, *D* = 2,304, 32 heads) reveals Amdahl's law immediately.

At full capacity, `chunk_kda` takes **1.23 ms** of the **3.43 ms** total. At half tokens (*L* = 2,048), the padding-aware core drops **38%** to **0.77 ms**, but the full module drops only **15%** to **2.91 ms**. Even at 12.5% fill (*L* = 512), core time falls **66%** to **0.42 ms** while surrounding dense projections keep a flat \~2.12–2.19 ms floor (2.54 ms total).

![Full DeltaRuleAttention replay time versus active token count L (captured Tmax=4096, N=32)](/devlogs/images/distributed/ragged_attention_kda_module_scaling.png)

*Figure 5: Full DeltaRuleAttention replay time versus active token count L (captured T<sub>max</sub>=4096, N=32). The KDA core scales down cleanly while dense projections hold a \~2.15 ms fixed-shape floor.*

![Merged annotated Perfetto trace comparing full (L=4096, M=32) and half-token (L=2048, M=16) replays of the same graph](/devlogs/images/distributed/ragged_attention_kda_perfetto.png)

*Figure 6: Merged annotated Perfetto trace comparing full (L=4096, M=32) and half-token (L=2048, M=16) replays of the same graph. The KDA core shrinks while surrounding projections remain unchanged.*

### 10. Chunkwise KDA, per-channel decay, and the rebasing trade-off

While building Attention Gym's Blackwell intra-chunk KDA kernels, we hit a causal trade-off closely analogous to MXFP8 block quantization, arising not from shared quantization scales, but from **exponential gate rebasing**.

KDA maintains a recurrent state *S<sub>i</sub>* = diag(2*<sup>g</sup><sub>i</sub>*) *S<sub>i</sub>*<sub>−1</sub> + *k<sub>i</sub>* *z<sub>i</sub>*<sup>T</sup>, where *z<sub>i</sub>* = *β<sub>i</sub>*(*v<sub>i</sub>* − *k<sub>i</sub>*<sup>T</sup> diag(2*<sup>g</sup><sub>i</sub>*) *S<sub>i</sub>*<sub>−1</sub>) and *o<sub>i</sub>* = *s* *q<sub>i</sub>*<sup>T</sup> *S<sub>i</sub>*. Unlike GDN (one scalar decay per head per token), KDA uses a **per-channel** cumulative log<sub>2</sub> gate *G<sub>i,d</sub>* = ∑*<sub>t</sub>*<sub>=0..</sub>*<sub>i</sub>* *δ<sub>t,d</sub>* (non-increasing from 0).

Chunkwise training converts that recurrence into local matrix multiplies plus an across-chunk state update. The intra-chunk weight telling query *i* how much to read from token *j*'s write is:

*A<sub>qk</sub>*\[*i*, *j*\] = ∑*<sub>d</sub>*<sub>=1..</sub>*<sub>D</sub>* *q<sub>i,d</sub>* *k<sub>j,d</sub>* 2*<sup>G</sup><sub>i,d</sub>*<sup> − </sup>*<sup>G</sup><sub>j,d</sub>*  (for *j* ≤ *i*; masked to 0 for *j* > *i*).

Because the decay mixes *i*, *j*, and channel *d* inside the sum, we cannot compute *QK*<sup>T</sup> first and scale afterward. Instead, we split the exponent and pick a shared per-channel block reference *r<sub>d</sub>* to keep both factors in floating-point range:

*Q̃<sub>i,d</sub>* = *q<sub>i,d</sub>* 2*<sup>G</sup><sub>i,d</sub>*<sup> − </sup>*<sup>r</sup><sub>d</sub>*,   *K̃<sub>j,d</sub>* = *k<sub>j,d</sub>* 2*<sup>r</sup><sub>d</sub>*<sup> − </sup>*<sup>G</sup><sub>j,d</sub>*,   *A<sub>qk</sub>* = mask(*Q̃* *K̃*<sup>T</sup>).

Here is the hardware catch. Attention Gym caps natural-log decay at [−5](https://github.com/meta-pytorch/attention-gym/blob/52c9eaa31e87a28dc0d3d9464af2088e6384a483/attn_gym/linear/kda/gate.py#L22) (matching K3), so at distance *k* from the reference the growing key factor reaches *e*<sup>5</sup>*<sup>k</sup>* = 2<sup>5</sup>*<sup>k</sup>*<sup> log</sup><sub>2</sub>*<sup>e</sup>*. After just **18 steps** (*N* = 19), that factor reaches \~2<sup>129.8</sup>, overflowing FP32/BF16 and risking 0 × Inf = `NaN`.

With a strictly causal **first-row reference (*G*<sub>0</sub>)**, the widest multiple-of-8 key tile that fits `tcgen05.mma` is **16 columns** (64×16×16). Moving the reference to the **block midpoint (*G*<sub>16</sub>)** halves the worst-case distance and unlocks **32-column tiles** (64×32×16), nearly doubling arithmetic throughput on B200:

![Worst-case base-2 exponent growth when every gate hits −5](/devlogs/images/distributed/ragged_attention_rebasing_exponent.png)

*Figure 7: Worst-case base-2 exponent growth when every gate hits −5. Causal first-row rebasing (G<sub>0</sub>) caps key width at 16 before overflow at 18 steps; midpoint rebasing unlocks 32-wide tcgen05 tiles.*

| Blackwell tcgen05 Shape (B200) | MMA Count (same work) | Throughput ↑ | Relative Speed |
| --- | --- | --- | --- |
| 64 × 16 × 16 (causal *G*<sub>0</sub>) | 128 | 388.8 TFLOP/s | 1.00× |
| 64 × 32 × 16 (midpoint) | 64 | **745.2 TFLOP/s** | **1.92×** |

*Source:* [*tcgen05\_throughput.py*](https://github.com/drisspg/transformer_nuggets/blob/6cb0ca2687d259f699a6b4b98e252332305761f6/benchmarks/tcgen05_throughput.py) *on B200 (BF16 SS inputs, FP32 accumulation, 128×128×128 work per CTA repeat; doubling work per instruction adds only \~4% amortized issue time).*

### 11. Does a model actually exploit midpoint rebasing?

In exact arithmetic, *r<sub>d</sub>* cancels identically. In BF16, *Q̃* and *K̃* are rounded separately before the MMA. Under midpoint rebasing (*G*<sub>8</sub> in a 16-wide tile), changing only the *future* gates at tokens 6, 7, and 8 shifts *r<sub>d</sub>* and alters the rounded value of earlier retained entries such as *A<sub>qk</sub>*\[5, 2\].

No causal mask fixes this: the mask zeroes only entries with *j* > *i*, leaving the perturbed entry at (5, 2) untouched. To test whether a model can exploit that signal in practice, we ran paired TorchTitan C4 training runs on GB300 comparing first-row (*G*<sub>0</sub>) against midpoint (*G*<sub>8</sub>) rebasing with identical seeds, data order, and 16-wide tiles:

| Model Pair | Total Params | C4 Tokens / Model | Tokens / Param | Seeds Tested |
| --- | --- | --- | --- | --- |
| **Pilot** | 520M | \~1.05B | ≈2.0 | 3 (11, 23, 42) |
| **Scaled** | 1.45B | \~4.0B | ≈2.8 | 1 (42) |

Following MatX's protocol, we evaluate each checkpoint on held-out sequences in both parallel and autoregressive modes and measure the excess autoregressive gap: *G* = CE<sub>autoregressive</sub> − CE<sub>parallel</sub> and *ΔG* = *G*<sub>midpoint</sub> − *G*<sub>causal</sub> (positive *ΔG* indicates worse autoregressive degradation under midpoint rebasing).

![Excess autoregressive gap ΔG = Gmidpoint − Gcausal (±1 SE)](/devlogs/images/distributed/ragged_attention_autoregressive_gap.png)

*Figure 8: Excess autoregressive gap ΔG = G<sub>midpoint</sub> − G<sub>causal</sub> (±1 SE). Left: 1.45B trajectory (64-seq curve plus 1,024-seq evaluations at steps 4k and 7.6k). Right: final checkpoints across all 4 paired runs (1,024 matched sequences each).*

Across seeds, *ΔG* changes sign and most 1-SE intervals straddle zero. On the 1.45B run (1,024 matched sequences), final *ΔG* = **+0.0000088 ± 0.0000512 nats/token**, essentially zero. **We found no detectable autoregressive penalty and no consistent midpoint advantage across seeds or checkpoints.**

### 12. Why the rounding channel is bounded (and why we still default to causal)

Isolating the BF16 casts for normal, finite rescaled operands explains why this signal is far smaller than block-quantized value scaling. With BF16 unit roundoff *u* = 2<sup>−8</sup> ≈ 0.39% (7 stored mantissa bits, round-to-nearest-even), one channel's contribution is:

*ĉ<sub>d</sub>*(*r*) = *c<sub>d</sub>* (1 + *ε<sub>Q</sub>*(*r*))(1 + *ε<sub>K</sub>*(*r*)),   \|*ε<sub>Q</sub>*\|, \|*ε<sub>K</sub>*\| ≤ *u*.

The reciprocal exponentials cancel, bounding product error by (2*u* + *u*<sup>2</sup>)\|*c<sub>d</sub>*\| ≈ 0.78% regardless of reference, and bounding the difference between any two references *r* and *r′* by (1 + *u*)<sup>2</sup> − (1 − *u*)<sup>2</sup> = 4*u* per channel. Because *q<sub>i</sub>* and *k<sub>j</sub>* are L2-normalized and causal decay is at most 1, the triangle inequality and Cauchy–Schwarz give an absolute per-entry bound:

\|*ΔA<sub>qk</sub>*\[*i*, *j*\]\| ≤ 4*u* ∑*<sub>d</sub>* \|*c<sub>d</sub>*\| ≤ 4*u* ∑*<sub>d</sub>* \|*q<sub>i,d</sub>* *k<sub>j,d</sub>*\| ≤ 4*u* = 4 × 2<sup>−8</sup> = 0.015625.

Even pessimistically discarding every rescaled query component below the normal floor (*τ* = 2<sup>−126</sup>) across a 16-key window (max boost *e*<sup>75</sup>) bounds lost contribution for *D* = 128 channels to √*D* τ *e*<sup>75</sup> ≈ 5 × 10<sup>−5</sup>. Contrast this with MatX's shared-scale example: BF16 rebasing shifts an individual operand by at most \~0.39%, whereas a future outlier in a shared quantization block can round an earlier value to zero (**100% relative error**).

Even so, **small does not prove unlearnable** if rounding patterns correlate with future tokens at larger scale. Out of caution, Attention Gym keeps [**causal first-row rebasing and 16-key windows as the default**](https://github.com/meta-pytorch/attention-gym/blob/b2698381be3fe82d35888e4560c86267c333d186/attn_gym/linear/kda/fwd/cute/chunk_kda_fwd_intra_engine.py#L481-L531), with 32-wide midpoint planned as an explicit option.

For KDA itself, diagonal *A<sub>qk</sub>* blocks still discard roughly half their entries (keeping 136/256 at width 16 or 528/1,024 at width 32), leaving substantial room for tighter hardware mappings.

## Conclusion and Next Steps

Two big takeaways from getting hybrid dense + linear attention fast on Blackwell in TorchTitan:

- **Stop paying worst-case CUDA Graph tax:** Pack out padding in the dataloader first, read active work on device with flat tile-prefix + bounded persistent schedulers so kernels never need `max_seqlen`, and reach for FA4 `varlen_attn` over Flex `FLASH` when you just want packed causal docs (save Flex for custom masks like SWA, prefix-LM, or block sparsity).
- **Don't assume a causal mask guarantees causality:** Widening Blackwell tiles in MXFP8 *PV* (shared 32-token V scales) or KDA (midpoint gate rebasing) can leak future tokens across the diagonal even with `is_causal=True` — always check the numerical channel directly.

**What's next:**

- **Leak-free MXFP8 attention training:** Finish landing our causal BF16-band MXFP8 stack in FA4 ([PR #3123](https://github.com/Dao-AILab/flash-attention/pull/3123), [#3202](https://github.com/Dao-AILab/flash-attention/pull/3202), [#3204](https://github.com/Dao-AILab/flash-attention/pull/3204) `mxfp8_attn_func`) alongside NVIDIA's non-leaky cuDNN path.
- **Warpdrive fused CuTeDSL backend:** We've already landed `warpdrive` (a fused FROST-style CuTeDSL chunk implementation) as the new default linear-attention backend in [Attention Gym](https://github.com/meta-pytorch/attention-gym) — dedicated deep dive coming next.

## References and Published Deep Dives

- [Ragged CUDA Graphs (Attention Gym Guide)](https://meta-pytorch.org/attention-gym/guides/ragged-cuda-graphs/): interactive Plotly sweeps, Perfetto embeds, and allocator pool widgets.
- [KDA Doesn't Care About the Future](https://drisspg.github.io/nuggets/KDA-Future-Token-Leakage): interactive rebasing explainer, full derivations, and downloadable JSON datasets.
- [meta-pytorch/attention-gym](https://github.com/meta-pytorch/attention-gym) and the [end-to-end KDA/GDN training example](https://github.com/meta-pytorch/attention-gym/blob/main/examples/linear/delta_rule_training.py).
- [TorchTitan CUDA Graph utilities](https://github.com/pytorch/torchtitan/blob/2807d3f550fe27db18bd9395ba63176364eaed6d/torchtitan/distributed/cudagraph.py#L189) and [PyTorch PR #178215](https://github.com/pytorch/pytorch/pull/178215) (`_resize_with_addr_`).
- [MatX: Future leakage in block-quantized attention](https://matx.com/research/leaky_quantization) and the [B200 tcgen05 throughput benchmark](https://github.com/drisspg/transformer_nuggets/blob/6cb0ca2687d259f699a6b4b98e252332305761f6/benchmarks/tcgen05_throughput.py).
- FA4 leak-free causal MXFP8 stack: [PR #3022](https://github.com/Dao-AILab/flash-attention/pull/3022) (BF16 causal band forward, merged) and training stack [PR #3204](https://github.com/Dao-AILab/flash-attention/pull/3204) (`mxfp8_attn_func`, stacked on [#3123](https://github.com/Dao-AILab/flash-attention/pull/3123) and [#3202](https://github.com/Dao-AILab/flash-attention/pull/3202)).
