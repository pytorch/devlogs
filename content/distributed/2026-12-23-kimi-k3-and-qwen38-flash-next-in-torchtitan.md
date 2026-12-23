---
title: "Kimi K3 and Qwen3.8-Flash-Next in TorchTitan"
date: 2026-12-23
author: "Shuhua Yu (@shuhuayu), Angel Li (@liangel-02)"
tags: [torchtitan, distributed, kimi-k3, qwen, moe, linear-attention, sparse-attention, context-parallelism, rl, performance]
---

## TL;DR

During the performance sprint we added two frontier models to TorchTitan and trained them at high throughput. Both are state-of-the-art architectures with components TorchTitan did not support before, which makes them a good test of how well TorchTitan supports frontier models:

- **Kimi K3** (2.8T total / 104B active): hybrid Kimi Delta Attention (KDA) + gated MLA, Attention Residuals (AttnRes) across depth, LatentMoE with 896 experts, contexts up to 1M tokens.
- **Qwen3.8-Flash-Next** (125B total / 6B active): four gated residual streams, hybrid GDN + Qwen Sparse Attention (QSA), and a 51.2B-parameter hashed n-gram embedding table (PLE). The same code also supports **Qwen4-35B-A3B** (20.5B PLE), a smaller model with the same architecture.

Both models landed as standard TorchTitan model abstractions and matched their Hugging Face references numerically. Both run on the same shared stack: FSDP, EP (Dist-MoE), PP, CP, TP, MXFP8, local compile, activation remat/offload and CUDA graphs. On that stack, both reach strong throughput on GB300 (forced round-robin expert routing, F32 master weights and optimizer state):

| Model, context length | GB300s | tok/s/GPU | TFLOP/s/GPU | Peak memory (GiB) |
| --- | --- | --- | --- | --- |
| Kimi K3 2.8T, 4K | 512 | **1,850** | **1,164.8** | 231.2 |
| Kimi K3 2.8T, 16K | 512 | **1,664** | **1,103.9** | 230.8 |
| Kimi K3 2.8T, 64K | 512 | **1,394** | **1,076.4** | 234.2 |
| Kimi K3 2.8T, 256K | 512 | **892** | **1,076.0** | 170.8 |
| Kimi K3 2.8T, 1M | 512 | **378** | **1,113.2** | 216.1 |
| Qwen3.8-Flash-Next 125B, 4K | 16 | **10,446** | **442.8** | 259.9 |
| Qwen4-35B-A3B, 4K | 4 | **17,978** | **368.8** | 258.9 |

K3 results use 33.55M tokens per optimizer step; Flash-Next uses 2M. K3 runs its expert and dense GEMMs, including the attention projections, in MXFP8; only the attention kernels themselves (FA4 and KDA) run in BF16. Flash-Next and Qwen4-35B-A3B run in BF16, so their TFLOP/s are against a lower peak. At 1M, K3 reaches 1.42× Megatron's published 1M number at the same GPUs and tokens/step. Peak memory is out of 276.6 GiB usable per GB300.

What the two integrations show:

- **New architectures fit the standard model abstractions.** Hybrid linear/sparse attention, residuals across depth, a 51.2B-parameter n-gram table, and latent MoE all went into the usual model-folder layout.
- **The shared stack carries over to new models.** Each model mostly reused existing components: parallelisms, Dist-MoE, MXFP8, compile, CUDA graphs and memory policies.
- Each model needed new work only for unique architectural components and most of the work was concentrated here. They took most of the effort, and they also held most of the performance.
  - AttnRes across pipeline stages, PLE ownership, and sparse-attention metadata.
  - Linear attention variants (KDA and GDN) in Attention Gym which support training/prefill and decode at SOTA performance, batch invariance, and are fully CUDA graphable.
- **The performance is strong.** K3 holds 1,076–1,165 TFLOP/s/GPU from 4K to 1M context. At 1M it reaches 1.42× Megatron's published number on the same GPUs and tokens per step.

One performance optimization is new beyond the DeepSeek-V3 work earlier in this series:

- **Non-uniform memory policy with activation offloading.** Each region of each layer gets its own policy: keep on GPU, save and offload to host memory, or recompute, chosen by depth and pipeline stage. We ranked candidate regions by **time saved per GiB of GPU memory (ms/GiB)** and spent the memory on the best ones first.

## Part 1: The two models, and what was new about them

*What makes Kimi K3 and Qwen3.8-Flash-Next different from earlier TorchTitan models, and which parts of the standard model abstractions are already covered.*

|  | Kimi K3 | Qwen3.8-Flash-Next |
| --- | --- | --- |
| Size | 2.8T total, 104B active; 93 layers, hidden 7168 | 125B total, 6B active; 48 layers, width 2,560 |
| Token mixing | **69 KDA (linear attention) + 24 gated MLA layers** | **3 GDN layers then 1 QSA layer, repeated** |
| Residual path | **Attention Residuals**: every sublayer reads a learned softmax over the outputs of all earlier 12-layer blocks | **Gated residuals**: 4 hidden streams; each sublayer reads one mix and writes a gated update to all 4 (97 `GatedResidual` modules) |
| MoE | LatentMoE: 896 experts, top-16, routed in a 3,584-wide latent space; SiTU-GLU; 2 shared experts | 512 experts, top-10, plus a sigmoid-gated shared expert |
| Unusual parameters | — | **PLE**: hashed bigram/trigram table, 320M × 160 rows (51.2B parameters), looked up by raw token IDs |

Every model used the same model abstractions (`torchtitan/models/README.md`): a model folder with `flavors.py`, `model.py`, `sharding.py`, `state_dict_adapter.py` and a README listing verified parallelisms and the HF numerics check. What differed was everything the model abstractions do not cover.

<img src="/devlogs/images/distributed/frontier_models_architectures.svg" style="width: 100%; max-width: 100%;" alt="Architectures of Kimi K3 and Qwen3.8-Flash-Next">

*Figure 1: The two architectures. Kimi K3 interleaves 3 KDA layers with 1 gated MLA layer, and each sublayer reads a learned softmax over the outputs of all earlier 12-layer blocks (Attention Residuals); its MoE routes in a 3,584-wide latent space. Qwen3.8-Flash-Next repeats 3 GDN layers and 1 QSA layer, keeps 4 residual streams that each sublayer reads as one gated mix and writes back to with per-stream gates, and adds the PLE lookup at layer 2.*

## Part 2: Making the novel parts compose with the stack

*How we made each model's new components (attention residuals, a 51B embedding table, sparse and linear attention) work with pipeline and context parallelism, FSDP and CUDA graphs.*

### Attention Residuals across pipeline stages

With AttnRes, each layer's input depends on *the outputs of all earlier blocks*, not just the previous layer. Under pipeline parallelism, this bank of completed blocks must cross every stage boundary, and it grows with depth (8 blocks at the output head). TorchTitan’s design, contributed by [@QIU023](https://github.com/QIU023):

- Each rank caches the blocks it has already seen, so an interleaved (VPP) hop only sends the blocks the receiver lacks, at the exact width of each hop.

<img src="/devlogs/images/distributed/frontier_models_attnres_pp_cache.svg" style="width: 100%; max-width: 100%;" alt="Attention Residuals block cache across pipeline stages">

*Figure 2: Forward pass with 4 ranks and 2 virtual stages each: with the cache, a hop carries at most 3 blocks instead of up to 7. Full design: [PP\_ATTN\_RES\_CACHE.md](https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/kimi_k3/pipeline_parallel/PP_ATTN_RES_CACHE.md).*

- Megatron-LM, the other public implementation, uses the same idea but does not allow VPP with packed variable-length sequences, which K3 training uses, and pads every hop to the largest delta. TorchTitan supports VPP with packing and sends each hop at its exact size (about 11% less per hop at PP4/VPP2, 27% at PP8/VPP2, computed from the layer layout).

Next, we plan to generalize this into a pipeline parallel design for any model whose stages pass more than a hidden state. [RFC #6250](https://github.com/pytorch/torchtitan/issues/6250) builds it on shared pipeline values, a new `torch.distributed.pipelining` API proposed in [pytorch #205752](https://github.com/pytorch/pytorch/issues/205752): PyTorch owns the rank-local cache, transfers and gradient sums, and a model only declares which stage outputs each block comes from. K3 would then use standard pipeline stages, and other models with residuals across stages could reuse the same design.

### A 51B embedding table that FSDP should not own (Flash-Next)

PLE is Flash-Next's lexical memory. At layer 2, each token's bigram and trigram are hashed into 16 rows of a 51.2B-parameter table, and the looked-up vectors are gated into the residual streams. This reads raw token IDs, not hidden states.

<img src="/devlogs/images/distributed/frontier_models_ple_lookup.svg" style="width: 100%; max-width: 100%;" alt="PLE lookup for one token">

*Figure 3: PLE for one token: 16 hash heads map its bigram and trigram to 16 rows of the table, and the 2560-wide result is gated into each residual stream.*

FSDP would all-gather the whole PLE table (95.37 GiB in BF16) for every forward and backward, even though a microbatch reads only about 40 MiB of it. So TorchTitan keeps the table sharded and moves only the rows each batch needs:

- **Sharding.** PLE is a DTensor on the dense mesh, excluded from FSDP. Each DP owner holds a contiguous block of rows (`Shard(0)`), and TP splits their features (`Shard(1)`).
- **Lookup.** Each rank deduplicates its hash IDs, sends them to the owners in one all-to-all and gets the vectors back. Backward returns the gradients the same way.
- **Static shapes.** Each owner gets a fixed-size slot of IDs, so the all-to-all can be captured in a CUDA graph. The cost is padding: traffic is 1.03× the minimum at DP16 (16K tokens per GPU) and 4.1× at DP64.
- **Memory.** FP32 parameters, gradients and Adam state for the table take 47.68 GiB per owner at DP16.
- **Trade-offs.** PLE doesn't support deferred FSDP reduction or CPU offload, and under PP the whole table lives on the stage that holds layer 2. The model README compares this design with TorchRec.

### Static shapes everywhere, for CUDA graphs

Both recipes replay forward and backward as CUDA graphs, which rules out data-dependent shapes. Flash-Next had to give QSA metadata and PLE lookups fixed capacities; K3's Dist-MoE uses fixed-size scratch buffers. Graphs were worth **1.58×** on K3 at 64K (593 → 939 tok/s/GPU, same recipe eager vs graphed).

### Attention and Context Parallelism

Full attention's compute grows quadratically with context length. Linear attention keeps a fixed-size state instead, so many new models are hybrids with only a few full-attention layers. K3 uses KDA and Flash-Next uses GDN, both linear attention; Flash-Next also uses QSA, a sparse attention.

We offer our own, native attention kernels reaching SOTA performance in Attention Gym (PyTorch’s annex repo for attention kernels). These kernels support both training and inference as well as batch invariance, aligning with TorchTitan’s goal for a unified codebase. For more, see Driss Guessous's ([@drisspg](https://github.com/drisspg)) posts on [a causality leak in KDA's chunk kernel](https://drisspg.github.io/nuggets/KDA-Future-Token-Leakage) and [CUDA graphs for ragged attention kernels](https://meta-pytorch.org/attention-gym/guides/ragged-cuda-graphs/).

#### Linear attention in Attention Gym

KDA and GDN have a lot of similarities in terms of the gated delta rule so we are able to generalize the implementation and in fact share the same recurrent kernel between the two.

We have two variants of the kernels:

- **Chunked**, for training and prefill when you process many tokens at a time. It splits each sequence into 64-token chunks, computes attention within each chunk, starting from the previous chunk's state, and updates the state once per chunk (instead of once per token).
- **Recurrent**, for decode. It advances the state one token at a time and is inference-only (this follows the recurrence relation). KDA decode in RL replays the chunk kernel instead; see Batch invariance below.

**KDA (Kimi K3)**

- **cuDNN chunk kernels on Blackwell:** **2.31 ms** for fwd + bwd, 16K packed tokens (32 heads)
- Paging-aware chunk kernel (which writes directly into vLLM state cache) for prefill: **0.48 ms** for 16K tokens (vLLM: 1.52 ms).
- Recurrent decode at K3's 96 heads: **0.52 ms** at 256 requests (vLLM: 0.59 ms).

<img src="/devlogs/images/distributed/frontier_models_kda_kernels.svg" style="width: 100%; max-width: 100%;" alt="KDA, Kimi K3 shape: 96 heads, head dim 128 (B200, BF16)">

*Figure 4: KDA, Kimi K3 shape: 96 heads, head dim 128 (B200, BF16).*

**GDN (Qwen3.8-Flash-Next, shared with Qwen3.5)**

- **cuDNN chunk kernels on Blackwell:** **1.85 ms** forward+backward, 16K packed tokens (16 QK / 48 V heads)
- Paging-aware prefill: **1.34 ms** for 64K tokens packed as 16 × 4K (vLLM: 1.76 ms).
- Recurrent decode: **0.29 ms** at 256 requests (vLLM: 0.31 ms).
- `in_proj` is fused + grouped by key head: decode step 9.03 → **7.76 ms** (-14%)
- FULL CUDA graphs in the generator: 2K-token prefill 687 → **39 ms**.

<img src="/devlogs/images/distributed/frontier_models_gdn_kernels.svg" style="width: 100%; max-width: 100%;" alt="GDN, Qwen3.8-Flash-Next shape: 16 QK / 48 V heads, head dim 128 (B200, BF16)">

*Figure 5: GDN, Qwen3.8-Flash-Next shape: 16 QK / 48 V heads, head dim 128 (B200, BF16).*

#### Batch invariance for linear attention

Batch invariance has been a topic of interest in RL — titanRL offers batch invariance as an option for synchronous on-policy RL to guarantee zero bitwise log prob difference between the trainer and generator to minimize noise, maximize debuggability, and support true on-policy RL.

We support batch invariance for many attention variants (see [here](https://events.linuxfoundation.org/pytorch-conference-north-america/program/schedule-posters/?id=1297855) for more details), but linear attention adds an additional layer of complexity. Usually for softmax attention, trainer and generator compute the same reduction over different memory layouts so batch invariance focuses on fixing reduction order, aligning units of computation, etc. Linear attention’s prefill and decode algorithms need all the above, but they are also just two different computations (chunked vs recurrent) for training/prefill vs decode, so there is no way to achieve bitwise parity without aligning the algorithm used.

[An earlier work](https://yichuan-w.github.io/blog/GDN-train-inference-mismatch-asyncRL/) ([@yichuan-w](https://github.com/yichuan-w)) on GDN closed the gap by moving the trainer forward, prefill, and decode to the recurrent kernel. This approach prioritizes decode speed and moves the cost to training/prefill.

For KDA, we make decode reproduce the chunk kernel. Each vLLM state slot keeps the state at the last complete 64-token boundary plus the tokens since then (the current partial state). A decode step appends its token, reruns the chunk kernel over that partial window, and keeps the last row. When the window reaches 64 tokens, the new boundary state is saved.

<img src="/devlogs/images/distributed/frontier_models_chunk_replay_decode.svg" style="width: 100%; max-width: 100%;" alt="Decode algorithm with chunked kernel">

*Figure 6: Decode algorithm with chunked kernel.*

For long-context RL, chunk replay is the faster scheme: with 32K-token prompts, KDA spends **1.6–2.1×** less time per RL step than with recurrent alignment (**2.0–2.4×** with reference and old-policy logprob passes), because training (**1.8×**) and prefill (**2.7×**) dominate and stay on the chunk kernel.

#### Gated MLA (K3)

- FA4 causal varlen is **+13.1%** faster than Flex at 1M (260 → 294 tok/s/GPU)
- K/V assembly with `local_compile` → 3.3× speedup
- Offloading core attention to host memory instead of recomputing increased throughput by 6.3% at 1M

#### Sparse Attention (QSA for Qwen 3.8-Flash-Next)

Sparse attention is another way to keep full attention cheap at long context. Each token looks at a subset instead of looking at every earlier token like in dense attention. Token t attends to \[recent window\] + \[tokens chosen by indexer\] + \[sink\].

QSA has the following 2 steps:

1. A cheap indexer scores compressed blocks (one pooled key per 4 tokens) and keeps each query's top-k blocks
2. Softmax attention runs over only those blocks plus the recent tokens that do not yet fill a block.

Attention Gym provides training/prefill as well as decode kernels that are paging aware and integrate with vLLM’s paged caches.

- Sparse attention kernel: **3.5 ms** forward+backward at 4K tokens (24 Q / 2 KV heads, head dim 256, 2,048 selected tokens per query) vs 4.3 ms for SDPA on the same selections; **199 ms** vs 1,127 ms at 64K (GB300).
- **Document-aware indexer:** `lightning_indexer` scores only blocks a query's document can reach, 1,280 of 4,096 at 16K tokens.
- Paged sparse decode on vLLM's KV pages: **57 µs** per layer for 64 decodes at 2K context, **58 µs** at 16K (vLLM: 63 µs and 64 µs, with the output gate fused into its kernel; our separate gate multiply is 5 µs).
- **Compressed indexer cache:** one pooled key per 4 tokens, plus a ring buffer for the unfinished block.

<img src="/devlogs/images/distributed/frontier_models_qsa_kernels.svg" style="width: 100%; max-width: 100%;" alt="Sparse attention (QSA), Qwen3.8-Flash-Next shape: 24 Q / 2 KV heads, head dim 256 (GB300, BF16)">

*Figure 7: Sparse attention (QSA), Qwen3.8-Flash-Next shape: 24 Q / 2 KV heads, head dim 256 (GB300, BF16).*

#### Context parallelism

For linear attention, you only need the recurrent state at the end of the tokens before it per KDA or GDN layer. So to support CP in Attention Gym, we pass state instead of K/V.

We first compute local summaries. Each GPU summarizes how its sequence slice transforms an incoming recurrent state into an outgoing state. Because each update is affine in the state, the summary can be computed from local inputs without knowing the incoming state so all GPUs compute their summaries in parallel. Then we do an all-gather the per-rank affine state transitions across the CP group. Finally, we initialize the state and run locally. Each GPU composes the summaries of the preceding slices in sequence order to obtain its initial state, then runs the normal chunk kernel on its local tokens. The backward pass is the same but in reverse.

For Kimi K3, we use Ulysses in TorchTitan. Normally with CP, each GPU holds a slice of the sequence for all heads. Ulysses uses an all-to-all so that each GPU instead holds the whole sequence for some heads. Since heads are independent, each GPU runs regular FA4 varlen attention on its heads as if there were no CP, and a second all-to-all sends the outputs back. Each GPU holds only 1/CP of the K/V, and its traffic shrinks as CP grows. The limit is that each GPU must hold whole heads, so CP has to divide K3's 96 heads: CP32 works but CP64 does not, which is why our 1M recipe runs Ulysses at CP32.

<img src="/devlogs/images/distributed/frontier_models_ulysses.svg" style="width: 100%; max-width: 100%;" alt="Ulysses context parallelism with CP = 4">

*Figure 8: Ulysses with CP = 4: an all-to-all turns sequence slices into whole-sequence heads, each GPU runs ordinary attention on its heads, and a second all-to-all sends the outputs back.*

The alternative strategies include all-gather K/V and selective K/V gather where K/V is moved to queries instead.

All-gather K/V works by every GPU fetching K/V for the whole sequence, but each GPU then needs to expand MLA’s compacted latent into K/V for all 96 heads. This results in 48 GiB per GPU for a single layer at 1M tokens, which caused us to OOM on our dry run.

Selective K/V gather is similar but each GPU fetches only the K/V its tokens actually need, so it is more memory-efficient than all-gather K/V when the sequence is packed with short documents but still OOMs on a single 1M document because the GPU holding the end of it needs almost all of the earlier tokens.

We can see that bringing K/V to the queries makes per-GPU memory grow with the full sequence length, so neither of these alternative options scale to a 1M document. In contrast, Ulysses does not depend on every GPU holding all heads’ K/V because it splits the heads across GPUs, which makes it the best approach for K3’s large head count.

## Part 3: Kimi K3 perf climb on GB300

*The best Kimi K3 recipe at each context length from 4K to 1M on 512 GB300, what each optimization was worth, and what we learned.*

### How we searched for recipes

Each 512-GB300 run costs about 400 GPU-hours, so we could not try every layout. We found each recipe in four stages: the first three pick a layout, each cheaper than the next, and the fourth tunes the winner:

1. **Rank with a roofline model.** An analytic [roofline model](https://shuhuayu.github.io/studies/kimi-k3-roofline.html) of compute, communication and memory (see also [Animesh Jain's](https://anijain2305.github.io/posts/kimi-k3-roofline/)) ranks every layout our stack supports and drops those that exceed GPU or host memory by estimated throughput. At 16K, the roofline model scored about 32,000 combinations of layout and memory policy; the \~13,800 that fit in memory cover 35 distinct layouts (PP/VPP/CP).
2. **Check memory with a fake-PG dry run** of each top candidate before submitting. A fake process group lets a single GPU run one rank of the 512-GPU job: collectives return without communicating, but the model, tensor shapes and memory allocations are real, so the dry run measures that rank's actual peak memory (except NCCL's own buffers). This caught layouts the model wrongly said would fit, two of them at 1M.
3. **Measure the few survivors at full scale.** The measured best was the model's #1 or #2 at 4K, 16K, 256K and 1M (20th of 34 at 64K). Measured runs land at 0.52–0.73 of the estimated throughput of the roofline model. In total the search took 67 full-scale runs across the five context lengths (about 26,900 GPU-hours), including tuning the winners' memory policy.
4. **Climb one change at a time.** Stage 3 picks a layout, then on top of it, each run changes one thing, and a change is kept only if a trace shows why it helped. We stopped when measured throughput reached 0.83–0.97 of the fake-PG compute-only ceiling[^1] (the same recipe with no network), since better communication could win back at most the rest. The rest of this section comes from this stage.

<img src="/devlogs/images/distributed/frontier_models_recipe_search.svg" style="width: 100%; max-width: 100%;" alt="The four-stage recipe search at 16K context">

*Figure 9: The recipe search at 16K: the roofline model narrows \~32,000 combinations to 35 ranked layouts, fake-PG dry runs drop the top candidates that would run out of memory, full-scale runs pick the winner, and the winner is then tuned one change at a time.*

[^1]: The ceiling is slightly conservative. Fake process groups skip the network, but the copy kernels around each collective still run and can slow compute by about 1–5%, so the true compute-only throughput is a bit higher and the measured ratios slightly overstate how close each recipe is to it.

Setup: 512 GB300, 33.55M tokens per update (65,536 per GPU), forced round-robin routing, FP32 master weights, optimizer state and gradient reduction with BF16 compute, DistMuon, Dist-MoE with MXFP8 experts, dense MXFP8. Throughput is the median of updates 8–12.

### Climb one change at a time

Gains are consecutive-run deltas on 512 GB300, so each is the lever's value on top of everything before it.

| Lever | Gain | Context |
| --- | --- | --- |
| `CUDA_DEVICE_MAX_CONNECTIONS=32` (PP waits stopped blocking CP collectives on 8 shared hardware queues) | +31% | 64K |
| CUDA graphs | 1.58× | 64K |
| Fewer, larger microbatches at PP1 (half the FSDP re-gathers) | +17% | 256K |
| MLA on FA4 causal varlen instead of Flex | +13.1% | 1M |
| Dist-MoE with MXFP8 experts and offloaded saved state, vs all-to-all BF16 (bundle) | +12.5% | 1M |
| Dense MXFP8 (attention projections, shared experts, layer-0 FFN, `lm_head`) | +11.1% | 4K |
| Offload MLA core attention instead of recomputing it | +7.5%, then +6.3% | 1M |
| Fused Triton AttnRes | +7.3% | 4K |
| P2P coalescing: one NCCL kernel per same-peer PP hop (upstream PyTorch fix, open) | +4.3% | 64K |
| Save + offload attention projections | +3.9% | 4K |
| KDA projections saved on GPU on 10 more late layers | +3.0% | 16K |
| MLA-balanced pipeline split | +2.7% | 64K |
| Host-gap fixes (prefetch 64 microbatches; walk the decoder config once per update) | +1.8% | 4K |

Rejected: Dist-MoE activation slots at 4K (-2.0% for +67 GiB), VPP4 (= VPP2 or worse), PP8 at 256K (-12.6%), TP2 at 1M (-1%).

### Best recipe per context length

| Context | Layout (TP1, EP64) | tok/s/GPU | TFLOP/s/GPU | Measured / fake-PG compute-only ceiling |
| --- | --- | --- | --- | --- |
| 4K | PP4 / VPP2 / FSDP128 | 1,850 | 1,164.8 | 0.917 |
| 16K | PP1 / CP1 / DP512 | 1,664 | 1,103.9 | 0.828 |
| 64K | PP8 / VPP2 / CP8 / DP8 | 1,394 | 1,076.4 | 0.901 |
| 256K | PP1 / CP16 / DP32 | 892 | 1,076.0 | 0.920 |
| 1M | PP1 / CP32 / DP16 | 378 | 1,113.2 | 0.972 |

The same per-GPU load on 256 GB300 reaches 1,753 / 1,509 / 1,244 / 899 tok/s/GPU at 4K / 16K / 64K / 256K. [Megatron's published K3 recipes](https://github.com/NVIDIA/Megatron-LM/issues/6872) match three of our setups in GPU type, GPU count and tokens per step: at 64K on 256 GB300 they report 1,113 tok/s/GPU (ours 1,244, 1.12×), at 256K on 256 GB300 693 (ours 899, 1.30×), and at 1M on 512 GB300 266 (ours 378, 1.42×). We compare tok/s/GPU because Megatron's TFLOP/s (813–878) also counts one MTP layer, about 3.5% more FLOPs per token.

### What we learned on K3

- **The runtime mattered as much as the model code.** Two of the largest wins at 64K were a hardware-queue setting and a PyTorch P2P fix, not model changes, and both were found by reading traces. The host sends work to the GPU through a fixed number of hardware queues (`CUDA_DEVICE_MAX_CONNECTIONS`, 8 by default), and each queue runs in order. With PP, CP, FSDP and EP communication on separate streams, streams had to share queues, so a pipeline receive waiting for its neighbor stage blocked the CP collectives queued behind it, even though they were ready to run. Raising the limit to 32 gave each stream its own queue: 946 → 1,239 tok/s/GPU (+31%). The P2P fix removes a similar wait: each pipeline hop to the same peer went out as separate NCCL kernels, and the second receive waited behind the first. Sending the hop as one kernel cut stage-0 pipeline waiting from 9.7 to 7.6 s (+4.3%).
- **Memory policy is per layer and per stage.** The best recipes mix three policies per region (keep on GPU, save and offload to host, recompute), chosen by depth and stage. The last layer at the end of each pipeline chunk (two per PP rank with VPP2) keeps its saves on GPU: its backward starts as soon as the gradient arrives from the next stage, so its reload cannot be prefetched.
- **Every microbatch pays a fixed cost, so fewer, larger microbatches win.** Some costs are paid once per microbatch, regardless of its size. At PP1, FSDP re-gathers and re-quantizes the weights, reduce-scatters the gradients, and runs the CP collectives for every microbatch. In any layout, so are the pipeline hops, the MoE barrier and CPU launch work. At 256K, 4 microbatches of 16K tokens per GPU (CP16) beat 8 of 8K (CP32) by 17%, and at 4K larger microbatches cut exposed P2P per token by 39% and CPU step time by 21%.
- **Fake process groups paid for themselves.** `--comm-backend fake` (one process per logical rank, no network) was our memory gate before every 512-GPU job and our compute-only ceiling; measured throughput reaches 0.83–0.97 of it.
- **Roofline models rank layouts well but overestimate throughput.** The ranking held at every context length except 64K, but measured runs land at 0.52–0.73 of the model. A 4K trace shows where the gap goes, about 15 s per step on one pipeline stage: the model ignores non-matmul kernels (7.1 s, 3.8 s of it AttnRes), assumes MXFP8 GEMMs run at peak (they ran at about 50%, 3.1 s), assumes perfect overlap (1.6 s of exposed communication), and leaves out the host gap before each CUDA graph replay (1.7 s) and the wait on the cross-stage grad-norm all-reduce (1.6 s).

## Part 4: Qwen3.8-Flash-Next perf climb on GB300

*How Flash-Next went from 200 to 442.8 TFLOP/s/GPU on 16 GB300, and why a small, wide MoE model needs different optimizations than K3.*

We searched for recipes the same way as for K3 (Part 3): Flash-Next's memory and roofline models narrowed 660 layouts to 134 that fit, and measurement picked from that shortlist.

Setup: 16 GB300 (4 nodes), 125B-A6B text, FSDP16 + EP16, Dist-MoE with one CUDA graph for forward/backward, full remat, DistMuon, C4. TFLOP/s/GPU averaged over steps 4–30.

| Tokens/step | TFLOP/s/GPU | Main changes |
| --- | --- | --- |
| 256K | 200.0 → 259.5 (+30%) | Compile the gated-residual read/write (+9.1%); keep the QSA indexer teacher out of remat (+7.7%); uniform 128-row DistMuon blocks for GDN `in_proj` (+7.3%); Dist-MoE activation slots 0.5 (+2.9%) |
| 2M | 259.5 → 418.2 (round-robin; 378.5 with the learned router) | 2M tokens/step; compiled indexer scores; fused gated-residual read; fused QSA teacher kernel (+9.0%); GDN `in_proj` split, bitwise (+2.5%) |
| 2M | 417.5 → 442.8 (round-robin) | Starting from the recipe on main: Dist-MoE scratch 4.0 → 1.0 plus activation slots; fused residual-gradient read; 4 × 32K microbatches; block-input offload funding more slots |

The recipe on main (`qwen38_flash_next_125b_dist_moe`) runs at 379 TFLOP/s/GPU with the learned router and 416 (16.7% MFU) with round-robin routing, and reproduced at 417.2 TFLOP/s/GPU on a second GB300 cluster.

### What we learned on Flash-Next

- **Why TFLOPs are low for a small, wide-MoE model.** Dist-MoE hides the token exchange inside the expert GEMMs: the dispatch GEMM reads token rows straight from peer GPUs and the combine GEMM writes its output rows straight back, tile by tile. That hides the NVLink traffic only if each byte carries enough math, which grows with the expert's width. As [Dist-MoE's kernel notes](https://github.com/meta-pytorch/dist_moe/blob/b76e0e042b4e97731fec981e974d375eb8eeed8b/dist_moe/kernels/dist_grouped_gemm.py#L161-L165) put it (K is the expert's hidden size): "Plain COMBINE FPROP sends each output element to a peer after 2\*K FLOPs. Up to K=3072 that NVLink stream rivals the MMA … At K=4096 the MMA dominates." Flash-Next's experts are narrow (K = 640, vs 3,072 for K3), so its MoE layers run at NVLink speed (combine at \~99% of peak bandwidth), and more tokens per microbatch do not help: they add bytes and FLOPs in equal proportion. The dense GEMMs run near peak (\~89%) but are only a fifth of the step. Early on, the step was even CPU-launch bound (\~98k GPU ops per step), so trimming launches and capturing CUDA graphs mattered more than GEMM speed.
- **Most early wins came from compile regions and remat placement**, not new kernels: +9.1%, +7.7% and +7.3% before any hand-written kernel.
- **Report learned and forced-balanced routing side by side.** The \~10% gap is the MoE load-imbalance tax (the Dist-MoE barrier waits for the busiest rank) and shows where to optimize next.

## Part 5: Qwen3.8-Flash-Next RL Performance

*How Flash-Next runs in RL on 52 GB300, where the step time goes (mostly generation), and which generator optimizations cut the decode step by 36%.*

Setup: 52 GB300 (13 hosts), Qwen3.8-Flash-Next 125B-A6B loaded from the HF checkpoint, DAPO-Math-17k with the DAPO grader (+1 / -1), DAPO loss (ratio clip 0.2 / 0.28, no KL), AdamW at lr 1e-6, 16 prompts × 8 samples per step, temperature 0.8, up to 16,384 response tokens. The PLE table and QSA indexer are frozen. Trainer and generators share the model code.

| Role | Layout |
| --- | --- |
| Trainer (32 GPUs) | FSDP 2 × TP 2 (SP) × PP 8, Interleaved1F1B with 16 microbatches, EP 4; Dist-MoE with BF16 experts; full remat; 20,480 tokens per microbatch per DP rank |
| Generators (2 × 8 GPUs) | vLLM DP 8 / TP 1 / EP 8 (QSA's 2 KV heads cap TP at 2); Dist-MoE inference runtime; FULL CUDA graphs for decode and mixed prefill + decode steps; `max_num_batched_tokens` 8,192 |
| Controller (1 host) | Default async scheduling: 32 groups in flight; the trainer takes groups as they finish (greedy batcher) and drops none |

### Performance breakdown

Steps 3–32 of a 40-step run. Trained tokens are the prompt + response tokens of trained samples.

| Metric | Value |
| --- | --- |
| Step time, median / mean | **46.3 s** / 47.9 s |
| Trained tokens/s (wall clock) | **10,723** |
| Trained tokens per step | 514k |
| Trainer: training compute per step, median / mean | 4.6 s / 5.8 s |
| Trainer: throughput during training compute, median | 90k tokens/s |
| Trainer: waiting for rollouts per step, median / mean | 39.9 s / 42.0 s |
| Weight sync per step | 1.1 s generator pull, overlapped with decoding except a \~0.3 s pause; trainer never blocked |
| Generator: decode inter-token latency, median | 12.2 ms |
| Generator: engine busy (rank 0, after the first 600 s) | 98.6% |
| Policy age, mean / max | 0.96 / 5 |
| Finished groups dropped | 0 |

The step is generator time: the trainer computes for 4.6 s of a 46.3 s median step and waits for rollouts the rest, and the weight sync never blocks it.

### Generator optimizations

Decode-step numbers are from a local benchmark. 48 layers on 4 GB300 (DP 4 / EP 4 / TP 1), real weights, 64 sequences (16 per GPU) at \~2.1K context, FULL CUDA graphs. Together the rows below cut the decode step by **36%**.

| Optimization | Improvement |
| --- | --- |
| QSA indexer under `local_compile` + paged lightning indexer  | QSA decode layer -75% (indexer -81%, 87% fewer kernels); batch 8, 4K context |
| Indexer cache writes as indexed stores in the compiled region; precomputed indexer weights; per-step metadata math moved into the metadata builder | indexer -24% |
| PLE per-request n-gram history moved out of vLLM's KV cache into a model-owned buffer keyed by the GDN state slot; QSA prefill plan compiled with dynamic shapes; shared expert on a side CUDA stream | -6% (CPU time per step -62%) |
| FULL CUDA graphs for mixed prefill + decode steps, not only pure decode steps | steps where new prompts arrive -91%; steady decode unchanged |
| Dist-MoE inference stack + generator `max_num_batched_tokens` default | -18% (routing kernels -64%, expert GEMMs -12%, plus PDL overlapping adjacent kernel launches) |
| Softmax + top-k router in one launch (42–51 → 12–14 µs per layer) and Dist-MoE padded-route mask in one launch (389 → 102 µs over 48 layers), both bitwise | -8% |
| GDN `in_proj` split reads the projection outputs in place instead of copying | -3% |
| GatedResidual activations in one launch (13.4 → 4.1 µs) and one-kernel QSA indexer cache update, both bitwise | -6% |
| Structured logger keeps its listener thread after vLLM's `logging.config.dictConfig` | generator busy time +14%; removes a 0.5–3 s stall on every generator rank about every 45 s (in the MAST run) |

### What we learned on Flash-Next RL

- **The RL step is generator time.** Training is 4.6 s of a 46.3 s step, and generators pull weights over RDMA while decoding (\~0.3 s pause), so they stay 98.6% busy. RL throughput is decode throughput.
- **Generators run without tensor parallelism.** A decode step adds one token per sequence, so each layer has little math. With TP 2, the two GPUs spend more time exchanging results and waiting for each other after every layer than computing. Giving each GPU its own sequences instead (DP 4 / TP 1) made the decode step \~15% faster (20.1 vs 23.3 ms on 4 GB300). The trainer keeps TP 2: its 20K-token microbatches give each layer enough math to make the exchange cheap.
- **CUDA graphs must cover mixed prefill + decode steps.** With async rollouts new prompts arrive constantly; FULL graphs for those steps cut them by 91%.
- **Most decode-step savings came from the work around the kernels, not the kernels.** We optimized the following:
  - QSA indexer: 141 small kernels per layer → one compiled region (87% fewer kernels, indexer -81%).
  - MoE router: we implemented a fused softmax top-k router kernel that does the softmax over 512 experts, top-10 pick, renormalization and routing map, instead of running them as separate kernels after the gate GEMM. This cut router time per layer by \~72% (42–51 → 12–14 µs), bitwise identical.
  - Dist-MoE padding mask: CUDA graphs pad each decode step to a fixed batch (e.g. 61 real tokens run as 64 rows), and padding rows must not reach the experts. Two `masked_fill` calls (4 kernels per layer) became one fused kernel, bitwise identical (389 → 102 µs per decode step).
  - vLLM metadata: keeping PLE history in vLLM's KV cache split the model into 73 KV-cache groups, each rebuilding attention metadata on CPU. Instead, we implemented a model-owned buffer which cuts CPU time per step by 62%.
