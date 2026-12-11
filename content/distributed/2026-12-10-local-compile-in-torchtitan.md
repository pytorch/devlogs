---
title: "Local Compile in TorchTitan"
date: 2026-12-10
author: "Jessica Zhong (@acisseJZhong), Felipe Mello (@felipemello1), Sherlock Huang (@SherlockNoMad), Driss Guessous (@drisspg), Animesh Jain (@anijain2305), Sanket Purandare (@sanketpurandare)"
tags: [torchtitan, distributed, compiler, inductor, performance]
---

## TL;DR

While GEMMs and attention dominate the FLOPs of a modern LLM training step, a surprisingly large slice of its time goes to everything else: norms, RoPE, gates, MoE router math, loss, residual adds, casts and concats. In TorchTitan, by default, we wrap these ops in small, named **local compile regions** and let TorchInductor generate the fused kernels while the rest of the model stays eager. This adapts to training shapes and hardware with less custom kernel code to maintain.

- **End-to-end speedup:** on 8× H100, default regions raise training throughput over eager by **20.6%** (Qwen3.5-35B-A3B) and **23.9%** (Qwen3.5-27B) with no extra memory.
- **Where Inductor matches or beats custom kernels:** simple memory-bound ops like norms. Gated RMSNorm is **1.02–2.41×** faster than our old Triton kernel, and OffsetRMSNorm is **1.27×** faster on average across 27 shapes, letting us remove its Triton custom kernel.
- **Where custom kernels still win (and when to fix Inductor instead):** structural gaps like data-dependent skipping or fusing work across GEMM boundaries still favor custom kernels. Single-op compiler gaps like small-k `torch.topk`, by contrast, can be fixed directly in Inductor so stock PyTorch beats hand-written Triton.

## The fusion problem

GEMMs and attention already run in heavily tuned kernels. The ops between them, however, are **memory-bound**: their runtime is set by how many bytes they move to and from High Bandwidth Memory (HBM), not by how many FLOPs they perform.

- **Eager mode:** each op launches its own kernel, writes the full intermediate activation to HBM, and leaves the next op to read it right back. For a 3-op chain like RMSNorm → gate → cast, that means **three full HBM round trips** (roughly 3× the memory traffic on a memory-bound path).
- **Fused kernel:** reads the inputs from HBM **once**, keeps intermediates on chip, and writes only the final output back to HBM.

![Eager mode vs. fused kernel HBM traffic for RMSNorm -> gate -> cast](/devlogs/images/distributed/local_compile_fusion_diagram.png)

## What is local compile?

A local compile region is a small, named function inside the model compiled on its own with the normal `torch.compile` stack: Dynamo traces the function into one FX graph, AOTAutograd derives its backward graph, and Inductor generates fused Triton kernels for both the forward and the backward. Everything outside enabled regions stays eager.

### How we got here: from whole-model to local compile

Before settling on function-scoped regions, TorchTitan tried compiling at coarser boundaries:

- **Whole-model compile ([#14](https://github.com/pytorch/torchtitan/pull/14)).** Early TorchTitan compiled the entire model end to end, which led to long compile times, frequent graph breaks from FSDP hooks, and hard-to-debug boundary issues under 2D parallelism (TP + SP).
- **Per-`TransformerBlock` compile ([#268](https://github.com/pytorch/torchtitan/pull/268)).** Compiling each `TransformerBlock` avoided top-level FSDP and embedding boundaries and fit pipeline parallelism, while keeping most fusion inside decoder layers. Over time, however, block-level boundaries still proved too coarse: they conflicted with components inside the layer (FlexAttention, FA4, Dist-MoE, custom kernels, and `torch_remat`'s [saved-tensor hooks](https://github.com/pytorch/torchtitan/blob/a9bf323378ab69750a503a2f6eae752f4d85e000/torchtitan/distributed/ACTIVATION_REMAT.md#L112-L124) for CPU offloading), introduced compiler side effects such as node reordering across the block that may or may not be desirable, and turned any graph break or recompile into a layer-wide issue.
- **Function-scoped `local_compile` regions ([#4895](https://github.com/pytorch/torchtitan/pull/4895), [#4894](https://github.com/pytorch/torchtitan/pull/4894)).** Local compile makes compilation an explicit, user-driven choice: rather than passing the entire layer to the compiler, we compile only the non-GEMM functions where we expect clear fusion gains. This leaves distributed hooks, `torch_remat`, Dist-MoE, and attention backends untouched, isolates recompiles to one function, and lets each region set its own compile options (`recompile_limit`, `dynamic`, or Inductor flags). Smaller graphs also cut cold-start compile time (for example, a Qwen3.5-4B engine starts in 42 s vs. 109 s with vLLM's compile).

## Using local compile in TorchTitan

### Declaring and enabling a region

The mechanism lives in [`torchtitan/distributed/local_compile.py`](https://github.com/pytorch/torchtitan/blob/a9bf323378ab69750a503a2f6eae752f4d85e000/torchtitan/distributed/local_compile.py#L105). A region is an ordinary PyTorch function with a decorator:

```python
@local_compile("gated_rmsnorm", batch_invariant=False)
def forward(self, input, gate):
    input_dtype = input.dtype
    normalized = F.rms_norm(
        input.float(), (input.shape[-1],), self.weight.float(), self.eps
    )
    return (normalized * self.activation_fn(gate.float())).to(input_dtype)
```

Which ops are worth compiling depends on the model, so each model config lists the regions it turns on. For example, [Qwen3.5](https://github.com/pytorch/torchtitan/blob/a9bf323378ab69750a503a2f6eae752f4d85e000/torchtitan/models/qwen3_5/model.py#L317) enables these regions by default:

```python
local_compile: LocalCompileConfig = field(
    default_factory=lambda: LocalCompileConfig(
        regions=[
            "loss", "fused_binary_activation", "gated_rmsnorm",
            "gdn_split_in_proj", "offset_rmsnorm", "partial_rope",
            "shared_expert_gate", "fp32_to_bf16_split",
            "attn_output_gate", "gdn_gate",
        ]
    )
)
```

To automate finding slow non-GEMM ops, choosing region boundaries, and verifying numerics on a new model, TorchTitan also includes the [`local_compile_perf`](https://github.com/pytorch/torchtitan/blob/main/.claude/skills/local_compile_perf/SKILL.md) agent skill.

### Design choices

- **Eager is the reference.** The decorated function is ordinary PyTorch, and with the region off the same code runs eager.
- **`fullgraph=True` is mandatory.** A region is one complete graph. A graph break is an error, not a silent slowdown. Other `torch.compile` arguments, such as Inductor `options`, `dynamic` or `recompile_limit`, are passed through per region.
- **`batch_invariant` is declared per region.** In batch-invariant mode (used for RL bitwise parity) a region that cannot guarantee batch invariance refuses to run instead of quietly changing numerics.
- **The backend is pluggable.** [`LocalCompileConfig._compile`](https://github.com/pytorch/torchtitan/blob/a9bf323378ab69750a503a2f6eae752f4d85e000/torchtitan/distributed/local_compile.py#L77) is a hook, so out-of-tree device backends can replace Inductor without touching model code.

## End-to-end results: regions on vs. off

To measure the real effect, we trained two Qwen3.5 models on one node of 8× H100, changing only `model.local_compile.regions`: the model's default list ("on") or an empty list ("off").

![Training throughput on 8x H100 with local compile regions off vs. on](/devlogs/images/distributed/local_compile_throughput_8xh100.png)

The profiles below show where the speedup comes from: non-GEMM ops drop from 937 to 641 ms/step on the MoE model (where they outweigh GEMMs) and from 1,669 to 723 ms on the dense model, while GEMM and attention times stay flat.

![GPU kernel time breakdown per training step on 8x H100](/devlogs/images/distributed/local_compile_profile_8xh100.png)

Compute kernel time on rank 0 for one training step (step 15), same setup as above. Communication kernels are not shown.

### Which regions matter?

To see where the speedup comes from, we turned on one region at a time and compared each run with the all-off baseline (steps 11–30). A few regions drive most of the gain: `offset_rmsnorm` leads (+9.4% MoE, +11.8% dense), followed by `gated_rmsnorm`, `fused_binary_activation` (SwiGLU), and `loss` on MoE (~3–4% each).

![Throughput gain with one local compile region enabled at a time](/devlogs/images/distributed/local_compile_per_region_8xh100.png)

## Local compile vs. custom kernels: two examples

The table compares the two approaches in general. The two examples below show both sides in practice: RMSNorm, where local compile matches or beats our hand-written Triton kernels out of the box, and small-k `torch.topk` in MoE routers, where a missing compiler lowering initially held Inductor back until we fixed it upstream.

| Dimension | Local compile | Custom kernel (Triton / CuTeDSL / CUDA) |
| --- | --- | --- |
| **Peak performance** | Limited to what Inductor can fuse | Supports data-dependent skipping and cross-GEMM fusion |
| **Shape & hardware portability** | Auto-tunes across shapes, GPUs, and backends (CUDA, ROCm) | Tuned for specific shapes, architectures, and platforms |
| **Development & maintenance** | PyTorch function + decorator; stays in sync with model code | Fwd/bwd kernels, `autograd.Function`, tests; updated by hand |
| **System composability** | Native remat, SPMD, CUDA graphs | Often needs kernel-specific integration |
| **Numerics** | Same math as eager (last-bit diff on sums) | Hand-verified against a reference |

### Example 1: RMSNorm: local compile matches or beats hand-written Triton

[`GatedRMSNorm`](https://github.com/pytorch/torchtitan/blob/a9bf323378ab69750a503a2f6eae752f4d85e000/torchtitan/models/common/norm.py#L35) (shown earlier) and [`OffsetRMSNorm`](https://github.com/pytorch/torchtitan/blob/a9bf323378ab69750a503a2f6eae752f4d85e000/torchtitan/models/qwen3_5/model.py#L84) combine an FP32 row reduction with pointwise ops and casts, launching multiple kernels per call in eager mode.

![Eager mode vs. fused kernel HBM traffic for RMSNorm -> gate -> cast](/devlogs/images/distributed/local_compile_fusion_diagram.png)

#### Result

Representative forward + backward shapes on one H100, against the hand-written Triton kernels we had before ([`kimi_rmsnorm_gated.py`](https://github.com/pytorch/torchtitan/blob/638dbed2b893f7170025b8c81ebed55753a84dff/torchtitan/overrides/kimi_rmsnorm_gated.py#L49) in [#4894](https://github.com/pytorch/torchtitan/pull/4894) for gated RMSNorm, [`offset_rmsnorm.py`](https://github.com/pytorch/torchtitan/blob/ef9c4ba24049490844650e01a51b20ec29f02e7d/torchtitan/overrides/offset_rmsnorm.py#L51) in [#4928](https://github.com/pytorch/torchtitan/pull/4928) for OffsetRMSNorm). A speedup above 1.0× means local compile is faster.

| Op and shape | Eager | Hand-written Triton | Local compile | Local compile vs. Triton |
| --- | --- | --- | --- | --- |
| Gated RMSNorm [8192, 12, 128] | 825 µs | 249 µs | 223 µs | **1.12×** |
| Gated RMSNorm [4096, 96, 128] | 3,089 µs | 972 µs | 406 µs | **2.39×** |
| Gated RMSNorm [16384, 96, 128] | 12,100 µs | fails to compile | 1,553 µs | n/a |
| OffsetRMSNorm [16384, 12, 256] | 3,654 µs | 474 µs | 252 µs | **1.88×** |
| OffsetRMSNorm [8192, 4096] | 2,430 µs | 237 µs | 204 µs | **1.16×** |
| OffsetRMSNorm [8192, 8192] | 4,694 µs | 452 µs | 493 µs | 0.92× |

#### Why local compile wins here

- **It is the kind of kernel Inductor writes well.** A row reduction with pointwise ops before and after it, memory-bound, with no data-dependent control flow. Inductor fuses all of it into one forward kernel and generates the backward, weight-gradient reduction included.
- **It re-tunes for every shape.** Inductor picks block sizes and reduction strategies per shape, whereas hand-written kernels tuned for a few shapes fall behind elsewhere.
- **Across all tested shapes:** compiled gated RMSNorm beats Triton by 1.02–2.41× (and runs on the five largest shapes where Triton fails to compile); compiled OffsetRMSNorm wins on 23 of 27 shapes (1.27× faster on average), losing by 4–8% only on the four widest 8K-token shapes.

### Example 2: When compile doesn’t work out of the box

While searching TorchTitan for local compile opportunities, we ran into an interesting case: `torch.topk` in our MoE routers. Initially, Inductor had no fused CUDA lowering for small-k `topk`, so it fell back to an unfused ATen implementation.

In cases like this, simply adding `@local_compile` is not enough. We first worked around the gap in [model code](https://github.com/pytorch/torchtitan/pull/5343), rewriting `topk` in Python as `k` rounds of `argmax` and masking. That fused the forward pass, but differentiating through `k` masking rounds fractured the backward pass, leaving it slower than our [hand-written Triton router](https://github.com/pytorch/torchtitan/pull/6445).

We then fixed the gap directly in [Inductor](https://github.com/pytorch/pytorch/pull/200740), lowering small-k `torch.topk` (`n <= 1024, k <= 16`) into fused Triton. That let us drop the Python workaround and compile stock `torch.topk` directly, beating our old workaround by **2.3×–3.1×**, eager by **5.6×–5.8×**, and the hand-written Triton kernel by **1.25×–1.54×** in training.

![Small-k torch.topk MoE router latency: eager vs. Python argmax workaround vs. hand-written Triton vs. compiled stock torch.topk](/devlogs/images/distributed/local_compile_topk_benchmark.png)

**Numerics.** [`topk_small_k`](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/decomposition.py#L174-L245) maps floats to the same order-preserving `int32` keys as ATen's radix-select `topk` and gathers from the original input, so values are bitwise identical to eager (including `NaN`, `-inf`, and `+0 > -0`) and indices break ties deterministically to the lowest index.

In summary:

- Some ops are not fused by Inductor out of the box.
- A short Python rewrite can sometimes work around a missing lowering.
- When a rewrite falls short, teams can still write and maintain a custom kernel.
- Fixing the gap directly in Inductor can beat custom kernels and unlock the speedup for all PyTorch users.

## Closing thoughts

Local compile changed our default in TorchTitan. Rather than compiling whole blocks or reaching straight for a custom kernel, we make compilation an explicit, user-driven choice: wrap the slow, memory-bound non-GEMM functions in smaller regions and let Inductor fuse and tune them across shapes and hardware while leaving distributed hooks, remat, and attention backends untouched.

Custom kernels are still essential where Inductor hits structural limits, such as data-dependent skipping or fusing work across GEMM boundaries. Starting with local compile simply narrows hand-written kernels to the places where they clearly pay off, while keeping everything else portable and easy to maintain.

To try this on your own model, start with one region around your slowest non-GEMM op, or point an agent at the [`local_compile_perf`](https://github.com/pytorch/torchtitan/blob/main/.claude/skills/local_compile_perf/SKILL.md) skill.
