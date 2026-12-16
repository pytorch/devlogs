---
title: "Fused In-Place Gradient Accumulation in TorchTitan"
date: 2026-12-16
author: "Sanket Purandare (@sanketpurandare), Animesh Jain (@anijain2305), Driss Guessous (@drisspg), Ivan Kobzarev (@IvanKobzarev), Tianyu Liu (@tianyu-l)"
tags: [torchtitan, distributed, autograd, performance, mxfp8, moe, pipeline-parallelism]
---

> **TL;DR** – With gradient accumulation, every microbatch after the first
> runs two GPU kernels per weight: a dW op (usually a matmul) that writes the
> weight gradient to a temporary tensor, and an add that folds it into `.grad`.
> We fused the two so the weight-gradient matmul accumulates directly into the
> existing `.grad` buffer. On DeepSeek-V3 16B across 16 GB300 GPUs this gave
> **4.91% higher median throughput**, a **5.43% shorter captured GPU span**,
> and removed **2,914 standalone accumulation kernels** on pipeline rank 0
> across two replays, with no change in live or peak memory.

To make this work we:

- added scaled accumulating matmul operators (`scaled_addmm` and
  `scaled_addmm_`) to PyTorch for MXFP8;
- wrote a custom autograd backward in TorchTitan that updates `.grad` in place
  and hands it back to autograd without counting it twice;
- pointed DistMoE's grouped expert kernels at the correct gradient buffers; and
- added the same fusion to TorchTitan's compiled backward graphs.

## Background: where the extra kernel comes from

Take a linear layer. The forward pass computes `y = x @ W.T`. In backward,
given `dy` (the gradient of the loss with respect to `y`), the gradient with
respect to the weight is `dy.T @ x`. We call this matmul **WGRAD**. With
gradient accumulation, each microbatch produces its own WGRAD contribution, and
those contributions are summed into `W.grad`.

PyTorch does this summing in the
[`AccumulateGrad`](https://github.com/pytorch/pytorch/blob/main/torch/csrc/autograd/functions/accumulate_grad.h)
node attached to each leaf parameter. Assume the step starts with
`W.grad = None`:

- **First microbatch.** `W.grad` is empty, so `AccumulateGrad` can usually
  attach WGRAD's output as `W.grad` directly, as long as the tensor's layout
  and ownership allow it. There is no extra kernel.
- **Every later microbatch.** `W.grad` already holds the running sum. WGRAD
  writes its result to a new temporary tensor, and `AccumulateGrad` then
  launches a second kernel that adds the temporary into `W.grad` in place.

The gradient buffer itself is already reused, so no new gradient memory is
allocated. The cost is the round trip: one kernel writes the temporary to GPU
memory and a second kernel reads it back. With 32 microbatches per step, that
happens 31 times for every weight.

Autograd also accumulates gradients *within* a single backward pass, when two
branches send gradients to the same node (see
[input buffers](https://github.com/pytorch/pytorch/blob/main/torch/csrc/autograd/input_buffer.cpp)).
That is a separate mechanism. This work only targets accumulation into a leaf
parameter's `.grad` across backward calls.

## The idea: accumulate inside the weight-gradient kernel

Instead of writing the new contribution out and adding it in a second kernel,
WGRAD loads the current gradient, adds the new contribution to it, and writes
the sum back to the same buffer. One kernel does the work of two.

![Figure 1: Unfused vs. fused gradient accumulation](/devlogs/images/distributed/fused_wgrad_accumulate_paths.png)

**Figure 1:** G is the parameter's gradient buffer and ΔWᵢ is the new
contribution. Top: WGRAD writes ΔWᵢ to memory and a separate kernel reads it
back and adds it to G. Bottom: WGRAD adds ΔWᵢ to G before writing its result.
Both paths load and update G; only the top one also writes and rereads ΔWᵢ.

## Handing the updated buffer back to autograd

Fusing the add into the kernel is the easy part. The harder part is that
autograd still expects backward to return a weight gradient, and
`AccumulateGrad` adds whatever we return to `W.grad`.

Here is a concrete example. `W.grad` holds **2** and the new contribution is
**3**. Our kernel updates the buffer in place to **5**. If backward now returns
that buffer, `AccumulateGrad` sees 5 already stored in `W.grad`, receives
another 5 from backward, adds them, and stores **10**. The contribution has
been counted twice.

To control this handoff, we wrote a custom `autograd.Function` backward. After
updating the buffer, it keeps a local reference to it, sets the parameter's
`.grad` to `None`, and returns the buffer. `AccumulateGrad` sees an empty field
and attaches the returned tensor, so the 5 is stored exactly once. Clearing the
field does not free the tensor, because our local reference keeps it alive. As
on the first microbatch, whether autograd can attach it without cloning still
depends on its layout and reference count.

![Figure 2: Clearing .grad before returning the updated buffer avoids double counting](/devlogs/images/distributed/fused_wgrad_autograd_handoff.png)

**Figure 2:** In both paths the kernel has already updated the buffer to 5.
Left: returning it while `W.grad` still points at it makes autograd store 10.
Right: we clear the parameter's field first, so autograd attaches 5 exactly
once.

The weight-gradient part of the custom backward is short. The input and bias
gradients follow their usual paths.

```python
grad = weight.grad
if grad is None:
    return compute_wgrad(...)
accumulate_wgrad_into(grad, ...)
weight.grad = None
return grad
```

**Why not a separate `main_grad` buffer?** We considered accumulating into a
dedicated `main_grad` buffer instead. Backward could then return no weight
gradient at all, but every downstream consumer (gradient reduction, clipping,
zeroing and the optimizer) would need to know about the extra buffer. Keeping
the gradient in `.grad` lets all of them keep using the standard PyTorch
interface unchanged.

## New PyTorch operators for scaled matmuls

For BF16 linears, PyTorch already had what we needed: `addmm` computes
`beta × input + alpha × (A @ B)`, and `addmm_` does the same in place. MXFP8
WGRAD is different. Its inputs are low-precision values with decoding scales,
and they go through `scaled_mm`, which had no accumulating variant. So we added
two operators to PyTorch ([PR](https://github.com/pytorch/pytorch/pull/195409)):

- `scaled_addmm` computes `beta × input + alpha × scaled_mm(A, B)` and returns
  a new tensor.
- `scaled_addmm_` computes the same thing and writes it into `input` in place,
  when the layout and scale recipe support it.

For gradient accumulation, `alpha` and `beta` are both 1. In TorchTitan's MXFP8
linear, the first backward of a step uses `scaled_mm` and every later backward
uses `scaled_addmm_`
([TorchTitan BF16 Linear](https://github.com/pytorch/torchtitan/pull/5250)).

## Numerics: one fewer rounding step

Inside the WGRAD matmul, the tensor cores accumulate products in FP32. The
**epilogue** is the final stage of the kernel, which converts those results and
stores them. That is where we do the accumulation: load the previous gradient,
widen it to FP32 if needed, add the FP32 contribution, and round once to the
buffer's dtype when storing.

![Figure 3: Accumulating in FP32 in the WGRAD epilogue](/devlogs/images/distributed/fused_wgrad_epilogue_rounding.png)

**Figure 3:** Our epilogue adds the new FP32 WGRAD result to the previous
gradient in FP32, then stores the updated gradient in the buffer's dtype.

The unfused path rounds twice: once when WGRAD stores its contribution as BF16,
and again when the add kernel stores the sum. The fused path skips the first
rounding, which can change the result. Near 1.0, neighboring BF16 values are
2⁻⁷ = 0.0078125 apart, so the next value above 1 is 1.0078125 and the midpoint
between them is 1.00390625. Suppose a BF16 buffer holds 1 and the FP32
contribution is about 0.003914:

- **Unfused.** The contribution is first stored as BF16, which rounds it to
  0.00390625. Adding that to 1 lands exactly on the midpoint, and
  round-half-to-even picks 1. The update is lost.
- **Fused.** The sum is formed in FP32 as about 1.003914, slightly above the
  midpoint, so the store rounds up to 1.0078125.

Fusion removes one rounding point, not all of them. A BF16 buffer still rounds
on every store, while an FP32 buffer keeps FP32 precision between backwards. It
also means fused and unfused runs are not bitwise identical.

## DistMoE: getting the expert kernels to accumulate

DistMoE's grouped WGRAD kernels already supported both modes we needed. They
can overwrite the destination (for the first contribution) or accumulate into
it with `output_accum` (for later contributions). We only had to give them the
right gradient buffer for each expert weight: **W13**, which holds the gate and
up projections, and **W2**, which holds the down projection.

Our first pipeline integration fused nothing: every launch stayed in overwrite
mode. We were looking up `.grad` on the prepared local view of each weight, but
under fully sharded data parallelism (FSDP) the gradient field belongs to the
outer parameter. The view returned `None` on every microbatch, so the kernels
treated every contribution as the first one.

To fix it, TorchTitan now passes the outer W13 and W2 parameters to DistMoE.
DistMoE resolves their local gradient storage and checks both destinations
before either kernel writes. Later contributions then run with `output_accum`
enabled, and the buffers are returned through the same autograd handoff
described above
([TorchTitan adapter](https://github.com/pytorch/torchtitan/pull/4541),
[eager integration](https://github.com/pytorch/torchtitan/pull/4542)).

![Figure 4: TorchTitan passes the outer expert parameters so DistMoE can find the gradient buffers](/devlogs/images/distributed/fused_wgrad_distmoe_buffers.png)

**Figure 4:** TorchTitan passes the two outer parameters so DistMoE can find the
full local gradient buffers. The grouped WGRAD kernels overwrite those
destinations on the first contribution and accumulate into them on later ones.

## When the fusion applies

The kernel can only accumulate in place if three conditions hold.

### 1. The full local gradient must survive across backwards

In-place accumulation needs a destination that persists from one backward to
the next. Pipeline parallelism provides this naturally. In the schedule we
tested, each stage ran 32 microbatches before FSDP reduced its gradients: the
first backward filled the buffer and the other 31 accumulated into it. FSDP's
reduce-scatter then combined gradients across data-parallel ranks and left each
rank holding only a shard, so the next step's first WGRAD needs a full local
destination again.

The same rule applies to single-program multiple-data (SPMD) training without
pipelining. With one backward per reduction, each parameter receives one
contribution and there is nothing to fuse. When gradient synchronization is
delayed, several backwards can accumulate into the same buffer as long as the
full local gradient stays available. Here "full local" means the complete
gradient for the weight this rank computes with. Under tensor or expert
parallelism, that weight may already be a slice of the model's weight.

![Figure 5: Gradient buffer lifetime across backwards and FSDP reduce-scatter](/devlogs/images/distributed/fused_wgrad_buffer_lifetime.png)

**Figure 5:** Each B is one backward. The middle and lower rows reuse a full
local gradient buffer across several backwards. FSDP reduce-scatter consumes
that buffer and produces a shard.

### 2. The buffer must have a dtype the kernel can update

Our runs used BF16 gradients with BF16 reduction. Older FSDP code paths could
keep the accumulated gradient in a private buffer when the dtypes differed,
leaving `.grad` empty and giving the kernel nothing to accumulate into. Newer
FSDP exposes the unsharded gradient
([FSDP gradient dtype](https://github.com/pytorch/pytorch/pull/194434)), and the
BF16 Linear tests also exercise an FP32 buffer
([TorchTitan FP32-buffer test](https://github.com/pytorch/torchtitan/pull/5250)).

### 3. Each backward must hand back one coordinated contribution per parameter

A tied weight may be used by several backward nodes, and overlapping kernels can
race on the same buffer. Those cases need coordination before any kernel can
update the buffer in place. Split pipeline schedules that call
`autograd.grad()` receive the requested gradients directly rather than through
`.grad`, so we disable the eager handoff there
([TorchTitan split-backward handling](https://github.com/pytorch/torchtitan/pull/5137)).
The compiled path below covers this case.

## Compiled backward graphs

The eager path reads and clears a Python attribute, which a traced graph cannot
do. When TorchTitan builds a backward graph, we instead pass the stage's
accumulation buffer into the graph as an explicit input. The graph starts out
with a weight-gradient producer followed by an `add_` into that buffer, and we
rewrite the pair into a single in-place operator wherever the producer supports
it:

| Weight-gradient producer | Fused in-place operator |
|--------------------------|-------------------------|
| BF16 matmul (`aten.mm`) | `aten.addmm_` |
| MXFP8 scaled matmul (`aten._scaled_mm`, `aten._scaled_mm_v2`) | `aten._scaled_addmm_` |
| DistMoE block-scaled grouped WGRAD (`dist_moe.block_scaled_backward`) | `dist_moe.block_scaled_backward_accumulate_` |
| DistMoE BF16 grouped WGRAD (`dist_moe.bf16_backward`) | `dist_moe.bf16_backward_accumulate_` |
| Anything else | Unchanged (keeps `add_`) |

See [stage accumulators](https://github.com/pytorch/torchtitan/pull/4768),
[compiler support](https://github.com/pytorch/pytorch/pull/195410) and
[DistMoE graph integration](https://github.com/pytorch/torchtitan/pull/5124).

We reset the stage buffer at the start of each accumulation window and reduce
it after the last contribution. Because the buffer is explicit, split weight
backward also gets a destination it can update. Under CUDA graph replay, the
buffer addresses and the order of updates are fixed at capture time, so replay
simply reruns the recorded kernels without repeating the Python-level decisions
made during capture
([pipeline graph accumulation](https://github.com/pytorch/torchtitan/pull/5208),
[storage views](https://github.com/pytorch/torchtitan/pull/5059),
[ordered accumulation chains](https://github.com/pytorch/torchtitan/pull/5119)).

## Results

### Setup

We trained DeepSeek-V3 16B on 16 GB300 GPUs with 4 pipeline ranks, 2 virtual
stages per rank and 32 microbatches per step. We toggled fusion independently
for dense MXFP8 linears and for DistMoE, and compared each run against a
control with both off.

Throughput is the median over 25 steps. The captured GPU span is averaged over
two profiled replays across the four sampled ranks. Kernel counts come from
pipeline rank 0 over the same two replays.

**Isolating the effect.** Our first DistMoE comparison changed more than
accumulation: the fused run also took a different execution path. We traced
the copies missing from that run to activation-offset packing in the registered
op. For the numbers below, the control and fused runs use the same eager path,
so accumulation is the only difference.

### Throughput and kernel counts

| Fusion enabled for | Median throughput | Accumulation kernels removed (rank 0, 2 replays) |
|--------------------|-------------------|--------------------------------------------------|
| Dense MXFP8 linears only | +3.40% | 2,170 |
| DistMoE only | +1.91% | 744 |
| **Both** | **+4.91%** | **2,914** (8,042 → 5,128) |

With both paths enabled, the captured GPU span fell by **5.43%**. The DistMoE
count is exactly what we predicted: 6 routed layers × 2 expert weight groups ×
31 later microbatches × 2 replays = 744. WGRAD and communication kernel counts
did not change, so the only kernels removed were the standalone accumulations.

![Figure 6: Throughput, GPU span and kernel-count changes for each configuration](/devlogs/images/distributed/fused_wgrad_ablation_results.png)

**Figure 6:** Top: each run compared with the control. Bottom: standalone
accumulation kernels removed on pipeline rank 0 across two profiled replays.

### Why the gain is smaller than the work removed

For DistMoE, the accumulating epilogue added about 4–4.5 ms per replay while
removing 22–26 ms of standalone accumulation kernels. Some of those kernels
overlapped with other work, so only part of the saving shows up in step time.

### Memory

Measured live and peak memory were unchanged. The peak is set by persistent
gradients, prepared weights and CUDA graph pools, none of which this change
affects.

## References

**PyTorch**

- [`scaled_addmm` and `scaled_addmm_`](https://github.com/pytorch/pytorch/pull/195409)
- [Compiler support for fused accumulation](https://github.com/pytorch/pytorch/pull/195410)
- [FSDP unsharded gradient dtype](https://github.com/pytorch/pytorch/pull/194434)

**TorchTitan**

- [BF16 Linear, including FP32-buffer test](https://github.com/pytorch/torchtitan/pull/5250)
- [DistMoE adapter](https://github.com/pytorch/torchtitan/pull/4541) and [eager integration](https://github.com/pytorch/torchtitan/pull/4542)
- [Split-backward handling](https://github.com/pytorch/torchtitan/pull/5137)
- [Stage accumulators](https://github.com/pytorch/torchtitan/pull/4768), [pipeline graph accumulation](https://github.com/pytorch/torchtitan/pull/5208), [storage views](https://github.com/pytorch/torchtitan/pull/5059) and [ordered accumulation chains](https://github.com/pytorch/torchtitan/pull/5119)
- [DistMoE graph integration](https://github.com/pytorch/torchtitan/pull/5124)
