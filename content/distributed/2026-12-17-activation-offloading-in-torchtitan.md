---
title: "Activation Offloading in TorchTitan"
date: 2026-12-17
author: "Animesh Jain (@anijain2305), Tianyu Liu (@tianyu-l)"
tags: [torchtitan, distributed, activation-offloading, remat, memory, fsdp, performance]
---

> **TL;DR** – TorchTitan can now offload the activations that `torch_remat` stashes for backward to pinned CPU memory, and bring them back just before backward needs them. Offloading is part of the remat policy: for every region remat keeps, you choose GPU or CPU. On TorchTitan's 64-GPU Muse Spark 816B benchmark recipe with 32K tokens per GPU, **remat + offload is the only policy that fits**. Every remat-only policy runs out of memory, even full remat. At 16K tokens per GPU, where remat-only policies do fit, they are **3.9–6.7% slower on GB300 and 4.5–5.9% slower on Vera Rubin**, and remat + offload uses **10.5–15.7% less GPU memory**. Offloading is also one of the optimizations behind the 4× speedup of this workload on Vera Rubin NVL72 reported in [this PyTorch blog post](https://pytorch.org/blog/meta-and-nvidia-accelerate-a-muse-spark-open-pretraining-workload-4x-on-vera-rubin-nvl72-with-torchtitan/). Getting there was mostly about timing: when to free, when to reload, and whose copy goes first.

The [`torch_remat` post](https://docs.pytorch.org/devlogs/distributed/2026-11-19-torch-remat-in-torchtitan/) ended with a teaser: we were also exploring activation offloading. This is that post.

Activation checkpointing trades compute for memory. Drop a tensor during forward, then recompute it when backward needs it. Offloading makes a different trade. Keep the tensor, but park it in CPU memory while it sits idle between forward and backward. You pay with bandwidth on the CPU–GPU link instead of FLOPs. If the copies overlap with compute, the memory is almost free.

Why did we need it? Until now, remat was the only way to trade time for activation memory in TorchTitan's default (eager) trainer. If a model did not fit, the answer was to recompute more. Sometimes that is not enough. TorchTitan's 64-GPU Muse Spark 816B benchmark recipe, at 32K tokens per GPU, runs out of memory even with full remat, because full remat still has to stash every layer's input. Offloading parks those layer inputs in host memory, and the model fits in HBM.

The post is organized as follows:

* Background - Save, Recompute, or Offload?
* Offloading Is Part of the Remat Policy
* The Free Point and the Reload Trigger
* The Last Block
* Playing Nicely with FSDP2
* Bandwidth, NUMA and Pinned Memory
* CUDA Graphs
* Results
* Storing Activations in FP8
* Closing Thoughts

## Background - Save, Recompute, or Offload?

First, a quick recap. The remat post introduced the word **stash** for a tensor that autograd keeps alive for backward. Every stashed tensor has three possible homes:

* **Keep it on the GPU.** This costs HBM.
* **Recompute it.** This costs FLOPs during backward. This is what remat does.
* **Offload it.** Copy it to CPU memory after forward produces it, and copy it back before backward reads it. This costs bandwidth on the CPU–GPU link, plus CPU memory.

The three compose. Remat decides what to recompute, and offloading decides where the rest lives.

The figure below reuses the four-layer example from the remat post. The top chart is the baseline, with no recomputation and no offloading: each block's stash stays on the GPU until its backward, so GPU memory grows through the forward pass and peaks where forward turns into backward. In the bottom chart, each block's stash is copied to the CPU as the block produces it, and dropped from the GPU once the next block's forward finishes. In backward, it is copied back one block before it is needed. At any moment, at most two blocks' offloaded tensors are on the GPU, however deep the model is.

![Memory timeline without and with offloading](/devlogs/images/distributed/activation_offload_memory_timeline.png)

**Figure 1.** GPU and pinned CPU memory over one step for a four-layer model. With offloading, a block's stash lives on the CPU between its forward and its backward, so GPU memory stays at about two blocks' worth. The last block, L4, stays on the GPU (see The Last Block).

The catch is that copies are only free when they hide behind compute. A copy that is still running when the GPU needs its memory back, or when backward needs the tensor, stalls training. Most of this post is about where to start each copy and where to wait for it.

## Offloading Is Part of the Remat Policy

The offloader works through **saved-tensor hooks**: `pack` runs when autograd stashes a tensor for backward, and `unpack` runs when backward reads it. Instead of PyTorch's generic hooks, it uses `torch_remat.saved_tensors_hooks`. These tell the offloader, for each tensor, *why* remat keeps it and *which region* keeps it. There are three reasons:

* **The block input** (`CHECKPOINT_INPUT`). This is where the backward replay starts.
* **A save region's output** (`SAVE_OUTPUT`). The replay reuses it instead of rerunning the region.
* **Tensors a save region's ops keep for their own gradient** (`BACKWARD`).

Anything remat recomputes is never packed, so there is nothing to offload there. That gives a natural way to configure offloading: as part of the remat policy itself.

```python
config.activation_remat = DefaultActivationRematConfig(
    offload_block_input=True,         # each block's input goes to CPU
    offload_regions=["attention.*"],  # and everything the attention regions retain
)
```

![What remat keeps for one block, and which of it goes to CPU under the policy above](/devlogs/images/distributed/activation_offload_what_is_offloaded.png)

**Figure 2.** For a dense model, `DefaultActivationRematConfig` saves every region, so only the code outside regions (the norms and SwiGLU) is recomputed. With `offload_block_input=True` and `offload_regions=["attention.*"]`, the block input and everything the attention regions keep go to CPU, while the feed-forward regions stay on the GPU.

`offload_regions` takes glob patterns over save-region names, and `["*"]` selects everything the save regions retain. Both fields can also be set per block through `block_overrides`, which we will use below.

So the remat policy is now the one place that decides, region by region, whether a tensor is recomputed, kept on the GPU, or sent to the CPU. If you want offloading *instead of* recomputing, set `save_regions=["*"]` and offload what you like. Then only the cheap code outside any region is recomputed. Offloading uses the same granularity as remat: one transformer block per **offload group**.

A few things are never offloaded, whatever the config says:

* **Parameters**, including the inner tensors of subclass parameters such as FSDP2's unsharded MXFP8 weights. The module holds them anyway, so copying them frees nothing, and under FSDP2 the copy would race with resharding.
* **Storages shared with the model part's input.** The caller, for example a pipeline stage, holds them.
* **Storages under 1 MiB**, such as routing metadata and loss scalars. Moving them saves nothing measurable.

Two smaller details keep this correct. First, offloading works per storage, not per tensor. If several saves are views of one storage (for example q, k and v as slices of a fused QKV output), the storage is copied once, and each save is rebuilt as a view of the reloaded copy. Second, autograd normally checks that a stashed tensor was not modified in place between forward and backward, but it skips that check when saved-tensor hooks pack the tensor. So the offloader records each tensor's version at `pack` and repeats autograd's check at `unpack`.

## The Free Point and the Reload Trigger

Queuing a copy saves no memory. Dropping the GPU copy does, and that is only safe once the copy has finished. In backward, the tensor must be back before anything reads it. So everything turns on two moments:

* The **free point**, where the compute stream waits for a group's GPU-to-CPU copies and then drops the GPU copies. A later free point gives the copies more time, but holds the memory longer.
* The **reload trigger**, which starts a group's CPU-to-GPU copies ahead of use. An earlier trigger gives the copies more time, but brings the memory back sooner.

![Forward and backward timelines of offloading and reloading block i](/devlogs/images/distributed/activation_offload_free_point_reload_trigger.png)

**Figure 3.** Top: block *i*'s copies run on a separate offload stream, overlapping block *i*+1's forward. Block *i*'s GPU copies are dropped at the free point, when block *i*+1 returns. Bottom: when block *i*+1's output gradient is ready, the reload trigger starts block *i*'s copies on a reload stream, overlapping block *i*+1's backward. Block *i*'s replay waits only on the copies it reads.

In forward, `pack` queues each selected tensor's copy on the offload stream as soon as block *i* stashes it. When block *i*+1 returns, group *i*'s free point runs. That gives group *i*'s copies all of block *i*+1's forward to finish, and it is why at most two groups are on the GPU at once.

In backward, the reload trigger fires when block *i*+1's output gradient is ready, one block before block *i* needs its tensors. The copies overlap block *i*+1's backward, which takes roughly twice as long as its forward, and longer still with the remat replay. So a volume that does not stall the forward rarely stalls the backward.

Two design choices keep the GPU busy. All waits are GPU-side events between streams, so the CPU never blocks and keeps queuing kernels ahead of the GPU. And there is one stream per direction. The link is full duplex, so one microbatch's offloads can run while another's reloads do, and a reload never waits behind a pending offload.

The copies themselves run on the GPU's copy engines, not its SMs. Each storage is copied as one flat block of bytes between GPU memory and a pinned host buffer, which becomes a plain `cudaMemcpyAsync`. So offloading takes no SMs away from compute. It costs link bandwidth and a little HBM bandwidth. The one exception is FP8 storage (below): its quantize and dequantize steps are kernels on the SMs, but its transfer still goes through the copy engines.

## The Last Block

The timing above needs a block of compute between a group's copy and its free point, and between its reload trigger and its use. The last block has only the loss in between, so offloading it would stall compute twice. Keep it on the GPU with a block override, `BlockRematOverride(blocks=[last_block], offload_block_input=False, offload_regions=[])`, as the `llama3_8b_activation_offload` recipe does.

Pipeline parallelism needs more work. Every stage has a last block, and offloading those needs the pipeline schedule to drive the stage boundary, the way it already drives FSDP's unshard and reshard. That is a [draft PR](https://github.com/pytorch/torchtitan/pull/6022).

## Playing Nicely with FSDP2

If the design looks familiar, that's because I borrowed FSDP2's structure: hooks on each block, one stream per transfer direction, event waits between streams, and a backward prefetch one block ahead, triggered by a hook on the block's output gradient. So why not build offloading into FSDP2? Because offloading has to understand `torch_remat`: what is saved versus recomputed, the save-region names, and whether a replay is running. Those concepts do not belong in PyTorch's FSDP2.

Sharing hooks with FSDP2 does mean the order of operations matters.

**Hook order in backward.** When a block's output gradient is ready, two hooks fire. FSDP2's pre-backward copies out the block's gathered weights, and the reload trigger starts reloading the previous block's activations. FSDP2's copy-out starts with a tiny CPU-to-GPU copy of a few KB of kernel metadata. This lesson comes from Andrew Gu's early offloading prototype on H100 ([pytorch/torchtitan#467](https://github.com/pytorch/torchtitan/pull/467)), where the reload was issued first. That tiny copy queued behind the whole reload in the copy engine, stalling a block that did not even read the reloaded activations, and throughput dropped by about 25%.

![Hook order at the start of a block's backward](/devlogs/images/distributed/activation_offload_fsdp_hook_order.png)

**Figure 4.** FSDP2's pre-backward is a tensor hook on the block's output; the reload trigger is a pre-hook on the same output's autograd node. Autograd runs a node's tensor hooks before its node pre-hooks, so FSDP2's copy-out is always queued first, and the reload, which waits on the compute stream, starts after its metadata copy.

The fix uses an ordering guarantee in autograd. FSDP2 registers its pre-backward as a *tensor hook* on the block's output. The offloader registers its reload trigger as a *pre-hook on that output's autograd node*. Autograd runs every tensor hook of a node before any of its node pre-hooks, so the reload is always issued after FSDP2's pre-backward, whether offloading was applied before or after `fully_shard`. A plain tensor hook would not have worked, because tensor hooks fire in registration order. GB300's copy engines did not serialize these copies in our measurements, but the ordering holds on any hardware.

**FSDP2 CPU parameter offload.** FSDP2 can also keep parameter shards in CPU memory (`CPUOffloadPolicy`), and that traffic shares the same link. In block *i*'s backward, FSDP2 copies block *i*–1's parameter shards to the GPU while the offloader reloads block *i*–1's activations, in the same direction. Left alone, the two copies are not ordered, so they share bandwidth and finish together.

![Sharing the link versus loading parameters first](/devlogs/images/distributed/activation_offload_fsdp_cpu_offload_order.png)

**Figure 5.** The parameters still need an all-gather after their copy; the activations need nothing more. Loading parameters first lets the all-gather overlap the activation reload, which saves up to min(all-gather time, *A*/BW), where *A* is the activation bytes and BW the link bandwidth.

If the two copies do not fit inside block *i*'s backward, sharing is the worst order: both finish after (*P* + *A*)/BW, and only then can the all-gather start. So each reload also waits on FSDP2's `all_gather_copy_in_stream`. I added [`FSDPModule.get_all_gather_copy_in_stream`](https://github.com/pytorch/pytorch/pull/205180) to PyTorch to expose that stream.

## Bandwidth, NUMA and Pinned Memory

Offloading is paid for in bandwidth, so it helps to know how much there is. On both GB300 and Vera Rubin, each CPU (Grace or Vera) is attached to two GPUs over NVLink-C2C.

![CPU-GPU copy bandwidth on GB300 and Vera Rubin, local and remote NUMA](/devlogs/images/distributed/activation_offload_numa_bandwidth.png)

**Figure 6.** 1 GiB pinned copies on idle hosts, same script on both. Vera Rubin roughly doubles every local case. With the pinned memory on the other CPU (remote), a copy runs at about 0.6× the local bandwidth on GB300 and about 0.1× on Vera Rubin.

Each GPU's link is fast on its own, but all host traffic of one CPU, from either GPU and in either direction, shares one budget: about 350 GB/s on Grace and 750–850 GB/s on Vera. Anything else that touches that CPU's memory, such as a CPU optimizer step, data loading or FSDP2 CPU parameter offload, draws on the same budget.

A useful rule of thumb: a block's offloads stay hidden when copying its offloaded bytes takes no longer than the next block's forward. Without pipeline parallelism, offloads and reloads get about 180 GB/s per GPU on GB300 and about 370 GB/s on Vera Rubin. Under pipeline parallelism, one microbatch's offloads overlap another's reloads, and each gets about 85 GB/s on GB300 and about 210 GB/s on Vera Rubin. So Vera Rubin can hide roughly twice as many offloaded bytes per block.

**NUMA binding.** Without binding, a rank's pinned memory lands on whichever NUMA node the allocating thread happened to run on. On the wrong node, it silently loses 40% of its bandwidth on GB300 and 90% on Vera Rubin. TorchTitan's `TrainingEngine` now binds each process to its GPU's NUMA node before anything allocates pinned memory ([#5991](https://github.com/pytorch/torchtitan/pull/5991)).

**Why pinned memory at all?** So the copies do not block the CPU. A `non_blocking` copy from pageable memory still returns only after the data has moved, so the CPU stops queuing kernels for the length of every copy. From pinned memory, the call returns right away, and the CPU stays ahead of the GPU.

## CUDA Graphs

TorchTitan captures the whole training step in a CUDA graph by default, so offloading has to be capturable. The hooks run once, during capture, and the copies, free points and reload triggers then replay unchanged. Every cross-stream dependency is an event wait, and every GPU buffer is allocated on the compute stream, so all of it can be captured.

Pinned memory needed one more piece. PyTorch's caching host allocator never reuses a block allocated during capture, so allocating a pinned buffer per copy would make every captured microbatch hold fresh pinned memory for the life of the process. Instead, each offloader keeps its own **pinned buffer pool**:

1. An offload takes a free buffer of the storage's size rounded up to a power of two, or allocates one. Rounding lets storages whose size changes every step, such as the tokens routed to an expert-parallel rank, share buffers.
2. When a reload's copy is queued, its buffer returns to the pool together with the copy's completion event.
3. The next offload into that buffer waits on that event, so reuse is ordered on the GPU.

The pool grows to the largest amount offloaded but not yet reloaded at any time: one microbatch's worth with gradient accumulation, times the microbatches in flight under PP. One caveat: reuse inside a graph is correct only if the graph contains both the offload and the reload of every transfer, since replay reuses the host addresses recorded at capture. Both of TorchTitan's graph modes (the whole step, or one microbatch group per graph) satisfy this. Separate forward and backward graphs with several microbatches in flight would not, and that is not enforced yet.

## Results

**Numerics.** Offloading moves tensors and copies them back unchanged, so it does not change numerics. On debug-size models, loss and gradient norm are bitwise identical with and without offloading across Llama 3 (including PP schedules and CUDA graphs), DeepSeek-V3 with Dist-MoE, LoRA and expert parallelism, and Muse Spark with TP, EP and LoRA.

**Muse Spark 816B on 64 GPUs.** The real test for offloading is a model that barely fits. We used TorchTitan's 64-GPU Muse Spark 816B CP1 MXFP8 benchmark recipe (FSDP 64, EP 64, one sequence per GPU) and ran it under FakePG on one GPU, on both GB300 and Vera Rubin. FakePG runs the full per-GPU computation of the 64-GPU job without real communication, while the offload copies still cross the real CPU–GPU link. The recipe saves the attention regions and the MoE projections, offloads them along with every block's input, and keeps the last block on the GPU. We compared it against four remat-only policies that change only the remat config:

* **Same saves, no offload.** Keep everything the recipe saves on the GPU.
* **Base saves.** Keep only the recipe's base saves (inner attention and the Dist-MoE region) on the GPU, and recompute the other attention regions and the MoE projections.
* **Dist-MoE saves.** Keep only the Dist-MoE region, and recompute all of attention.
* **Full remat.** Save no regions.

**At 32K tokens per GPU, only remat + offload fits.** With all 62 layers, the recipe peaks at 262 GiB of GB300's 276.6 GiB. Every other policy runs out of memory in the first step, on both machines, even full remat. Why doesn't recomputing everything help? Because of the block inputs. Block-level remat always stashes each block's input, since that is where the backward replay starts. So 62 × 512 MiB, about 31 GiB, stays on the GPU no matter what the policy recomputes. Only offloading can move it.

**At 16K tokens per GPU, offloading is both faster and smaller.** With one 16K sequence per GPU, and nothing else changed, the remat-only policies fit, so we can measure what offloading saves:

| Policy | GB300 step time | Vera Rubin step time | Peak memory | Saved by offload |
| --- | --- | --- | --- | --- |
| **Remat + offload (recipe)** | **3.01 s** | **1.73 s** | **228.3 GiB** | – |
| Same saves, no offload | out of memory | out of memory | – | – |
| Base saves | 3.12 s (+3.9%) | 1.81 s (+4.5%) | 270.8 GiB | 42.5 GiB (15.7%) |
| Dist-MoE saves | 3.20 s (+6.5%) | 1.84 s (+5.9%) | 255.0 GiB | 26.8 GiB (10.5%) |
| Full remat | 3.21 s (+6.7%) | 1.84 s (+5.8%) | 255.0 GiB | 26.8 GiB (10.5%) |

Every remat-only policy is slower and uses more memory than remat + offload. The closest one, base saves, recomputes what the recipe offloads (except inner attention, which it keeps on the GPU). It is 116 ms per step slower on GB300 and 78 ms slower on Vera Rubin, and it needs 42.5 GiB more memory, which puts it at 274.5 GiB of GB300's 276.6 GiB as seen by the driver. Keeping the recipe's saves on the GPU without offloading still runs out of memory. Peak memory is the same on both machines. Vera Rubin runs about 1.7× faster, so recompute costs fewer milliseconds there, but the ranking does not change.

These FakePG runs isolate what offloading does on one GPU. For the full 64-GPU results of this workload on Vera Rubin NVL72, with real communication and activation offloading among the optimizations, see the PyTorch blog post [Meta and NVIDIA Accelerate a Muse Spark Open Pretraining Workload 4× on Vera Rubin NVL72 with TorchTitan](https://pytorch.org/blog/meta-and-nvidia-accelerate-a-muse-spark-open-pretraining-workload-4x-on-vera-rubin-nvl72-with-torchtitan/).

![Muse Spark 816B benchmark: remat only versus remat plus offload at 32K and 16K tokens per GPU](/devlogs/images/distributed/activation_offload_muse_spark_benchmark.png)

**Figure 7.** TorchTitan's Muse Spark 816B CP1 MXFP8 benchmark recipe, all 62 layers, under FakePG on one GPU (logical 64 GPUs), steps 11–30. Left: at 32K tokens per GPU, only remat + offload fits. Middle and right: at 16K, every remat-only policy that fits is slower and uses more memory. Step times are means of 3 runs (2 for Dist-MoE saves and full remat), and repeats agreed within 1.5%.

**Llama 3 8B: the memory–throughput curve.** On a smaller dense model, the question is not whether it fits but how much memory offloading can free without slowing training down. That depends on how much you offload relative to the compute available to hide it.

![Llama 3 8B: peak memory and throughput as more is offloaded](/devlogs/images/distributed/activation_offload_results_llama3_8b.png)

**Figure 8.** Llama 3 8B, FSDP over 4 GB300 GPUs, 8K tokens per GPU, whole-step CUDA graph, NUMA binding, median of 30 steps. Offloading the block inputs and the attention regions frees 8.4 GiB at unchanged throughput. Offloading more keeps lowering memory, but the copies no longer fit behind compute.

Each row is a different point on the memory–throughput curve:

* Offloading the block inputs and what the attention regions keep moves 8.75 GiB per forward and costs nothing measurable. Peak memory drops from 60.82 to 52.43 GiB. This is the `llama3_8b_activation_offload` recipe.
* Adding the SwiGLU input (`w13`) moves 15.5 GiB, cuts peak memory by a quarter, and costs 8.9% throughput.
* Offloading everything the save regions retain moves 22.3 GiB, saves 22.1 GiB of peak memory, and costs 29% throughput.

The setup matters. Without CUDA graphs or NUMA binding, the copies compete with the CPU that launches kernels: on 2 GB300 GPUs the recipe still saves 8.5 GiB, but throughput drops by 5%.

**What offloading cannot reach yet.** On Muse Spark 816B LoRA (8 GB300 GPUs, FSDP 8 × EP 8, 4K tokens), offloading lowers peak memory from 252.84 GiB to between 245.44 GiB (block inputs, −1.0% throughput) and 238.57 GiB (everything, −3.9%). The savings are smaller because Dist-MoE keeps its expert intermediates in its own buffers (28.95 GiB per GPU here), not in autograd saves, so the offloader never sees them. Offloading those buffers is future work.

## Storing Activations in FP8

Once retained activations went through one place, the activation store, a natural next step was to change *how* they are stored, not only where. JavaZero ([#6449](https://github.com/pytorch/torchtitan/pull/6449)) added block-wise FP8 storage: E4M3 values with one FP32 scale per 128 elements, about half the bytes of BF16. It is chosen per region and is independent of offloading:

| Region matches | Stored as |
| --- | --- |
| neither | original dtype, on GPU |
| `offload_regions` only | original dtype, on CPU |
| `quantization.regions` only | FP8, on GPU |
| both | FP8, on CPU: half the copy and half the pinned buffer |

```python
fp8 = Float8Blockwise128Quantizer.Config
config.activation_remat = DefaultActivationRematConfig(quantization=fp8(regions=["feed_forward.*"]))
```

Quantization is not free: quantizing in forward and dequantizing in backward are kernels on the compute stream, so they take SM time. Moving the FP8 payload does not, since it is copied as bytes on the copy engines like any other storage. Halving the bytes matters most when the link is the bottleneck. On DeepSeek-V3 16B with EP 2 on GB200, offloading everything ran at 16.0K tokens/s per GPU in BF16 and 22.6K in FP8 (+41%), with pinned memory dropping from 96 to 51 GiB per GPU. Unlike offloading, FP8 storage does change numerics, which is why it is chosen per region. In small-scale tests, feed-forward regions tracked BF16 closely, attention regions were less forgiving, and the attention log-sum-exp stays in FP32.

## Closing Thoughts

That's it for this post. Offloading is a simple and powerful way to make the most of GPU memory. Together with remat, it gives a rich set of trade-offs between performance and memory, chosen region by region. With Vera Rubin's faster NVLink-C2C link and larger host memory, we believe offloading will become a critical technique for long-context training.

An [earlier devlog](https://docs.pytorch.org/devlogs/distributed/2026-06-23-cpu-offloading/) described a graph-based offloading pass for TorchTitan's `graph_trainer`, which rewrites the traced graph. This post covered the eager path that most TorchTitan recipes use. It is built on `torch_remat`'s saved-tensor hooks, so it composes directly with the remat regions from the previous post.

## References

- [TorchTitan activation store design doc](https://github.com/pytorch/torchtitan/blob/main/torchtitan/distributed/ACTIVATION_STORE.md)
- [Activation offloading on `torch_remat` saved-tensor hooks (#6020)](https://github.com/pytorch/torchtitan/pull/6020)
- [Reload after FSDP2's parameter copy-in (#6137)](https://github.com/pytorch/torchtitan/pull/6137)
- [NUMA binding in `TrainingEngine` (#5991)](https://github.com/pytorch/torchtitan/pull/5991)
- [Block-wise FP8 activation storage (#6449)](https://github.com/pytorch/torchtitan/pull/6449)
- [`torch_remat` offloading guide](https://github.com/meta-pytorch/remat/blob/main/docs/offloading.md)
- [Meta and NVIDIA Accelerate a Muse Spark Open Pretraining Workload 4× on Vera Rubin NVL72 with TorchTitan](https://pytorch.org/blog/meta-and-nvidia-accelerate-a-muse-spark-open-pretraining-workload-4x-on-vera-rubin-nvl72-with-torchtitan/)
- [Making `torch_remat` work in TorchTitan](https://docs.pytorch.org/devlogs/distributed/2026-11-19-torch-remat-in-torchtitan/)
- [Graph-based CPU offloading for TorchTitan](https://docs.pytorch.org/devlogs/distributed/2026-06-23-cpu-offloading/)
