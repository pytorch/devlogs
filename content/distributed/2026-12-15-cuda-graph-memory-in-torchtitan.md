---
title: "CUDA Graph Memory Management in TorchTitan"
date: 2026-12-15
author: "Chien-Chin Huang (@fegin), Sanket Purandare (@sanketpurandare)"
tags: [torchtitan, distributed, cudagraph, fsdp, memory]
---

## Introduction

CUDA Graphs are crucial for training performance on Blackwell GPUs. TorchTitan
supports CUDA Graphs for training forward/backward, evaluation, and (opt-in)
optimizer updates. Enabling CUDA Graphs brings two main challenges:

1. Making model code and training infrastructure graph-capturable.
2. Ensuring GPU memory usage does not grow compared to eager training.

This post covers the second challenge, using TorchTitan as a concrete case
study. Many of the techniques here -- shared memory pools, gradient reference
bookkeeping, and stream-aligned allocations -- came from discussions across
PyTorch teams rather than any single project. Our goal is to write down what
works, why it works, and the traps we hit so other PyTorch training frameworks
can apply the same patterns.

### GPU Memory Usage Challenge

Why can CUDA Graphs increase GPU memory usage? PyTorch's CUDA caching allocator
separates normal eager memory from each CUDA Graph's private memory pool. A
graph cannot reuse memory allocated in the normal pool or in another graph's
private pool. In addition, CUDA Graph replay never calls the CUDA caching
allocator. All memory addresses are fixed during capture based on PyTorch
tensor usage at that moment.

Because TorchTitan uses multiple CUDA Graphs (forward/backward, optimizer, and
evaluation), naive capture duplicates temporary memory across different private
memory pools and allocates long-lived tensors outside the pool. Our goal is to
match, or stay close to, eager GPU memory usage.

### Memory Categories

To explain the memory plan for multiple CUDA Graphs, we group tensors into
three categories (defined only for this post):

1. **Persistent buffers.** Parameters, optimizer states, NCCL internal buffers,
   and symmetric memory buffers created and managed by PyTorch. These are
   allocated during setup or eager warmup and live for the entire run, so
   enabling CUDA Graphs does not change when or where they are allocated and
   freed. (Graph capture also keeps static input buffers alive for replay,
   which are small compared to model state.)
2. **Intra-graph transient buffers.** Tensors created and freed within a single
   CUDA Graph, such as forward activations and intermediate tensors. We want
   different CUDA Graphs to reuse the same memory space for these buffers.
3. **Inter-graph transient buffers.** Tensors created in one graph and used
   beyond that graph. The main example is `param.grad`, which is written by the
   forward/backward graph and read by the optimizer graph.

<img src="/devlogs/images/distributed/cudagraph_memory_categories.png" style="width: 100%; max-width: 100%;" alt="Figure 1: Three memory categories across Forward/Backward, Optimizer, and Eval graphs">
<p style="text-align: center; color: var(--text-muted); font-size: 0.875rem; margin-top: -0.75rem;"><em>Figure 1: Three memory categories across Forward/Backward, Optimizer, and Eval graphs.</em></p>

Category 1 needs no special handling. Category 2 is solved by sharing one
memory pool across graphs. Category 3 is the hardest part and requires
explicit lifetime management and stream alignment.

### How the CUDA Caching Allocator Reuses Memory

Before looking at the solutions, let's review two rules of PyTorch's CUDA
caching allocator that decide when a memory block can be reused:

- **Tensor lifetime (reference count) decides reuse.** When the last reference
  to a tensor is dropped, its memory block returns to the allocator's free list
  so a later allocation can reuse it. For example, once backward no longer
  needs a forward activation tensor, its block becomes available for later
  allocations such as gradients.
- **Reuse is per allocation stream.** The CUDA caching allocator tracks free
  blocks by the stream that allocated them. A block allocated on one stream is
  not reused directly by another stream, even inside the same memory pool
  (memory only moves across streams when segments or pages are released via
  `empty_cache()`, OOM retry, or expandable-segment unmapping).

These two rules apply in both eager execution and CUDA Graph capture. During
CUDA Graph capture, the allocator assigns every buffer address once using these
rules, and every later CUDA Graph replay writes to those same addresses.

## Solutions

### Shared Memory Pool

By default, each `CUDAGraph` creates its own private memory pool. If
forward/backward, optimizer, and evaluation each use a separate pool, their
Category 2 buffers never reuse the same memory space, which can significantly
increase peak memory usage.

TorchTitan uses a single `AcceleratorGraphManager` that owns one shared memory
pool and one capture stream for all graphs. During capture, allocations come
from this shared pool.

#### When Pool Sharing and Dropping References Are Safe

Pool sharing has two safety requirements and two efficiency requirements.

**Required for safety:**

1. **Sequential execution.** Graphs never run concurrently. TorchTitan replays
   forward/backward, optimizer, and evaluation one at a time on the same
   stream.
2. **Keep inter-graph tensors referenced while they are needed.** If you drop
   the Python reference to a tensor after capturing Graph A, a later allocation
   in the same pool (possibly in a different graph) can reuse that address and
   overwrite its data on replay. For Category 2 tensors (activations and
   intermediate tensors), this is safe because their values are dead once
   Graph A finishes. For Category 3 tensors (`param.grad`), their values are
   still needed after forward/backward until the optimizer finishes reading
   them. Keeping a Python reference prevents any later capture from reusing and
   overwriting that memory block while it is live. It does not prevent an
   already captured graph from overwriting it. For example, if evaluation
   shares storage with gradients, it must not run between backward and the
   optimizer update.

**Required to save memory (efficiency, not safety):**

1. **Matching allocation streams.** Memory can only be reused directly when
   tensors are allocated on the same stream. TorchTitan captures all graphs on
   `AcceleratorGraphManager`'s single capture stream.
2. **No overlap between eager warmup and a live graph pool.** When evaluation
   capture is enabled, TorchTitan waits until all registered CUDA Graph
   wrappers finish eager warmup before any graph captures. This ensures a
   reserved graph pool does not overlap with eager warmup's temporary
   allocations in the normal pool. Note that Natalia Gimelshein
   ([@ngimel](https://github.com/ngimel)) has pointed out that warmup can also
   use the same memory pool as CUDA Graphs to further save memory. We will
   investigate this; for this post, TorchTitan still uses the normal pool for
   eager warmup.

### Gradients Management

Category 3 (`param.grad`) creates a direct conflict between memory and
correctness:

- **`zero_grad(set_to_none=False)` wastes memory.** Before capturing any CUDA
  Graph, TorchTitan runs eager warmup steps to initialize lazy state (such as
  FSDP metadata, NCCL communicators, and optimizer moments). Because no graph
  pool is active during eager warmup, those steps allocate gradient buffers in
  the normal pool. With `set_to_none=False`, `zero_grad` zeroes those buffers
  in place instead of freeing them. Later during capture, because gradient
  tensors already exist, FSDP2 still allocates reduce-scatter outputs in the
  graph pool and accumulates (`+=`) into those normal-pool gradient buffers. As
  a result, the gradient tensors stay in the normal pool through forward,
  backward, optimizer, and evaluation, and the graph pool cannot reuse their
  storage for activations (Figure 2A).
- **Naive `zero_grad(set_to_none=True)` breaks training.** During capture,
  autograd allocates each gradient in the graph pool and assigns it to
  `param.grad`. That assignment happens on the host (CPU), so CUDA Graph
  capture does not record it. On the next step, `zero_grad(set_to_none=True)`
  clears `param.grad`. Graph replay runs the captured GPU kernels, but it does
  not re-run the host-side `param.grad = ...` assignment. An eager optimizer sees
  `param.grad is None` and skips those parameters. An already captured
  optimizer graph reads the recorded addresses directly.

<img src="/devlogs/images/distributed/cudagraph_gradient_reuse.png" style="width: 100%; max-width: 100%;" alt="Figure 2: Why gradient borrowing needs both bookkeeping and current-stream allocation">
<p style="text-align: center; color: var(--text-muted); font-size: 0.875rem; margin-top: -0.75rem;"><em>Figure 2: Why gradient borrowing needs both bookkeeping and current-stream allocation.</em></p>

#### Bookkeeping Gradient States

To make `set_to_none=True` work with CUDA Graphs, following an idea from Boyuan
Feng ([@boyuanfeng](https://github.com/boyuanfeng)), TorchTitan wraps
forward/backward capture with `_AcceleratorGraphGradientState`
(`torchtitan/distributed/accelerator_graph.py`):

```python
# Before capture: verify all param.grad are None
zero_grad(set_to_none=True)
grad_state.require_cleared()
graph = capture_and_replay(fwd_bwd)  # backward allocates grads inside the shared pool
grad_state.record()                  # save (param, grad) references after first replay

# Every replay step
zero_grad(set_to_none=True)          # clears param.grad; grad_state keeps storage alive
grad_state.require_cleared()
graph.replay()                       # writes fresh grads to the captured addresses
grad_state.restore()                 # re-attaches param.grad so the optimizer sees them

# At teardown
grad_state.teardown()                # drop saved refs, then destroy graphs and pool
```

In short, `_AcceleratorGraphGradientState` repeats the `param.grad` assignment
that CUDA Graph replay skips. Because `param.grad` is `None` when capture
starts, backward allocates the gradients from the shared graph pool *after*
forward activations have been freed. We call this **gradient borrowing**
(defined only for this post): gradients allocated during backward borrow memory
blocks freed by forward activations inside the shared pool, instead of holding
a separate permanent gradient buffer. At replay, forward kernels write
activations and backward kernels write fresh gradients to the same address
range with no zeroing kernel needed.

#### FSDP2 Stream Issue

When we first measured `_AcceleratorGraphGradientState` with FSDP2, it saved
almost no memory (about 1 GiB). The reason was the CUDA caching allocator's
per-stream rule (Figure 2B).

FSDP2 overlaps communication with backward computation by running
reduce-scatter and post-reduce casts on dedicated communication streams. To
avoid calling `record_stream`, which delays memory reuse and causes memory
spikes (see Jane Xu's post on
[FSDP & CUDACachingAllocator](https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486)
and the PyTorch devlog on
[cross-stream memory management without `record_stream`](https://docs.pytorch.org/devlogs/eager/2026-09-29-cross-stream-memory-without-record-stream/)),
FSDP2 allocated the reduce-scatter output and post-reduce cast buffers on those
communication streams. Because forward activations live on the compute stream
and these reduce-scatter or cast outputs (which become `param.grad`) were
allocated on communication streams, the CUDA caching allocator could not reuse
freed activation memory for them.

We added an opt-in upstream PyTorch API,
`set_reduce_buffers_in_current_stream()`
([pytorch/pytorch#208170](https://github.com/pytorch/pytorch/pull/208170)), to
allocate the reduce-scatter output and cast/padding buffers on the current
(compute) stream while keeping stream safety via event waits instead of
`record_stream`, with a follow-up PR
([pytorch/pytorch#208687](https://github.com/pytorch/pytorch/pull/208687)) to
enable it by default (Figure 2C).

Note that this issue and its fix are general to PyTorch's CUDA caching
allocator, as discussed in "How the CUDA Caching Allocator Reuses Memory." We
did not see memory savings from `_AcceleratorGraphGradientState` alone because
even eager execution could not reuse that memory across streams.

In TorchTitan, gradient accumulation (GA) counts microbatch groups per
optimizer step. A group is one microbatch without pipeline parallelism (PP),
or one complete pipeline schedule with PP. Even with this fix enabled, note
when gradient borrowing actually saves memory:

- **Saves up to one full sharded-gradient copy:** GA = 1 or deferred gradient
  reduction (where FSDP waits until the last group to reduce gradients). PP
  defers reduction within a schedule, not necessarily across schedules. In
  both cases, sharded gradients are allocated *after* the last forward's
  activation peak. Note that deferred gradient
  reduction itself keeps unsharded gradients live across microbatches and costs
  more memory overall than per-microbatch reduction (on Llama 3 8B with 4
  microbatches, deferred reduction still uses ~15 GiB more even after gradient
  borrowing), so only use deferral when your schedule or communication pattern
  already requires it.
- **Cannot save gradient memory:** GA > 1 with reduction after each group.
  Sharded gradients created in group 1 must stay live while groups 2..N run
  forward, so their lifetimes fundamentally overlap with activations.

#### Capturing the Entire Gradient Accumulation

The distinction above directly motivates why TorchTitan captures all
microbatch groups in a single forward/backward graph by default
(`accelerator_graph_per_microbatch_group=False`), rather than capturing one
graph and replaying it per group
(`accelerator_graph_per_microbatch_group=True`):

1. **Enabling deferred reduction.** As mentioned above, `GA > 1` can only
   borrow activation memory for sharded gradients when reduction is deferred
   to the last group
   (`parallelism.storage_sharding.defer_gradient_reduction=True`). FSDP2
   accumulates unsharded gradients until then. A single per-group graph cannot
   run different work on the last group, so per-group capture does not support
   deferred gradient reduction (losing gradient borrowing at `GA > 1`). By
   capturing the entire gradient accumulation loop, we can enable deferred
   gradient reduction to reduce communication.
2. **Keeping gradients in the graph pool across microbatches.** With reduction
   after each group, `param.grad` is `None` on group 1, so FSDP2 assigns a
   newly allocated pool buffer. On groups 2..N, `param.grad` is not `None`, so
   FSDP2 accumulates in place (`+=`). A single per-group graph cannot capture
   both Python branches, so per-group capture must fall back to
   `set_to_none=False`, leaving gradients in the normal pool from eager
   warmup. Capturing the full accumulation loop keeps gradients inside the
   graph pool -- avoiding the memory fragmentation cost from eager warmup (see
   the Muse Spark results below) even under per-microbatch reduction, and
   preserving gradient borrowing at `GA = 1` and under deferred reduction.

### Coordinating Training, Optimizer, and Evaluation Graphs

Sharing one memory pool across training, optimizer, and evaluation introduces
two peak-memory issues (Figure 3).

<img src="/devlogs/images/distributed/cudagraph_eval_gate_and_order.png" style="width: 100%; max-width: 100%;" alt="Figure 3: Coordinating training and evaluation graphs with a capture gate and eval-first order">
<p style="text-align: center; color: var(--text-muted); font-size: 0.875rem; margin-top: -0.75rem;"><em>Figure 3: Coordinating training and evaluation graphs with a capture gate and eval-first order.</em></p>

1. **No overlap between warmup and capture (capture gate).** Training and
   optimizer each run two eager warmup steps -- the first creates lazy state
   such as Adam moments and FSDP metadata, and the second stabilizes the memory
   pattern. Evaluation has no backward pass or optimizer state, so it needs
   only one eager warmup pass. If evaluation captured right after step 1, its
   graph pool would stay reserved while step 2 ran eager training warmup in the
   normal pool, spiking peak memory by the size of the entire evaluation pool
   (Figure 3, top). When evaluation capture is enabled, TorchTitan enforces the
   no-overlap rule from *Shared Memory Pool* with a capture gate that holds off
   all captures until every registered wrapper (training, eval, optimizer)
   finishes warmup.
2. **Eval-first capture order.** Once gradients live on the compute stream,
   `_AcceleratorGraphGradientState` keeps them referenced until teardown. If
   evaluation is captured *after* training, those live gradient blocks can stay
   off-limits and fragment the compute bucket into smaller holes (Figure 3,
   bottom). Capturing evaluation *first* frees all evaluation intermediate
   tensors before training allocates gradients, so evaluation buffers and
   gradients share the same address range cleanly. This is safe at replay
   because evaluation only runs after the optimizer finishes, when gradient
   values are no longer needed (Figure 1). In our Llama 3 8B and Muse Glimmer
   30B runs, evaluation buffers were small enough to fit into the remaining
   holes either way, so eval-first is implemented as a defensive default for
   workloads with larger evaluation buffers.

## Results

All tables below report peak reserved GPU memory per rank (unless noted as
steady reserved).

### Muse Spark (MoE): Gradient Borrowing at Scale

Setup: Muse Spark on 1x GB300 using fake process groups for a 256-GPU run,
sequence length 32K, `fp32` reduction, 8 microbatches, deferred gradient
reduction, with `set_reduce_buffers_in_current_stream(True)` (PR #208170) and
default PyTorch allocator settings (expandable segments off).

| Mode | Peak Reserved (GiB) | vs. Eager |
| --- | --- | --- |
| Eager | 185.61 | -- |
| Whole-step CUDA Graph with `_AcceleratorGraphGradientState` | 185.62 | +0.01 GiB |
| CUDA Graph without `_AcceleratorGraphGradientState` (`set_to_none=False`, patched run) | 205.87 | +20.26 GiB |

- With `_AcceleratorGraphGradientState` and deferred gradient reduction,
  whole-step CUDA Graph matches eager peak memory within 0.01 GiB (peak
  allocated is 181.71 GiB in both).
- Compared to `set_to_none=False`, `_AcceleratorGraphGradientState` saves
  20.25 GiB: 12.12 GiB from borrowing the sharded-gradient copy, plus ~8 GiB
  from avoiding split-block fragmentation when eager gradients live outside the
  graph pool with expandable segments off. (With `expandable_segments:True`,
  eager deferred reduction drops from 196.08 GiB to 183.89 GiB when enabling
  `set_reduce_buffers_in_current_stream(True)`, a 12.19 GiB saving.)

### Llama 3 8B: Gradient Borrowing Across Accumulation and PP Modes

We use a smaller model so we have enough memory headroom to verify three
things (Llama 3 8B on 2x GB200, FSDP2, sequence length 8192, from PR #208170):

1. **Both pieces are required for gradient borrowing:** compare
   `set_to_none=True` (whole-step CUDA Graph with
   `_AcceleratorGraphGradientState`) against `set_to_none=False` (gradients
   kept across steps, as in per-group capture), with reduce buffers on the
   communication stream vs. the current stream (FSDP's
   `set_reduce_buffers_in_current_stream`).
2. **Which accumulation modes save memory:** test 1 microbatch (borrowing
   works), PP2 with 4 pipeline microbatches (one 1F1B schedule, `GA=1`; real
   PP and simulated FSDP communication on a four-rank logical mesh with `pp=2`
   and `dp_shard=2`), and 4 microbatches with per-microbatch reduction
   (gradients stay live across forwards, so borrowing cannot save memory).
3. **No throughput or numerics regression:** verify step time and bitwise
   identical loss and `grad_norm` with current-stream reduce buffers enabled.

| Configuration | Reduce buffers on comm stream (GiB) | Reduce buffers on current stream (GiB) | Change |
| --- | --- | --- | --- |
| 1 microbatch, `set_to_none=True` | 91.09 | 79.31 | -11.78 GiB |
| 1 microbatch, `set_to_none=False` | 92.09 | 91.60 | -0.49 GiB |
| 4 microbatches, `set_to_none=True` | 92.07 | 92.68 | +0.61 GiB |
| 4 microbatches, `set_to_none=False` | 92.10 | 91.60 | -0.50 GiB |
| PP2 (1F1B, 4 microbatches, simulated `dp_shard=2`), `set_to_none=True` | 78.77 | 71.54 | -7.23 GiB |
| PP2 (1F1B, 4 microbatches, simulated `dp_shard=2`), `set_to_none=False` | 79.77 | 79.00 | -0.77 GiB |

- Combining `_AcceleratorGraphGradientState` (`set_to_none=True`) with
  `set_reduce_buffers_in_current_stream(True)` saves 12.29 GiB at 1 microbatch
  and 7.46 GiB with PP2 compared to keeping gradients (`set_to_none=False`).
- At 4 microbatches without deferred reduction, gradients from microbatch 1
  overlap with later forwards, so borrowing cannot save memory. The graph pool
  is unchanged; the +0.61 GiB is in the normal pool from eager warmup.
- Throughput is unchanged across 3 runs per configuration (+0.18% for 1
  microbatch, -0.11% for 4 microbatches `set_to_none=True`, +0.06% for 4
  microbatches `set_to_none=False`). Loss and `grad_norm` are bitwise identical
  in all runs.

### Training and Evaluation Pool Sharing

Setup: Llama 3 8B (real FSDP2 on 2x GB200, sequence length 8192) and Muse
Glimmer 30B (1x GB200 using fake process groups for 8-way FSDP2, sequence
length 16384, full activation checkpointing), measured with
`set_reduce_buffers_in_current_stream(False)` (steady-state and pool-size
savings do not depend on `set_reduce_buffers_in_current_stream`; on Llama with
current-stream reduce buffers enabled, eager warmup sets the 79.31 GiB peak, so
the peak saving narrows to 1.59 GiB while the steady-state and pool-size
savings remain 4.12 GiB).

| Variant | Llama 3 8B: peak / steady (GiB) | Muse Glimmer 30B: peak / steady (GiB) |
| --- | --- | --- |
| Eager train + eval | 91.07 / 91.07 | 82.45 / 82.45 |
| CUDA Graph: eval in separate pool | 95.22 / 95.22 | 93.29 / 93.29 |
| CUDA Graph: shared pool, no capture gate | 95.20 / 91.09 | 93.27 / 82.47 |
| CUDA Graph: shared pool + gate + eval-first (TorchTitan) | 91.09 / 91.09 | 82.47 / 82.47 |

- Sharing the pool removes the entire evaluation pool: 4.13 GiB peak (4.12 GiB
  pool size) on Llama 3 8B and 10.82 GiB on Muse Glimmer 30B.
- Without the warmup capture gate, peak memory spikes by the same amount
  (+4.11 GiB on Llama, +10.80 GiB on Glimmer). With the gate enabled, train +
  eval CUDA Graphs match eager peak memory within 0.02 GiB.

## Future Work

Capturing the entire gradient accumulation loop in one CUDA Graph allows us to
reuse activation memory for gradients when reduction is deferred (or at
`GA = 1`). However, it has two limits. First, the number of accumulation steps
`N` must stay fixed. That does not work well for RL workloads like TitanRL,
where the number of microbatches changes every step, so TitanRL cannot capture
the full accumulation loop today. Second, capture time grows with `N` when `N`
is large.

A next step is to split gradient accumulation into **four reusable graphs**
that share one memory pool (Figure 4):

<img src="/devlogs/images/distributed/cudagraph_split_ga_graphs.png" style="width: 100%; max-width: 100%;" alt="Figure 4: Splitting gradient accumulation into four reusable graphs">
<p style="text-align: center; color: var(--text-muted); font-size: 0.875rem; margin-top: -0.75rem;"><em>Figure 4: Splitting gradient accumulation into four reusable graphs.</em></p>

- **Single-microbatch graph (`N = 1`):** starts with `param.grad` as `None`,
  allocates gradients in the shared pool, and runs end-of-step communication.
- **First-microbatch graph (`N >= 2`):** starts with `param.grad` as `None`,
  allocates gradients in the shared pool, and saves their references.
- **Middle-microbatch graph (`N >= 3`):** accumulates into those gradients
  (`+=`) and replays `N - 2` times.
- **Last-microbatch graph (`N >= 2`):** accumulates (`+=`) and runs
  end-of-step communication (deferred reduce-scatter and reshard).

With this design, capture time no longer grows with `N`, and `N` can change
from step to step. It also keeps `set_to_none=True` and deferred reduction, and
lets the trainer preprocess each microbatch right before its graph replays. Two
design details need care: under deferred reduction, the first and middle graphs
accumulate into FSDP's *unsharded* gradients (sharded `param.grad` is only
created in the last graph), so unsharded gradients need their own inter-graph
reference bookkeeping beyond `_AcceleratorGraphGradientState`; and if both the
`N = 1` and `N >= 2` first-microbatch graphs are captured in the same run, they
will hold separate gradient sets unless they share gradient storage. We plan to
explore this design next.

## Acknowledgments

- **Boyuan Feng** ([@boyuanfeng](https://github.com/boyuanfeng)): came up with the idea that made `_AcceleratorGraphGradientState` possible.
- **Natalia Gimelshein** ([@ngimel](https://github.com/ngimel)): guidance and discussions on CUDA Graph memory pool usage.
- **Simon Fan** ([@xmfan](https://github.com/xmfan)): wrote the initial TorchTitan CUDA Graph diffs.
- **Tianyu Liu** ([@tianyu-l](https://github.com/tianyu-l)): reviewed the TorchTitan PRs.
