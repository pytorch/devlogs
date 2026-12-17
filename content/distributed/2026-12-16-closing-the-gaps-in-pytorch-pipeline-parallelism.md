---
title: "Closing the Gaps in PyTorch Pipeline Parallelism: CUDA Graphs, Memory and Overlap"
date: 2026-12-16
author: "Sanket Purandare (@sanketpurandare), Chien-Chin Huang (@fegin), Sherlock Huang (@SherlockNoMad), Tianyu Liu (@tianyu-l)"
tags: [torchtitan, distributed, pipeline-parallelism, cuda-graphs, fsdp, memory, performance]
---

## TL;DR

PyTorch’s pipeline parallelism (PP) lagged behind state-of-the-art open-source implementations in three ways. It could not be fully captured in a CUDA graph, it reserved far more memory for communication buffers than it needed, and it left FSDP communication exposed on the critical path. During a performance sprint on PyTorch and TorchTitan, we worked through each gap. This post explains what we changed, why, and what it bought us.

| Section | Area | What changed | Effect |
| --- | --- | --- | --- |
| [1A](#1a-reproducing-pipeline-bugs-on-a-few-gpus) | Debugging | Fake PP and real-PP / fake-SPMD modes | Reproduce a four-rank pipeline’s communication and capture issues on four GPUs |
| [1B](#1b-the-fix-one-communicator-per-direction) | CUDA graphs | One point-to-point communicator per directed rank pair, connected before capture | The full PP schedule captures and replays without hanging (tested workload) |
| [2A](#2a-receive-buffers-allocate-when-needed-not-up-front) | Receive buffers | Allocate each buffer when its receive is posted | 28 GiB reserved → 1.039 GiB peak live (estimate) |
| [2B](#2b-send-buffers-release-when-the-transfer-is-done) | Send buffers | Explicit send waits, a shared send budget, `GradientEdge` | 28 GiB held → 448 MiB pending (estimate) |
| [3A](#3a-deferring-the-gradient-reduction-wait) | Gradient reduction | Defer the wait for FSDP’s reduce-scatter | **+3.20%** throughput for +0.11 GiB peak memory |
| [3B](#3b-prefetching-weights-lookahead-versus-residency) | Weight prefetch | Separate the residency limit from unshard lookahead | **+1.04%** alone, **+4.00%** combined with deferred reduction (3C) |
| [4A](#4a-evaluation-without-a-backward-pass) | Evaluation | Forward-only schedule; one CUDA graph pool shared by training and validation | Evaluation cleans up without a backward pass and reserves less memory |
| [4B](#4b-tracing-replayed-work-back-to-pipeline-actions) | Tracing | Label GPU work with its PP action during capture | Replay traces show stage, action and microbatch |

*Throughput numbers come from a matched 16-GPU PP2/VPP4 experiment. Memory numbers are analytical estimates for the running example used in Part 2.*

The rest of the post follows the order in which we ran into these problems. First we had to make the schedule replay under CUDA graphs (Part 1). Then we had to make it fit in memory (Part 2) and run fast (Part 3). Finally, we made evaluation and profiling work under the new setup (Part 4).

## Background: stages, microbatches and schedules

Pipeline parallelism splits a model across GPUs and keeps them all busy by working on several pieces of the batch at once. Follow one of those pieces, a **microbatch**, through three stages. In forward, the first stage sends an activation to the second, which computes a new activation and sends it on to the third. In backward, the second stage receives the gradient of its output, uses it to compute the gradient of its input, and sends that gradient back to the first stage.

Backward also produces gradients for each stage’s **own weights**. Fully Sharded Data Parallel (FSDP) combines these with the weight gradients of data-parallel peers that hold the **same** stage. So there are two kinds of traffic: activation gradients flow back along the pipeline, while weight gradients are combined across replicas.

![Figure 1: Pipeline traffic versus FSDP traffic for one microbatch](/devlogs/images/distributed/pp_traffic_kinds.png)

**Figure 1.** Follow the middle stage. Its forward receive and send carry activations x and y; its backward receive and send carry their gradients. FSDP reduce-scatters stage 1’s weight gradients with the same stage on other data-parallel replicas (dashed).

A rank can own several **virtual stages**, so a microbatch can leave a GPU and come back to it later. We write **PP4/VPP4** for four pipeline ranks that each own four virtual stages (16 stages in total). **The schedule** is the ordered list of actions each rank runs: compute, send, receive, gather weights and wait. PyTorch calls this list the schedule IR. In action names, F and B are forward and backward, U is an FSDP unshard (all-gather of full weights), and `SEND`/`RECV` are point-to-point transfers. A CUDA graph records the GPU work produced by the schedule once; replay relaunches that recorded work without running the Python schedule again.

## Part 1: Replaying the pipeline in a CUDA graph

### 1A. Reproducing pipeline bugs on a few GPUs

Our first blocker was a hang. CUDA graph capture of the full PP schedule succeeded, but replaying the captured graph hung. Debugging at full scale is slow and expensive, so we first wanted a smaller reproduction. Faking all communication would not work, because the hang could disappear along with the traffic that caused it. We needed to keep the pipeline traffic real and fake everything else.

TorchTitan now provides two reduced modes:

- **Fake PP** runs one selected pipeline rank. It uses known tensor shapes and dtypes instead of asking absent peers for them, which makes it useful for checking how stages are built and what actions the schedule contains.
- **Real PP / fake SPMD** keeps the pipeline’s point-to-point links real and fakes the other parallel dimensions (data, tensor and expert parallelism, collectively “SPMD”). A four-rank pipeline runs on four GPUs, even when its logical configuration calls for many more.

![Figure 2: Which processes are real in fake PP and real PP / fake SPMD modes](/devlogs/images/distributed/pp_fake_modes.png)

**Figure 2.** Rows are PP ranks and columns are SPMD ranks in an illustrative PP4 × SPMD4 layout; a dot marks a real process. The hybrid mode keeps all four PP ranks real but fakes the FSDP groups, so it reproduces neighbor sends and receives without launching all 16 processes, though not real FSDP traffic.

The hybrid mode exercises real pipeline ordering and CUDA graph capture, and it shows which tensors are live on each pipeline GPU. Because its data-parallel peers are fake, it cannot tell us how much FSDP communication overlaps with compute. Distributed numerics and end-to-end performance still need a fully real run.

**Code.** TorchTitan: [fake and hybrid modes #4652](https://github.com/pytorch/torchtitan/pull/4652), [static-metadata setup #4540](https://github.com/pytorch/torchtitan/pull/4540).

### 1B. The fix: one communicator per direction

With a small reproduction in hand, the question became what replay needs to keep separate. Put four model stages on two GPUs. Stages alternate between ranks, so the forward path goes **rank 0 → rank 1 → rank 0 → rank 1**. “Forward” therefore does not map to a single physical direction. In fact, the **same** physical direction carries both forward activations and backward gradients, from different stage boundaries.

![Figure 3: The model runs from stage 0 to stage 3 while ranks 0 and 1 alternate](/devlogs/images/distributed/pp_directed_communicators.png)

**Figure 3.** The model runs from stage 0 to stage 3 while ranks 0 and 1 alternate. At the highlighted boundary between stages 1 and 2, the forward message travels from rank 1 to rank 0 and the backward message from rank 0 to rank 1 (outlined). Each queue lists the messages that use it, not their posting order. Bottom: the communicator layouts we tested on the 16B-parameter DeepSeek-V3 configuration and whether replay succeeded.

We fixed replay by giving each **directed pair of physical ranks**, (sender, receiver), its own NCCL communicator. All messages from rank 0 to rank 1 share one ordered queue, and all messages from rank 1 to rank 0 share another. Sender and receiver still have to agree on the order of messages inside each queue; the schedule determines that order.

We also tried a single shared communicator, one communicator per forward/backward direction, and one per unordered rank pair. On the 16B-parameter DeepSeek-V3 configuration we used for these tests, each of them captured the CUDA graph and then hung on the first replay (bottom of Figure 3). Only one communicator per directed rank pair captured and replayed. Our working explanation is that a shared queue ties the progress of unrelated transfers together, but the ablations do not pin down the exact NCCL dependency cycle in the variants that failed.

Setup order matters too. The schedule derives the communicators once it knows where each stage lives, creates them in the same order on every rank, and connects them before capture. Setup messages for each communicator are kept isolated from one another. With that in place, TorchTitan captures the whole schedule as one callable: the Python bookkeeping for split backward runs once during capture, and replay simply relaunches the recorded GPU work.

**Code.** PyTorch: [directed groups #196666](https://github.com/pytorch/pytorch/pull/196666), [connection setup #197488](https://github.com/pytorch/pytorch/pull/197488), [setup isolation #196665](https://github.com/pytorch/pytorch/pull/196665). TorchTitan: [full-schedule capture #4591](https://github.com/pytorch/torchtitan/pull/4591).

## Part 2: Cutting communication-buffer memory

Once the schedule replayed, the next problem was memory. Both ends of every pipeline boundary held their buffers far longer than necessary. The receiving side allocated destinations for every microbatch up front, and the sending side kept every source alive until the end of the step.

> **Running example.** Rank 1 of a PP4/VPP4 schedule with 64 microbatches. Rank 1 owns stages 1, 5, 9 and 13. All four are interior stages, so each one sends and receives in both directions. Each boundary tensor holds 4,096 tokens × hidden size 7,168 × 2 bytes (BF16) = **56 MiB**.

### 2A. Receive buffers: allocate when needed, not up front

Picture stage 1 waiting for microbatch 0. The incoming message needs somewhere to land, but there is no reason to also reserve space for microbatch 63 before microbatch 0 has even arrived. The old code did exactly that: it preallocated a destination for every microbatch, in both directions.

A stage has two kinds of receive, with different lifetimes:

- A **forward receive** (`RECV_F`) brings in the input activation from the previous stage. Forward can use it as soon as it arrives, but backward may still need it much later.
- A **backward receive** (`RECV_B`) brings in the gradient of this stage’s output from the next stage. A full backward consumes it immediately. With split backward, whatever the later weight-gradient step needs must survive until that step runs.

![Figure 4: Receive-buffer lifetimes for one microbatch](/devlogs/images/distributed/pp_recv_lifetimes.png)

**Figure 4.** Receive-buffer lifetimes for one microbatch. Each buffer is now allocated when its receive is posted. The forward input outlives forward because backward still needs it; the backward gradient arrives much later and is consumed by backward. Before, every destination was preallocated for the whole step (gray).

Setup now records only shapes and dtypes. Each tensor is allocated just before its receive is posted. When the stage’s computation takes the tensor, the receive descriptor drops its reference, and from then on the stage and autograd keep exactly what they need. Dropping the descriptor’s reference never frees an activation that backward still needs.

**What the old scheme cost.** In the running example, one stage reserves 64 × 56 MiB = **3.5 GiB** for forward receives and another 3.5 GiB for backward receives. Rank 1 has four such stages, so it reserves 4 × 7 GiB = **28 GiB**, or 512 preallocated destinations.

**What stays live now.** We walked the actual schedule, adding a buffer at each receive and removing it after its last consumer. At the busiest moment on rank 1, **18 forward inputs and 1 backward gradient** are live together: 19 × 56 MiB = **1.039 GiB**. Live buffers climb during warm-up and then stay between 17 and 19 for the entire steady state (Figure 5, bottom). That is why halving to 32 microbatches halves the old reservation but leaves the new peak unchanged. For PP2/VPP8, each rank drops from 52.5 GiB preallocated to under 1 GiB live.

![Figure 5: Rank 1 of PP4/VPP4 with 64 microbatches and 56 MiB per buffer](/devlogs/images/distributed/pp_recv_memory.png)

**Figure 5.** Rank 1 of PP4/VPP4 with 64 microbatches and 56 MiB per buffer. Top: every destination the old scheme preallocated versus the peak that is live at once now. Bottom: live receive buffers at each of the step’s 512 forward and backward actions, computed by walking PyTorch’s lowered Interleaved1F1B schedule with the receive-lifetime rules above.

These are analytical estimates, not measurements. They assume Interleaved1F1B, full backward, full unshard lookahead, receive deferral off and a send budget of eight. They count only distinct boundary payloads, so FSDP storage, other saved activations and allocator overhead are excluded. If forward and backward tensors differ in size, price them separately. Stages at either end of the model have fewer remote directions and need less.

**Can we do better than allocating on demand?** A draft **static receive pool** assigns each receive a reusable slot ahead of time, based on lifetimes in the final schedule. It requires compatible shapes and must account for aliases that outlive their slot. In its tests it reduced peak reserved memory by a further **0.49–0.73 GiB** on top of lazy allocation. Note that CUDA graph replay already reuses the addresses recorded when the lazy receives were captured.

**Code.** PyTorch: [lazy receive allocation #196463](https://github.com/pytorch/pytorch/pull/196463), [static pool draft #196465](https://github.com/pytorch/pytorch/pull/196465), [schedule actions used for the count](https://github.com/pytorch/pytorch/blob/main/torch/distributed/pipelining/schedules.py).

### 2B. Send buffers: release when the transfer is done

Now look at the other side of the same boundary. A non-blocking send returns before the GPU has finished reading its source buffer. The old schedule kept every send handle, and the tensor it referenced, until the end of the step. Even when microbatch 0’s transfer finished early, its source stayed alive while the remaining microbatches ran.

In the running example, that is 256 forward outputs plus 256 backward input gradients: 512 × 56 MiB = **28 GiB** held by references (52.5 GiB per rank for PP2/VPP8). These are references, not 512 transfers still in flight, and a buffer that autograd also holds is still only one allocation.

**Where to wait.** Two new schedule actions, `WAIT_SEND_F` and `WAIT_SEND_B`, join a send so that the transport can drop its reference. The question is where in the schedule to place them:

- **A forward send has a natural signal.** The next stage cannot return the output gradient until it has used the activation. So by the time this stage runs its local backward, the forward send has completed, which makes local backward a safe place for `WAIT_SEND_F`.
- **A backward send gets no reply.** The input gradient goes upstream *after* local backward, and nothing comes back. `WAIT_SEND_B` has to join the transfer explicitly.

In both cases, moving a wait earlier is safe only if the matching receive on the peer can still make progress. Replay never reorders actions. If two ranks each block on a wait before posting the receive the other one needs, the pipeline hangs.

![Figure 6: Where the forward and backward send waits can go](/devlogs/images/distributed/pp_send_wait_placement.png)

**Figure 6.** Top: the next stage can return the output gradient only after using the activation, so its arrival tells this stage that the forward send is done. Bottom: an input-gradient send gets no reply, so the planner must place its wait, checking that the peer can still make progress.

**A shared budget caps both directions.** Moving only the forward waits still leaves the 256 backward payloads, **14 GiB**, pending in our example. So we added a **shared send budget**. Under a budget of eight, before issuing a ninth pending send, the planner must either find a safe wait or reject the budget. That caps the example at 8 × 56 MiB = **448 MiB**. The budget counts sends, not bytes, and a tighter budget can force earlier waits and lose overlap.

![Figure 7: Pending send payloads in the running example, split by direction](/devlogs/images/distributed/pp_send_budget.png)

**Figure 7.** Pending send payloads in the running example, split by direction. Waiting for forward sends at backward removes only the forward half; a shared budget of eight caps both directions together.

**Removing the stage’s own reference.** A forward output could also stay alive for a second reason: the stage kept the output tensor itself as the starting point for backward. In eligible cases we now keep a `GradientEdge` instead, which records the autograd node and output slot without holding the tensor. The send wait can then retire the transport’s reference, and no other reference is left. If a derivative needs the data, saved tensors still keep it alive, and unsupported paths keep the old, conservative behavior. We also considered polling for send completion, but explicit waits put the dependency in the schedule, where it is visible before capture.

![Figure 8: Replacing the stage’s output reference with a GradientEdge](/devlogs/images/distributed/pp_gradient_edge.png)

**Figure 8.** Arrows mean “holds a reference.” Before: both the stage record and the outstanding send hold the forward output. After: for eligible paths, a GradientEdge points at the same autograd node and slot without holding the output, so once `WAIT_SEND_F` releases the send handle the output can be freed.

**Code.** PyTorch: [forward output release #196963](https://github.com/pytorch/pytorch/pull/196963), [explicit waits #196726](https://github.com/pytorch/pytorch/pull/196726), [shared send budget #196727](https://github.com/pytorch/pytorch/pull/196727).

## Part 3: Hiding FSDP communication

With the schedule replaying and memory under control, we turned to throughput. Two FSDP waits sat on the critical path: the wait for gradient reductions at the end of a stage’s backward, and the wait for weight all-gathers at the start of the step.

### 3A. Deferring the gradient-reduction wait

After the last microbatch’s backward for a stage, FSDP holds the local sum of that stage’s **weight** gradients. A reduce-scatter combines it with the sums on data-parallel peers and leaves each peer with its shard. The `REDUCE_GRAD` action used to launch this reduce-scatter and wait for it immediately. A rank that was ready to run another local stage’s backward therefore sat idle until the first stage’s reduction finished.

Our first attempt was to launch the reduction earlier. Traces showed more overlap, but throughput fell by **1.16%**, because the earlier reduction competed with pipeline transfers. So we kept the launch point where it was and **moved the wait** instead.

![Figure 9: Immediate versus deferred wait for gradient reduction](/devlogs/images/distributed/pp_deferred_reduce_wait.png)

**Figure 9.** S1 and S2 are two stages on the same rank, and G1–G3 are S1’s FSDP parameter groups. Top: with an immediate wait, compute sits idle until S1’s reduction finishes. Bottom: with a deferred wait, the rank runs S2’s backward first and joins S1 just before launching S2’s reduction. The timeline is schematic.

Concretely, suppose two stages on one rank, S1 and S2, are finishing. After S1’s final backward, `REDUCE_GRAD(S1)` starts FSDP’s asynchronous finalization and returns a handle. The rank then runs useful backward and pipeline work for S2. `WAIT_REDUCE_GRAD(S1)` joins S1 before S2’s reduction starts. The last wait of the step completes cleanup and gradient scaling before clipping and the optimizer run.

**What does “in flight” mean here?** S1 is one pending **stage**, not one collective. A stage can have several FSDP parameter groups, whose reduce-scatters are queued or running on the communication stream while the compute stream works on S2. The communication context owns the input buffers and completion events until they are safe to release. The full weights may already be resharded; the gradient inputs have their own lifetime.

FSDP also had an internal limit. With only one reduction input buffer allowed in flight, FSDP waits while issuing the next parameter group so it can retire the previous buffer, and an asynchronous handle cannot undo those waits. We raised the cap to the stage’s number of groups. Separate per-stage communication contexts keep S1’s finalization independent of S2’s. Joining S1 before S2’s reduction still limits the schedule to **one pending stage per rank**, instead of holding every stage’s buffers until the end of the step. The immediate wait remains the default.

**Code.** PyTorch: [asynchronous FSDP finalization #196724](https://github.com/pytorch/pytorch/pull/196724), [deferred wait #196725](https://github.com/pytorch/pytorch/pull/196725).

### 3B. Prefetching weights: lookahead versus residency

A different wait showed up at the start of the step. FSDP must all-gather a stage’s full weights before the stage can run, and keeping four local stages’ weights resident avoids gathering them twice. But the old schedule also used that same “four” to decide how many all-gathers to issue at once. Rank 0, whose first activation is ready immediately, faced a burst of four gathers before it could start.

Shrinking that window spread out the gathers, but it could evict weights and force them to be gathered again. The fix was to split the one number into two knobs:

- `max_active_stages` limits how many stages’ full weights may stay resident.
- **Lookahead** decides how early to start the gathers we already need.

Each stage still waits for its own weights before computing, and changing lookahead adds no extra gathers as long as residency stays fixed.

![Figure 10: PP4/VPP4 startup with full lookahead (top) and per-rank lookahead of 2, 3, 4, 4 (bottom)](/devlogs/images/distributed/pp_unshard_lookahead.png)

**Figure 10.** PP4/VPP4 startup with full lookahead (top) and per-rank lookahead of 2, 3, 4, 4 (bottom). Only ranks 0 and 1 change; ranks 2 and 3 are faded because they match the top panel. Purple badges mark where unshards are issued, blue blocks are forward actions grouped by stage, dashed blocks continue past the window, and shaded gaps are warm-up idle time a rank can use to gather weights.

Rank 0 has no upstream wait. With per-rank lookahead it queues `U0` and `U4` at startup, then issues `U8` before `F4` and `U12` before `F8`, so those gathers overlap with forward work. Rank 1 has one forward slot of idle time before its first activation; it issues three gathers at startup and `U13` before `F5`. Ranks 2 and 3 have two and three idle slots, so they issue all four gathers up front and use their longer warm-up gaps.

The automatic policy sets lookahead to `min(pp_rank + 2, max_active_stages)`: **2, 3, 4, 4** here, while residency stays at four. The policy uses the warm-up gap to decide how much to launch early. How much actually finishes inside the gap depends on how long compute and communication take. Full lookahead and explicit per-rank settings remain available for schedules with a different startup pattern.

**Code.** PyTorch: [residency limit #193972](https://github.com/pytorch/pytorch/pull/193972), [unshard lookahead #196706](https://github.com/pytorch/pytorch/pull/196706). TorchTitan: [lookahead configuration #4592](https://github.com/pytorch/torchtitan/pull/4592).

### 3C. Results

We measured both changes in a matched 16-GPU PP2/VPP4 experiment, each against the same baseline:

| Configuration | Throughput vs. baseline |
| --- | --- |
| Deferred reduction wait | +3.20% |
| Automatic per-rank lookahead | +1.04% |
| **Both** | **+4.00%** |

Every configuration beat the baseline on all 20 paired steps; the per-step standard deviation of the gain was about 1%. The deferred wait cost **0.11 GiB** of peak reserved memory (46.12 → 46.23 GiB). Over two profiled steps, it cut exposed reduce-scatter time from **69.40 ms to 22.99 ms** on PP rank 0 and from 71.10 ms to 33.93 ms on PP rank 1. Lookahead is less robust: its per-step spread is as large as its mean gain, and later runs on OSS configurations were flat or slightly negative, so treat it as a knob to tune for each workload rather than a guaranteed win.

![Figure 11: Matched 16-GPU PP2/VPP4 runs against the same baseline](/devlogs/images/distributed/pp_overlap_results.png)

**Figure 11.** Matched 16-GPU PP2/VPP4 runs against the same baseline. Left: throughput change, with whiskers showing ±1 standard deviation of the paired per-step deltas over 20 steps, and each configuration’s change in peak reserved memory. Right: exposed reduce-scatter on PP ranks 0 and 1, totalled over two profiled steps.

## Part 4: Evaluation and observability

### 4A. Evaluation without a backward pass

Evaluation sends activations forward, but no gradient ever comes back. That removes the event that training relies on to retire a forward send and its output, namely the returned output gradient, so simply turning off gradients is not enough. The PyTorch **forward-only draft** gives evaluation its own send waits and cleanup. The caller or the loss owns any outputs it needs, and FSDP finishes forward cleanup without expecting a backward. The draft also reuses dependency information instead of repeatedly walking large schedules.

There was also a memory opportunity. Evaluation and training never run at the same time, so they do not need separate space for temporary tensors. TorchTitan now shares one CUDA graph memory pool across the validation, training and optimizer graphs. After warmup, evaluation is captured before training, so later training gradients can reuse storage that evaluation no longer needs. The order matters because graphs replay at the addresses recorded during capture. Separate pools would be simpler but would reserve more memory.

![Figure 12: Forward-only send waits and the shared CUDA graph pool](/devlogs/images/distributed/pp_eval_shared_pool.png)

**Figure 12.** Top: evaluation needs its own forward-send wait because backward never runs. Bottom: memory regions (rows) over time. Separate pools reserve two regions that each sit idle half the time; TorchTitan’s shared pool reserves one region whose addresses hold validation temporaries during evaluation and training gradients afterwards. Schematic, not to scale.

A follow-up validation PR, still under review, avoids recreating workers and data sources between evaluations. It also supports validation batch sizes that differ from training, by keeping separate stage metadata and receive state.

**Code.** PyTorch: [forward-only draft #200643](https://github.com/pytorch/pytorch/pull/200643). TorchTitan: [shared graph pool #5241](https://github.com/pytorch/torchtitan/pull/5241), [validation follow-up #5326](https://github.com/pytorch/torchtitan/pull/5326).

### 4B. Tracing replayed work back to pipeline actions

Once the step replayed, we still had to be able to explain what it was doing. In eager mode, Python opens a trace range around each schedule action. Under CUDA graph replay those Python calls never run, so a GPU trace shows graph nodes executing but not which stage or microbatch they belong to.

Now PyTorch tags the GPU work with its PP action during capture, TorchTitan collects the mapping, and the profiler joins it to the replayed graph nodes. Backward work gets its own label instead of being attributed to the forward that built its autograd graph.

![Figure 13: Perfetto view of CUDA graph replay on PP ranks 0 and 1 of a PP4 training run](/devlogs/images/distributed/pp_cudagraph_trace_annotations.png)

**Figure 13.** Perfetto view of CUDA graph replay on PP ranks 0 and 1 of a PP4 training run. Capture associates each graph node with its PP label, so the replay trace shows the stage, action and microbatch of the GPU work. A label such as `PP:4F141` means stage 4, forward, microbatch 141.

**Code.** PyTorch: [capture annotations #195072](https://github.com/pytorch/pytorch/pull/195072). TorchTitan: [trace integration #4359](https://github.com/pytorch/torchtitan/pull/4359).
