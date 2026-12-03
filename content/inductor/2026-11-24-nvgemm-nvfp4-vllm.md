---
title: "Achieving SOTA NVFP4 Inference in vLLM with TorchInductor's NVGEMM CuTeDSL Backend"
date: 2026-11-24
author: "Michael Lazos (@mlazos)"
tags: [inductor, nvgemm, cutedsl, nvfp4, vllm, blackwell, autotuning, pdl]
---

> **TL;DR**
> * On an NVIDIA GB200, TorchInductor with NVGEMM reduced end-to-end NVFP4 inference latency relative to vLLM's FlashInfer CuTeDSL backend by a **median 3.40% E2E** across seven models up to batch size 128.
> * We observed up to **11.27% E2E** for Phi-4 reasoning-plus at batch 128 (595.67 ms to 528.55 ms). Torch exceeded a > 1% E2E speedup in 21 of the 28 configurations.
> * The work also made autotuning more reliable, improved candidate selection for decode shapes, and added PDL.

## Overview and Background

Previous post: [Generating State-of-the-Art GEMMs with TorchInductor's CuteDSL backend](https://pytorch.org/blog/gemms-torchinductor-cutedsl-backend/) (PyTorch Blog)

NVGEMM is a CuTeDSL GEMM backend for TorchInductor which integrates NVIDIA's [CUTLASS](https://github.com/NVIDIA/cutlass) operator library and CuTeDSL kernel implementations with Inductor's lowering, autotuning, and scheduling. The backend supports multiple matrix multiplication recipes, including narrow-width datatypes such as NVFP4.

NVFP4 stores two 4-bit values per byte and uses block scales plus global scaling factors. A vLLM NVFP4 linear prepares packed activations, packed weights, and their scales, then calls `torch._scaled_mm`. TorchInductor lowers that operation to compatible kernel candidates, benchmarks them, and caches the selected implementation. The ModelOpt global output factor initially appears as a multiply following the matrix multiplication.

This post describes the integration of NVFP4 into vLLM's Torch linear backend and the TorchInductor optimizations used to select and launch NVGEMM kernels on NVIDIA Blackwell GPUs. The implementation combines shape-specific candidate selection, output-scale fusion, and Programmatic Dependent Launch (PDL).

* **vLLM torch linear backend:** prepares the tensors and scaling arguments for `torch._scaled_mm`. The benchmark changes only the `nvfp4_w4a4` linear override.
* **Inductor graph passes:** recognize supported patterns around the matrix multiplication, including a scalar output multiply, and rewrite them before kernel lowering.
* **NVGEMM lowering and autotuning:** filter candidates by shape, data type, layout, and architecture; compile and benchmark eligible choices alongside other enabled backends; cache the selected implementation.
* **Code generation and scheduling:** emit the selected kernel and supported fused work, then coordinate dependencies with neighboring kernels. PDL is enabled only for compatible producers and consumers.

## Optimizations

### More reliable candidate measurements

Decode matrix multiplications can take only a few microseconds. At that scale, graph-launch overhead, replay policy, and cache state can change the ranking of candidates. The autotuning harness was updated to make those measurements consistent after some anomalies were observed ([PyTorch #194649](https://github.com/pytorch/pytorch/pull/194649)):

* **Worker measurement policy loaded at benchmark time.** Autotune workers are long-lived, so their settings could drift from the compiler's, and one candidate might be timed eagerly while another ran under CUDA graphs. Each request now sends its max-autotune and CUDA-graph policy to the worker, so every candidate is timed the same way.
* **Configurable replay count.** Eligible small NVFP4 decode problems use 16 GEMM invocations inside each captured graph for NVGEMM-only decisions and the folded output-scale path. The measured replay time is divided by that count. Repeating the GEMM reduces fixed graph replay overhead per reported invocation; using the same count keeps this overhead comparable across choices.
* **Weight and scale rotation.** During autotuning, rotation is enabled automatically for NVFP4 projections with 0 < M ≤ 256 when NVGEMM is the only autotune backend or the folded output-scale path is used. It cycles cloned weight and weight-scale buffers and distinct outputs, preserving their layouts. The folded output-scale ATen alternative uses the same policy. The heuristic targets a combined weight and weight-scale working set of at least twice L2 capacity, using up to 16 buffer sets. If the pool remains smaller than that target, eviction is not guaranteed.
* **Stream resolution at invocation.** A launcher that saves the current CUDA stream while it is constructed can later launch onto that stale stream during graph capture. The intended work can then escape capture or invalidate it. NVGEMM launch closures now obtain the current stream when invoked. The graph timing therefore captures work on the active stream, and synchronization after benchmarking exposes CUDA errors.

### Better candidate selection for decode shapes

For a projection `[M, K] × [K, N]`, M is the number of activation rows, K is the reduction dimension, and N is the output width. Decode typically has small M relative to K and N. Tile geometry, thread-block clusters, operand orientation, and prefetch behavior therefore affect utilization and data movement.

The candidate pool supplements the operator heuristic with guarded alternatives ([PyTorch #194652](https://github.com/pytorch/pytorch/pull/194652)):

* **Swap-AB variants:** exchange the physical operand roles and corresponding output orientation, offering different tiling choices for the same logical projection.
* **Prefetch variants:** prefetch input and block-scale tiles into the L2 cache ahead of their tensor memory accelerator (TMA) loads for supported NVFP4 shape families.
* **Supplemental shape families:** add candidates for observed projection shapes while retaining benchmark-based selection.

The pool starts with a capped set of heuristic-ranked candidates and adds guarded supplemental families and operator variants. Setup logs show 9–19 candidates benchmarked per decision.

### Output-scale fusion pattern matching

An unfused ModelOpt output scale requires a separate kernel to read, multiply, and write the matrix multiplication output. A post-gradient graph rewrite passes a supported scalar multiply into NVGEMM's native output-scale argument ([PyTorch #194651](https://github.com/pytorch/pytorch/pull/194651)). This removes a launch and an additional pass over the output when the rewrite applies.

The rewrite targets the NVFP4 recipe with a zero-dimensional CUDA FP32 scale. It excludes bias and fast-accumulation cases and preserves patterns needed by collective fusion. For query/key/value (QKV) projections, applying the scale before the output allows better benchmarking and candidate selection without enabling `benchmark_epilogue_fusion` - this is important to keep compile time competitive. Unsupported cases retain their existing lowering and epilogue-fused path.

**Example: scaling before QKV fan-out**

Here `a` and `b` are packed NVFP4 operands, `scale_a` and `scale_b` are their block scales, and `alpha` is a zero-dimensional CUDA FP32 global output factor. The output widths are illustrative:

```python
qkv = torch._scaled_mm(a, b, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.bfloat16)
qkv = qkv * alpha
q, k, v = torch.split(qkv, (4096, 1024, 1024), dim=-1)
```

The split creates three views consumed by the query, key, and value paths. The GEMM output therefore fans out to multiple consumers through the scaled projection. A template epilogue pass that requires a single consumer cannot carry the multiply through this pattern.

The graph rewrite recognizes the multiply before lowering and passes `alpha` to NVGEMM. The selected GEMM writes the scaled projection directly; the split remains a view operation. This eliminates the separate multiply kernel and its output read/write pass. Numerics are unchanged: the scale is still applied in the original order.

### Programmatic Dependent Launch

PDL allows a dependent kernel to begin eligible work before its producer has fully completed. The producer signals that dependent kernels may launch. The consumer waits for producer completion and memory visibility before accessing dependent data. This can overlap launch overhead and independent work with the producer's remaining execution ([PyTorch #197485](https://github.com/pytorch/pytorch/pull/197485)).

PDL support is threaded through autotuning, caching, code generation, and scheduling. NVGEMM supports two wait locations, entry and late, and a shape-based rule picks one.

* **NVGEMM dependency wait:** the default waits at kernel entry. The late-wait variant first performs independent descriptor, layout, and pipeline setup, then waits before loading dependency-produced inputs. This lets setup overlap with the preceding kernel while preserving data visibility. The global output factor is also loaded after the wait.
* **NVGEMM producer release:** near the end, after issuing output stores, each thread block reaches the dependent-launch trigger. This permits the next grid to begin eligible work. Its dependency wait supplies completion and memory visibility before it reads the output.
* **Triton consumer wait:** code generation examines buffer dependencies and inserts a wait before an access to producer output. It removes redundant waits; independent work can precede the required wait.

For PDL-enabled NVFP4 kernels with 1×16 block scaling, the late wait is selected for the following logical dimensions. Other eligible shapes use the entry wait.

| Activation rows M | Reduction width K |
| --- | --- |
| 0 < M ≤ 32 | K ≤ 4096 |
| 32 < M ≤ 64 | K ≤ 5120 |

These thresholds are hand-tuned from measured decode shapes.

A Triton consumer is eligible only when it has a real read-after-write dependency on a PDL-capable NVGEMM producer on the same stream and is a supported single-launch kernel. Workspace, combined-kernel, and multi-kernel cases are excluded. Eligible consumers include quantization, activation, reduction, and deferred alignment copies.

## Performance evaluation

### Benchmark configuration

The measurements use `vllm bench latency` on one NVIDIA GB200 GPU. The software stack is PyTorch `b767e2f97c3` (2.16.0a0), vLLM `ffdf26702`, CuTeDSL 4.8.1, NVGEMM operators 0.3.0, and FlashInfer 0.7.2.post1.

* **Workload:** input length 32 and output length 128, with detokenization disabled. Seven models use batches 8, 32, 64, and 128. We separately verified accuracy.
* **Backend comparison:** Torch versus the default vLLM `flashinfer_cutedsl` backend with FlashInfer tactic autotuning enabled. Attention, KV-cache, BF16, expert, sampling, and scheduling policies match. Independently tuned BF16 and expert kernels can differ.
* **GPU controls:** graphics clock target 1950 MHz, power cap 1120 W, and verified memory clock 3996 MHz. Actual clocks may run below target.

Latency covers prefill and generation of 128 output tokens, including attention, KV-cache work, normalization, quantization, linears, sampling, and scheduling. It excludes model loading, compilation, autotuning, warmup, and detokenization.

Nemotron-Nano-9B-v2 batches 64 and 128 required rebuilding BF16 epilogue-fusion (EFC) binaries before warmup to avoid a binary-cache reload error. Both backends retained selected tactics and NVFP4 binaries. No retuning occurred during the measured runs.

### End-to-end performance results

Displayed latencies are the average of fresh-process medians. The signed Torch reduction is `100 × (FlashInfer latency − Torch latency) / FlashInfer latency`; positive values favor Torch.

![End-to-end NVFP4 latency speedup: Torch (NVGEMM) vs FlashInfer CuTeDSL on GB200](/devlogs/images/inductor/2026-11-24-nvgemm-nvfp4-e2e-speedup.jpg)

The sole slowdown is on Nemotron-3, and the main reason for this is that the output projections are wrapped in an opaque MoE operator which prevents torch.compile from compiling the output projections. As a result, the main opportunities for speedup are run in eager, which does not fuse the output scale.

### Cold and cache-warm startup: Llama-3.1-8B, batch 32

Both backends were measured in fresh processes. Cold runs started with empty private compilation and tuning caches, including FlashInfer tactics, compiled kernels, generated sources, and cubins, plus Inductor, Triton, CuTeDSL, Quack, CUDA driver JIT, vLLM, Torch extensions, and FlashAttention caches. No installed FlashInfer AOT kernel cache was used. Installed packages, model/tokenizer assets, and the OS page cache remained available; required downloads and compilation were included.

The cache-warm runs reused the compilation and tuning caches populated by the corresponding cold runs. They also started in fresh processes, so model initialization and graph capture were still included. We observed no new logged Inductor tuning or FlashInfer kernel compilation in either cache-warm run. The vLLM model compilation cache was disabled in both runs; the cache-warm runs reused Inductor and kernel/tactic caches.

The configuration used Llama-3.1-8B NVFP4 at batch 32, dummy weights, 32 input tokens, 128 output tokens, O2, and static compile/capture size 32.

FlashInfer NVFP4 tuning was explicitly enabled with `VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=""`, matching the latency benchmark. This vLLM commit normally skips CuTeDSL GEMM tuning and uses the heuristic fallback because tuning JIT-compiles every tactic. These measurements use the tuned benchmark configurations.

| Compilation/tuning caches | Torch (s) | FlashInfer (s) |
| --- | --- | --- |
| Cold | 241.0 | 409.9 |
| Warm | 40.0 | 40.4 |

Startup time is measured from process launch through the first complete 128-token response. It includes imports, model initialization, compilation, autotuning, graph capture, and generation.

The cold logs record compilation of FlashInfer sampling, attention, and profiling utilities, as well as NVFP4 CuTeDSL tactics.

## Using NVGEMM with TorchInductor

### 1. Install dependencies

Use a recent PyTorch build with NVGEMM support on an NVIDIA Blackwell GPU. Install CuTeDSL and the CUTLASS operators package, including its PyTorch integration and matrix-multiplication heuristics:

```bash
python -m pip install -U nvidia-cutlass-dsl \
  "nvidia-cutlass-operators[torch,heuristics]"
```

For CUDA 13, install `nvidia-cutlass-dsl[cu13]` in place of `nvidia-cutlass-dsl`. The versions used for this post are listed in the benchmark setup.

### 2. Enable max-autotune

Add NVGEMM to the GEMM autotuning backend set before starting Python, then compile with max-autotune:

```bash
export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS=ATEN,TRITON,NVGEMM
```

In Python:

```python
import torch

compiled_model = torch.compile(model, mode="max-autotune", dynamic=False)
```

Inductor benchmarks eligible NVGEMM kernels alongside the other enabled backends and caches the selected implementation. The current integration requires static GEMM dimensions; `dynamic=False` specializes the example to its input shapes.

### 3. Use with vLLM

For NVFP4 inference in vLLM, enable Inductor max-autotune and select the Torch implementation for NVFP4 linears:

```bash
export TORCHINDUCTOR_MAX_AUTOTUNE=1
export VLLM_USE_AOT_COMPILE=0

vllm serve "$NVFP4_MODEL" -O2 \
  --kernel-config '{"linear_backend_per_quant":{"nvfp4_w4a4":"torch"}}'
```

Set `NVFP4_MODEL` to an NVFP4 checkpoint identifier or local path. The current NVGEMM path uses runtime JIT compilation, so this example disables vLLM's AOT compilation.

**Planned default.** NVGEMM will become part of Inductor's default max-autotune backend set on Blackwell, removing the need to add it explicitly.

## Future work

* **AOTI support.** AOTI is not currently supported, but a CuTeDSL avenue for AOTI kernels could be reused here: `export_to_c` and TVM FFI can implement this. The pieces exist, but they need to be wired through Inductor.
* **Reduce initialization cost.** Break down cold-start cost (compilation, preparation, benchmarking) across more models, and evaluate candidate pruning and reusable Inductor caches while checking steady-state performance.
* **Evaluate BF16 profiling caps.** More aggressive candidate caps reduced tuning time in exploratory runs, but need broader coverage and steady-state validation before adoption.
* **Improve large-batch coverage and throughput.** Explore candidate selection and fusion at larger batch sizes, including 256. Evaluate kernel throughput as well as end-to-end latency.
* **Expand shape coverage.** Validate new projection shapes against the current candidate policy within a bounded search budget. Evaluate learned ranking, such as a decision tree, to remove manual heuristics.
