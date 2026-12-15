---
title: "Weight and Gradient Dtypes in FSDP2 and Pipeline Parallelism"
date: 2026-12-14
author: "Wei Feng (@weifengpy), Animesh Jain (@anijain2305), Sanket Purandare (@sanketpurandare), Chien-Chin Huang (@fegin), Anshul Sinha (@anshul-si), Jeffrey Wan (@soulitzer), Driss Guessous (@drisspg), Tianyu Liu (@tianyu-l)"
tags: [distributed, fsdp, pipeline-parallelism, mixed-precision, torchtitan, mxfp8]
---

> **TL;DR** – With FSDP2, your model owns the storage dtypes (`param.dtype` for master weights, `param.grad_dtype` for the gradients the optimizer reads), and `MixedPrecisionPolicy` owns the transient ones (`param_dtype` for all-gather and compute, `reduce_dtype` for the unsharded gradient, its accumulation and the reduce-scatter); FSDP2 bridges the two by setting the unsharded weight's `grad_dtype`. This post walks through that contract for microbatch gradient accumulation and pipeline parallelism, custom kernels that fuse weight-gradient accumulation, and MXFP8, using TorchTitan's DeepSeek-V3 recipes.

## 1 Why Mixed Precision {#section-1}

**Mixed precision follows one rule: multiply in narrow formats, add in wide ones.** A multiplier's area and energy grow roughly with the square of its significand width, an adder's only linearly, and each product's rounding error is relative to that product and roughly zero-mean, so narrow multiplies are fast and their errors largely cancel over a dot product. A sum's rounding error is relative to the running total instead, so a narrow accumulator drops small addends once the total is large; Tensor Cores therefore multiply BF16 inputs and accumulate in FP32.

**In a training step, the rule leaves four dtypes to choose, and a mixed-precision recipe is one choice for each.** They are the four boxes of [Figure 1](#figure-1):

- **What dtype stores the weights the optimizer updates?** Wide. BF16 keeps 8 significant bits, so it rounds away updates below a fraction of a percent of the weight, like weight decay's shrinkage; the optimizer updates FP32 master weights (its moments tolerate BF16).
- **What dtype are weights all-gathered and computed in?** Narrow. The matmul reads only BF16 bits, so FSDP2 casts before the all-gather, which halves its bytes. Going below BF16 before the all-gather is quantization (MXFP8, [Section 6](#section-6)).
- **What dtype are gradients accumulated and reduce-scattered in?** Wide, because both are additions. In most layers, the weight-gradient (WGRAD) GEMM multiplies BF16 activations by BF16 output gradients and accumulates over every token in FP32, but writing the result in BF16 rounds that sum. Layers with FP32 outputs, such as the MoE router and the LM head, are the exception: their output gradients are FP32 ([torchtitan #4923](https://github.com/pytorch/torchtitan/pull/4923)). A BF16 reduce-scatter halves traffic but rounds the cross-rank sum ([Section 7](#section-7)).
- **What dtype does the optimizer read?** The weights' dtype, unless you set `param.grad_dtype`; the common reason is FP32 gradients on BF16 weights ([Section 3.2](#section-3-2)).

**This is not `torch.autocast`.** Autocast picks per-op activation dtypes; this guide covers weight and gradient dtypes.

## 2 Who Owns Each Dtype: Your Model vs. FSDP2 {#section-2}

![Figure 1: One training step and its four knobs](/devlogs/images/distributed/grad_dtype_boundaries.png)

<a id="figure-1"></a>**Figure 1:** One training step and its four knobs. Green: set by your model. Blue: used by `MixedPrecisionPolicy` only while unsharded. Grey: TorchTitan's DeepSeek-V3 (DSv3) values and `PrecisionConfig` fields ([Section 7](#section-7)).

**Separate *storage* (master) precision from transient *compute and communication* precision.** PyTorch splits dtype ownership across two layers:

- **Your `nn.Module` owns the storage dtypes and the optimizer boundary.** The plain PyTorch tensor attributes `param.dtype` and `param.grad_dtype` declare the sharded master weights and the optimizer-facing sharded gradients, matching single-device semantics whenever FSDP2 does not override them.
- **FSDP2's `MixedPrecisionPolicy` owns transient compute and communication dtypes.** Passed as `fully_shard(model, mp_policy=...)`, its `param_dtype` sets the unsharded compute and all-gather weights, while `reduce_dtype` sets one unified precision for unsharded gradients, microbatch accumulation, and reduce-scatter.

**`grad_dtype` lets a gradient be wider than its weight.** It is an ordinary tensor attribute ([pytorch #164751](https://github.com/pytorch/pytorch/pull/164751), PyTorch 2.10): left unset, autograd produces a parameter's gradient in `param.dtype`; set, autograd casts the gradient to `grad_dtype`. FSDP2 needs it because the unsharded weight is narrow (BF16) while accumulation and the reduce-scatter are additions that want FP32 ([Section 1](#section-1)).

<a id="listing-1"></a>**Listing 1:** A two-layer MLP under FSDP2, one unit per layer, with the four dtypes of [Figure 1](#figure-1)

```python
# Two-layer MLP, FP32 weights (P_S, the master weights); run on every rank (e.g. torchrun)
model = nn.Sequential(nn.Linear(4096, 4096), nn.ReLU(), nn.Linear(4096, 4096))
mp_policy = MixedPrecisionPolicy(
    param_dtype=torch.bfloat16,  # P_C: all-gather, forward and backward in BF16
    reduce_dtype=torch.float32)  # G_C: unsharded grad, unsharded accumulation, reduce-scatter
for module in (model[0], model[2], model):  # bottom-up: one unit per layer, then the root
    fully_shard(module, mp_policy=mp_policy)
# param.grad_dtype is unset, so G_S = P_S = FP32: the optimizer reads FP32 gradients
```

<a id="table-1"></a>**Table 1:** Notation for the four dtypes of [Listing 1](#listing-1) and [Figure 1](#figure-1).

| Symbol | Knob | Owner | Used for | Left unset |
|---|---|---|---|---|
| P<sub>S</sub> | `param.dtype` | your model | sharded (master) weight; optimizer update | the model's dtype |
| P<sub>C</sub> | `mp_policy.param_dtype` | FSDP2 | all-gather, forward, backward | P<sub>S</sub> |
| G<sub>C</sub> | `mp_policy.reduce_dtype` | FSDP2 | unsharded gradient, unsharded accumulation, reduce-scatter | G<sub>S</sub> |
| G<sub>S</sub> | `param.grad_dtype` | your model | sharded gradient (optimizer input) | P<sub>S</sub> |

**FSDP2 connects the two boundaries by setting the *unsharded* parameter's `grad_dtype`.** [Figure 1](#figure-1) walks through one step for either weight of [Listing 1](#listing-1): ① cast and all-gather, ② forward and backward, ③ reduce-scatter, ④ optimizer step. Custom layers ([Section 5](#section-5)), microbatch accumulation and pipelining ([Section 4](#section-4)), and single-device training follow the same contract.

## 3 Configuring Weight and Gradient Dtypes {#section-3}

### 3.1 Weights: `param.dtype` (P<sub>S</sub>) and `MixedPrecisionPolicy.param_dtype` (P<sub>C</sub>) {#section-3-1}

**Four public knobs set every dtype in a step: the four boxes of [Figure 1](#figure-1).** Each row pairs a storage dtype your model declares (green) with the transient dtype FSDP2 uses while the parameter is unsharded (blue). The notation says which: P for the parameter and G for its gradient, subscript S for storage and C for compute and communication ([Table 1](#table-1)). This subsection covers the weight row, which has two dtypes: P<sub>S</sub> while sharded, and P<sub>C</sub> only while unsharded.

- **Storage: `param.dtype` (P<sub>S</sub>).** Your model decides it, as constructed or through `model.to(...)` or `model.bfloat16()`. FSDP2 shards the parameter in P<sub>S</sub> and the optimizer updates that shard, so P<sub>S</sub> is the precision of your master weights: FP32 in TorchTitan, or BF16 to drop the FP32 master copy ([Section 7](#section-7)).
- **Compute: `param_dtype` (P<sub>C</sub>).** Before a unit's forward, FSDP2 casts its local shards to P<sub>C</sub> and all-gathers them (MXFP8 weights are quantized instead; [Section 6](#section-6)), so the all-gather moves P<sub>C</sub> bytes and forward and backward run on a P<sub>C</sub> weight. The unsharded copy is transient: FSDP2 frees it after forward and re-gathers it for backward (`reshard_after_forward=True`), or keeps it until backward ends. The sharded P<sub>S</sub> weight never changes dtype. Left unset, P<sub>C</sub> equals P<sub>S</sub> and nothing is cast.
- **Inputs follow P<sub>C</sub>.** With `cast_forward_inputs=True` (the default), FSDP2 also casts each unit's floating-point forward inputs to P<sub>C</sub>, so activations stay in P<sub>C</sub>.
- **Per-parameter compute dtype.** The keyword-only `param_dtype_override_fn` on `MixedPrecisionPolicy` ([pytorch #196626](https://github.com/pytorch/pytorch/pull/196626)) keeps selected weights, such as norms or routers, in their storage dtype for all-gather and compute inside the same FSDP2 unit. FSDP2 calls it once per parameter when `fully_shard` is applied; it must return the same value on every rank (documented, not checked) and may return only `None`, `param_dtype`, or the parameter's own dtype ([Listing 2](#listing-2)). Inputs are still cast to `param_dtype`, so a module that keeps an FP32 weight must cast its own input (a plain `nn.Linear` raises otherwise).

### 3.2 Gradients: `reduce_dtype` (G<sub>C</sub>) and `param.grad_dtype` (G<sub>S</sub>) {#section-3-2}

**Gradients mirror weights** (the gradient row of [Figure 1](#figure-1))**: G<sub>C</sub> while unsharded, G<sub>S</sub> once sharded.** G<sub>C</sub> is `reduce_dtype`. Left unset, G<sub>C</sub> follows `param.grad_dtype`, else P<sub>S</sub>. G<sub>S</sub> is `param.grad_dtype`; left unset, it is P<sub>S</sub>. FSDP2 sets the unsharded weight's `grad_dtype` to G<sub>C</sub> (the bridge in [Figure 1](#figure-1)), so one dtype, G<sub>C</sub>, covers the unsharded `param.grad`, microbatch accumulation into it, and the reduce-scatter (with HSDP, also the cross-replica all-reduce); [Section 4](#section-4) covers when FSDP2 defers the cast to G<sub>C</sub>. After the reduction, FSDP2 casts each shard to G<sub>S</sub>, the dtype the optimizer reads. P<sub>C</sub> (`param_dtype`) never decides a gradient dtype unless `grad_dtype` is explicitly `None` (below). [Table 2](#table-2) lists the four combinations.

<a id="table-2"></a>**Table 2:** Gradient dtypes for each combination of the two gradient knobs, written as unsharded gradient, accumulation and reduce-scatter dtype → sharded gradient dtype; the arrow is FSDP2's cast after the reduce-scatter. Colors as in [Figure 1](#figure-1).

|  | `reduce_dtype` unset | `reduce_dtype` = G<sub>C</sub> |
|---|---|---|
| **`param.grad_dtype` unset**<br>most models | <span style="color:#2DA44E">P<sub>S</sub></span> → <span style="color:#2DA44E">P<sub>S</sub></span><br>accumulates in P<sub>S</sub> even when P<sub>C</sub> is narrower | <span style="color:#2F81F7">G<sub>C</sub></span> → <span style="color:#2DA44E">P<sub>S</sub></span><br>TorchTitan's default (FP32 → FP32) |
| **`param.grad_dtype` = G<sub>S</sub>** | <span style="color:#2DA44E">G<sub>S</sub></span> → <span style="color:#2DA44E">G<sub>S</sub></span><br>reduce-scatter promoted if the unit mixes dtypes | <span style="color:#2F81F7">G<sub>C</sub></span> → <span style="color:#2DA44E">G<sub>S</sub></span><br>a narrower G<sub>C</sub> is cast back to G<sub>S</sub> |

**Mixed gradient dtypes in one FSDP2 unit are promoted, not rejected.** When `reduce_dtype` is unset and the parameters of one unit have different gradient dtypes (e.g. `param.grad_dtype` = FP32 on the norms of a BF16 model), FSDP2 reduce-scatters the unit in `torch.promote_types` of those dtypes (one fused copy-in kernel on CUDA), then casts each shard back to its own G<sub>S</sub> or P<sub>S</sub>.

**Most models leave `param.grad_dtype` unset; setting it decouples the gradient dtype from the weight dtype.** The common case is FP32 gradients on BF16 weights, for example so the optimizer reads FP32 gradients without FP32 master weights ([Table 4](#table-4)), so microbatches accumulate and reduce-scatter in FP32 when `reduce_dtype` is unset ([Table 2](#table-2)), or so selected parameters such as norms get a different gradient dtype from the rest of their unit. Autograd applies its cast in the engine ([pytorch #164751](https://github.com/pytorch/pytorch/pull/164751)), so it also covers `torch.autograd.grad`; FSDP2 preserves whichever state you choose ([pytorch #194434](https://github.com/pytorch/pytorch/pull/194434), using the override flag exposed by [pytorch #197504](https://github.com/pytorch/pytorch/pull/197504)).

- **Unset (the default, and what most models use).** Gradients follow `param.dtype`, including after `model.bfloat16()` or `model.to(...)`, so FP32 master weights get FP32 gradients. TorchTitan never sets `param.grad_dtype`.
- **An explicit dtype G<sub>S</sub>** makes autograd cast incoming gradients to G<sub>S</sub> and survives dtype conversions; under FSDP2 it is also inherited by the parameter that `load_state_dict(assign=True)` registers (plain eager `assign=True` drops it). Assigning a `.grad` of another dtype raises.

**Explicit `None` is rare to set but common to read.** FSDP2 sets it on the unsharded weight while it defers the upcast ([Section 4](#section-4)), so custom kernels must handle it ([Section 5](#section-5)). If you set it on a parameter yourself, autograd stops casting, and the sharded gradient keeps the dtype FSDP2 reduced it in instead of being cast to P<sub>S</sub>: G<sub>C</sub> if set, otherwise the backward's dtype (usually P<sub>C</sub>, promoted if the unit mixes dtypes). The rest of the guide uses only the two states above.

### 3.3 Putting it together {#section-3-3}

[Listing 2](#listing-2) combines Sections [3.1](#section-3-1) and [3.2](#section-3-2) for a DeepSeek-V3-style MoE model.

<a id="listing-2"></a>**Listing 2:** Configuring the dtype contract on raw FSDP2 (DeepSeek-V3-style wrapping)

```python
# dp_mesh: 1D mesh over all data-parallel ranks
# ep_mesh: 2D mesh ("edp_shard", "ep"); routed experts are already DTensors
#          sharded over "ep" by expert parallelism

# 1. One dtype policy for every FSDP2 unit: BF16 compute, FP32 reduction;
#    keep norms and routers in FP32
keep_fp32 = {p for n, p in model.named_parameters()
             if "norm" in n or "router" in n}
mp_policy = MixedPrecisionPolicy(
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.float32,
    param_dtype_override_fn=lambda p: p.dtype if p in keep_fp32 else None,
)

# 2. Optional: set the sharded grad_dtype before the first forward
#    (only needed when the sharded grad dtype differs from param.dtype)
for p in model.parameters():
    p.grad_dtype = torch.float32

# 3. Wrap bottom-up, DeepSeek-V3 style: routed experts shard over
#    "edp_shard" (2D with their EP sharding), the rest of each block on
#    the 1D dp_mesh; the root unit picks up embeddings and the output head
for block in model.layers:
    if block.moe is not None:
        fully_shard(block.moe.experts, mesh=ep_mesh["edp_shard"],
                    mp_policy=mp_policy)
    fully_shard(block, mesh=dp_mesh, mp_policy=mp_policy)
fully_shard(model, mesh=dp_mesh, mp_policy=mp_policy)
```

**Set these dtypes any time before the first forward.** FSDP2 captures `param.dtype` and `param.grad_dtype` at lazy initialization, so `model.to(...)`, `load_state_dict(assign=True)`, or assigning `grad_dtype` after `fully_shard` is honored, while changing them mid-training is not supported ([Listing 2](#listing-2)).

**Wrap one FSDP2 unit per transformer block, bottom-up.** [Listing 2](#listing-2) follows TorchTitan's DeepSeek-V3 layout. Dense parameters (attention, norms, router, shared experts) shard over the 1D data-parallel mesh. Routed experts are already sharded over `ep` by expert parallelism; they form their own unit on `edp_shard`, which gives them a 2D (`edp_shard`, `ep`) layout. The root `fully_shard(model)` picks up the embeddings and the output head. Every unit takes the same `mp_policy`, and each unit all-gathers and reduce-scatters its parameters as one group, so the gradient rules of [Section 3.2](#section-3-2) (including promotion in mixed units) apply per unit. TorchTitan (`f663a98`) instead keeps each MoE block a single unit and picks the mesh per parameter through `shard_placement_fn`, whose per-parameter mesh needs the private `ShardPlacementResult`; the nested experts unit gets the same placement with public APIs only.

## 4 Microbatch Gradient Accumulation and Pipeline Parallelism {#section-4}

![Figure 2: Microbatch accumulation with BF16 compute and FP32 reduction](/devlogs/images/distributed/grad_dtype_pp_accum.png)

<a id="figure-2"></a>**Figure 2:** Microbatch accumulation with BF16 compute and FP32 reduction. Extension-backed linears read a pinned FP32 `grad_dtype` and fuse accumulation into the GEMM. BF16 layers defer the upcast to `AccumulateGrad`; under pipelining schedules their first microbatch is widened by `post_backward`. A custom fused BF16 linear ([Listing 3](#listing-3)) follows lanes 2–3 on microbatch 1 and fuses microbatches 2+ into the FP32 `param.grad`.

**Gradient accumulation keeps the running sum either sharded, in G<sub>S</sub>, or unsharded, in G<sub>C</sub>.** `set_requires_gradient_sync` decides which, whoever calls it: a training loop or a pipeline schedule. Either way, the reduce-scatter runs in G<sub>C</sub>. TorchTitan chooses with `parallelism.fsdp_defer_gradient_reduction` ([torchtitan #4658](https://github.com/pytorch/torchtitan/pull/4658)):

- **Sharded accumulation (default): one reduce-scatter per microbatch, running sum in G<sub>S</sub>.** Every backward reduces: the unsharded gradient is reduce-scattered in G<sub>C</sub>, cast to G<sub>S</sub> (else P<sub>S</sub>), and added to the sharded `param.grad`. Weights and gradients go back to sharded after every microbatch, at the cost of one reduce-scatter per microbatch. A narrower G<sub>S</sub>, such as BF16, rounds the running sum; `param.grad_dtype = torch.float32` keeps it in FP32 ([Section 3.2](#section-3-2)).
- **Unsharded accumulation (deferred): one reduce-scatter per step, running sum in G<sub>C</sub>.** Without pipelining, the trainer calls `set_requires_gradient_sync`, `set_reshard_after_backward` and `set_is_last_backward` before each microbatch with whether it is the last one, so weights and gradients stay unsharded in between. The unsharded `param.grad` itself holds the running sum, with no separate buffer ([pytorch #194434](https://github.com/pytorch/pytorch/pull/194434)), so code that reads `param.grad`, such as a custom kernel, can add into it in place ([Section 5](#section-5)); the last backward reduce-scatters it once.

**By default, a pipeline schedule accumulates unsharded within one `step()`; across `step()` calls, `finalize_gradients` chooses.** Every schedule in `torch.distributed.pipelining` (GPipe, 1F1B, Interleaved 1F1B, Zero-Bubble, DualPipeV) calls `set_requires_gradient_sync(False)` and `set_reshard_after_backward(False)` right before each microbatch's backward, so weights stay unsharded and no microbatch reduce-scatters. Only the stage's gradient-reduction action (`REDUCE_GRAD`, after its last backward) turns sync back on and calls `FSDPModule.finalize_backward(async_op=True)`, which issues one reduce-scatter per FSDP parameter group ([#196640](https://github.com/pytorch/pytorch/pull/196640), [#196724](https://github.com/pytorch/pytorch/pull/196724)). `step(..., finalize_gradients=True)`, the default, does this at the end of every call, so repeated calls accumulate sharded in G<sub>S</sub>; `False` keeps accumulating unsharded until a later call with `True` ([#196641](https://github.com/pytorch/pytorch/pull/196641); TorchTitan: `fsdp_defer_gradient_reduction`). [pytorch #203431](https://github.com/pytorch/pytorch/pull/203431) (open) adds `FSDPPolicy(reduce="microbatch")`, which reduce-scatters every microbatch: sharded accumulation in G<sub>S</sub>.

**What the training loop sees: when accumulation ends, `param.grad` is the sharded gradient in G<sub>S</sub> (else P<sub>S</sub>).** The mode and the schedule change only where the running sum lives until then (sharded in G<sub>S</sub>, or unsharded in G<sub>C</sub>) and how many reduce-scatters run. A standard layer's weight gradient is rounded once, to P<sub>C</sub>, where its GEMM writes it; every sum after that runs in G<sub>C</sub> or G<sub>S</sub>. A custom layer can skip that rounding by writing G<sub>C</sub> directly ([Section 5](#section-5)).

**Custom layers also see `weight.grad_dtype`: in forward it is G<sub>C</sub> or `None`, and honoring either is correct.** `None` means “return the gradient in the compute dtype P<sub>C</sub>”: autograd skips its cast, and the gradient is widened to G<sub>C</sub> later: by `AccumulateGrad` when it adds into an unsharded running sum, otherwise by FSDP2 (below). Any parameter whose G<sub>C</sub> is wider than P<sub>C</sub> can read `None`, except two kinds that always read G<sub>C</sub>: *extension-backed* parameters, whose sharded tensor implements FSDP2's all-gather extension hooks, such as MXFP8 weights ([#200196](https://github.com/pytorch/pytorch/pull/200196), [Section 6](#section-6)), and DTensor parameters replicated on a non-data-parallel mesh dimension, such as tensor-parallel norms ([#198668](https://github.com/pytorch/pytorch/pull/198668)). [Section 5](#section-5) covers how a layer honors it.

**FSDP2 internals: why the unsharded weight's `grad_dtype` is often `None`** ([pytorch #198668](https://github.com/pytorch/pytorch/pull/198668)). `None` skips autograd's cast, saving a kernel and a G<sub>C</sub> copy per gradient, when a later kernel widens the gradient anyway. So in `pre_forward`, FSDP2 sets `grad_dtype` to `None` if sync is on (the reduce-scatter copy-in widens it, [#200179](https://github.com/pytorch/pytorch/pull/200179)) or a running sum already exists (`AccumulateGrad` adds into it), and to G<sub>C</sub> otherwise; every `post_backward` resets it to G<sub>C</sub>. Under a pipeline schedule:

- **A microbatch's backward can see G<sub>C</sub> after its forward saw `None`.** Microbatches in flight share one unsharded parameter, so a backward sees G<sub>C</sub> if another microbatch's `post_backward` ran after its forward and no forward ran since. Autograd then casts, so `param.grad` is unchanged; a custom layer reads `grad_dtype` once, in forward ([Section 5](#section-5)).
- **With default accumulation, microbatch 1's gradient starts the running sum.** Schedules turn sync off only right before each backward, so its forward gets `None`; with no running sum yet, `post_backward` widens its P<sub>C</sub> gradient to G<sub>C</sub>. Without pipelining, deferred accumulation turns sync off before the forward, so microbatch 1 gets G<sub>C</sub> ([Figure 2](#figure-2)).

**Known limitation, not yet solved: split-backward schedules cannot fuse WGRAD accumulation in place.** Their weight gradients are still correct and still accumulate in G<sub>C</sub>; what they lose is the fused, in-place accumulation of [Section 5](#section-5). The Zero-Bubble schedules (`ScheduleInterleavedZeroBubble`, `ScheduleZBVZeroBubble`) and part of `ScheduleDualPipeV`'s chunks split each backward into an input pass and a later weight pass through `torch.autograd.grad` (`stage_backward_weight`), the dI/dW split that runs the autograd engine twice. Outside a forward and its backward, FSDP2 restores `grad_dtype` to G<sub>C</sub>, and autograd applies it in the engine ([Section 3.2](#section-3-2)), so the weight pass receives a G<sub>C</sub> `dw` and adds it into `weight.grad` separately. Because `torch.autograd.grad` never invokes `AccumulateGrad`, a custom backward that clears `weight.grad` and returns the buffer ([Listing 3](#listing-3)) would drop earlier microbatches, so TorchTitan disables `inplace_wgrad_accum` on any schedule with weight-only backward actions. Supporting the in-place protocol in the weight pass remains to be done.

## 5 Custom Kernels: Reading `grad_dtype` and Fusing WGRAD {#section-5}

**Returning the weight gradient in any dtype is always correct — autograd casts it to `grad_dtype`.** Returning the wider target dtype directly from the GEMM is an optional optimization: it avoids rounding each microbatch's weight gradient to BF16 before it is added, and it saves autograd's separate cast kernel. The gain is mainly precision ([Section 1](#section-1)). A layer that does this follows four rules:

- **Read `weight.grad_dtype` once, in `forward`.** The value read in forward is FSDP2's decision for that microbatch. With several microbatches in flight, another microbatch's forward or `post_backward` can change `grad_dtype` before this microbatch's backward runs, because all of them share one unsharded parameter ([Section 4](#section-4)).
- **Treat `None` as “return the compute dtype”.** FSDP2 widens the gradient later, more cheaply than a separate cast. When P<sub>C</sub> is narrower than G<sub>C</sub>, most parameters read G<sub>C</sub> only on microbatch 1 with gradient sync turned off before the forward, and `None` otherwise ([Section 4](#section-4)); extension-backed parameters always read G<sub>C</sub> ([Figure 2](#figure-2)).
- **To accumulate in place, return the buffer.** Keep the leaf `weight` on `ctx` directly, not through `save_for_backward` (saved-tensor hooks may unpack a different object). When `weight.grad` exists, add the new WGRAD into it in place, set `weight.grad` to `None`, and return the buffer, so `AccumulateGrad` reattaches it instead of adding it twice. TorchTitan's MXFP8 and BF16 linears use this protocol ([torchtitan #4911](https://github.com/pytorch/torchtitan/pull/4911), [torchtitan #5250](https://github.com/pytorch/torchtitan/pull/5250)); Animesh Jain's [DevLog post](https://docs.pytorch.org/devlogs/distributed/2026-11-12-mxfp8-in-torchtitan/) walks through it for MXFP8. Split-backward schedules cannot use it ([Section 4](#section-4)).
- **Pass `out_dtype=` only when it differs from the input dtype**: CPU has no `mm` or `addmm` kernel with `out_dtype`.

<a id="listing-3"></a>**Listing 3:** A custom linear that reads `grad_dtype` in forward and fuses WGRAD accumulation (simplified from TorchTitan's `_LinearFunction`, [#5250](https://github.com/pytorch/torchtitan/pull/5250))

```python
class FusedWgradLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        ctx.weight_param = weight  # exact leaf parameter for .grad mutation
        ctx.wgrad_dtype = weight.grad_dtype or weight.dtype
        return x @ weight.t()

    @staticmethod
    def backward(ctx, grad_out):
        x, w_saved = ctx.saved_tensors
        weight = ctx.weight_param
        g2 = grad_out.reshape(-1, grad_out.shape[-1])
        x2 = x.reshape(-1, x.shape[-1])
        grad_x = (g2 @ w_saved).view(x.shape)
        grad = weight.grad
        if grad is None:  # first microbatch: emit wgrad_dtype from GEMM
            if ctx.wgrad_dtype == x2.dtype:
                grad_w = g2.t().mm(x2)
            else:
                grad_w = torch.mm(g2.t(), x2, out_dtype=ctx.wgrad_dtype)
        else:  # later microbatches: fuse into epilogue, clear .grad
            if grad.dtype == x2.dtype:
                torch.addmm(grad, g2.t(), x2, out=grad)
            else:
                torch.addmm(grad, g2.t(), x2, out_dtype=grad.dtype, out=grad)
            weight.grad = None
            grad_w = grad
        return grad_x, grad_w
```

**Keep fused-WGRAD layers out of `torch.compile` for now.** `torch.compile` does not trace `grad_dtype` yet, so a compiled region rounds a custom FP32 WGRAD to BF16 and rejects in-place accumulation.

## 6 Worked Example: MXFP8 Linear {#section-6}

**An MXFP8 linear uses both mechanisms of this guide: an FSDP2 all-gather extension at the unsharded-weight boundary, and a WGRAD that reads `weight.grad_dtype`.** Master storage, accumulation, reduce-scatter and the optimizer are untouched. TorchTitan enables it with `MXFP8LinearTransform`. It is a prototype (no backward-compatibility guarantees) that needs an NVIDIA B200 (SM100) or newer GPU, a PyTorch nightly and TorchAO 0.18 or later, and it accepts only BF16 activations and weights. Animesh Jain's PyTorch DevLog post [“Making MXFP8 Work in TorchTitan”](https://docs.pytorch.org/devlogs/distributed/2026-11-12-mxfp8-in-torchtitan/) covers the parameter lifecycle this section relies on. For the format itself, its kernels and measured speedups, see TorchTitan's [MXFP8 README](https://github.com/pytorch/torchtitan/blob/f663a988b3ad5646d86a4a76db25e73fabb33909/torchtitan/quantization/mxfp8/README.md), TorchAO's [`mx_formats`](https://github.com/pytorch/ao/tree/main/torchao/prototype/mx_formats) prototype, and the OCP MX specification and PyTorch blog post in [Section 8](#section-8).

**At the weight boundary,** TorchTitan's sharded-tensor wrapper (`torchtitan/quantization/_fsdp_tensor.py`) implements the `fsdp_pre_all_gather` / `fsdp_post_all_gather` hooks. The pre-all-gather hook casts the FP32 shard to `param_dtype` (BF16); the post-all-gather hook quantizes the BF16 weight into one E4M3 data tensor in 32×32 square tiles — transpose-invariant, so the forward GEMM uses a `.t()` view of the same allocation as the input-gradient GEMM — plus two swizzled E8M0 scale tensors (forward and input-gradient layouts). `fsdp_should_release_all_gather_outputs_after_post_all_gather` returns `True`, so the temporary BF16 all-gather buffer is freed immediately. The subclass reports `torch.bfloat16` as its logical dtype.

<a id="table-3"></a>**Table 3:** Dtype at each stage of a TorchTitan MXFP8 linear under FSDP2 (P<sub>S</sub>=FP32, P<sub>C</sub>=BF16, G<sub>C</sub>=FP32).

| Stage | Hook / op | Format & dtype |
|---|---|---|
| **Pre-all-gather** | `fsdp_pre_all_gather` | FP32 shard cast to P<sub>C</sub> (BF16); all-gather in BF16 |
| **Post-all-gather** | `fsdp_post_all_gather`, then release the BF16 buffer | E4M3 data (32×32 tiles) + 2 E8M0 scale layouts; logical dtype BF16 |
| **Fwd & bwd** | `F.scaled_mm` (microbatch 1), `F.scaled_addmm_` (2+) | WGRAD in the pinned `weight.grad_dtype` (FP32) → FP32 `param.grad` |
| **Reduce & step** | FSDP2 reduce-scatter → optimizer | FP32 reduce-scatter → sharded grad (G<sub>S</sub> or P<sub>S</sub>) → FP32 weights |

- **MXFP8 weights read G<sub>C</sub> in every forward.** FSDP2 never defers the upcast on extension-backed parameters, so `weight.grad_dtype` stays pinned to G<sub>C</sub> (e.g. FP32) on every microbatch, forward and backward ([Figure 2](#figure-2), top lane).
- **`MXFP8Linear` follows [Section 5](#section-5).** It captures `ctx.wgrad_dtype = weight.grad_dtype or weight.dtype` in forward, calls `F.scaled_mm(..., output_dtype=ctx.wgrad_dtype)` when no running gradient exists, and fuses later microbatches in place with `F.scaled_addmm_` ([torchtitan #4911](https://github.com/pytorch/torchtitan/pull/4911)). Pass `output_dtype` explicitly: `F.scaled_mm` defaults to BF16. The WGRAD dtype follows G<sub>C</sub>: TorchTitan's DeepSeek-V3 671B recipes set `reduce_dtype="bfloat16"`, so their MXFP8 WGRAD is BF16.
- **Quantize before all-gather to cut bytes.** TorchTitan quantizes *after* all-gather today; the same extension API allows quantizing *before* all-gather to roughly halve all-gather bytes without changing master storage, accumulation, reduce-scatter, or optimizer behavior.

## 7 Production Recipes (TorchTitan DeepSeek-V3) {#section-7}

**Each row of [Table 4](#table-4) is a DeepSeek-V3 config function in TorchTitan** (`torchtitan_recipes/models/deepseek_v3.py` at `f663a98`), described by the knobs it changes relative to the baseline. `PrecisionConfig` exposes `dtype` → P<sub>S</sub>, `param_dtype` → P<sub>C</sub> and `reduce_dtype` → G<sub>C</sub>, each `"bfloat16"` or `"float32"` and always explicit. An explicit `param.grad_dtype` has no config field: set it in your own code after the model is built and before the first forward. Optimizer state dtypes are the optimizer's own setting: they follow the sharded weights and gradients (P<sub>S</sub>, G<sub>S</sub>) and options such as AdamW's `moment_dtype`, never `MixedPrecisionPolicy`.

<a id="table-4"></a>**Table 4:** DeepSeek-V3 recipes in TorchTitan, plus the no-master-weights variant.

| Recipe | Knobs | Compute | Accum & RS | Sharded grad / optimizer |
|---|---|---|---|---|
| **Baseline**<br>`deepseek_v3_671b()` | `PrecisionConfig` defaults (P<sub>S</sub>=FP32, P<sub>C</sub>=BF16, G<sub>C</sub>=FP32); AdamW; Interleaved 1F1B PP | BF16; the MoE router gate (`HiMidLoLinear`) emits FP32 | FP32 | FP32 grads and AdamW moments |
| **MXFP8**<br>`deepseek_v3_671b_dist_moe_mxfp8()` | `reduce_dtype="bfloat16"`, `moment_dtype="bfloat16"`, `fsdp_defer_gradient_reduction=True`; MXFP8 dense linears (including the LM head) and MXFP8 experts; SM100 or newer ([Section 6](#section-6)) | MXFP8 (reports BF16) | BF16; WGRAD follows G<sub>C</sub> | FP32 grads, BF16 moments |
| **No FP32 master weights**<br>variant, not a DSv3 recipe | TorchTitan: `precision.dtype="bfloat16"`.<br>Raw FSDP2: P<sub>S</sub>=BF16, `grad_dtype=torch.float32`, P<sub>C</sub>=G<sub>C</sub>=`None` | BF16 | FP32 | TorchTitan: BF16 grads & moments.<br>Raw FSDP2: FP32 grads<sup>†</sup> |

<small><sup>†</sup>Stock `torch.optim.Adam`/`AdamW` (foreach, fused and single-tensor) reject BF16 parameters with FP32 gradients; `torch.optim.SGD` and `torch.optim.Muon` accept them and keep an FP32 momentum buffer (`experiments/optimizer_mixed_dtype.py`). TorchTitan's `DistMuon` also sizes its momentum from the sharded gradient.</small>

## 8 References {#section-8}

#### Design discussion

- A. Jain, [“Making MXFP8 Work in TorchTitan”](https://docs.pytorch.org/devlogs/distributed/2026-11-12-mxfp8-in-torchtitan/) (PyTorch DevLog, 2026-11-12): the MXFP8 parameter lifecycle under FSDP2, TP and PP, and in-place WGRAD accumulation.
- [@difficultyang](https://x.com/difficultyang), [“The whiteboard at PyTorch composability today”](https://x.com/difficultyang/status/2098117063017480301) (X, 2026-09-10): the dtype flow this guide describes, sketched by hand (master weights, `grad_dtype`, unsharded accumulation, reduce-scatter, and the MXFP8 case).

#### PyTorch (landing dates on `main`)

- [pytorch #164751](https://github.com/pytorch/pytorch/pull/164751) (2.10): `Tensor.grad_dtype` (unset / explicit dtype / explicit `None`).
- [pytorch #197504](https://github.com/pytorch/pytorch/pull/197504) (2.15; 2026-09-21): expose whether `grad_dtype` is explicit (`_has_grad_dtype_override`).
- [pytorch #194434](https://github.com/pytorch/pytorch/pull/194434) (2.15; 2026-10-02): separate sharded and unsharded gradient dtypes; accumulate directly on `param.grad` (fixes [pytorch #170648](https://github.com/pytorch/pytorch/issues/170648)).
- [pytorch #198668](https://github.com/pytorch/pytorch/pull/198668) (2.15; 2026-10-02): defer gradient upcasts to `AccumulateGrad` and the reduce-scatter copy-in, keeping 2.14 speed and memory.
- [pytorch #196626](https://github.com/pytorch/pytorch/pull/196626) (2.15): per-parameter `param_dtype_override_fn`.
- [pytorch #196641](https://github.com/pytorch/pytorch/pull/196641) (2.15; 2026-09-23): outer gradient accumulation in pipelining (`step(..., finalize_gradients=False)`).
- [pytorch #196640](https://github.com/pytorch/pytorch/pull/196640) (2.15; 2026-09-28): FSDP2 gradient accumulation finalization API (`finalize_backward`); [pytorch #196724](https://github.com/pytorch/pytorch/pull/196724) (2.15; 2026-09-28): asynchronous finalization (`async_op=True`); [pytorch #196725](https://github.com/pytorch/pytorch/pull/196725) (2.15; 2026-09-29): pipelining defers the reduction waits.
- [pytorch #200179](https://github.com/pytorch/pytorch/pull/200179) (2.16; 2026-10-08): fold the reduce-scatter copy-in into `chunk_cat_mixed_dtype` (adds FP16→FP32 and leading-dimension support).
- [pytorch #200196](https://github.com/pytorch/pytorch/pull/200196) (2.16; 2026-10-09): keep the unsharded `grad_dtype` fixed across each microbatch's forward and backward; never defer for extension-backed parameters; preserve FP32 for zero-bubble weight passes.
- [pytorch #199856](https://github.com/pytorch/pytorch/pull/199856) (open): preserve and guard on leaf `grad_dtype` under `torch.compile` (AOTAutograd).
- [pytorch #203431](https://github.com/pytorch/pytorch/pull/203431) (open): `FSDPPolicy` for pipeline schedules: reduce-scatter every microbatch (`reduce="microbatch"`) and reshard per FSDP group (`reshard="layer"`).
- Docs: [`fully_shard` and `MixedPrecisionPolicy`](https://docs.pytorch.org/docs/main/distributed.fsdp.fully_shard.html) (“Changed in version 2.15” note on `reduce_dtype`); `Tensor.grad_dtype` docstring in `torch/_tensor_docs.py` (since 2.10).
- Release cadence ([`RELEASE.md`](https://github.com/pytorch/pytorch/blob/main/RELEASE.md)): 2.15.0 released 2026-10-28; 2.16 branch cut 2026-11-30, release planned 2026-12-22 (`v2.16.0-rc2` tagged).

#### TorchTitan (merge dates)

- [torchtitan #4658](https://github.com/pytorch/torchtitan/pull/4658) (2026-09-29): `parallelism.fsdp_defer_gradient_reduction` (one reduce-scatter per accumulation group).
- [torchtitan #4911](https://github.com/pytorch/torchtitan/pull/4911) (2026-09-28): fuse MXFP8 WGRAD accumulation across microbatches (`F.scaled_addmm_`).
- [torchtitan #5250](https://github.com/pytorch/torchtitan/pull/5250) (2026-10-10): in-place WGRAD accumulation for the BF16 Linear (`inplace_wgrad_accum`).
- [torchtitan #5399](https://github.com/pytorch/torchtitan/pull/5399) (2026-10-15): produce the first WGRAD in the weight's `grad_dtype`.
- In-tree docs at `f663a98`: `components/optim/BF16_OPTIMIZER_STATES.md`, `quantization/mxfp8/README.md`, `quantization/_fsdp_tensor.py` (storage vs. communication dtype), `models/common/linear/inplace_wgrad_accum.py`, `distributed/pipeline_parallel.py` (split-backward detection).
- PyTorch blog, [“Accelerating 2K+ Scale Pre-training up to 1.28x with TorchAO MXFP8 and TorchTitan on Crusoe B200 Cluster”](https://pytorch.org/blog/accelerating-2k-scale-pre-training-up-to-1-28x-with-torchao-mxfp8-and-torchtitan-on-crusoe-b200-cluster/).

#### Numerical background

- Open Compute Project, [“OCP Microscaling Formats (MX) v1.0 Specification”](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) (MXFP8: 32-element blocks sharing an E8M0 scale).
- P. Micikevicius et al., “Mixed Precision Training,” ICLR 2018, [arXiv:1710.03740](https://arxiv.org/abs/1710.03740).
- D. Kalamkar et al., “A Study of BFLOAT16 for Deep Learning Training,” 2019, [arXiv:1905.12322](https://arxiv.org/abs/1905.12322).
- N. Wang et al., “Training Deep Neural Networks with 8-bit Floating Point Numbers,” NeurIPS 2018, [arXiv:1812.08011](https://arxiv.org/abs/1812.08011) (“swamping” in low-precision accumulation).
- P. Zamirai et al., “Revisiting BFloat16 Training,” 2020, [arXiv:2010.06192](https://arxiv.org/abs/2010.06192) (weight-update cancellation).
- DeepSeek-AI, “DeepSeek-V3 Technical Report,” 2024, [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) (FP32 promotion of FP8 partial sums).
- N. J. Higham, “The Accuracy of Floating Point Summation,” SIAM J. Sci. Comput. 14(4), 1993, [doi:10.1137/0914050](https://doi.org/10.1137/0914050).
- M. Horowitz, “Computing's Energy Problem (and What We Can Do About It),” ISSCC 2014 (energy per add and multiply by width).
