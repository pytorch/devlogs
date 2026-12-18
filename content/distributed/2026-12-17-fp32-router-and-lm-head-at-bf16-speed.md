---
title: "Bringing fp32 Precision to TorchTitan's Router and LM Head at bf16 Speed"
date: 2026-12-17
author: "Felipe Mello (@felipemello1), Animesh Jain (@anijain2305), Driss Guessous (@drisspg), Sanket Purandare (@sanketpurandare)"
tags: [torchtitan, distributed, autograd, numerics, mixed-precision, performance, moe, rl]
---

> **TL;DR** – LLMs are full of matrix multiplications, but two of them are special: the router and the LM head. These two require fp32 precision, but fp32 matmuls can’t use tensor cores. `HiMidLoLinear` ([torchtitan#4923](https://github.com/pytorch/torchtitan/pull/4923)) gets close to fp32 precision at near-bf16 speed. On Qwen3.5-35B-A3B, the LM head is 13x faster than with fp32 matmuls, and its weight-gradient error is 58x smaller than with a bf16 backward. For the router, it takes 7x less GPU time than fp32 matmuls, and its error is 89x smaller.

## Background - Why is fp32 Precision Required?

Let’s try to understand why the two matmuls need extra precision.

In pretraining, the router is a tiny matmul, but it decides where every token goes, so we run it in full fp32. In bf16, router scores of 0.5012 and 0.5019 are both 0.5, so rounding, not the model, picks between the two experts.

In RL, everything hinges on the logprobs coming out of the LM head. The trainer and the generator compute each token's probability with different kernels, and the loss compares the two. MiniMax [traced their mismatch to this one layer](https://www.minimax.io/news/post-training-experience-and-insights-for-agent-models): "the numerical precision of the prediction layer, namely the LLM_head, was critical". In their [M1 report](https://arxiv.org/abs/2506.13585), the fix took the correlation between training and inference token probabilities from 0.987 to 0.997. Similarly, the [ScaleRL paper](https://arxiv.org/abs/2510.13786) measured what the fix buys. The default run levels off at a pass rate of 0.52. The run with an fp32 LM head is still rising at 0.58 when it ends, and the paper's fit puts its ceiling at 0.61:

![RL pass rate against thousands of GPU hours: the fp32 LM head run keeps rising toward a fitted ceiling of 0.61, the default run levels off at 0.52](/devlogs/images/distributed/himidlo_scalerl_pass_rate.png)

*Figure 1: With an fp32 LM head, ScaleRL's RL run keeps improving after the default run levels off. Redrawn from Figure 5(b) of the [ScaleRL paper](https://arxiv.org/abs/2510.13786) (Khatri et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).*

Meanwhile, every other matmul in the model (projections, grouped matmuls, and so on) runs in bf16, MXFP8, or, more recently, even [NVFP4](https://thinkingmachines.ai/blog/end-to-end-4-bit-training/). Before this effort, TorchTitan simply ran these two as fp32 matmuls. This post is about why that was slow, and how we arrived at a new belief: **autograd.Function is a feature, not a hack**!

## Background - What Happens Inside a bf16 Matmul?

Let's start with the simplest case to orient ourselves: the bf16 matmul, where all inputs and outputs are bf16. It is by far the most common one, and two things about it matter for this post.

- **Tensor cores.** They run bf16 and lower precision, and you can't get good performance without them. IEEE fp32 matmuls don't run on them.

- **Accumulation precision.** Even with bf16 inputs and outputs, tensor cores accumulate in fp32 internally. To return a bf16 output, the matmul downcasts (rounds to nearest bf16) at the very end.

![A bf16 matmul inside torch.matmul: bf16 x and W, accumulate in fp32 on tensor cores, then a downcast to a bf16 output y](/devlogs/images/distributed/himidlo_bf16_matmul.png)

*Figure 2: A bf16 matmul accumulates in fp32, then rounds its output to bf16.*

On the code side, life is easy: call `torch.matmul` and the backward comes for free. The forward runs with matching input and output dtypes, the op has a registered backward formula, and autograd generates the dgrad and wgrad matmuls as bf16 gemms. Everything is nice. (Spoiler: it wasn't. We will come back to `param.grad_dtype` later.)

## Can We Get fp32 Precision Without fp32 Matmuls?

The Router's inputs are bf16. So before all this work, we just converted them to fp32. That let us keep using `torch.matmul`, because now every matmul, forward and backward, has fp32 inputs and outputs. The LM head did the same thing for RL. It looks like this

![The simple version: x and W are upcast from bf16 to fp32, adding 16 zero bits and a full fp32 copy of W, then an fp32 matmul runs without tensor cores](/devlogs/images/distributed/himidlo_upcast_fp32_matmul.png)

*Figure 3: The simple version: upcast both inputs and run an fp32 matmul, without tensor cores.*

But as we said, fp32 matmuls can't use tensor cores, and it is slow. [One issue](https://github.com/pytorch/torchtitan/issues/4273) found that the Router, arguably one of the smallest matmuls in the model, ran at just 4% of the GPU's speed-of-light and ate ~8-9% of the training step on B300. The LM head was worse: every forward made an fp32 copy of a 248k x 2048 weight (Qwen3.5-35B-A3B) just to feed the slow gemm.

Note that we were still using `torch.matmul` and letting the autograd engine write the backward for us.

Can we do better? Yes. Two observations drive it.

**1. When the inputs are already bf16, upcasting them first buys nothing.** The product of two bf16 numbers is exact in fp32 (8 bits times 8 bits fits in 24), and tensor cores always accumulate in fp32. For example, 3.125 x 3.125 = 9.765625: fp32 holds it exactly, while bf16 would round it to 9.75. So instead of upcasting, we can run the matmul with bf16 inputs and an fp32 output (Figure 4):

![bf16 x and W go into a tensor core matmul that returns all 24 accumulator bits as an fp32 y; the product of two 8-bit values fits in 16 bits, so fp32 holds it exactly](/devlogs/images/distributed/himidlo_bf16_in_fp32_out.png)

*Figure 4: bf16 inputs, fp32 output: tensor cores, and the product loses no bits.*

There is a catch, though, and it shows up in the backward. Once the forward output is fp32, the gradient flowing back into it, `grad_output`, is fp32 too. Look at the two backward gemms:

![Forward y fp32 = x bf16 @ W.T bf16; in backward, dgrad dx = dy @ W and wgrad dW = dy.T @ x each have one fp32 operand, dy; the options are to round dy to bf16, upcast W and x, or emulate the fp32 gemm with bf16 gemms](/devlogs/images/distributed/himidlo_backward_operands.png)

*Figure 5: In the backward, dy is fp32, so each gradient matmul has one fp32 input.*

Each has one fp32 operand. A common approach stops right here: it keeps Figure 4's fp32 output in the forward, then rounds `dy` to bf16 in the backward and runs regular bf16 matmuls. That is fast, and the logits stay fp32. But rounding `dy` keeps only 8 of its 24 significant bits. What if we want a more precise backward? We want one for the router, and for RL, where few weights change: [Mukherjee et al.](https://arxiv.org/abs/2505.11711) found that RL finetuning updates only 5% to 30% of a model's parameters. So how do we get a more precise backward without slow fp32 matmuls? That brings us to the second observation.

**2. We can emulate an fp32 gemm with bf16 gemms.** An fp32 number has 24 significant bits and a bf16 has 8, but they share the same 8-bit exponent. So any fp32 number splits exactly into three bf16 pieces, each one catching the next 8 bits that the previous piece couldn't hold.

![0.1 in fp32 split into its top, next and last 8 bits: three bf16 pieces a0 = 0.099609375, a1 = 0.000389099 and a2 = 0.000001527 that add back to 0.1 exactly](/devlogs/images/distributed/himidlo_fp32_split_into_bf16.png)

*Figure 6: An fp32 number is exactly the sum of three bf16 pieces.*

Split both inputs of a gemm this way, A = a0 + a1 + a2 and B = b0 + b1 + b2, and A @ B becomes nine bf16 gemms, one per pair. That gives us a knob. The nine products have very different magnitudes: `a0*b0` carries the top bits, while `a2*b2` is 2<sup>-32</sup> smaller and barely registers. So one can also drop the smallest terms and trade accuracy for speed (BF16x3, BF16x6), or keep all nine (BF16x9). Here is how the pieces flow, with each tile shaded by the variant that first keeps it:

![BF16x9: A and B are each split into three bf16 pieces; the 3x3 grid of bf16 gemms runs from a0 times b0, the largest, to a2 times b2, about 2^-32 smaller; BF16x3 keeps 3 tiles, BF16x6 keeps 6, BF16x9 keeps all 9](/devlogs/images/distributed/himidlo_bf16x9_grid.png)

*Figure 7: BF16x9: split both inputs into three bf16 pieces, and multiply every pair.*

Tensor cores are so disproportionately fast that even all 9 bf16 gemms can beat 1 fp32 gemm. This is the BF16x9 trick, and PyTorch recently got kernels for it on Blackwell, thanks to Driss Guessous. (We will come back to this grid later on)

But a bf16 forward with an fp32 output has a consequence. We now need something like

```python
y = torch.mm(bf16_x, bf16_weight.T, out_dtype=torch.float32)
```

*Figure 8: The forward we want: bf16 inputs, fp32 output.*

and, strangely enough, **this op has no registered backward formula** ("derivative for aten::mm is not implemented"). Autograd can no longer write our dgrad and wgrad for us.

PyTorch users had complained about this, and the TorchTitan team too felt it was something core should provide. Then Natalia Gimelshein explained that PyTorch core doesn't support it because there are genuinely many ways to write that backward (round `dy`? emulate it? split it into how many pieces?), and the right answer depends on the user. Her suggestion: use `autograd.Function`.

If you haven't written one in a while: an `autograd.Function` is an op where you write both passes yourself. Here is a plain linear layer as one:

```python
class MyLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, W):
        ctx.save_for_backward(x, W)
        return x @ W.T                  # y

    @staticmethod
    def backward(ctx, dy):              # autograd hands us dy = dLoss/dy
        x, W = ctx.saved_tensors
        return dy @ W, dy.T @ x         # dx (dgrad), dW (wgrad): ours to write

y = MyLinear.apply(x, W)
```

This was a turning point in how the TorchTitan team thought about it. We had treated `autograd.Function` as something to use sparingly, a hack that takes control away from the framework. Between this work and [the MXFP8 work](https://docs.pytorch.org/devlogs/distributed/2026-11-12-mxfp8-in-torchtitan/), we came to see it as a feature.

## The Downcast You Didn't Ask For - param.grad_dtype

Earlier we said regular bf16 gemms were fine with plain `torch.matmul`, no `autograd.Function` needed. But we spotted an accuracy and performance opportunity hiding right there, in the weight gradients.

In training, we want weight gradients in fp32 even though the all-gathered weight is bf16 (the master copy is fp32, but compute runs in bf16). PyTorch now supports this through `param.grad_dtype`, which lets `param.dtype` and `param.grad_dtype` differ (thanks to Jeffrey Wan for this core feature and Wei Feng for integrating it in FSDP2).

When the wgrad's dtype doesn't match `param.grad_dtype`, autograd quietly inserts an upcast. But remember: tensor cores always accumulate in fp32. So here is what actually happens: `matmul` accumulates in fp32, downcasts to bf16 because its inputs are bf16, and then autograd upcasts it right back to fp32. This is the top half of the following figure

![Top, torch.matmul then autograd: the matmul downcasts dW to bf16, and autograd upcasts it back to an fp32 param.grad with only 8 real bits. Bottom, autograd.Function: the fp32 accumulator goes straight into param.grad](/devlogs/images/distributed/himidlo_wgrad_downcast_upcast.png)

*Figure 9: Plain autograd rounds the fp32 wgrad to bf16 and upcasts it back. Our Function keeps it fp32.*

That's a loss on both fronts. The downcast throws away precision the accumulator already had, and the upcast costs an extra kernel plus a full-size bf16 temporary. It hurts most with gradient accumulation (and chunked loss), where every microbatch's wgrad gets rounded to bf16 before landing in the fp32 running gradient.

How do we fix it? Yup, you guessed it: `autograd.Function`.

We own the backward, so we simply never downcast (the bottom half of the figure). The first microbatch writes the gemm's fp32 accumulator straight out with `mm(out_dtype=grad_dtype)`, and later microbatches add it directly into the running fp32 gradient with `addmm(out_dtype=grad_dtype, out=param.grad)`. No downcast, no upcast, no temporary. For more background, see the posts on [weight and gradient dtypes](https://docs.pytorch.org/devlogs/distributed/2026-12-14-weight-and-gradient-dtypes-fsdp2-pp/) (`param.grad_dtype`), [fused in-place gradient accumulation](https://docs.pytorch.org/devlogs/distributed/2026-12-16-fused-inplace-grad-accumulation-in-torchtitan/) (`addmm` into `.grad`) and [MXFP8](https://docs.pytorch.org/devlogs/distributed/2026-11-12-mxfp8-in-torchtitan/) (PP + FSDP composability).

## Putting It Together - RouterGateLinear

Ok, back to the Router and LM head. We have all the pieces now, so let's assemble our `autograd.Function`:

- Forward: a bf16 gemm with an fp32 output. This uses tensor cores.
- Backward: `dy` is fp32, so dgrad and wgrad use BF16x9 emulation trick, so they also use tensor cores.
- wgrad comes out in fp32, matching `param.grad_dtype`.

![Our Function so far: a bf16 gemm with fp32 output in forward; in backward, dgrad and wgrad upcast W or x to fp32 and run BF16x9, nine bf16 gemms, on the fp32 dy](/devlogs/images/distributed/himidlo_bf16x9_backward.png)

*Figure 10: Our Function so far: bf16 forward, BF16x9 backward.*

This is roughly what `RouterGateLinear` did for the Router, with a global `fp32_precision="bfx9"` setting for the backward gemms, except that it still rounded wgrad to bf16. A big step up from the simple version, but the backward still runs 9 gemms per gradient.

One catch here is that the emulation trick in the backward requires both inputs to be fp32, so `W` and `x` get upcasted first (the UPCAST steps in Figure 10). Can we do better?

## HiMidLo - Only One Side Is fp32

Look at the backward inputs once more. Because of the upcast, 6/9 of the GEMMs are zeros and a complete waste of compute. That motivated us to create a new autograd function that is closer to bf16 speed, while keeping near fp32 precision!

![Before, BF16x9 dgrad in RouterGateLinear: W is upcast and split back into b0 = W, b1 = 0 and b2 = 0, so 6 of the 9 gemms multiply by zero. After, HiMidLo: only dy is split, so dx = a0 W + a1 W + a2 W in 3 gemms, or 2 if a2 is dropped](/devlogs/images/distributed/himidlo_bf16x9_vs_himidlo.png)

*Figure 11: Only dy is fp32, so 6 of BF16x9's 9 gemms multiply by zero.*

So to be accurate, we just need 3 gemms instead of 9. We call the three pieces `hi`, `mid` and `lo` (a0, a1 and a2 above), hence the name HiMidLo. If we are willing to trade some accuracy, we can get away with 2 gemms by dropping `lo` and keeping `hi·W + mid·W`.

**What are the trade-offs of adding `lo`?** Each value of `dx` is a sum of many products. Every time the gemm adds one in fp32, the sum is rounded and picks up a little error. Add enough products, and this accumulation error is larger than the accuracy that `lo` would bring. Therefore:

- **Router: 3 gemms** (`hi+mid+lo`). Each value of `dx` adds up only 256 products, one per expert: the split is its main error, and `lo` cuts it 3.6x. On the small router, this is cheap.
- **LM head: 2 gemms** (`hi+mid`). Each value of `dx` adds up 248k products, and that long fp32 sum loses far more than `lo` adds back. Here `lo` improves neither `dx` nor `dW` (`dW` error: 2.24e-5 for both) and adds 20 ms to the 60.8 ms microbatch (80.6 vs 60.8 ms, Figure 13).

**Round, Don't chop:** We can further improve accuracy a bit by how we cut `dy` into pieces. One way is to truncate: each piece keeps its exact 8 bits, as in Figure 6. A better alternative is to round, which means that `mid` is not exactly the 8 intermediate bits, but the nearest bf16 to what `hi` missed (`dy - hi`). On our LM head's `dW`, this trick reduces the error by 38%.

```python
hi  = bf16(dy)             # nearest bf16 to dy
mid = bf16(dy - hi)        # nearest bf16 to what hi missed
lo  = bf16(dy - hi - mid)  # the rest; drop it for 2 gemms
```

*Figure 12: The split: each piece is the nearest bf16 to what is left.*

Owning the backward has another perk: the non-matmul part is ours too. The split, i.e. breaking an fp32 tensor into bf16 pieces, is just a few elementwise ops, so we wrap it in `torch.compile` and it fuses into a single kernel, while the matmuls stay plain cuBLAS calls.

## Results - 3x Faster Backward, +23% End to End

The setup:

- one training microbatch of the Qwen3.5-35B-A3B LM head (vocab 248320, hidden 2048)
- 16384 tokens in 8 chunks of 2048,
- forward + cross-entropy + backward,
- on a single GB300.

Every row keeps the weight gradient in fp32, so the chart compares the matmul methods without plain autograd's bf16 downcast (Figure 9). Errors are measured against exact fp64 gradients. The logprob error is the mean absolute error of the sampled token's logprob, also against fp64.

![Time, logprob error and dW error for the Qwen3.5-35B-A3B LM head on one 16,384-token microbatch on one GB300: upcast plus fp32 gemm 765.7 ms, HiMidLo with 2 gemms 60.8 ms and dW error 2.24e-5, the common fp32-out bf16-backward approach 41.0 ms and dW error 1.30e-3](/devlogs/images/distributed/himidlo_lm_head_results.png)

*Figure 13: The LM head on one 16384-token microbatch, with `dW` kept in fp32 in every row: time, logprob error, and `dW` error.*

A few things jump out:

- HiMidLo with 2 gemms (`hi+mid`) is **3.1x faster** than the BF16x9 backward (60.8 vs 187.6 ms), with a dW error of the same order (2.24e-5 vs 1.77e-5). It is **13x faster** than upcasting to fp32 matmuls (60.8 vs 765.7 ms).
- Against the common approach (`fp32 out, bf16 backward`): our torch implementation of it rounds `dy` to bf16, runs bf16 dgrad and wgrad, and adds wgrad's fp32 accumulator into the fp32 gradient. It takes 41.0 ms, and HiMidLo with 2 gemms takes 60.8 ms: 48% longer, because its dgrad and wgrad do twice the work. We think this is acceptable, since it’s already a small number compared to FP32. In exchange, **HiMidLo's dW error is 58x lower** (2.24e-5 vs 1.30e-3).

End to end, on a different model, Qwen3-30B-A3B (2 nodes x 4 GB300, PP2 x DP4, EP4), switching the fp32 LM head from `CastLinear`, which upcast both inputs to fp32 first (Figure 3), to HiMidLo took MFU from 15.3% to 18.8%, i.e. +23% tokens/s, with loss on par. (That run also switched the Router's backward to HiMidLo. It used an early version of the code: two chopped pieces for both layers, and bf16 weight gradients.)

The Router alone moved the needle by just +0.6%, since it already had the bf16 forward. What it gained is precision, which is why it is fp32 in the first place. In a microbenchmark of the 40 Qwen3.5-35B-A3B routers (Figure 14), HiMidLo's input gradient matches fp64 on 99.96% of values (99.98% with fp32 matmuls). Its weight gradient now stays in fp32, so its error drops from 1.66e-3 to 1.71e-5. It takes 7x less GPU time than fp32 matmuls (5.4 vs 38.0 ms), and its weight-gradient error is 89x smaller than with a bf16 backward (1.71e-5 vs 1.53e-3).

![GPU time and dW error for the 40 Qwen3.5-35B-A3B router gates on one 16,384-token microbatch on one GB300: upcast plus fp32 gemm 38.0 ms and dW error 1.02e-6, a BF16x9 backward 12.4 ms and 3.58e-7, HiMidLo with 3 gemms 5.4 ms and 1.71e-5, the common fp32-out bf16-backward approach 2.7 ms and 1.53e-3](/devlogs/images/distributed/himidlo_router_results.png)

*Figure 14: The 40 router gates of one 16384-token microbatch, with `dW` kept in fp32 in every row: GPU time and `dW` error. The router gradients include the load-balance loss.*

## Closing Thoughts

That's it for this post! We set out to make two special matmuls fp32, and ended up rethinking the whole linear layer. Autograd's built-in formulas tie a matmul's output dtype and gradient dtype to its input dtype. Mixed-precision training keeps wanting to break that tie: in the forward for the Router and LM head, and in the wgrad for every layer. The solution: `autograd.Function` all the way.
