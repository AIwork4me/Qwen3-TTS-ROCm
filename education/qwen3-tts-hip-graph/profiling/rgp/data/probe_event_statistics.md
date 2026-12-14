# Probe trace — Event statistics (UIA-extracted from RGP Overview, verbatim counts)

Source: RGP v2.7.1.13 Overview → Event statistics tables of
`raw/minimal_eager_c02.rgp` and `raw/minimal_hip_graph_c02.rgp` (identical workload:
3000-dispatch capture window, `tiny_chain` ≈300 micro-ops per iteration, BF16).
Window arithmetic: ≈429 eager iterations vs ≈427 graph-replay iterations fall inside
the respective capture triggers; per-iteration kernel structure is IDENTICAL
(7 kernels: mul, add, abs, mean-reduce, add, rsqrt, mul) plus 1 CmdBarrier per kernel
in the eager path; the graph path shows the same kernels with copyBuffer DMA ops for
the input refresh.

## minimal_eager_c02.rgp (eager)

| Event | Count |
|---|---|
| CmdBarrier | 3,000 |
| at::native::vectorized_elementwise_kernel<8, CUDAFunctorOnSelf_add<c10::BFloat16>> | 858 |
| at::native::reduce_kernel<512, 1, ReduceOp<BF16, MeanOps<BF16, float, float, BF16>>> | 429 |
| at::native::vectorized_elementwise_kernel<8, AbsFunctor<c10::BFloat16>> | 429 |
| at::native::elementwise_kernel_manual_unroll<128, 8, gpu_kernel_impl_nocast<BinaryFunctor<BF16,BF16,BF16, MulFunctor<float>>>> | 428 |
| at::native::vectorized_elementwise_kernel<8, AUnaryFunctor<BF16,BF16,BF16, MulFunctor<float>>> | 428 |
| at::native::vectorized_elementwise_kernel<8, rsqrt_kernel_cuda…> | 428 |

Profile window: 31,527.022 µs · GPU idle 80.39% · "The application is CPU bound"
· profiling overhead 8.01 MB video memory.

## minimal_hip_graph_c02.rgp (HIP graph replay)

| Event | Count |
|---|---|
| CmdBarrier | 3,000 |
| at::native::vectorized_elementwise_kernel<8, CUDAFunctorOnSelf_add<c10::BFloat16>> | 855 |
| at::native::vectorized_elementwise_kernel<8, AUnaryFunctor<BF16,BF16,BF16, MulFunctor<float>>> | 428 |
| at::native::elementwise_kernel_manual_unroll<128, 8, gpu_kernel_impl_nocast<BinaryFunctor<BF16,BF16,BF16, MulFunctor<float>>>> | 427 |
| at::native::reduce_kernel<512, 1, ReduceOp<BF16, MeanOps<BF16, float, float, BF16>>> | 427 |
| at::native::vectorized_elementwise_kernel<8, AbsFunctor<c10::BFloat16>> | 427 |
| at::native::vectorized_elementwise_kernel<8, rsqrt_kernel_cuda…> | 427 |
| __amd_rocclr_copyBuffer | 9 |

Profile window: 10,781.991 µs · GPU idle 41.85% · "The application is CPU bound"
· profiling overhead 8.03 MB video memory.

## Reading

- Same computation → same per-kernel counts inside the graph replay as in eager
  (±3 boundary kernels): **replay executes the real dispatch sequence on the GPU**;
  nothing is "compressed away".
- The replay window is ~3× denser in GPU time (10.78 ms vs 31.53 ms for the same
  ~427 iterations of work) and GPU idle drops 80.39% → 41.85%: the win comes from
  removing host-side submission gaps, not from different kernels.
- Kernel identity counts also prove each `tiny_chain` iteration ≈ 7 kernels
  (2 mul + 2 add + abs + mean-reduce + rsqrt), consistent with the demo source.
