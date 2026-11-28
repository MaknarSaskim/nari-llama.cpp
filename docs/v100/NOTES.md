# V100 notes: design, checks and dead ends

This page explains the Volta work in this fork: what the kernels do, how correctness was checked, how speed was
measured and what did not work. Read the AI disclosure in the [README](../../README.md) first. These notes were
written by the same AI agents from their work logs.

## Where the time goes

Before this work, one decode token of Qwen3.8-27B NariQ 3.0 bpw cost 2,827 CUDA kernels and 31.9 ms of GPU time. Now
it costs about 1,150 kernels and about 28 ms.

- **Matrix-vector products (GEMV), about 22 ms.** Each weight is a trellis code that must be decoded with integer
  operations before use. Nsight Compute shows these kernels limited by instruction issue (issue slots 78–79% at the
  start, IPC 3.2), with DRAM at 34–46% of peak. They are not limited by memory bandwidth.
- **The rest, about 6 ms.** These were mostly kernels of 3–5 µs each: rotations, quantization, norms and the Gated
  DeltaNet small operations. Each one is a short chain of memory latencies. Removing kernels, not speeding them up,
  is what helped.

## Kernel design

- **dp4a GEMV** (`ggml/src/ggml-cuda/libtrellis/src/gemv-dp4a.cu`).
  - Each warp decodes a weight tile to int8 in registers and multiplies it with `__dp4a` against 8-bit activations.
  - The activations are packed per group of 16 inputs as 128-byte tiles, which hold the bytes, the scale and the
    bias.
  - From 2 rows up, the weights are decoded once and reused for every row: MTP draft and verify batches are 2 to 4
    rows.
  - A row's scale and bytes come in one 16-byte load.
- **Input side.** The coded layers need an input permutation, a Hadamard rotation (128, 1024 or 2048 points) and the
  8-bit quantization. On Volta these run in one launch.
- **Groups.** Matrices with the same input form a group, with one quantization and one GEMV launch. The groups are
  DeltaNet qkv, gate, alpha and beta; attention q, k, v and gate; and MLP gate and up. The MLP runs as a chain: the
  gate and up output sides, `swiglu` and the down product's input side are fused, and the down input is written
  directly as q8 tiles.
- **Small matrices.** The 48- and 1024-output matrices used to run on 3 or 64 blocks. Up to N = 2048, a single launch
  does the input side, a split-K product and the output side, using a counter so the last block finishes the work.
  For larger N, handing off work between blocks costs 15–40 µs per launch, so they keep separate launches.
- **Output side.** The 128-point output rotation runs in the tail of the GEMV.
- **ggml fusions** (`ggml/src/ggml-cuda/ggml-cuda.cu`, one sequence of 1 to 8 tokens, so MTP draft and verify
  batches are covered too).
  - `add` + `rms_norm` + `mul` + the quantization of the next group, across several blocks. The normalized tensor has
    no other reader, so it is not written. The residual sum is written by the last block.
  - Gated DeltaNet: the q/k norms with scale, softplus and sigmoid of the gates in one launch, and the gated output
    norm with `silu(z)` in another.
  - The DeltaNet convolution state update (concat and copy) in one launch. In batches of 2–8 tokens it also keeps the
    per-token states that MTP needs to roll back rejected drafts.
  - At four rows, an MTP verify step went from 2,090 to 1,356 kernels and from 46.6 to 44.2 ms. Setting
    `NARIQ_TRELLIS_TRIAL=no-batch-fusion` restores the unfused path for batches.
- **Batches of 9 to 64 rows** (`volta_small_k` in `libtrellis/src/decode.cu`). These come from long copied drafts
  (see the [benchmarks](BENCHMARKS.md#drafts-copied-from-the-context)) and short prompts. One kernel decodes each
  64-input chunk of a 64-output weight tile once into shared memory, as F16, and multiplies it with all the rows using
  WMMA 16×16×16 tensor-core fragments and F32 accumulation. The next chunk's codes and inputs are loaded into
  registers meanwhile. When there are fewer than 320 blocks, K is split up to 8 ways and the parts are added in a fixed
  order, so results are deterministic. No dense F16 matrix is written and cuBLAS is not called. A 9-row batch went from
  174 to 62 ms. `NARIQ_TRELLIS_TRIAL=no-small-gemm` restores the old path.
- **Prompt processing** (65 rows or more). The weights are decoded to F16 in slabs of up to 128 MiB, and cuBLAS runs
  with F32 accumulation. The input Hadamard is fused into the F16 staging. cuBLAS was estimated at about 91 TFLOPS
  (not measured directly), and prompt processing is limited by the 200 W power cap.
- **Embeddings.** Coded embedding rows are decoded on the GPU, one warp per row.
- **MTP head sharing.** When the optional MTP embedding and head weights are missing, the MTP graph uses the trunk's
  coded embedding lookup and output head. The graft script then only copies the 15 tensors of block 64 (348 MB).

## Correctness

- **Unit tests.** `test-trellis` covers CPU and Volta: TRL1–6, strides, batches of 1 to 9, 12, 16, 17, 24, 32, 35,
  48, 63, 64 and 65 rows.
  `test-trellis-metadata` covers the MTP case with a coded embedding and a shared head.
- **Against the CPU.** The CPU TRELLIS path is upstream's reference. The GPU path was compared with it at the start
  of the work.
  - GEMV normalized error: 0.644% max, 0.542% mean. GEMM: 0.031% max, 0.029% mean.
  - Greedy decode of 16 tokens gives the same token IDs as the CPU. Logit difference: 0.107 max absolute, 0.012 mean
    absolute.
- **Bit identity.** Every later optimization had to give logits bit-identical to that GPU reference (20 logit vectors
  from a prompt and 16 greedy tokens, `test-trellis-model`). That way speed and quality are measured separately.
  - One exception: an intermediate split-K version changed the order of sums (same tokens, max logit difference
    0.19). That path is no longer used.
  - The 9–64 row kernel is not bit-identical to the F16 and cuBLAS path it replaces, because it sums in another
    order. In `test-trellis-model` with micro-batches of 9, 16 and 32, the greedy and evaluated tokens are the same and
    logits differ by at most 0.12–0.14. The old path already differed from the 1-row results by 0.135–0.137.
    Perplexity with `-ub 32` is 6.1820 (old path 6.1824), and with `-ub 64` 6.1821. Batches of 1 to 8 rows and of 65
    or more are unchanged and still bit-identical.
- **Perplexity**, WikiText-2 raw test, 512-token chunks, 40 chunks, KV q8_0. 3.0 bpw: 6.182. 2.5 bpw: 6.726.
  On the first 2 chunks of the 2.5 bpw file, GPU 6.8519 vs CPU 6.8510.
- **MTP.** Answers and accepted-draft counts on the two test prompts stay the same across optimizations.
  With MTP, the text can differ from plain greedy decoding at near-ties. The cause is upstream's flash attention
  choice on Volta, not the TRELLIS kernels: VEC for 1 row, with Q quantized to Q8_1, and TILE for 2–4 rows, in F16. At
  the same position, the logits differed by up to 0.14 between a 1-row and a multi-row batch, and batches of 2, 3 and
  4 rows gave identical logits. Forcing VEC everywhere made the MTP texts match plain greedy.

The reference is our own GPU build, checked against upstream's CPU path, on one card. These checks do not prove the
kernels correct for shapes or models not tested here.

## How speed was measured

- `llama-bench`, 3 repetitions. MTP was measured in process (no HTTP) on two fixed prompts, one asking for code and
  one for prose, with 256 generated tokens each, greedy sampling and reasoning off.
- **A/B tests interleave** the two variants on the same binary (with a runtime switch), 3 repetitions each, 4 rounds.
  Running long series one after the other gave misleading results.
- **Power and memory temperature set the clock.** A first reading (decode at about 60 W and 1530 MHz, no throttle
  reason) was wrong: those samples came from model loading. Sampling every 200 ms with
  `clocks_event_reasons.active` and `temperature.memory` shows:
  - Decode draws 165–200 W, as much as prompt processing. It first runs into the 200 W power cap (reason `0x4`, SM
    at about 1190–1460 MHz).
  - After about 14 s the HBM memory reaches 85 °C, its maximum operating temperature, and the driver adds a software
    thermal slowdown (reason `0x20`, SM at 1080–1200 MHz). The GPU core stays at 73–75 °C.
  - Prompt processing behaves the same way: at the power cap the SM clock is about 1050–1090 MHz (median), down to
    945 MHz once the HBM is hot; core up to 80 °C, HBM up to 86 °C.
  - This is the likely cause of the run-to-run variance: the same build gives 33.6–35.3 tokens/s.
  - The core limits are 83 °C (max operating), 87 °C (hardware slowdown) and 90 °C (shutdown). Over one day of runs the
    driver also counted 24 s of hardware thermal slowdown.
- Each change was profiled with Nsight Systems: kernel count and GPU time per token.

## What did not work

All were measured, and every one was worse or within noise. The tg128 values are in tokens/s; the baseline at the time
was 31–35.

| Idea | Result |
|---|---|
| Split-K with atomics for decode | worse, down to 25 |
| Software prefetch; L2 prefetch 2, 4 or 8 steps ahead | 27.7; 32.4–33.1 |
| More blocks per SM (`minBlocks` 6 and 8), launch bounds 2 and 3 | 30.3 and 20.0; no change |
| 16-warp blocks for small N; 10 or 12 warps for the 320-tile GEMVs | no change or worse; 34.8 (noise) and 33.7 |
| Unroll 3 and 4 in the inner loop | 29.2 and 33.2 |
| Double buffering in registers | 31.0, and 32.5 capped at 64 registers |
| Shifts as `mul.hi`, to move work from the integer unit to the FMA unit | compiled to half-rate `IMAD.WIDE`, no gain |
| One launch for large matrices too | loses 15–40 µs per launch in block hand-offs |
| Replicated activation bytes for multi-row GEMV | MTP code 60 → 50; replaced by decode-once |
| Single-block fused norm + quantize | 20 µs vs 9.3 µs for the multi-block version |
| Prefill WMMA and other GEMM variants | slower prefill |
| Prefill at 250 W instead of 200 W | no gain: the card reached 78–79 °C and slowed down |
| MTP draft head limited to the first N vocabulary rows | no gain: the output head's permutation spreads token IDs over all row blocks, and prose acceptance drops |
| MTP draft confidence threshold (`--spec-draft-p-min` 0.5, 0.7, 0.85 with 3–6 drafts) | no gain: best with a threshold was 2% slower on prose than 3 drafts with none |
| Higher-precision MTP block (Q8_0 or BF16 from `ggml-org/Qwen3.8-27B-GGUF` instead of Q6_K) | Q8_0: code +1.8%, prose −2.6%; BF16 slower on both; acceptance about the same |
| Flash attention VEC instead of TILE for MTP verify (2–8 rows) | MTP −1.7% code, −2.8% prose, −6.9% on a long prompt; at 32K context one 4-row verify took 20.7 ms of attention instead of 12.3 |
| Split-KV flash decoding for Volta (64-key segments, log-sum-exp reduction) | more accurate (max error 0.000376 vs 0.003151 for VEC against FP64) but slower at every depth: `tg128` at 32K 22.2 vs 23.8–24.2 |
| Lookup drafts with a 12-token key (`--spec-ngram-simple-size-n 12`) | best on the copy test, but code with MTP 64 → 57 tokens/s from wrong copies; 24 is the safer default |

Two compiler lessons:
- With an unsigned 32-bit tile index, `ptxas` recomputed the 64-bit address on every iteration: 34 → 28.8 tokens/s.
  A 64-bit index lets the pointer advance.
- 17 KB of static shared memory took L1 away from the activations.

## What is left

- The GEMVs run at 60–65% of the issue limit, at 40 warps per SM. Memory latency stops them. Every lever tried to hide
  it costs more registers or instructions than it saves.
- Remaining ggml fusions are worth about 1% each.
- MTP decode is limited by the verify cost and by draft acceptance on prose (about 53%, against 64% for the IQ3_S
  file with the same MTP block; see the [comparison](BENCHMARKS.md#comparison-with-an-iq3_s-file)).
