# nari-llama.cpp for Tesla V100 (sm_70)

This is a fork of [nari-labs/nari-llama.cpp](https://github.com/nari-labs/nari-llama.cpp) that runs the NariQ
trellis-coded [Qwen3.8-27B GGUFs](https://huggingface.co/nari-labs/Qwen3.8-27B-NariQ-GGUF) on the GPU of an NVIDIA
Tesla V100.

Upstream NariQ CUDA kernels need compute capability 8.0 or newer. On a V100 (7.0) the coded matrix products fall back
to the CPU, which gives about 0.7 tokens/s. This fork adds Volta kernels for them.

On one V100-SXM2-16GB with the 3.0 bpw file, Qwen3.8-27B decodes at **35 tokens/s**, or 47–67 tokens/s with MTP
speculative decoding, and up to 120 tokens/s when the answer copies text from the prompt. The whole model and a 32K context fit in the 16 GB.

> [!IMPORTANT]
> **This code was written by AI agents, not by a person.** I own this repository and I am not a programmer.
> I directed the work and ran the tests on my own hardware. The CUDA and C++ code was written by AI coding agents:
> [Claude Code](https://claude.com/claude-code) (Anthropic) planned and checked the work, and
> [OpenAI Codex](https://openai.com/codex/) wrote much of the code under its direction. Each commit says which agent
> wrote it.
>
> No human CUDA expert has reviewed this code. Correctness rests on the automated tests and the logit comparisons
> described below, run on **one GPU**. Use it at your own risk. Issues and corrections are welcome, but support is
> best effort.

## What it does

- Decodes the NariQ trellis weights in registers and multiplies them with int8 `dp4a` against 8-bit activations, for 1
  to 8 rows (single-token decode and MTP draft or verify batches).
- Runs the input and output rotations of the coded layers on the GPU, and fuses them with the quantization of the
  activations.
- Groups matrices that share an input, so the input is quantized once and one launch covers the group. The MLP
  gate, up and down products run as a chain.
- Fuses small ggml operations for one sequence of 1 to 8 tokens (decode and MTP batches): add with `rms_norm` and the
  following quantization, and the Gated DeltaNet gate, norm and state update operations.
- Uses a tensor-core kernel for batches of 9 to 64 rows (long copied drafts and short prompts), which decodes the
  weights once per tile and multiplies them with all rows.
- Uses F16 staging with cuBLAS for prompt processing (65 rows or more), with the input rotation fused into the staging.
- Decodes coded embedding rows on the GPU.
- Lets the MTP head share the trunk's coded embedding and output head, so grafting the MTP block adds only 348 MB. The
  upstream NariQ files have no MTP block (see [MTP](#mtp-speculative-decoding)).

Every change keeps the logits bit-identical to an earlier GPU reference build, so speed changes are measured apart
from quality. The one exception is the 9–64 row kernel, which sums in another order: same tokens and perplexity,
logits within 0.14 (see the notes).

## Hardware and software tested

| Item | Value |
|---|---|
| GPU | **one** Tesla V100-SXM2-16GB on an SXM2-to-PCIe adapter board, VBIOS 88.00.4F.00.09 |
| GPU power limit | 200 W (the card's default is 300 W) |
| CPU | Intel Core i7-9700K, 8 threads used |
| Driver, CUDA | 580.196.07, CUDA 12.8 |
| Model | `Qwen3.8-27B-NariQ-3.0bpw.gguf` (sha256 `1eaad934…f8419`, as published), and the same file with the MTP block grafted |
| Base | `nari-labs/nari-llama.cpp` tag `b12431-nariv0` (`9d5c990`) |

**Not tested:** V100 32GB, V100 PCIe cards, SXM2 modules in their original servers (such as DGX-1), other Volta cards (Titan V, Quadro GV100), multi-GPU, Windows, and the 2.0 bpw
file. The 2.5 bpw file ran in earlier rounds. These kernels only run on compute capability 7.0. Newer GPUs keep the
upstream kernels.

## Results

All on the card above, `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`. Details, commands and caveats are in
[docs/v100/BENCHMARKS.md](docs/v100/BENCHMARKS.md).

| Test | tokens/s |
|---|---:|
| Decode, `tg128` | 35.2 |
| Decode after 32K tokens of context, `tg128 @ d32768` | 24.4 |
| Prompt processing: `pp512` · `pp1024` (`-ub 1024`) · `pp4096` (`-ub 1024`) | 875 · 956 · 923 |
| MTP, 3 draft tokens, 256-token answers: code prompt · prose prompt | 66 · 48 |
| MTP with drafts copied from the context, answer that rewrites a 149-line file | 120 |
| Several sequences (`llama-batched-bench`, pp512 + tg128), total decode for 1 / 2 / 4 / 8 | 33 / 50 / 76 / 101 |
| Upstream `b12431-nariv0` on the same card (CPU fallback, 2.5 bpw file): `tg128` · `pp512` | 0.67 · 7.5 |

On this card the same build can measure up to 7% apart from one run to the next. See the benchmarks page.

How far this is from the card's limit:
- **Memory bandwidth:** about 10 GB of weights per token at about 830 GB/s would allow about 80 tokens/s.
- **Instructions:** trellis decoding is bound by integer instruction issue. At 100% issue the estimate is about 65
  tokens/s, including the other operations. The matrix kernels now run at 60–65% of issue.

[docs/v100/NOTES.md](docs/v100/NOTES.md) explains the kernel design, how the work was measured, and what was tried
and discarded.

If your V100 has 32 GB, also look at engines written for that card, such as
[NInfer](https://github.com/geoffwatts/ninfer-v100), which reports much higher speeds there with other quantizations.
This fork is about the NariQ format and the 16 GB card.

## Build

```sh
git clone --branch v100 https://github.com/MaknarSaskim/nari-llama.cpp.git
cd nari-llama.cpp
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build -j
```

`-DCMAKE_CUDA_ARCHITECTURES=70` builds for Volta only. Add other architectures if you need them.
`LLAMA_USE_PREBUILT_UI=OFF` avoids the web UI assets step. There are no prebuilt binaries for this fork.

## Run

Download the 3.0 bpw file from [nari-labs/Qwen3.8-27B-NariQ-GGUF](https://huggingface.co/nari-labs/Qwen3.8-27B-NariQ-GGUF)
and check its sha256 against `SHA256SUMS` there. Then:

```sh
./build/bin/llama-server -m Qwen3.8-27B-NariQ-3.0bpw.gguf -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 32768 \
    --jinja --port 8080
```

### MTP speculative decoding

The NariQ files have no MTP block. `scripts/graft-nariq-mtp.py` copies the MTP block of another Qwen3.8-27B GGUF into
a NariQ file. It checks the architecture, tokenizer and block layout of both files first. It was tested with
`Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` from
[ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) (sha256
`58fd8267…8c12f`), whose MTP block is Q6_K. Q8_0 and BF16 MTP blocks were not faster (see the notes):

```sh
pip install ./gguf-py
python3 scripts/graft-nariq-mtp.py Qwen3.8-27B-NariQ-3.0bpw.gguf Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf \
    Qwen3.8-27B-NariQ-3.0bpw-MTP-shared.gguf
sha256sum Qwen3.8-27B-NariQ-3.0bpw-MTP-shared.gguf
# 921174803ceba18e6b28d9e328017dc845dff6725ae822e76653892522c21c9c (10,472,096,800 bytes)
./build/bin/llama-server -m Qwen3.8-27B-NariQ-3.0bpw-MTP-shared.gguf -ngl 99 -fa on -ctk q8_0 -ctv q8_0 \
    -c 32768 -b 2048 -ub 2048 -np 1 --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-ubatch 128 \
    -ctkd q8_0 -ctvd q8_0 --jinja --port 8080
```

When answers often repeat text from the prompt (editing code, quoting documents), add drafts copied from the context.
MTP drafts whenever no copy matches:

```sh
    --spec-type ngram-simple,draft-mtp --spec-ngram-simple-size-n 24 --spec-ngram-simple-size-m 48 \
    --spec-ngram-simple-min-hits 1
```

On our copy test this went from 70 tokens/s with MTP alone to 120. On the code and prose prompts it stayed within
noise of MTP alone. See the [benchmarks](docs/v100/BENCHMARKS.md#drafts-copied-from-the-context).

`-np 1` (one request at a time) is needed with MTP at this context size. With the server's default of 4 slots, the
16 GB card runs out of memory.

The grafted MTP block comes from a different quantization of the same model. It only drafts tokens: the NariQ trunk
verifies every one, so the draft never decides the output.

The output with MTP can still differ slightly from decoding without it. On Volta, llama.cpp's flash attention uses
one kernel for a single row (VEC, which quantizes Q to 8 bits) and another for 2 to 8 rows (TILE, F16). Plain decoding
runs 1 row per step and MTP verification runs several, so at near-ties the greedy choice can change. In our prose test
the two runs went "all year long" and "all year round". Both kernels are upstream code and both are within normal
error; TILE was the closer of the two to an FP64 reference. Draft acceptance on our two test prompts was 86% for code and 53%
for prose.

The IQ3_S file the MTP block comes from has a lower perplexity (5.94 vs 6.18) and accepts more prose drafts with the
same block (64%), so with MTP it is faster on prose (53 vs 48 tokens/s). NariQ is smaller and faster for plain
decoding, prompts and copying. The [comparison](docs/v100/BENCHMARKS.md#comparison-with-an-iq3_s-file) has the
numbers.

## Known limits

- Tuned for one user: decode with 1 to 8 rows and batches up to 64. Prompt processing uses cuBLAS F16 and is limited
  by the 200 W power cap on this card.
- The ggml fusions apply to one sequence at a time. With several sequences the unfused path runs.
- The code has debugging switches (`NARIQ_TRELLIS_TRIAL`, `NARIQ_FA_TRIAL`) that select older paths for A/B tests.
  They are off by default.
- Measured on a single card, so other V100s, drivers or hosts may differ.

## Ideas and contributions welcome

Anyone with ideas to make this faster or better, or who wants to carry the work on, is welcome. You do not need to
ask first.
- **Results from other cards are very useful:** a V100 32GB, PCIe V100s, SXM2 modules in their original servers, or
  other Volta GPUs. Open an issue with your numbers and the exact commands.
- **Bug reports, reviews of the CUDA code and pull requests are welcome.** A review by someone who knows CUDA would be
  especially valuable, since no human expert has read this code yet.
- **Forks and ports are fine too:** to other models, other quantizations or upstream. The license allows it, and
  [NOTES.md](docs/v100/NOTES.md) lists what was already tried so you can skip the dead ends.

I will read everything, but as said above I am not a programmer, so answers may be slow. Good pull requests may also
belong upstream at [nari-labs/nari-llama.cpp](https://github.com/nari-labs/nari-llama.cpp).

## Upstream and licensing

Everything else is upstream [nari-labs/nari-llama.cpp](https://github.com/nari-labs/nari-llama.cpp): see its README,
kept here as [README.nari-llama.md](README.nari-llama.md). Neither Nari Labs nor the llama.cpp project are involved in or
endorse this fork.

This fork keeps upstream's licenses: [MIT](LICENSE) for llama.cpp and the NariQ additions, and
[Apache-2.0](ggml/src/ggml-cuda/libtrellis/LICENSE) for the vendored libtrellis, where most of the new Volta kernels
live. Model weights are not included or redistributed.
