# V100 benchmarks

All numbers come from **one** Tesla V100-SXM2-16GB on an SXM2-to-PCIe adapter board (power limit 200 W), driver 580.196.07, CUDA 12.8, an Intel
i7-9700K host, and the `v100` branch of this fork at its first public commit. Measured on 27 November 2026. The model
is `Qwen3.8-27B-NariQ-3.0bpw.gguf` (sha256 `1eaad934aa05579b8eba47ed9b26450392f9875fc2354efe8cfa8b29be8f4419`), fully
on the GPU.

During all runs, another program held about 1.9 GB of the card's memory. An empty card has that much more headroom.

`llama-bench` labels this model "BF16" and 9.42 GiB. The label is a display quirk: the weights are NariQ trellis
codes.

## Read this first: variance

On this card, the same build measured minutes apart can differ by **up to 7%**.
- The SM clock drops from 1530 MHz when cool to 1395–1447 MHz at 65–74 °C, without a throttle reason being reported.
- Runs at the same temperature and clock still varied: `llama-batched-bench` with one sequence gave 34.3 and 30.6
  tokens/s for the same binary.

The numbers below are single sessions. Where we have repeated runs, a range is given. To compare two builds, interleave
them (A, B, A, B, …) rather than running one long series after the other.

## Single sequence

```sh
B="./build/bin/llama-bench -m Qwen3.8-27B-NariQ-3.0bpw.gguf -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -r 3"
$B -p 512 -n 128
$B -ub 1024 -p 1024,4096 -n 0
$B -p 512 -n 128 -d 32768
```

| Test | tokens/s |
|---|---:|
| `tg128` | 35.21 ± 0.22 (33.7–35.3 over the day) |
| `pp512` | 874.6 ± 1.8 |
| `pp1024`, `-ub 1024` | 955.8 ± 1.7 |
| `pp4096`, `-ub 1024` | 923.3 ± 2.7 |
| `tg128` after 32,768 tokens of context (`-d 32768`) | 24.4 ± 0.5 |
| `pp512` after 32,768 tokens of context | 554.0 ± 1.5 |

During prompt processing the card sits at the 200 W power cap. A 250 W cap gave no gain in an earlier test.

## MTP speculative decoding

The file has the MTP block grafted (`Qwen3.8-27B-NariQ-3.0bpw-MTP-shared.gguf`, see the README). Settings:
- context 32,768, `-b 2048 -ub 2048`, draft micro-batch 128, KV q8_0 for both target and draft;
- greedy sampling, reasoning off, one slot;
- generated in process, with no HTTP.

There are two fixed prompts: one asks for code (88 prompt tokens) and one for prose (75 prompt tokens). Each
generates 256 tokens.

| Draft tokens | Code: tokens/s (accepted) | Prose: tokens/s (accepted) |
|---:|---:|---:|
| 2 | 59.0 (164/181, 91%) | 46.6 (139/230, 60%) |
| 3 | 64.1–65.2 (183/213, 86%) | 46.7–47.4 (156/297, 53%) |
| 4 | 64.1 (192/252, 76%) | 43.8 (162/371, 44%) |

Three draft tokens is the best overall. MTP speed depends mostly on how predictable the text is. Code is very
predictable. Real chat or reasoning output will usually land closer to the prose numbers, or below.

## Several sequences

```sh
./build/bin/llama-batched-bench -m Qwen3.8-27B-NariQ-3.0bpw.gguf -ngl 99 -fa on -ctk q8_0 -ctv q8_0 \
    -c 8192 -b 2048 -ub 512 -npp 512 -ntg 128 -npl 1,2,4,8
```

| Sequences | Total decode tokens/s | Range over 4 runs (B ≤ 4) |
|---:|---:|---:|
| 1 | 32.8 | 30.5–34.3 |
| 2 | 50.5 | 48.5–53.8 |
| 4 | 76.0 | 75.4–80.3 |
| 8 | 101.3 | 101–105 (two runs) |

## Starting point

Upstream `b12431-nariv0` on the same card runs the coded products on the CPU, because its CUDA kernels need compute
capability 8.0. Measured with the 2.5 bpw file and a context of 8,192: `pp512` 7.48 tokens/s, `tg128` 0.67 tokens/s.

## Correctness

See [NOTES.md](NOTES.md#correctness). Every optimization kept the logits bit-identical to a GPU reference build. That
build was checked against upstream's CPU path: same greedy tokens, logit differences of 0.107 max and 0.012 mean.
WikiText-2 perplexity of the 3.0 bpw file: 6.182 (512-token chunks, 40 chunks).
