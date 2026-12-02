# V100 benchmarks

All numbers come from **one** Tesla V100-SXM2-16GB on an SXM2-to-PCIe adapter board (power limit 200 W), driver 580.196.07, CUDA 12.8, an Intel
i7-9700K host, and the `v100` branch of this fork. Measured on 27 November 2026, at the first public commit unless a
section says otherwise. The model
is `Qwen3.8-27B-NariQ-3.0bpw.gguf` (sha256 `1eaad934aa05579b8eba47ed9b26450392f9875fc2354efe8cfa8b29be8f4419`), fully
on the GPU.

During all runs, another program held about 1.9 GB of the card's memory. An empty card has that much more headroom.

`llama-bench` labels this model "BF16" and 9.42 GiB. The label is a display quirk: the weights are NariQ trellis
codes.

## Read this first: variance

On this card, the same build measured minutes apart can differ by **up to 7%**.
- In decode and in prompt processing the card draws 165–200 W and sits at the 200 W power cap. Once the HBM memory
  reaches 85 °C, its maximum operating temperature, the driver also applies a software thermal slowdown. The SM clock
  then moves between about 945 and 1460 MHz. An earlier version of this page said the clock dropped "without a
  throttle reason being reported": that was wrong, see [NOTES.md](NOTES.md#how-speed-was-measured).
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

## Four-row gate and up projections on Volta

Set `NARIQ_COMPACT_FOUR=1` before starting the process to test the compact
activation layout. The trial applies to a pair of gate and up projections with
5,120 inputs, 17,408 outputs each and four activation rows. One CUDA kernel
packs their quantized inputs into a stream-local buffer. In a microbenchmark
that includes this packing cost, throughput improved by 7.5–12.9% across five
pairs of weight bit widths.

The server comparison on 1 December 2026 used the shared-MTP 3.0 bpw GGUF,
63,488 tokens of total context, q4_0 K and V, batch and microbatch 2,048, and
the same CUDA backend with the switch off and on. Each run warmed up for 1,024
generated tokens. Each measured request generated 256 tokens with prompt caching
disabled. The one-slot tests used an experimental server with adaptive MTP
depth 2–3, n-gram lookup up to 63 and a target checkpoint on the GPU. The
four-slot tests used target-only decoding.

| Throughput (tokens/s) | Switch off | Switch on | Change |
|---|---:|---:|---:|
| One request, server decode | 50.87 | 52.16 | +2.53% |
| One request, client end to end | 47.42 | 48.27 | +1.80% |
| Four concurrent requests, aggregate client end to end | 63.98 | 65.93 | +3.04% |

The single-request result covers four paired runs with three prompts per run.
Excluding the pair in which another process used the GPU gives +1.52% at the
client. The four-slot result covers two paired runs with two groups per run.
The two pairs improved by 4.35% and 1.77%.

All 12 pairs of single-request messages matched. On a fixed sequence, all
32,033,280 FP32 logits matched bit for bit over the last prompt position and
128 subsequent positions evaluated four at a time. With four concurrent requests,
4 of 16 message pairs matched, including reasoning text. Repeats within each
setting matched for 8 of 8 messages with the switch off and 4 of 8 with it on.
A replay with fixed sequence IDs, positions and batch order is still needed to
check numerical equivalence across multiple sequences.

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

**After the 2–8 row fusions** (commit `5fbee5d`), with 3 draft tokens: code 65.3–66.7 tokens/s, prose 46.9–48.6.
Accepted drafts and generated texts are the same as before. In alternating A/B runs the fusions gave about +3% on code
and +2% on prose. Those runs used `-ub 512`.

## Drafts copied from the context

When the answer repeats text from the prompt (editing a file, quoting, refactoring), drafts can be copied from the
context with `ngram-simple` and MTP fills in where no copy matches. The two are combined as a list in `--spec-type`:

```sh
--spec-type ngram-simple,draft-mtp --spec-ngram-simple-size-n 24 --spec-ngram-simple-size-m 48 \
    --spec-ngram-simple-min-hits 1 --spec-draft-n-max 3
```

The test asks to return a 149-line Python file with small changes (1,267 prompt tokens, 512 generated tokens), with
`-ub 512`. Two alternating rounds:

| Configuration | Copy test: tokens/s (accepted) |
|---|---:|
| MTP only | 68.7–70.9 (383/384) |
| Lookup 24→48 + MTP, before the 9–64 row kernel | 78.2–82.7 (472/575) |
| Lookup 24→48 + MTP, after the 9–64 row kernel (commit `c895d4a`) | 119.9–121.3 (472/575) |

Copied drafts are up to 48 tokens long, so the verify batch has up to 49 rows. Before commit `c895d4a` those batches
went through F16 staging and cuBLAS, which cost as much as for a full prompt. On the code and prose prompts the lookup
rarely matches, and the speed stayed within noise of MTP alone (code 65.9–66.6, prose 46.3–48.6).

A shorter key (`--spec-ngram-simple-size-n 12`) copied more on the copy test but slowed the code prompt from 64 to 57
tokens/s, because wrong copies cost a long verify batch.

## Batches of 9 to 64 rows

Time to process a prompt of T tokens, `llama-bench -p T -n 0`, two alternating rounds, in milliseconds. The IQ3_S
column is `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` with upstream llama.cpp kernels, for reference.

| T | before `c895d4a` | after | IQ3_S |
|---:|---:|---:|---:|
| 8 | 63.0 | 62.5–63.0 | 63.0 |
| 9 | 174 | 61.8–62.5 | 78 |
| 12 | 176 | 63.2–63.3 | 79 |
| 16 | 177–180 | 64.9–65.3 | 80 |
| 24 | 192–199 | 80.5–81.0 | 95 |
| 32 | 198–200 | 84.6 | 106–107 |
| 48 | 256 | 103.9–104.5 | 131–132 |
| 64 | 264–274 | 129.4–129.5 | 440 |

From 65 rows up nothing changed: `pp512` is 866–868 tokens/s with both builds.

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

## Comparison with an IQ3_S file

The same model as `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` from
[ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF), run with
llama.cpp's own CUDA kernels in the same build and with the same settings. Its MTP block is the one grafted into the
NariQ file above.

| Test | NariQ 3.0 bpw | IQ3_S |
|---|---:|---:|
| File size | 9.43 GiB | 11.29 GiB |
| `tg128`, mean of 2 alternating runs | 34.9 | 32.1 |
| `pp512` | 864 | 680 |
| `tg128` after 32,768 tokens of context | 23.9 | 22.9 |
| WikiText-2 perplexity, 40 × 512, `-ub 256` | 6.182 | **5.935** |
| MTP, 3 drafts, code (accepted) | 65.3–66.7 (86%) | 64.0–64.6 (86%) |
| MTP, 3 drafts, prose (accepted) | 46.9–48.6 (53%) | **53.1–53.3** (64%) |
| Copy test, lookup + MTP | **120–121** | 111 |

The clocks differed between runs: in the `tg128` runs NariQ ran at a lower mean clock (1,215 vs 1,294 MHz) and was
still faster. IQ3_S has the lower perplexity, and its prose acceptance is higher with the same MTP block. We did not
find out why: its trunk is closer to the full model, and it is the trunk the MTP block was quantized with. IQ3_S with
MTP at 32K context also fits on the 16 GB card, but with less headroom. It is the better choice for prose quality and
prose speed; NariQ is smaller and faster for plain decode, prompts and copying.

## Starting point

Upstream `b12431-nariv0` on the same card runs the coded products on the CPU, because its CUDA kernels need compute
capability 8.0. Measured with the 2.5 bpw file and a context of 8,192: `pp512` 7.48 tokens/s, `tg128` 0.67 tokens/s.

## Correctness

See [NOTES.md](NOTES.md#correctness). Every optimization kept the logits bit-identical to a GPU reference build, except
the 9–64 row kernel, which sums in a different order (see the notes). That build was checked against upstream's CPU
path: same greedy tokens, logit differences of 0.107 max and 0.012 mean.
WikiText-2 perplexity of the 3.0 bpw file: 6.182 (512-token chunks, 40 chunks).
