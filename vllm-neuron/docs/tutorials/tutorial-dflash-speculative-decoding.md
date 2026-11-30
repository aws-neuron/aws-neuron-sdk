---
myst:
  html_meta:
    description: "Deploy DFlash speculative decoding with vLLM Neuron using Llama 3.1 8B Instruct and the public DFlash UltraChat draft checkpoint."
    keywords: "vLLM, Neuron, DFlash, speculative decoding, Llama 3.1, Trainium, block parallel, throughput, acceptance rate"
    date-modified: "2026-11-03"
---

# Tutorial: Deploy DFlash speculative decoding with vLLM Neuron

<!-- Content type: procedural-tutorial -->

This tutorial guides you through deploying DFlash speculative decoding with
vLLM on Neuron. You will launch Llama 3.1 8B Instruct with a compatible DFlash
draft model, compare its greedy output with a non-speculative baseline, inspect
draft acceptance metrics, and measure performance on your workload.

## Overview

Speculative decoding uses a lightweight *draft* model to propose several
candidate tokens. The larger *target* model verifies those candidates in one
forward pass. Accepted candidates allow one target step to emit multiple tokens
without changing the target model's output distribution.

DFlash proposes a block of tokens in parallel instead of generating draft
tokens autoregressively. It projects auxiliary hidden states from selected
target layers into the draft model's KV cache (KV Injection), then applies bidirectional attention
to a block containing the latest accepted token followed by mask tokens, producing multiple
draft tokens at once. The target model verifies the resulting draft tokens with the standard speculative
decoding rejection sampler.

This tutorial uses the following validated target and draft pair:

- **Target:** [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
- **Draft:** [z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat](https://huggingface.co/z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat)

The draft checkpoint defines a block size of 10: one accepted target token and
nine draft positions. Therefore, this tutorial sets
`num_speculative_tokens` to `9`.

## Before you start

This tutorial assumes that you are familiar with:

- Running a vLLM Neuron server. See the
  [online serving quickstart](../getting-started/quickstart-online-serving.md).
- Working with Hugging Face models and access tokens.
- Basic speculative decoding concepts.

## Model details

The commands use the following settings:

- `tensor-parallel-size 8`
- `max-num-seqs 1`
- `max-model-len 2048`
- `max-num-batched-tokens 2048`
- `num_speculative_tokens 9`

## Prerequisites

- A `trn2.48xlarge` instance with Neuron SDK 2.31 or later. See the
  [setup guide](../getting-started/setup-guide.md).
- The vLLM Neuron plugin installed from a version that includes DFlash support (>= 0.24.0).
- A Hugging Face account that has accepted the Llama 3.1 license at <https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct>.
- A Hugging Face access token with read access to public gated repositories.

## Prepare your environment

Set your Hugging Face access token in the shell you will use to launch the
server. You do not need to pre-download the checkpoints — vLLM resolves both model
IDs and downloads them on first launch.

```bash
export HF_TOKEN=hf_XXXXXXXXXXXXXXXXXXXXXXXXXXXX
```

Verify that it can access both checkpoint configurations:

```bash
python - <<'PY'
from huggingface_hub import hf_hub_download

for repo_id in (
    "meta-llama/Llama-3.1-8B-Instruct",
    "z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat",
):
    hf_hub_download(repo_id=repo_id, filename="config.json")
    print(f"Access confirmed: {repo_id}")
PY
```

If the script prints `OK`, you are ready. If it returns `403 Forbidden`, update
your token permissions at <https://huggingface.co/settings/tokens> and retry.

Download the ShareGPT dataset for the throughput benchmarks in Step 1 and
Step 3. The file is about 670 MB.

```bash
wget https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
```

`vllm bench serve` samples 100 conversations from this file with its default
seed and sends the first user turn of each as a prompt.

## Step 1: Run the non-speculative baseline

Launch the target model without speculative decoding:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --tensor-parallel-size 8 \
    --max-num-seqs 1 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{
        "neuron_config": {
          "on_device_sampling_config": {"all_greedy": "true"}
        }
      }' \
    --port 8000
```

First-run compilation and warmup take several minutes. Wait until the server log
prints `INFO: Application startup complete.` before continuing.

Confirm the server responds:

```bash
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
      "model": "meta-llama/Llama-3.1-8B-Instruct",
      "prompt": "I am gonna keep counting forever, 1 2 3 4 5 ",
      "max_tokens": 32,
      "temperature": 0
    }'
```

The `text` field should continue the counting sequence (for example,
`"6 7 8 9 10 "`).

Run the baseline benchmark:

```bash
vllm bench serve \
    --base-url http://localhost:8000 \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --backend openai-chat \
    --endpoint /v1/chat/completions \
    --dataset-name sharegpt \
    --dataset-path ./ShareGPT_V3_unfiltered_cleaned_split.json \
    --sharegpt-output-len 256 \
    --temperature 0 \
    --num-prompts 100 \
    --max-concurrency 1 \
    --save-result \
    --result-filename baseline.json
```

`--backend openai-chat` with `--endpoint /v1/chat/completions` sends each prompt
as a chat message, so the server applies the model's chat template.
`--sharegpt-output-len 256` caps each response at 256 tokens; a response ends
earlier when the model emits its end-of-sequence token. `--temperature 0` sends
greedy requests, which matches the server's `all_greedy` setting.

When the benchmark finishes, stop the baseline server with `Ctrl+C`. Both servers
require all 8 Neuron devices for `--tensor-parallel-size 8`, so the DFlash server
in Step 2 cannot run alongside it.

## Step 2: Run DFlash

In this step, you will launch the DFlash server, smoke-test it, benchmark it on
the same dataset, and compare the results against the baseline from Step 1.

Launch the same target with DFlash enabled:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --tensor-parallel-size 8 \
    --max-num-seqs 1 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --speculative-config '{
        "method": "dflash",
        "model": "z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat",
        "num_speculative_tokens": 9
      }' \
    --additional-config '{
        "neuron_config": {
          "on_device_sampling_config": {"all_greedy": "true"}
        }
      }' \
    --port 8000
```

The relevant configuration fields are:

- `method: dflash`: Selects the DFlash proposer.
- `model`: Identifies the DFlash checkpoint trained for the target model.
- `num_speculative_tokens: 9`: Uses all nine draft positions in the
  checkpoint's ten-position block.
- `on_device_sampling_config.all_greedy: true`: Declares that every request uses
  greedy sampling. This selects the deterministic argmax path, making baseline
  and DFlash outputs directly comparable.

The first launch takes longer than the baseline because it compiles both target
verification graphs and the DFlash draft graph. Wait again for `INFO: Application startup complete.`.

Confirm the server responds. Under greedy sampling, DFlash is a lossless
acceleration: the target model's output is unchanged regardless of what the draft
proposes, so the response should match the baseline output from Step 1.

```bash
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
      "model": "meta-llama/Llama-3.1-8B-Instruct",
      "prompt": "I am gonna keep counting forever, 1 2 3 4 5 ",
      "max_tokens": 32,
      "temperature": 0
    }'
```

The generated text should match the baseline. DFlash changes how many tokens the
target verifies per step, not which greedy tokens the target emits.

## Step 3: Inspect acceptance and performance

Run the same benchmark against the DFlash server:

```bash
vllm bench serve \
    --base-url http://localhost:8000 \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --backend openai-chat \
    --endpoint /v1/chat/completions \
    --dataset-name sharegpt \
    --dataset-path ./ShareGPT_V3_unfiltered_cleaned_split.json \
    --sharegpt-output-len 256 \
    --temperature 0 \
    --num-prompts 100 \
    --max-concurrency 1 \
    --save-result \
    --result-filename dflash.json
```

The DFlash benchmark reports speculative decoding metrics. Representative
output on `trn2.48xlarge`:

```text
---------------Speculative Decoding---------------
Acceptance rate (%):                     31.97
Acceptance length:                       3.88
Drafts:                                  6075
Draft tokens:                            54675
Accepted tokens:                         17480
Per-position acceptance (%):
  Position 0:                            79.67
  Position 1:                            59.06
  Position 2:                            43.80
  Position 3:                            32.33
  Position 4:                            23.90
  Position 5:                            18.16
  Position 6:                            13.55
  Position 7:                            10.02
  Position 8:                            7.24
```

Key fields:

- **Acceptance rate:** Fraction of draft tokens accepted by the target.
- **Acceptance length:** Average number of tokens emitted per target step.
  `1.0` means that no draft tokens were accepted. With nine speculative tokens,
  the theoretical maximum is `10.0`.
- **Per-position acceptance:** Acceptance rate for each of the nine positions in
  the DFlash draft block.

Compare the saved benchmark results:

```bash
python - <<'PY'
import json

with open("baseline.json") as f:
    baseline = json.load(f)
with open("dflash.json") as f:
    dflash = json.load(f)

for key in ("output_throughput", "median_tpot_ms", "median_ttft_ms"):
    print(
        f"{key:20s} baseline={baseline[key]:.2f} "
        f"dflash={dflash[key]:.2f}"
    )

speedup = dflash["output_throughput"] / baseline["output_throughput"]
print(f"\nDFlash output throughput speedup: {speedup:.2f}x")
PY
```

Representative output on `trn2.48xlarge`:

```text
output_throughput    baseline=172.51 dflash=407.02
median_tpot_ms       baseline=5.72 dflash=2.40
median_ttft_ms       baseline=20.39 dflash=25.06

DFlash output throughput speedup: 2.36x
```

In this run, DFlash achieved 2.36x the baseline output throughput and reduced
median time per output token by 58.1%. Median time to first token rose by
4.7 ms.

Do not evaluate DFlash from acceptance rate alone. The useful configuration is
the one that improves end-to-end throughput or time per output token for your
request distribution.

## Tune for your workload

- **Keep the target and draft paired.** The checkpoint's target-layer mapping,
  vocabulary, token embedding, and LM head must match the target model. Do not
  substitute another Llama checkpoint based only on architecture similarity.
- **Benchmark representative prompts.** The UltraChat-trained draft can have
  different acceptance behavior on code, mathematics, or domain-specific text.
- **Match `num_speculative_tokens` to the checkpoint block.** This checkpoint
  provides nine draft positions, so `num_speculative_tokens` must be `9`.
- **Size sequence buckets for production concurrency.** This tutorial uses
  `max_num_seqs=1`. For larger batches, include the intended values in
  `num_seqs_buckets` so they compile during startup.

## Confirmation

You have launched a baseline server and a DFlash server, confirmed equivalent
greedy output, inspected speculative acceptance, and compared performance.

## Benchmarks

:::{note}
These numbers are illustrative. Throughput depends on prompt distribution,
input and output lengths, and draft acceptance behavior. Benchmark traffic that
represents your workload before choosing a DFlash configuration.
:::

| Platform | Metric | Baseline | DFlash (`num_speculative_tokens=9`) |
| --- | --- | ---: | ---: |
| trn2.48xlarge, TP8 | Output throughput (tok/s) | 172.51 | 407.02 |
| trn2.48xlarge, TP8 | Median TPOT (ms) | 5.72 | 2.40 |
| trn2.48xlarge, TP8 | Median TTFT (ms) | 20.39 | 25.06 |
| trn2.48xlarge, TP8 | Average draft acceptance rate | n/a | 31.97% |
| trn2.48xlarge, TP8 | Mean acceptance length | n/a | 3.88 |
| trn2.48xlarge, TP8 | Per-position acceptance (positions 0-8) | n/a | 79.67% / 59.06% / 43.80% / 32.33% / 23.90% / 18.16% / 13.55% / 10.02% / 7.24% |

Measured with vLLM 0.32.0 and the Step 1 and Step 3 commands: 100 ShareGPT
prompts (147 tokens at the median and 836 at most after the chat template), up
to 256 output tokens, greedy requests, `--max-concurrency 1`. Prefix caching was
disabled in both runs, and both servers used greedy on-device sampling. This
configuration produced a 2.36x output throughput speedup and 58.1% lower median
TPOT.

## Common issues

- **Acceptance rate is 0% or near 0%.** Confirm that the target and draft
  implementations are accurate and that the draft checkpoint was trained
  against this exact target.
- **HTTP 403 when the server pulls the model.** Your Hugging Face token lacks
  read access to public gated repositories, or the account has not accepted the
  Llama 3.1 license. Update the token permissions, accept the license, and
  restart the server.
- **Throughput regressed with DFlash enabled.** The acceptance rate is not high
  enough to compensate for speculative decoding overhead. Check the
  speculative decoding metrics in Step 3 and benchmark a lower
  `num_speculative_tokens`.

## Clean up

Stop the vLLM server with `Ctrl+C`. If you launched an EC2 instance for this
tutorial, terminate it to avoid ongoing charges.

## Next steps

- [Features guide](../guides/features-guide.md) - Configure related serving
  features.
- [EAGLE3 speculative decoding tutorial (Llama 3.1 8B)](tutorial-eagle3-speculative-decoding-llama-3-1.md)
  and [EAGLE3 speculative decoding tutorial (GPT-OSS-120B)](tutorial-eagle3-speculative-decoding-gpt-oss.md)
  - Compare DFlash with an autoregressive speculative drafter.
- [Quickstart: Offline serving](../getting-started/quickstart-offline-serving.md)
  - Learn more about the `vllm.LLM` Python API.
