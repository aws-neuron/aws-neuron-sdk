# Model Recipes

Production-ready deployment recipes for specific models on AWS Trn2 and Trn3. Each recipe includes instance sizing, configuration, and performance guidance.

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Deploy Llama 3
:link: llama-3
:link-type: doc

Model recipe for the Llama 3 family (1B, 8B, 70B) on Trn2/Trn3.
:::

:::{grid-item-card} Deploy GPT-OSS
:link: gpt-oss
:link-type: doc

Model recipe for GPT-OSS 20B and 120B (MoE) on Trn2/Trn3.
:::

:::{grid-item-card} Deploy Qwen3-32B
:link: qwen3-32b
:link-type: doc

Model recipe for Qwen3-32B (dense) on Trn2/Trn3.
:::

:::{grid-item-card} Deploy Qwen3-VL 32B
:link: qwen3-vl
:link-type: doc

Model recipe for Qwen3-VL 32B (multimodal) on Trn2/Trn3.
:::

:::{grid-item-card} Deploy Qwen3-Embedding 8B
:link: qwen3-embedding-8b
:link-type: doc

Model recipe for Qwen3-Embedding 8B (pooling / embeddings) on Trn2/Trn3.
:::

:::{grid-item-card} Deploy Qwen3-ASR 1.7B
:link: qwen3-asr
:link-type: doc

Model recipe for Qwen3-ASR 1.7B speech recognition on Trn2.
:::

::::

## Validated checkpoints

The table describes Neuron 2.34. It lists the Hugging Face checkpoints, by model family, that the vLLM Neuron test suite runs end to end on Trainium. A checkpoint that the table does not list may work, but this release has not tested it.

| Family | Checkpoint | Instances |
|---|---|---|
| Llama 3 | `meta-llama/Llama-3.2-1B-Instruct` | Trn2, Trn3 |
| Llama 3 | `meta-llama/Llama-3.1-8B-Instruct` | Trn2 |
| Llama 3 | `meta-llama/Llama-3.3-70B-Instruct` | Trn2 |
| Llama 3 | `nvidia/Llama-3.3-70B-Instruct-FP8` | Trn2, Trn3 |
| GPT-OSS | `openai/gpt-oss-20b` | Trn2, Trn3 |
| GPT-OSS | `openai/gpt-oss-120b` | Trn3 |
| Qwen3 | `Qwen/Qwen3-32B` | Trn2 |
| Qwen3-VL | `Qwen/Qwen3-VL-8B-Instruct` | Trn2 |
| Qwen3-VL | `Qwen/Qwen3-VL-32B-Instruct` | Trn2, Trn3 |
| Qwen3-VL | `Qwen/Qwen3-VL-32B-Thinking` | Trn2, Trn3 |
| Qwen3-VL | `Qwen/Qwen3-VL-8B-Thinking` | Trn2 |
| Qwen3-Embedding | `Qwen/Qwen3-Embedding-8B` | Trn2 |
| Qwen3-ASR | `Qwen/Qwen3-ASR-1.7B` | Trn2, Trn3 |

For instance sizes and serving flags, see the recipe for each family. For feature support, see the [features guide](../guides/features-guide.md).

:::{toctree}
:maxdepth: 1
:hidden:

Llama 3 <llama-3>
GPT-OSS <gpt-oss>
Qwen3-32B <qwen3-32b>
Qwen3-VL <qwen3-vl>
Qwen3-Embedding <qwen3-embedding-8b>
Qwen3-ASR <qwen3-asr>
:::
