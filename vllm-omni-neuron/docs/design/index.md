# Concepts & architecture

How vLLM Omni Neuron works under the hood — engine and model integration, context parallelism for diffusion inference, and autoregressive (AR) diffusion on Trainium.

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} vLLM Omni Neuron overview
:link: vllm_omni_neuron_overview
:link-type: doc

Engine, worker, and model integration — how the plugin attaches to vLLM Omni.
:::

:::{grid-item-card} Context parallelism
:link: context_parallelism
:link-type: doc

Sequence-parallel context handling for diffusion inference on Neuron.
:::

:::{grid-item-card} AR-Diffusion
:link: ar_diffusion
:link-type: doc

Autoregressive video diffusion on upstream's paged KV manager: the Neuron runner, the paged KV
pool, how a pipeline plugs in, and LingBot-World-V2's real-time chunk loop.
:::

::::

:::{toctree}
:maxdepth: 1
:hidden:

vLLM Omni Neuron overview <vllm_omni_neuron_overview>
Context parallelism <context_parallelism>
AR-Diffusion <ar_diffusion>
:::
