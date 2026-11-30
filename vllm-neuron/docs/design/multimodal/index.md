# Multimodal

Design documentation for multimodal inference. For configuration guidance,
see [Multimodal support](../../guides/features-guide.md#multimodal-support)
in the features guide.

| Topic | Description |
| --- | --- |
| [Block Packing Attention](block_packing_attention.md) | FFD block packing for multi-image attention efficiency |
| [Vision Block Bucket Planner](vision_block_bucket_planner.md) | Choosing an attention block ladder for a mixed-resolution workload |
| [On-Device Encoder Cache](on_device_encoder_cache.md) | Block-based on-device cache for encoder outputs |
| [Encoder Cache Metrics](encoder_cache_metrics.md) | mm / prefix / encoder cache layers and their Prometheus metrics |
| [M-RoPE](mrope.md) | Spatial position embeddings for VLMs |

:::{toctree}
:maxdepth: 1
:hidden:

block_packing_attention
vision_block_bucket_planner
on_device_encoder_cache
encoder_cache_metrics
mrope
:::
