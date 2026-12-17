---
myst:
  html_meta:
    description: "Model card for LingBot-World-V2 14B causal-fast on AWS Trainium with the vLLM Omni Neuron plugin — supported features (real-time camera-controlled image-to-video, 480p, BF16, TP/CP parallelism, VAE patch parallelism, paged KV cache), the recommended 80-core configuration at LNC 1, VBench-I2V accuracy on Neuron, and known limitations."
    keywords: "LingBot-World, LingBot-World-V2, lingbot-world-v2-14b-causal-fast, model card, world model, real-time video, camera control, image-to-video, I2V, autoregressive diffusion, AR-Diffusion, paged KV cache, realtime video, vLLM, vLLM Omni, Neuron, Trainium, trn2, trn3, BF16, tensor parallelism, context parallelism, VAE patch parallelism, LNC 1, VBench-I2V"
    content_type: "model-card"
    date-modified: "2026-11-19"
---

# LingBot-World-V2 Model Card


## Introduction

[LingBot-World-V2 14B causal-fast](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers) is a camera-controlled world model that turns a source image and a text prompt into a video following a camera path. It is an autoregressive diffusion model: it generates the video chunk by chunk (12 frames per chunk), and each chunk attends to the cached keys and values of the chunks before it, so the video can be streamed while it is generated and steered while it plays. The checkpoint is distilled to 4 denoising steps per chunk without classifier-free guidance. It generates 480p video at 16 fps.

LingBot-World-V2 runs in real time with [vLLM Omni](https://docs.vllm.ai/projects/vllm-omni/en/latest/) and the Neuron SDK on AWS Trainium2 (`trn2`) and Trainium3 (`trn3`) hardware. The video streams to the client over the `/v1/realtime/video` WebSocket. For how an autoregressive diffusion model runs on Neuron, see [AR-Diffusion in vLLM Omni Neuron](../design/ar_diffusion.md).

**Compatible model checkpoints:**

| Model | HuggingFace | Hardware | Quantization |
|-------|-------------|----------|--------------|
| LingBot-World-V2 14B causal-fast | [robbyant/lingbot-world-v2-14b-causal-fast-diffusers](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers) | Trn2, Trn3 | BF16 |

> The checkpoint is licensed CC-BY-NC-SA-4.0. Review the license on Hugging Face before you use it.

## Features

Per-model feature availability for LingBot-World-V2. See the [tutorial](../tutorials/tutorial-lingbot-world-v2.md) for configuration details.

| Category | Feature | Status |
|---|---|---|
| **Generation** | Image-to-Video with camera control | ✅ |
| | Real-time streaming (`/v1/realtime/video`) | ✅ |
| | Camera trajectory | ✅ |
| | Camera action script | ✅ |
| | Camera interaction | ✅ |
| | 832x480 resolution (480p) | ✅ |
| **Quantization** | BF16 | ✅ |
| **Parallelism** | Tensor Parallelism (TP) | ✅ |
| | Context Parallelism (CP) | ✅ |
| | [VAE Patch Parallelism](https://docs.vllm.ai/projects/vllm-omni/en/latest/design/feature/vae_parallel/) | ✅ |
| **Performance** | Paged KV cache | ✅ |
| | Temporal Chunking (VAE) | ✅ |
| | Continuous request batching | Limited |
| **Compilation** | torch.compile | ✅ |

**Status legend:**

- ✅ Supported: integrated and tested for LingBot-World-V2
- Limited: accepted, but concurrent sessions run serially rather than as a batched forward pass

### Recommended configuration

The recommended configuration runs on 72 or 80 of the 128 physical NeuronCores of one `trn2.48xlarge` or `trn3.48xlarge`, at a logical NeuronCore size of 1 (`NEURON_LOGICAL_NC_CONFIG=1`), matching the [72-core](https://github.com/aws-neuron/vllm-omni-neuron/blob/main/examples/lingbot_world/lingbot_world_v2_stepwise_neuron_72.yaml) and [80-core](https://github.com/aws-neuron/vllm-omni-neuron/blob/main/examples/lingbot_world/lingbot_world_v2_stepwise_neuron.yaml) deploy configs:

- **DiT**, cores 0-63: `tensor_parallel_size=8` × `ulysses_degree=8` (context parallelism) = 64.
- **Text encoder, condition encoder and VAE decode**, cores 64-71 or 64-79: the UMT5 text encoder at TP8/16; the VAE encode of each chunk's image condition and the VAE decode of each chunk, both split over a 2 x 4 or 2 x 8 spatial grid of 8 or 16 ranks.

The DiT and the encoders and decoder run on separate cores (disaggregated serving), so the VAE decode of a chunk runs while the DiT generates the next chunk.

A 64-core configuration ([`lingbot_world_v2_stepwise_neuron_64.yaml`](https://github.com/aws-neuron/vllm-omni-neuron/blob/main/examples/lingbot_world/lingbot_world_v2_stepwise_neuron_64.yaml)) runs everything on cores 0-63 (monolithic serving): the DiT, the UMT5 text encoder at TP64, and the condition encoder and VAE decode on an 8 x 8 spatial grid; the VAE decode does not overlap the DiT.

Context parallelism shards the chunk's latent tokens across the 8 CP ranks; each rank attends over the whole chunk and its cached history.

VAE patch parallelism splits each decoded frame into a 2 x 8 grid of disjoint blocks (8 x 8 with padded rows in the 64-core configuration), one per rank, and exchanges a 1-pixel halo between neighboring blocks at each convolution, so the result equals the decode on one core. The VAE decoder decodes one chunk at a time with the causal cache of the chunks before it (temporal chunking), so no spatial tiling is needed.

The KV cache holds the keys and values of the chunks before the current one, paged on the device with one block per latent frame. See [AR-Diffusion in vLLM Omni Neuron](../design/ar_diffusion.md#kv-cache-and-pool) for details.

## Accuracy Evaluation

**Benchmark:** [VBench-I2V](https://github.com/Vchitect/VBench/tree/master/vbench2_beta_i2v) is the image-to-video track of [VBench](https://github.com/Vchitect/VBench), a comprehensive benchmark suite for video generation models. It scores generation quality alongside how faithfully the video preserves the subject and background of the source image.

See the [VBench paper](https://arxiv.org/abs/2311.17982) for the original benchmark
and the [VBench++ paper](https://arxiv.org/abs/2411.13503) for its image-to-video extension.

**LingBot-World-V2 14B causal-fast (BF16), 480p**

| Subtask and metric | Trn2 | Trn3 |
|--------------------|------|------|
| I2V Subject | 92.50% | 90.89% |
| I2V Background | 94.90% | 94.81% |
| Subject Consistency | 84.38% | 84.44% |
| Background Consistency | 90.90% | 90.21% |
| Motion Smoothness | 97.66% | 97.47% |
| Aesthetic Quality | 58.30% | 59.84% |
| Imaging Quality | 74.21% | 74.34% |

- Scores are the mean over six image-to-video cases, each a 477-frame (40-chunk) video with a camera action script, seed 42.

**Reproduce:** Serve the model and stream image-to-video sessions following the [tutorial](../tutorials/tutorial-lingbot-world-v2.md). Send `"fps": 16` and a lossless stream (`extra_params.video_codec_options`: `{"preset": "ultrafast", "tune": "zerolatency", "crf": "0"}`), and save each video with its 832x480 source image under the same base name. Then run VBench-I2V evaluation:

```bash
git clone https://github.com/Vchitect/VBench.git
cd VBench && pip install . && cd ..
python VBench/evaluate_i2v.py \
    --videos_path lingbot_output_dir \
    --custom_image_folder lingbot_input_images \
    --dimension i2v_subject i2v_background \
        subject_consistency background_consistency motion_smoothness \
        aesthetic_quality imaging_quality \
    --mode=custom_input
```

Scores depend on the source images, prompts, camera paths and seeds, and on the VBench and scorer package versions, so they are not directly comparable with the table above.

## Known limitations

- **Camera interaction streams slower.** With camera interaction, the next chunk's camera is known only at the chunk boundary, so the next chunk's denoise cannot start while the current chunk decodes. A camera action script or a camera trajectory, whose next chunk's camera is known in advance, streams in real time.
- **One session at a time.** The pipeline generates one video per session; concurrent sessions run serially.
- **480p only.** The graphs are compiled for 832x480 at load.
- **LNC 1 only.** All configurations need one logical NeuronCore per physical core.
- **Long first start.** The server compiles and warms up every graph at load, which takes about an hour on a cold cache.

## Tutorials

- [Tutorial: Deploy LingBot-World-V2 with vLLM Omni Neuron](../tutorials/tutorial-lingbot-world-v2.md)
- [AR-Diffusion in vLLM Omni Neuron](../design/ar_diffusion.md)
