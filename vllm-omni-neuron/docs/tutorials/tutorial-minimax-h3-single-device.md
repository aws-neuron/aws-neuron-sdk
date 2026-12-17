---
myst:
  html_meta:
    description: "Tutorial for running MiniMax-H3 with vLLM Omni Neuron on a single Trainium2 device (trn2.3xlarge), covering the instance-store setup for host weights, the DLC container, the single-device stage configuration, and offline text-to-audio-video (t2va) generation at 768P."
    keywords: "vLLM Omni, Neuron, MiniMax-H3, single device, trn2.3xlarge, text-to-audio-video, t2va, diffusion, video generation, audio, BF16, tensor parallelism, host weights, instance store, NVMe, weight streaming, tutorial, Trn2, Trainium"
    content_type: "procedural-tutorial"
    date-modified: "2026-12-11"
---

# Tutorial: Run MiniMax-H3 on a Single Device

This tutorial runs the MiniMax-H3 diffusion video model with the vLLM Omni Neuron plugin on
one Trainium2 device: the 4 NeuronCores of a `trn2.3xlarge`. It covers the instance-store
setup, the container, the single-device stage configuration, and offline video generation.
MiniMax-H3 is served by this plugin:

- **[MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)** —
  See its [model card](../models/minimax-h3.md).

The model and its encoders do not fit together in the HBM of one device, so the single-device
configuration keeps part of the weights in host memory and moves them through the device as
they are needed. It runs the same 768P t2va requests as the
[64-core tutorial](tutorial-minimax-h3.md), with the same entry script. BF16 is the precision
throughout.

| Task | Entry script | Default resolution | Instance | Cores |
|------|--------------|--------------------|----------|-------|
| t2va | `examples/minimax_h3/run.py` | 1344x768 | `trn2.3xlarge` | 4 (TP4) |

**Prerequisites:**

- One SSH-accessible `trn2.3xlarge` instance. It has one Trainium2 device (`/dev/neuron0`)
  and one NVMe instance-store volume, which Step 1 prepares.

## Step 1: Prepare the instance store

The single-device configuration writes its host copies of the weights as files under
`host_weights_dir` and memory-maps them, so the operating system can drop those pages and read
them again from the files instead of swapping them out. The stage config sets `host_weights_dir` to
`/mnt/nvme/minimax_h3`. Put this directory on the instance's NVMe instance store.

Find the instance-store volume. The `MODEL` column shows `Amazon EC2 NVMe Instance Storage`:

```bash
lsblk -o NAME,SIZE,MODEL,MOUNTPOINT
```

Format it and mount it at `/mnt/nvme`, replacing `/dev/nvme1n1` with the device that `lsblk`
shows:

```bash
sudo mkfs.ext4 /dev/nvme1n1
sudo mkdir -p /mnt/nvme
sudo mount /dev/nvme1n1 /mnt/nvme
sudo mkdir -p /mnt/nvme/minimax_h3
sudo chown "$USER" /mnt/nvme/minimax_h3
```

:::{note}
`mkfs.ext4` erases the volume. An instance store keeps its data across a reboot, but the mount
does not persist: run the `mount` command again after a reboot. The instance store loses its
data when the instance stops or terminates: run this whole step again after a stop. The
pipeline writes the host copies again on the next run when they are missing.
:::

## Step 2: Set up your environment

Complete the [setup guide](../getting-started/setup-guide.md), choosing manual or DLC
installation, with these changes for a single device:

- **DLC:** pass only `--device=/dev/neuron0`, start the container with `--shm-size=16g`
  instead of `--shm-size=2g`, and add `-v /mnt/nvme:/mnt/nvme` to mount the instance store from
  Step 1.
- **Manual installation:** no change.
- **Verification (both flows):** run `neuron-ls` and the Python package check, and skip the
  Wan2.2 generation. It uses the 64-core Wan2.2 stage config.

Run these commands in an SSH session on the instance host, using its DLC container
`vllm-omni-neuron`. For manual installation,
run the Python commands in the activated environment, omit
`sudo docker exec vllm-omni-neuron`, and replace `/workspace` with
`$VLLM_OMNI_HOME`.

## Step 3: Download the model (optional)

```bash
sudo docker exec vllm-omni-neuron hf download \
    MiniMaxAI/MiniMax-H3 \
    --local-dir /workspace/huggingface/MiniMax-H3
```

:::{note}
This step is optional. To run from this download, add
`--model-path /workspace/huggingface/MiniMax-H3` to the commands in Step 5. Without it, the
commands pass the Hugging Face model ID (`MiniMaxAI/MiniMax-H3`), and the weights are
downloaded automatically on first run into the mounted cache.
:::

## Step 4: Review the stage configuration

The parallelism layout and the memory settings live in a stage-config YAML. The entry script
takes it with `--stage-config`; the single-device config is
[`examples/minimax_h3/minimax_h3_stage_single_device.yaml`](https://github.com/aws-neuron/vllm-omni-neuron/blob/main/examples/minimax_h3/minimax_h3_stage_single_device.yaml):

```yaml
# engine_args in the stage config
model_class_name: MiniMaxH3ModularPipeline  # resolved to NeuronMiniMaxH3Pipeline by the plugin
dtype: bfloat16
vae_use_tiling: true            # tile the VAE decode
model_config:
  adaln_on_host: true           # the AdaLN projections stay on the host
  compile_per_block: true       # the DiT as per-block graphs, one NEFF for all 50 blocks
  rope_by_matmul: true          # partial RoPE as a small matmul instead of strided slices
  attention_heads_per_call: 2   # attention over 2 heads per kernel launch
  adaln_cache: true             # compute the AdaLN projections once per schedule
  text_encoder_stream_layers: 4 # stream the conditioner's blocks through the device, 4 at a time
  vae_swap_dit_blocks: 50       # swap the video decoder in for the decode, the 50 DiT blocks out
  vae_fused_vit: true           # the video decoder's ViT blocks on fused NKI kernels
  host_weights_dir: /mnt/nvme/minimax_h3  # file-backed host copies (Step 1)
parallel_config:
  tensor_parallel_size: 4       # TP over the device's 4 NeuronCores
  ring_degree: 1                # no context parallelism
  cfg_parallel_size: 1          # guidance-distilled: no guidance pass to run in parallel
  vae_patch_parallel_size: 4    # decode the VAE tiles over the 4 ranks
```

- **`text_encoder_stream_layers`** keeps the 50 blocks of the conditioner on the host. They
  pass through the device 4 blocks at a time, and the next 4 are copied in while the current
  ones run.
- **`vae_swap_dit_blocks`** keeps the video decoder on the host. For the decode, the decoder
  moves to the device and the DiT blocks move out; after the decode, they swap back. Both directions
  read the host copies in `host_weights_dir`.
- **`adaln_on_host`** computes the AdaLN projections of the 50 blocks on the host, so their
  weights never take HBM. FP8 runs on Trn3 only and needs these projections on the device, so
  this configuration runs in BF16.

## Step 5: Run inference

### Text-to-audio-video (t2va)

Quick smoke test (22 frames, 6 steps) to validate the setup:

```bash
sudo docker exec vllm-omni-neuron python /workspace/plugin/examples/minimax_h3/run.py \
  --stage-config /workspace/plugin/examples/minimax_h3/minimax_h3_stage_single_device.yaml \
  --num-frames 22 --num-inference-steps 6
```

Full 768P generation (124 frames, 1344x768, 50 steps):

```bash
sudo docker exec vllm-omni-neuron python /workspace/plugin/examples/minimax_h3/run.py \
  --stage-config /workspace/plugin/examples/minimax_h3/minimax_h3_stage_single_device.yaml \
  --num-frames 124 --height 768 --width 1344 --num-inference-steps 50 \
  --prompt "A sun conure parrot springs off a pale perch, opens its orange and green wings and flies toward a glass office tower, sunlight flashing off the windows" \
  --output 768P.mp4
```

vLLM Omni Neuron compiles the model on the first run and writes the host copies to
`host_weights_dir`.
With the DLC flow, copy the output with
`docker cp vllm-omni-neuron:/workspace/768P.mp4 .`; with manual installation, it is in your working directory.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `NRT_FAILURE` in `nrt_init()` / "Logical Neuron Core(s) not available" | Driver/runtime incompatibility, or the container does not see `/dev/neuron0` | Follow the host prerequisites and device checks in the setup guide, and pass `--device=/dev/neuron0`. |
| Silent crash / `SIGBUS` on output | `/dev/shm` too small for the returned video | Start the container with `--shm-size=16g`. |
| Each weight swap in the text encode and VAE decode takes seconds to tens of seconds | `host_weights_dir` is on the root EBS volume: the instance store is not mounted at `/mnt/nvme`, or not mounted into the container | Mount the instance store at `/mnt/nvme` (Step 1) and, for the DLC, mount it into the container with `-v /mnt/nvme:/mnt/nvme`. |
| Very long first-run latency | Compiler generating NEFFs on first inference | Wait for the first compilation to complete. |

## Conclusion

You have run MiniMax-H3 on one Trainium2 device — text-to-audio-video at 768P, in BF16.
Generation runs offline through the vLLM Omni Neuron entrypoint.

## Next steps

- **Run on 64 NeuronCores** — the TP8 × CP8 configuration:
  [Tutorial: Deploy MiniMax-H3](tutorial-minimax-h3.md).
