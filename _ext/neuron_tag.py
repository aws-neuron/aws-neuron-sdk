import os

from docutils import nodes
from docutils.statemachine import ViewList

from sphinx.util.docutils import SphinxDirective
from sphinx.util.nodes import nested_parse_with_titles


# =============================================================================
# Legacy add/clear lists (used only for files NOT handled by explicit overrides)
# =============================================================================

# These lists use substring matching via in_list(). They apply ONLY when no
# explicit_override was set. As more paths get explicit overrides, entries
# here become dead code. Kept for backward compatibility with paths not yet
# explicitly overridden.

add_inf1_tag = [
    'platforms/arch',
    'archive/mxnet-neuron',
    'about-neuron/announcements/index',
    'archive/tensorflow/tensorflow-neuron/',
]

add_trn1_tag = [
    'frameworks/torch/inference-torch-neuronx',
    'libraries/nemo-megatron/',
    'libraries/nxd-training/',
]

add_trn2_tag = [
    'libraries/nxd-training/',
]

add_trn3_tag = [
    'platforms/arch/neuron-hardware/neuron-core-v4',
    'platforms/arch/neuron-hardware/trn3-arch',
]

add_neuronx_tag = [
    'frameworks/torch/torch-neuronx/',
    'archive/tensorflow/tensorflow-neuronx/',
    'frameworks/torch/inference-torch-neuronx/',
    'libraries/neuronx-distributed/',
    'libraries/nxd-training',
    'setup/tensorflow-neuronx',
]

clear_inf1_tag = [
    'platforms/arch/neuron-features/neuron-caching',
    'platforms/arch/neuron-features/eager-debug-mode',
    'platforms/arch/neuron-features/collective-communication-operations',
    'platforms/arch/neuron-features/dynamic-shapes',
    'platforms/arch/neuron-features/control-flow',
    'platforms/arch/neuron-features/collective-communication',
    'platforms/arch/neuron-features/rounding-modes',
    'platforms/arch/neuron-hardware/trn1-arch',
    'platforms/arch/neuron-hardware/inf2-arch',
    'platforms/arch/neuron-hardware/inferentia2',
    'platforms/arch/neuron-hardware/trainium',
    'platforms/arch/neuron-hardware/neuron-core-v2',
    'platforms/arch/neuron-hardware/trn2-arch',
    'platforms/arch/neuron-hardware/trn3-arch',
    'platforms/arch/neuron-hardware/neuron-core-v3',
    'platforms/arch/neuron-hardware/neuron-core-v4',
    'about-neuron/announcements/neuron2.x/dlami-pytorch-introduce',
    'about-neuron/announcements/neuron2.x/sm-training-trn1-introduce',
    'about-neuron/announcements/neuron2.x/sm-training-dlc-2.9.1',
    'devflows/training',
    'devflows/inference/byoc-hosting-devflow-inf2',
    'compiler/neuronx-cc/',
    'frameworks/torch/torch-neuronx/',
    'frameworks/torch/training',
    'frameworks/torch/inference-torch-neuronx',
    'archive/tensorflow/tensorflow-neuronx/',
    'archive/tensorflow/tensorflow-neuronx-inference',
    'frameworks/torch/torch-neuronx/transformers-neuronx/readme',
    'release-notes/neuron-cc/index',
    'release-notes/runtime/aws-neuronx-collectives/',
    'release-notes/torch/torch-neuronx/',
    'release-notes/torch/transformers-neuronx/index',
    'release-notes/tensorflow/tensorflow-neuronx/',
    'release-notes/compiler/neuronx-cc/',
    'archive/tensorboard/tutorial-tensorboard-scalars-mnist',
    'tools/tutorials/tutorial-neuron-monitor-mnist',
    'archive/tensorboard/getting-started-tensorboard-neuronx-plugin',
    'tools/neuron-sys-tools/nccom-test',
    'setup/torch-neuronx',
    'setup/tensorflow-neuronx',
    'setup/neuron-setup/tensorflow/neuronx/',
    'setup/neuron-setup/pytorch/neuronx/',
    'nki/',
    'frameworks/jax/',
    'libraries/nxd-training/',
    '/release-notes/components/nki',
    '/release-notes/components/nki-lib',
    '/release-notes/components/compiler'
]

clear_inf2_tag = [
    'frameworks/torch/torch-neuronx/training',
    'frameworks/torch/training',
    'archive/torch-neuron/inference-torch-neuron',
    'archive/tensorflow/tensorflow-neuron-inference',
    'frameworks/jax/',
    'platforms/arch/neuron-hardware/trn1-arch',
    'platforms/arch/neuron-hardware/trainium',
    'platforms/arch/neuron-hardware/trn2-arch',
    'platforms/arch/neuron-hardware/trn3-arch',
    'platforms/arch/neuron-hardware/neuron-core-v3',
    'platforms/arch/neuron-hardware/neuron-core-v4',
    'platforms/arch/neuron-features/logical-neuroncore-config',
    'neuronx-distributed/nxd-training',
    'libraries/nxd-training/',
    'tools/neuron-sys-tools/nccom-test',
    'release-notes/runtime/aws-neuronx-collectives/',
]

clear_trn1_tag = [
    'platforms/arch/neuron-hardware/inf2-arch',
    'platforms/arch/neuron-hardware/inferentia2',
    'platforms/arch/neuron-hardware/trn2-arch',
    'platforms/arch/neuron-hardware/trn3-arch',
    'platforms/arch/neuron-hardware/trainium2',
    'platforms/arch/neuron-hardware/neuron-core-v3',
    'platforms/arch/neuron-hardware/neuron-core-v4',
]

clear_trn2_tag = [
    'archive/tensorflow/',
    'libraries/transformers-neuronx/',
    'platforms/arch/neuron-hardware/trn1-arch',
    'platforms/arch/neuron-hardware/trainium',
    'platforms/arch/neuron-hardware/neuron-core-v2',
    'platforms/arch/neuron-hardware/neuron-core-v4',
    'platforms/arch/neuron-hardware/trn3-arch',
]

clear_trn3_tag = [
    'archive/tensorflow/',
    'libraries/transformers-neuronx/',
    'platforms/arch/neuron-hardware/trn1-arch',
    'platforms/arch/neuron-hardware/trainium',
    'platforms/arch/neuron-hardware/neuron-core-v2',
    'platforms/arch/neuron-hardware/neuron-core-v3',
    'libraries/neuronx-distributed/context_parallelism_overview',
]

# Neuron 1.x / NeuronCore v1 era content — clear all non-Inf1 tags
clear_nc_v2_tag = [
    'tools/tutorials/tutorial-neuron-check-model',
    'tools/tutorials/tutorial-neuron-gatherinfo',
    'tools/tutorials/getting-started-tensorboard-neuron-plugin',
    'archive/tensorboard/getting-started-tensorboard-neuron-plugin',
    'tools/helper-tools/tutorial-neuron-check-model',
    'tools/helper-tools/tutorial-neuron-gatherinfo',
    'archive/arch/neuron-hardware/inf1-arch',
    'archive/arch/neuron-hardware/inferentia',
    'archive/arch/neuron-hardware/neuron-core-v1',
    'archive/arch/neuron-features/neuroncore-pipeline',
    'about-neuron/announcements/neuron1.x/',
    'containers/dlc-then-ec2-devflow',
    'containers/dlc-then-ecs-devflow',
    'containers/dlc-then-eks-devflow',
    'containers/container-sm-hosting-devflow',
    'containers/rn',
    'containers/tutorials/k8s-neuron-scheduler',
    'archive/compiler/neuron-cc/',
    'release-notes/mxnet-neuron/',
    'release-notes/torch/torch-neuron/',
    'release-notes/tensorflow/tensorflow-neuron/',
    'release-notes/compiler/neuron-cc/',
    'release-notes/neuron1/',
    'archive/torch-neuron/',
    'archive/torch-neuron/inference-torch-neuron',
    'archive/tensorflow/tensorflow-neuron/',
    'archive/tensorflow/tensorflow-neuron-inference',
    'archive/mxnet-neuron/',
    'setup/tensorflow-neuron',
    'setup/torch-neuron',
    'setup/mxnet-neuron',
    'setup/neuron-setup/pytorch/neuron/',
    'setup/neuron-setup/mxnet/neuron/ubuntu/',
    'setup/neuron-setup/mxnet/neuron/amazon-linux/',
    'setup/neuron-setup/tensorflow/neuron/ubuntu/',
    'setup/neuron-setup/tensorflow/neuron/amazon-linux/',
]

# Top-level directories used for initial tag assignment
NEURON1_DIRS = ['n1']
COMMON_DIRS = [
    'tools', 'neuron-runtime', 'release-notes', 'containers', 'compiler',
    'frameworks', 'src', 'about-neuron', 'setup', 'devflows', 'dlami', 'libraries',
    'platforms',
]

INF1_REDIRECT_STUBS = (
    'deploy/ec2/inference',
    'deploy/ec2/inference-dlc',
    'deploy/tutorials/inference/index',
    'deploy/tutorials/inference/k8s-rn50-demo',
    'deploy/tutorials/inference/tutorial-infer',
    'setup/torch-neuron',
    'setup/mxnet-neuron',
    'setup/torch-neuron-ubuntu20',
    'src/examples/tensorflow/tensorflow_serving_tutorial',
    'deploy/docker-examples/inference/Dockerfile-inference-dlc',
    'deploy/docker-examples/inference/Dockerfile-tf-serving',
    'deploy/docker-examples/v1/inference/Dockerfile-app-rt-diff',
    'deploy/docker-examples/v1/inference/Dockerfile-app-rt-same',
    'deploy/docker-examples/v1/inference/Dockerfile-neuron-rtd',
    'deploy/docker-examples/v1/inference/Dockerfile-torch-neuron',
    'deploy/docker-examples/v1/inference/dockerd-entrypoint-app-rt-same',
)

TEXT_TEMPLATE = '**This document is relevant for**: '


# =============================================================================
# Hardware architecture page map (exact docname → instance list)
# =============================================================================

HW_ARCH_MAP = {
    'archive/arch/neuron-hardware/inf1-arch': ['Inf1'],
    'platforms/arch/neuron-hardware/inf2-arch': ['Inf2'],
    'archive/arch/neuron-hardware/inferentia': ['Inf1'],
    'platforms/arch/neuron-hardware/inferentia2': ['Inf2'],
    'archive/arch/neuron-hardware/neuron-core-v1': ['Inf1'],
    'platforms/arch/neuron-hardware/neuron-core-v2': ['Inf2', 'Trn1'],
    'platforms/arch/neuron-hardware/neuron-core-v3': ['Trn2'],
    'platforms/arch/neuron-hardware/neuron-core-v4': ['Trn3'],
    'platforms/arch/neuron-hardware/trainium': ['Trn1'],
    'platforms/arch/neuron-hardware/trainium2': ['Trn2'],
    'platforms/arch/neuron-hardware/trainium3': ['Trn3'],
    'platforms/arch/neuron-hardware/trn1-arch': ['Trn1'],
    'platforms/arch/neuron-hardware/trn2-arch': ['Trn2'],
    'platforms/arch/neuron-hardware/trn3-arch': ['Trn3'],
    'platforms/arch/neuron-hardware/trn3sr-arch': ['Trn3SR'],
}

# NxD Core training-specific pages (no Inf2)
NXD_CORE_TRAINING_PAGES = [
    'libraries/neuronx-distributed/index-training',
    'libraries/neuronx-distributed/developer-guide-training',
    'libraries/neuronx-distributed/api-reference-guide-training',
    'libraries/neuronx-distributed/tp_developer_guide',
    'libraries/neuronx-distributed/pp_developer_guide',
    'libraries/neuronx-distributed/ptl_developer_guide',
    'libraries/neuronx-distributed/save_load_developer_guide',
    'libraries/neuronx-distributed/activation_memory_reduction',
    'libraries/neuronx-distributed/activation_memory_reduction_developer_guide',
    'libraries/neuronx-distributed/standard_mixed_precision',
    'libraries/neuronx-distributed/tensor_parallelism_overview',
    'libraries/neuronx-distributed/pipeline_parallelism_overview',
    'libraries/neuronx-distributed/lora_finetune_developer_guide',
    'libraries/neuronx-distributed/model_optimizer_wrapper_developer_guide',
    'libraries/neuronx-distributed/context_parallelism_overview',
]


def _in_list(cur_file, file_list):
    """Return True if any entry in file_list is a substring of cur_file."""
    return any(entry in cur_file for entry in file_list)


def _splitall(path):
    """Split a path into all its components."""
    parts = []
    while True:
        head, tail = os.path.split(path)
        if head == path:
            parts.insert(0, head)
            break
        elif tail == path:
            parts.insert(0, tail)
            break
        else:
            path = head
            parts.insert(0, tail)
    return parts, len(parts)


def _get_explicit_override(cur_file):
    """Return (instances, True) if cur_file has an explicit CSV-based override,
    or (None, False) otherwise.

    Rules are evaluated top-to-bottom. More specific paths must come AFTER
    broader paths so they can override them (last match wins).
    """

    # --- Libraries -----------------------------------------------------------

    # NxD Core = Inf2, Trn1, Trn2 (default for all neuronx-distributed pages)
    if cur_file.startswith('libraries/neuronx-distributed/'):
        result = ['Inf2', 'Trn1', 'Trn2']
        # Training-specific pages drop Inf2
        if cur_file in NXD_CORE_TRAINING_PAGES:
            result = ['Trn1', 'Trn2']
        if cur_file.startswith('libraries/neuronx-distributed/tutorials/training') or \
           cur_file.startswith('libraries/neuronx-distributed/tutorials/finetune'):
            result = ['Trn1', 'Trn2']
        return result, True

    if cur_file.startswith('libraries/transformers-neuronx/'):
        return ['Inf2', 'Trn1'], True

    if cur_file.startswith('libraries/nxd-training/'):
        return ['Trn1', 'Trn2'], True

    # vLLM must come before general nxd-inference
    if cur_file.startswith('libraries/nxd-inference/vllm/'):
        return ['Inf2', 'Trn1', 'Trn2'], True

    if cur_file == 'libraries/vllm-neuron/neuron-inference-overview':
        return ['Inf2', 'Trn1', 'Trn2', 'Trn3'], True

    if cur_file in ('release-notes/components/vllm-neuron',
                    'release-notes/components/vllm-omni-neuron'):
        return ['Trn2', 'Trn3'], True

    if cur_file == 'release-notes/components/observer':
        return ['Trn2', 'Trn3'], True

    # SGLang-Neuron public preview: LLMs on Trn3, diffusion models on Trn2
    if cur_file == 'release-notes/components/sglang-plugin':
        return ['Trn2', 'Trn3'], True

    # SGLang-Neuron docs: LLM pages are Trn3 only, the diffusion tutorial is
    # Trn2 only, and the shared pages (home, overview, reference) are both.
    if cur_file.startswith('sglang-neuron/'):
        if cur_file == 'sglang-neuron/tutorials/tutorial-text-to-video-wan22':
            return ['Trn2'], True
        if cur_file in ('sglang-neuron/get-started/quickstart-serve-qwen3',
                        'sglang-neuron/tutorials/tutorial-disaggregated-gpt-oss',
                        'sglang-neuron/tutorials/tutorial-multi-turn-kimi-k3'):
            return ['Trn3'], True
        return ['Trn2', 'Trn3'], True

    if cur_file == 'release-notes/components/torchneuron':
        return ['Trn2', 'Trn3'], True

    # vLLM Omni Neuron (Beta) — Trn2/Trn3 only. Covers the docs landing
    # page and all synced plugin docs.
    if cur_file.startswith('vllm-omni-neuron/docs/'):
        return ['Trn2', 'Trn3'], True

    if cur_file == 'release-notes/components/torchneuron':
        return ['Trn2', 'Trn3'], True

    if cur_file.startswith('libraries/nxd-inference/'):
        return ['Inf2', 'Trn1', 'Trn2'], True

    if cur_file.startswith('nki/deep-dives/mxfp-matmul'):
        return ['Trn3'], True

    # --- Tools ---------------------------------------------------------

    if cur_file == 'release-notes/components/dev-tools':
        return ['Inf2', 'Trn1', 'Trn2', 'Trn3'], True

    # Neuron Observer public beta — Trn2/Trn3 only
    if cur_file.startswith('tools/neuron-observer/'):
        return ['Trn2', 'Trn3'], True

    # --- NKI -----------------------------------------------------------------

    if cur_file.startswith('nki/'):
        return ['Trn2', 'Trn3'], True

    # --- CustomOps -----------------------------------------------------------

    # Archived in Neuron 2.33 (aws-neuronx-gpsimd-customop-lib is in maintenance
    # mode). NeuronCore-v2 only, so keep the Inf2/Trn1 tags.
    if cur_file.startswith('archive/neuron-customops/'):
        return ['Inf2', 'Trn1'], True

    # --- Frameworks ----------------------------------------------------------

    if cur_file.startswith('frameworks/jax/'):
        return ['Trn2', 'Trn3'], True

    # TensorFlow NeuronX (must come before TensorFlow Neuron check)
    if 'tensorflow/tensorflow-neuronx' in cur_file:
        return ['Inf2', 'Trn1'], True

    # TensorFlow Neuron (Inf1)
    if 'tensorflow/tensorflow-neuron' in cur_file and 'neuronx' not in cur_file:
        return ['Inf1'], True

    # Training-only TorchNeuron pages drop Inf2 (no training on Inf2). These
    # must come before the general torch/ rule below (first match wins). Trn1
    # is dropped (EOL).
    if cur_file in ['torch/tutorials/tutorial-simple-training',
                    'torch/tutorials/tutorial-torch-distributed',
                    'torch/guides/torch-distributed']:
        return ['Trn2', 'Trn3'], True

    # TorchNeuron native PyTorch docs live at the top-level torch/ tree
    # (Neuron 2.33+). Trn2/Trn3 only. Trn1 is dropped (EOL). Inf2 is dropped
    # per Cyril Bortolato's content-plan review: Inf2 users should stay on the
    # older SDK + PyTorch/torch-xla 2.9 (frameworks/torch/ XLA docs), not the
    # native TorchNeuron stack. startswith('torch/') matches only these
    # top-level pages, not frameworks/torch/... below.
    if cur_file.startswith('torch/'):
        return ['Trn2', 'Trn3'], True

    # MXFP8 training and auto-tuning tutorials: Neuron MXFP8 is gated on
    # Trainium3, so these pages are Trn3-only.
    if cur_file.startswith('training/torchtitan/tutorials/tutorial-mxfp8'):
        return ['Trn3'], True

    # MXFP8 weight all-gather deep dive: Neuron MXFP8 is gated on Trainium3,
    # so this page is Trn3-only.
    if cur_file == 'training/torchtitan/concepts/mxfp8-weight-all-gather':
        return ['Trn3'], True

    # Expert parallelism (EP) pages: the Neuron EP backend (neuron_ep) runs on
    # Trn3, so these pages are Trn3-only.
    if cur_file in (
        'training/torchtitan/tutorials/tutorial-expert-parallelism-training',
        'training/torchtitan/guides/how-to-use-ep-to-train-model',
    ):
        return ['Trn3'], True

    # TorchTitan on Neuron docs live at the top-level training/torchtitan/ tree
    # (Neuron 2.33+). Training-only, so no Inf2; Trn1 is dropped (EOL), leaving
    # Trn2/Trn3.
    if cur_file.startswith('training/torchtitan/'):
        return ['Trn2', 'Trn3'], True

    # TorchAO Neuron (training/torchao-neuron/) is Trn3 only: its Neuron MXFP8
    # ops register only on Trn3 (torchao kernels.py gates them on is_trn3()).
    # Must come before the general training/ rule below.
    if cur_file.startswith('training/torchao-neuron/'):
        return ['Trn3'], True

    # Top-level task landing page training.rst and the native-vs-legacy
    # comparison page training/index. These cover the legacy XLA training path
    # as well as native TorchNeuron, and legacy XLA still supports Trn1, so
    # keep Trn1 alongside Trn2/Trn3. Training-only, so no Inf badges.
    if cur_file in ['training', 'training/index']:
        return ['Trn1', 'Trn2', 'Trn3'], True

    # New native training tree at the top-level training/ (Neuron 2.33+),
    # e.g. training/best-practices (training/index is handled above). Training-only (no Inf2);
    # Trn1 is dropped (EOL), leaving Trn2/Trn3. Scoped to the top-level
    # training/ tree only. Legacy XLA training docs under libraries/ (e.g.
    # libraries/neuronx-distributed/) match their own earlier rules and are
    # unaffected.
    if cur_file.startswith('training/'):
        return ['Trn2', 'Trn3'], True

    # TorchNeuron native PyTorch (must come before torch-neuronx check)
    if 'torch/pytorch-native' in cur_file:
        return ['Trn2', 'Trn3'], True

    # PyTorch NeuronX (Torch/XLA)
    if 'torch/torch-neuronx' in cur_file:
        return ['Inf2', 'Trn1', 'Trn2'], True

    # PyTorch NeuronX top-level pages (not in torch-neuronx/ subdir)
    if cur_file in ['frameworks/torch/inference-torch-neuronx',
                     'frameworks/torch/training-torch-neuronx',
                     'frameworks/torch/training',
                     'frameworks/torch/inference']:
        return ['Inf2', 'Trn1', 'Trn2'], True

    # PyTorch Neuron (Inf1)
    if 'torch/torch-neuron' in cur_file and 'neuronx' not in cur_file:
        return ['Inf1'], True

    if cur_file == 'archive/torch-neuron/inference-torch-neuron':
        return ['Inf1'], True

    # MXNet
    if 'mxnet-neuron' in cur_file:
        return ['Inf1'], True

    # --- Neuron Runtime ------------------------------------------------------

    # Collectives (more specific, must come after general runtime)
    if cur_file.startswith('neuron-runtime/about/collectives') or \
       cur_file in ['neuron-runtime/explore/internode-collective-comm',
                     'neuron-runtime/explore/intranode-collective-comm',
                     'neuron-runtime/explore/compute-comm-overlap']:
        return ['Trn1', 'Trn2', 'Trn3'], True

    if cur_file.startswith('neuron-runtime/'):
        return ['Inf2', 'Trn1', 'Trn2', 'Trn3'], True

    # --- Compiler ------------------------------------------------------------

    if cur_file.startswith('compiler/error-codes/'):
        return ['Inf2', 'Trn1', 'Trn2', 'Trn3'], True

    if cur_file.startswith('archive/compiler/neuron-cc/'):
        return ['Inf1'], True

    if cur_file == 'compiler/neuronx-cc' or cur_file.startswith('compiler/neuronx-cc/'):
        return ['Inf2', 'Trn1', 'Trn2', 'Trn3'], True

    # --- aarch64 (Arm) hosts ---------------------------------------------------

    # aarch64 host support applies to Trn3 Gen2 instances (trn3en.24xlarge).
    if cur_file.startswith('platforms/aarch64/') or cur_file == 'setup/aarch64':
        return ['Trn3 Gen2'], True

    # The 2.34.1 patch release adds aarch64 host support for Trn3 Gen2, so
    # its release notes page carries the Trn3 Gen2 banner only.
    if cur_file in ('release-notes/2.34.1', 'release-notes/prev/2.34.1'):
        return ['Trn3 Gen2'], True

    # --- Platforms landing page ------------------------------------------------

    # The landing page covers every platform, so it carries no banner.
    if cur_file == 'platforms/index':
        return [], True

    # --- Setup ---------------------------------------------------------------

    if cur_file.startswith('archive/setup/install-templates/inf1/'):
        return ['Inf1'], True
    if cur_file.startswith('setup/install-templates/inf2/'):
        return ['Inf2'], True
    if cur_file.startswith('setup/install-templates/trn1/') or \
       cur_file == 'setup/install-templates/launch-trn1-dlami':
        return ['Trn1'], True

    if cur_file in ['setup/setup-neuron', 'archive/setup/torch-neuron', 'archive/setup/torch-neuron-ubuntu20']:
        return ['Inf1'], True

    if cur_file.startswith('setup/neuron-setup/pytorch/neuronx/'):
        return ['Inf2', 'Trn1', 'Trn2'], True
    if cur_file.startswith('setup/neuron-setup/tensorflow/neuronx/'):
        return ['Inf2', 'Trn1'], True
    if cur_file.startswith('setup/neuron-setup/pytorch/neuron/'):
        return ['Inf1'], True
    if cur_file.startswith('setup/neuron-setup/tensorflow/neuron/'):
        return ['Inf1'], True

    # TorchNeuron install hub and its DLAMI/DLC/manual pages (setup/pytorch/,
    # Neuron 2.33+). TorchNeuron supports Trn2/Trn3 only; Trn1 is dropped (EOL)
    # and Inf2 stays on the legacy torch-xla path.
    if cur_file.startswith('setup/pytorch/'):
        return ['Trn2', 'Trn3'], True

    if cur_file == 'setup/jax-neuronx':
        return ['Trn2', 'Trn3'], True
    if cur_file == 'setup/torch-neuronx':
        return ['Inf2', 'Trn1', 'Trn2'], True
    if cur_file == 'setup/tensorflow-neuronx':
        return ['Inf2', 'Trn1'], True
    if cur_file == 'setup/tensorflow-neuron':
        return ['Inf1'], True

    return None, False


def _get_page_override(cur_file):
    """Return (instances, True) for page-specific overrides that don't fit
    neatly into _get_explicit_override (devflows, containers, tools, about-neuron, etc.).
    """

    # --- Devflows ------------------------------------------------------------

    if cur_file == 'devflows/inference/byoc-hosting-devflow-inf2':
        return ['Inf2'], True
    if cur_file == 'devflows/inference/ec2-then-ec2-devflow-inf2':
        return ['Inf2'], True
    if cur_file == 'devflows/parallelcluster-flows':
        return ['Trn1', 'Trn2'], True

    if cur_file.startswith('devflows/training/batch/') or \
       cur_file.startswith('devflows/training/ec2/') or \
       cur_file.startswith('devflows/training/parallelcluster/') or \
       cur_file.startswith('devflows/training/sm-devflow/'):
        return ['Trn1', 'Trn2', 'Trn3'], True

    if cur_file.startswith('devflows/plugins/npd'):
        return ['Inf2', 'Trn1', 'Trn2'], True

    # --- Containers ----------------------------------------------------------

    # OCI Hooks
    if 'tutorial-oci-hook' in cur_file:
        return ['Inf2', 'Trn1', 'Trn2'], True

    # DRA
    if cur_file == 'containers/neuron-dra' or cur_file.startswith('containers/files/'):
        return ['Trn2', 'Trn3'], True

    if cur_file == 'containers/how-to/how-to-ultraserver':
        return ['Trn2', 'Trn3'], True

    # DLC quickstarts
    if cur_file == 'containers/get-started/quickstart-configure-deploy-dlc':
        return ['Trn2', 'Trn3'], True
    if cur_file == 'containers/get-started/quickstart-pytorch-inference-dlc':
        return ['Inf2', 'Trn1', 'Trn2', 'Trn3'], True

    # Inf1-era container content
    if cur_file == 'containers/tutorial-docker-runtime1.0':
        return ['Inf1'], True
    if cur_file == 'containers/container-deployment-flows' or \
       cur_file.startswith('containers/docker-example/inference/') or \
       cur_file.startswith('containers/docker-example/v1/') or \
       cur_file == 'containers/ec2-then-ec2-devflow' or \
       cur_file == 'containers/neo-then-hosting-devflow':
        return ['Inf1'], True

    # Container training/inference tutorials and docker examples
    if cur_file.startswith('containers/docker-example/training/'):
        return ['Trn1', 'Trn2', 'Trn3'], True
    if cur_file.startswith('containers/tutorials/inference/'):
        return ['Inf1'], True
    if cur_file.startswith('containers/tutorials/training/'):
        return ['Trn1', 'Trn2', 'Trn3'], True

    # Neuron Monitor Container
    if cur_file == 'containers/tutorials/k8s-neuron-monitor':
        return ['Inf2', 'Trn1', 'Trn2'], True

    # Node Problem Detector
    if cur_file.startswith('containers/tutorials/k8s-neuron-problem-detector'):
        return ['Inf2', 'Trn1', 'Trn2'], True

    # --- Tools ---------------------------------------------------------------

    if cur_file == 'tools/tutorials/performance-profiling-vllm':
        return ['Trn2', 'Trn3'], True

    # Neuron Agentic Development: the vLLM Neuron profiling and profile-analysis
    # pages target the vLLM Neuron backend, which is Trainium2 and later. Without
    # this, 'tools' in COMMON_DIRS tags them Inf1/Inf2/Trn1 as well. Matches the
    # scope _inject_vllm_neuron_myst_tags() applies to vllm-neuron/docs/.
    if cur_file in (
        'tools/neuron-agentic-development/developer_guides/neuron-framework-profiling-vllm-neuron',
        'tools/neuron-agentic-development/developer_guides/neuron-framework-profile-analysis-vllm-neuron',
        'tools/neuron-agentic-development/tutorials/profiling-vllm-neuron-tutorial',
        'tools/neuron-agentic-development/tutorials/profile-analysis-vllm-neuron-tutorial',
    ):
        return ['Trn2', 'Trn3'], True

    # Neuron Explorer (not supported on Inf1)
    if cur_file.startswith('tools/neuron-explorer/'):
        return ['Inf2', 'Trn1', 'Trn2', 'Trn3'], True

    # TensorBoard plugin (End Of Support)
    if cur_file == 'archive/tensorboard/getting-started-tensorboard-neuronx-plugin' or \
       cur_file == 'archive/tensorboard/tutorial-tensorboard-scalars-mnist' or \
       cur_file == 'archive/tensorboard/torch-neuronx-profiling-with-tb':
        return ['Inf2', 'Trn1'], True

    # --- Announcements -------------------------------------------------------

    if cur_file.startswith('about-neuron/announcements/'):
        return [], True

    # --- Hardware architecture -----------------------------------------------

    if cur_file in HW_ARCH_MAP:
        return HW_ARCH_MAP[cur_file], True

    # --- Arch features -------------------------------------------------------

    if cur_file == 'archive/neuron-features/custom-c++-operators':
        return ['Inf2', 'Trn1'], True
    if cur_file == 'platforms/arch/neuron-features/logical-neuroncore-config':
        return ['Trn2', 'Trn3'], True

    # --- Quickstarts landing page (Neuron 2.33+) -----------------------------

    # Root quickstarts.rst groups TorchNeuron, vLLM Neuron, vLLM Omni Neuron,
    # NKI, Neuron Explorer, and Neuron Observer quickstarts. All target Trn2/Trn3.
    if cur_file == 'quickstarts':
        return ['Trn2', 'Trn3'], True

    # --- Inference landing pages (Neuron 2.33+) ------------------------------

    # Root inference.rst routes readers to vLLM Neuron, vLLM Omni Neuron, and
    # native PyTorch (TorchNeuron); inference-native-pytorch.rst covers native
    # PyTorch inference. All of these paths target Trn2/Trn3.
    if cur_file in ['inference', 'inference-native-pytorch']:
        return ['Trn2', 'Trn3'], True

    # --- Archived About Neuron pages (moved to archive/ in Neuron 2.33) -------

    # Keep the instance tags these pages carried before they moved, so the
    # "relevant for" line still tells readers which retired hardware they cover.

    # Model samples
    if cur_file == 'archive/models/index':
        return ['Inf1', 'Inf2', 'Trn1'], True
    if cur_file == 'archive/models/training-trn1-samples':
        return ['Trn1'], True
    if cur_file == 'archive/models/inference-inf1-samples':
        return ['Inf1'], True
    if cur_file == 'archive/models/inference-inf2-trn1-samples':
        return ['Inf2', 'Trn1'], True

    # Benchmarks
    if cur_file == 'archive/benchmarks/index':
        return ['Inf1', 'Inf2', 'Trn1'], True
    if cur_file.startswith('archive/benchmarks/inf1/'):
        return ['Inf1'], True
    if cur_file.startswith('archive/benchmarks/inf2/'):
        return ['Inf2'], True
    if cur_file.startswith('archive/benchmarks/trn1/'):
        return ['Trn1'], True

    # Older FAQs
    if cur_file == 'archive/faq/index':
        return ['Inf1', 'Trn1'], True
    if cur_file.startswith('archive/faq/inference/') or cur_file == 'archive/faq/onnx-faq':
        return ['Inf1'], True
    if cur_file.startswith('archive/faq/training/'):
        return ['Trn1'], True

    # transformers-neuronx app note and calculator
    if cur_file in ['archive/transformers-neuronx/generative-llm-inference-with-neuron',
                    'archive/transformers-neuronx/neuron-calculator']:
        return ['Inf2', 'Trn1'], True

    # Redirect stubs left at the old paths of the pages archived in December 2026
    if cur_file in INF1_REDIRECT_STUBS:
        return [], True

    # Live Docker examples: the folder name 'inference' must not imply Inf1
    if cur_file.startswith('deploy/docker-examples/inference/'):
        return ['Inf2', 'Trn1', 'Trn2', 'Trn3'], True

    # Archived Inf1 deployment, tutorial, install-snippet, and setup pages
    if cur_file.startswith(('archive/deploy/', 'archive/src/examples/tensorflow/',
                            'archive/setup/torch-neuron', 'archive/setup/mxnet-neuron')):
        return ['Inf1'], True

    # Archived quickstarts
    if cur_file == 'archive/quick-start/training-quickstart':
        return ['Trn1'], True
    if cur_file == 'archive/quick-start/inference-quickstart':
        return ['Inf2'], True

    return None, False


class NeuronTag(SphinxDirective):

    def run(self):
        cur_file = self.env.docname
        path_split, path_len = _splitall(cur_file)

        # Landing page gets no tag
        if path_split[0] == 'index':
            return self._render('')

        # Step 1: Assign default instances based on top-level directory
        return_instances = []
        if path_split[0] in NEURON1_DIRS:
            return_instances = ['Inf1']
        elif path_split[0] in COMMON_DIRS:
            return_instances = ['Inf2', 'Trn1', 'Trn2', 'Trn3']

        # Step 2: Check explicit overrides (CSV-based, highest priority)
        explicit_override = False

        result, matched = _get_explicit_override(cur_file)
        if matched:
            return_instances = result
            explicit_override = True

        if not explicit_override:
            result, matched = _get_page_override(cur_file)
            if matched:
                return_instances = result
                explicit_override = True

        # Step 3: Directory-based inference/training heuristic
        if not explicit_override:
            if path_len >= 2:
                parent_dir = path_split[path_len - 2]
                if parent_dir == 'inference':
                    return_instances = ['Inf1']
                elif parent_dir == 'training':
                    return_instances = ['Trn1', 'Trn2', 'Trn3']

        # Step 4: Legacy add/clear tag lists (only for non-overridden files)
        if not explicit_override:
            if _in_list(cur_file, add_trn1_tag):
                if 'Trn1' not in return_instances:
                    return_instances.extend(['Trn1', 'Trn2', 'Trn3', 'Inf2'])

            if _in_list(cur_file, add_trn2_tag):
                if 'Trn2' not in return_instances:
                    return_instances.extend(['Trn2', 'Trn3'])

            if _in_list(cur_file, add_trn3_tag):
                if 'Trn3' not in return_instances:
                    return_instances.append('Trn3')

            if _in_list(cur_file, add_neuronx_tag):
                if 'Trn1' not in return_instances:
                    return_instances.extend(['Trn1', 'Trn2', 'Trn3', 'Inf2'])

            if _in_list(cur_file, add_inf1_tag):
                if 'Inf1' not in return_instances:
                    return_instances.append('Inf1')

            if _in_list(cur_file, clear_nc_v2_tag):
                for tag in ['Trn1', 'Trn2', 'Trn3', 'Inf2']:
                    if tag in return_instances:
                        return_instances.remove(tag)

            if _in_list(cur_file, clear_trn1_tag):
                if 'Trn1' in return_instances:
                    return_instances.remove('Trn1')

            if _in_list(cur_file, clear_trn2_tag):
                if 'Trn2' in return_instances:
                    return_instances.remove('Trn2')

            if _in_list(cur_file, clear_trn3_tag):
                if 'Trn3' in return_instances:
                    return_instances.remove('Trn3')

            if _in_list(cur_file, clear_inf1_tag):
                if 'Inf1' in return_instances:
                    return_instances.remove('Inf1')

            if _in_list(cur_file, clear_inf2_tag):
                if 'Inf2' in return_instances:
                    return_instances.remove('Inf2')

        # Step 5: Generate output
        return_instances = sorted(set(return_instances))
        if return_instances:
            text = TEXT_TEMPLATE + ', '.join('``' + i + '``' for i in return_instances)
        else:
            text = ''

        return self._render(text)

    def _render(self, text):
        """Parse RST text and return docutils nodes."""
        rst = ViewList()
        rst.append(text, "neuron-tag", 1)
        node = nodes.section()
        node.document = self.state.document
        nested_parse_with_titles(self.state, rst, node)
        return node.children


def _inject_vllm_neuron_myst_tags(app, docname, source):
    """Add Trn2/Trn3 instance tags to vLLM Neuron and vLLM Omni Neuron MyST pages.

    ``rst_prolog`` and ``rst_epilog`` add the directive to RST pages, but
    Sphinx does not apply them to MyST Markdown sources. These docs are synced
    from their plugin repos as Markdown and are Trn2/Trn3 only.
    """
    if not (docname.startswith('vllm-neuron/docs/')
            or docname.startswith('vllm-omni-neuron/docs/')):
        return

    tag_text = TEXT_TEMPLATE + '`Trn2`, `Trn3`'
    front_matter, body = _split_myst_front_matter(source[0])
    source[0] = f'{front_matter}{tag_text}\n\n{body.rstrip()}\n\n{tag_text}\n'


def _split_myst_front_matter(text):
    """Split a MyST source into its YAML front matter block and the body.

    MyST only treats a ``---`` block as front matter when it starts on the
    first line. Inserting the tag line above it turns the YAML into body text
    and the closing ``---`` into a setext heading, which then shows up as
    the page title and in the navigation. Returns ('', text) when there is
    no front matter.
    """
    if not text.startswith('---\n'):
        return '', text
    end = text.find('\n---\n', 3)
    if end == -1:
        return '', text
    cut = end + len('\n---\n')
    return text[:cut] + '\n', text[cut:]


def setup(app):
    app.add_directive("neuron-tag", NeuronTag)
    app.connect("source-read", _inject_vllm_neuron_myst_tags)
    return {
        'version': '0.2',
        'parallel_read_safe': True,
        'parallel_write_safe': True,
    }
