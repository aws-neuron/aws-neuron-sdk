.. meta::
   :description: Tutorial for validating a model ported to vLLM Neuron (or, legacy, NxD Inference) against its HuggingFace reference using the Neuron Agentic Development Equivalence skill.
   :keywords: equivalence, tutorial, model validation, NxD Inference, vLLM, vLLM Neuron, Neuron Agentic Development, Trainium, R-ratio, logical NeuronCore config
   :date-modified: 2026-11-17

.. _equivalence-tutorial:

Tutorial: Validate a model port using the Equivalence skill
=============================================================

This tutorial walks you through validating a ported model against its HuggingFace
reference using the Equivalence agent. You will provide model parameters, invoke the
agent, and the agent will handle the rest: structural analysis, component-level testing,
fault localization, debugging, and end-to-end accuracy verification.

The agent validates ports to **vLLM Neuron**, the supported inference stack on Trn2 and
Trn3, and detects the stack from your modeling file's imports. :ref:`equiv-tutorial-vllm`
lists what differs for a vLLM Neuron port. The worked example in Steps 1 and 2 uses the
parameter names of the agent's NxD Inference adapter.

By the end of this tutorial you will have a validated model port with metrics confirming
numerical equivalence between the Neuron implementation and the HuggingFace reference.

.. note::
   NxD Inference is a legacy target. Neuron 2.33.0 is the last release that supports the
   NxD Inference library on Trn2 and Trn3 (:ref:`announce-eos-nxdi-nxd-core-inference`);
   on Inf2 and Trn1 it remains in maintenance mode at Neuron SDK 2.31. Port new models
   with :doc:`/tools/neuron-agentic-development/tutorials/autoport-vllm-neuron-tutorial`.

Prerequisites
-------------

Set up a Trainium instance
^^^^^^^^^^^^^^^^^^^^^^^^^^

You need a ``trn2.48xlarge`` instance for a vLLM Neuron port (vLLM Neuron also runs on
Trn3). The legacy NxD Inference example was written for ``trn1.32xlarge`` (32 NeuronCores).
Launch the instance from the Neuron Deep Learning AMI (DLAMI) and SSH in.

Verify Neuron devices are available.

.. code-block:: bash

   neuron-ls

You should see 64 NeuronCores on ``trn2.48xlarge`` at the default LNC=2 setting (32 on
``trn1.32xlarge``). If you see 0, your instance does not have Neuron hardware attached.
Stop here and fix that first.

.. note::
   Stages 0, 2, 3, and 4 of the Equivalence workflow run in CPU mode and do not require
   Neuron hardware. Stages 1, 5, 6, and 7 require a compiled model and device access —
   note that this includes Stage 1, the smoke test, even though its stage number is low.

Install Neuron Agentic Development
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If you have not already installed the package, follow the
:ref:`Getting Started guide <neuron-agentic-development-getting-started>`.

Make sure the deploy step completed.

.. code-block:: bash

   # For Claude Code
   deploy-neuron-agentic-development-to-claude

   # For Kiro
   deploy-neuron-agentic-development-to-kiro

Activate your Python environment
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   source /opt/aws_neuronx_venv_pytorch_inference_vllm_<version>/bin/activate

Verify the target stack's package is installed.

.. code-block:: bash

   python3 -c "import vllm_neuron"

For the legacy NxD Inference target, check for ``neuronx-distributed-inference`` instead:

.. code-block:: bash

   pip list | grep neuronx-distributed-inference

Have a completed model port
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The Equivalence skill validates an existing port. It does not perform porting itself.
You need:

- A ported modeling file: for vLLM Neuron, the model's ``model.py`` (imports from
  ``vllm_neuron``) and its ``config.py``; for the legacy NxD Inference target, a modeling
  file such as ``modeling_arcee.py`` with NxD Inference classes.
- A compiled model from a successful compilation.
- The original HuggingFace model weights downloaded locally.

If you do not have a port yet, use the
:ref:`Autoport vLLM Neuron skill <autoport-vllm-neuron-tutorial>` first.

.. warning::
   Your model must be a **causal LM** — it needs a ``ForCausalLM`` class and a next-token
   distribution, because every stage compares tokens or logits. A pooling or embedding
   model (no ``lm_head``, no sampler, fixed-size embedding output) has nothing to supply
   for ``TARGET_CAUSAL_CLASS`` and no logits to compare, so this tutorial does not apply.
   See the scope section of the
   :doc:`/tools/neuron-agentic-development/developer_guides/neuron-framework-equivalence`
   guide for the embedding-cosine alternative.

Download your model weights
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Download the HuggingFace model you want to validate against. For this example we use a
small model to keep validation fast.

.. code-block:: bash

   mkdir -p agent_artifacts/data
   huggingface-cli download arcee-ai/AFM-4.5B-Base --local-dir agent_artifacts/data

Step 1. Gather your model parameters
--------------------------------------

The Equivalence agent needs eight pieces of information about your model. Gather these
before you start. The example values are for an NxD Inference port (legacy); for a vLLM
Neuron port, ``TARGET_CONFIG_CLASS`` points at the model's ``config.py`` and the agent
selects the vLLM Neuron adapter from the modeling file's imports (see
:ref:`equiv-tutorial-vllm`).

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Parameter
     - What it is
     - Example value
   * - ``SOURCE_MODEL_PATH``
     - Path to reference model weights (HuggingFace format)
     - ``agent_artifacts/data``
   * - ``COMPILED_MODEL_PATH``
     - Path to the compiled target model (NEFF artifacts)
     - ``agent_artifacts/data/compiled_model``
   * - ``TARGET_MODELING_FILE``
     - Path to the target port's modeling Python file
     - ``neuron_port/modeling_arcee.py``
   * - ``TARGET_INNER_CLASS``
     - Inner model class name (extends ``NeuronBaseModel``)
     - ``NeuronArceeModel``
   * - ``TARGET_CAUSAL_CLASS``
     - ``ForCausalLM`` wrapper class name
     - ``NeuronArceeForCausalLM``
   * - ``TARGET_CONFIG_CLASS``
     - ``InferenceConfig`` class name
     - ``ArceeInferenceConfig``
   * - ``VENV``
     - Path to Python virtual environment with torch and the target stack's packages.
       Run ``echo $VIRTUAL_ENV`` after you activate the environment to get it.
     - ``/opt/aws_neuronx_venv_pytorch_inference_vllm_<version>``
   * - ``EXP_DIR``
     - Experiment output directory for all artifacts
     - ``agent_artifacts/equiv_arcee``

To find the class names for an NxD Inference port, open the target modeling file and look
for classes that extend ``NeuronBaseModel`` (inner class), ``NeuronBaseForCausalLM``
(causal class), and ``InferenceConfig`` (config class).

Step 2. Invoke the Equivalence agent
--------------------------------------

Open your agentic IDE (Claude Code or Kiro) on the Trainium instance.

Invoke the agent with your parameters.

.. code-block:: text

   Validate equivalence with inputs as SOURCE_MODEL_PATH is agent_artifacts/data,
   COMPILED_MODEL_PATH is agent_artifacts/data/compiled_model,
   TARGET_MODELING_FILE is neuron_port/modeling_arcee.py,
   TARGET_INNER_CLASS is NeuronArceeModel,
   TARGET_CAUSAL_CLASS is NeuronArceeForCausalLM,
   TARGET_CONFIG_CLASS is ArceeInferenceConfig,
   VENV is /opt/aws_neuronx_venv_pytorch_inference_vllm_<version>,
   EXP_DIR is agent_artifacts/equiv_arcee

The agent confirms your parameters and starts working. You do not need to do anything
else. The agent runs through all stages automatically.

Step 3. What happens during validation
----------------------------------------

The agent works through eight stages. Here is what you will see at each one.

**Stage 0: Structural scaffolding.** The agent builds model trees for both the HuggingFace
reference and the Neuron port. It compares the two hierarchies and creates a component
mapping that pairs each source module with its target equivalent. It also detects
components that use different classes in CPU mode versus device mode. This takes a few
seconds.

**Stage 1: Smoke test.** The agent runs 10 prompts through both models with greedy decoding
and checks token match rate. This is a quick liveness check — if the port produces
coherent output, it passes. A match rate above 30% is sufficient to continue. This stage
requires the compiled model and a Neuron device.

**Stage 2: Component-level testing.** The agent writes test files for each mapped
component using the 3-tensor R-ratio method. It tests normalization, embeddings, linear
projections, rotary encoding, MLP, attention, and full decoder layers — ordered from
simplest to most complex. Each test compares the source in FP32, source in BF16, and
target in BF16 using the same weights.

**Stage 3: Fault localization.** If any component has an R-ratio above 1.2, the agent
analyzes the pattern of divergence. It identifies whether errors are spikes (transient)
or steps (propagating), and classifies root causes: missing algorithms, precision
ordering issues, or over-precision.

**Stage 4: Debug and patch.** The agent fixes failing components by writing standalone
monkey patches. It never modifies the original port files. After each patch, it re-runs
the affected tests to verify the R-ratio drops to approximately 1.0. It iterates until
all components pass.

**Stage 5: End-to-end comparison.** The agent compares the full assembled model with real
weights under teacher forcing. At each token position, both models receive the same prefix
(from the FP32 reference), so logits are compared under identical contexts.

**Stage 6: Distributional validation.** The agent checks three conditions beyond the
R-ratio: cosine similarity (>= 0.95), KL divergence (<= calibrated threshold), and
top-1 agreement (> 50%). All must pass for the port to be considered equivalent.

**Stage 7: Downstream evaluation (optional).** The agent runs industry-standard
benchmarks (GSM8K, MMLU) and compares scores against the HuggingFace baseline. Scores
must not regress by more than 2 percentage points.

Step 4. Understand the R-ratio results
----------------------------------------

The R-ratio is the core metric. It measures how much additional error the port introduces
beyond the expected precision loss from FP32 to BF16.

.. code-block:: text

   R = ||target - source_fp32|| / (||source_bf16 - source_fp32|| + epsilon)

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - R-ratio
     - Interpretation
   * - near 1.0
     - Port matches the precision baseline. No porting bug.
   * - < 1.2
     - Within acceptable tolerance. Minor TP rounding or kernel differences.
   * - 1.2 to 3.0
     - Possible porting bug. Missing multiplier or precision ordering issue.
   * - 3.0 to 10.0
     - Likely porting bug. Investigate the root cause.
   * - >> 10
     - Missing algorithm (e.g., YaRN scaling absent from RoPE).
   * - >> 100
     - Completely wrong computation.
   * - < 1.0
     - Over-precision. Extra ``.float()`` calls not present in reference.

The agent considers the validation successful when all component R-ratios are below 1.2,
end-to-end metrics pass all three conditions, and downstream benchmarks show no
regression.

Step 5. Check the results
--------------------------

When the agent finishes, you will have these outputs.

.. code-block:: text

   agent_artifacts/equiv_arcee/
   ├── model_tree/                        # Stage 0: model structure analysis
   │   ├── model_tree_source_pretty.txt   # Human-readable source tree
   │   ├── model_tree_target_pretty.txt   # Human-readable target tree
   │   └── ...                            # JSON trees and flat paths
   ├── component_mapping.json             # Source-to-target component mapping
   ├── class_divergence_report.json       # CPU vs device class differences
   ├── tests/                             # Stage 2: component test files
   │   ├── conftest.py                    # Test infrastructure
   │   ├── tensor_compare.py             # Comparison utility
   │   ├── test_00_rmsnorm.py            # Normalization test
   │   ├── test_01_embedding.py          # Embedding test
   │   └── ...                            # More component tests
   └── results/                           # Test results (JSON)
       ├── stage1.json                    # Smoke test results
       ├── stage2.json                    # Component R-ratios
       ├── stage3.json                    # Fault localization (if needed)
       └── teacher_forced.json            # E2E comparison results

The ``results/`` directory contains the quantitative validation data. The ``tests/``
directory contains the component tests the agent wrote — you can inspect or re-run them
independently.

Step 6. Re-run validation after fixing your port (optional)
-------------------------------------------------------------

If you manually update your port after validation, you can re-run the Equivalence agent
to confirm the changes did not introduce regressions. Point it at the same ``EXP_DIR``
and it will regenerate the results.

You can also run individual stages manually. For example, to re-run only the component
tests after a code change (this example uses the NxD Inference adapter's CPU mode):

.. code-block:: bash

   source /opt/aws_neuronx_venv_pytorch_inference_vllm_<version>/bin/activate
   NXD_CPU_MODE=1 python3 ${SCRIPTS_DIR}/run_stage2.py \
     --tests-dir agent_artifacts/equiv_arcee/tests \
     --tau-r 1.2 \
     --output agent_artifacts/equiv_arcee/results/stage2.json

.. _equiv-tutorial-vllm:

Step 7. What changes for a vLLM Neuron port
--------------------------------------------

The worked example above uses the NxD Inference adapter. For a
`vLLM Neuron <https://github.com/vllm-project/vllm-neuron>`_ port, one whose modeling
file imports from ``vllm_neuron``, the eight-stage workflow is the same; the agent swaps
in a vLLM Neuron stack adapter that handles the framework-specific differences for you.
You invoke the agent exactly as in Step 2.

The agent detects the stack automatically from your modeling file's imports. If you want to
be explicit, tell it ``target_stack is vllm_neuron`` when you provide your parameters.

Here is what changes under the hood, so the output makes sense when you read it:

- **Version pin.** The adapter requires vLLM 0.32.0 and the matching vLLM Neuron 0.32.0
  plugin. It checks both as soon as it starts and exits with a message naming the offending
  package if either is off that line, so you find out before any stage runs rather than
  mid-validation.
- **Comparison metric.** vLLM Neuron ports are not scored with the R-ratio. The agent uses
  vLLM Neuron's own accuracy tooling, which reports the **Bhattacharyya Coefficient (BC)**
  and the **σ-ratio** instead. A component passes when ``BC >= 0.99`` or ``σ-ratio <= 1.0``,
  with the L-infinity ratio under 5.0 and the L2 ratio under 3.0.
- **Config class.** Point ``TARGET_CONFIG_CLASS`` at the model's ``config.py`` module. The
  agent builds the config with ``from_configs()`` rather than ``from_pretrained()``.
- **Weights.** All linear weights are transposed relative to HuggingFace, and q/k/v are
  fused into a single ``qkv_proj_weight``. The agent handles this when it loads weights and
  writes the component tests — you do not transpose anything by hand.
- **Attention tests.** Full attention is not testable on its own (it needs a live KV cache),
  so the agent tests the QKV projection and the output projection as separate components.

.. warning::
   On ``trn2.48xlarge``, running a vLLM Neuron model with **TP=1 can crash with a SIGSEGV
   and no error message** if the model requires multi-core sharding. The correct TP degree is
   model-specific — check the model's example run script
   (``examples/vllm_neuron/models/<MODEL>/run.py``) for the value it uses.

.. important::
   If your target runs at LNC=2, export ``NEURON_LOGICAL_NC_CONFIG=2`` before the device
   stages. Under the 0.32 pin this variable defaults to **1** where it used to default to 2,
   and a model compiled at one logical NeuronCore config but launched at another fails with
   ``NCC_ENKI003`` — including at TP=1.

For the full list of weight transforms, the forward signature, KV cache shapes, and the
diagnostic tools the agent uses on failure, see the
:ref:`vLLM Neuron section of the deep dive <equiv-vllm-neuron>`.

Troubleshooting
---------------

The agent handles most issues automatically, but here are things that might require
your input.

**Agent asks for missing parameters.** If you forgot a parameter, the agent will ask
for it. Provide the value and it continues.

**Stage 0 fails with "NoneType has no attribute windowed_context_encoding_size".** The
target config requires ``neuron_config``. The bundled script handles this, but if you
see this error, verify your ``TARGET_CONFIG_CLASS`` is correct.

**Component tests import failures.** Make sure ``tensor_compare.py`` is in the tests
directory and ``conftest.py`` has all required constants filled in. The agent does this
automatically, but manual re-runs may need you to verify the test directory structure.

**Stage 5 fails but all Stage 2 tests passed.** This typically indicates
compilation-induced divergence (operator fusion or kernel numerics) rather than a porting
bug. The agent will note this in its output. Capture the compiled artifacts and the
Stage 2/Stage 5 result JSON, and open an issue on the Neuron SDK GitHub repository.

**Validation keeps failing on the same component.** Check the
``class_divergence_report.json`` — the component may use a different class on device than
in CPU mode. The agent writes dual tests (CPU class and device algorithm) to catch this,
but complex NKI kernels may need manual inspection.

**No NeuronCores detected.** Run ``neuron-ls``. If it shows 0 devices, your instance
either does not have Neuron hardware or the driver is not loaded. Check that
``aws-neuronx-dkms`` is installed. Note that Stages 0, 2, 3, and 4 do not need hardware,
but Stages 1, 5, 6, and 7 do.

**vLLM Neuron port crashes with a SIGSEGV and no error.** One common cause is running with
a TP degree that is too low for the model's memory requirements (for example, TP=1 for a
model that needs multi-core sharding). Other possible causes include mismatched Neuron SDK
versions, incorrect ``NEURON_SKIP_EFA_AFFINITY`` settings, or a corrupted compiled model
artifact. Start by checking the tensor parallel size in the model's example ``run.py`` and
verifying it matches your invocation. If the TP size is correct, verify the Neuron SDK
version matches the version the model was compiled against.

**Device stage fails with NCC_ENKI003.** The model was compiled at one logical NeuronCore
config and launched at another. Under the vLLM 0.32 pin ``NEURON_LOGICAL_NC_CONFIG``
defaults to ``1``, so export ``NEURON_LOGICAL_NC_CONFIG=2`` for an LNC=2 target and make
every LNC option in ``NEURON_CC_FLAGS`` and ``neuron_config.compiler_args`` agree with it,
including at TP=1.

**Validation exits immediately naming vllm or vllm-neuron.** The installed packages are off
the 0.32 line the adapter pins. Install vLLM 0.32.0 and the matching vLLM Neuron 0.32.0
plugin, then re-invoke the agent.

Related resources
-----------------

- :doc:`/tools/neuron-agentic-development/developer_guides/neuron-framework-equivalence` for the deep dive on how the Equivalence skill works internally.
- :doc:`/tools/neuron-agentic-development/tutorials/autoport-vllm-neuron-tutorial` for porting a model before validating it.
- :doc:`/tools/neuron-agentic-development/getting-started` for installation and setup.
- :doc:`/vllm-neuron/docs/getting-started/quickstart-online-serving` for deploying validated models with vLLM Neuron.
- :doc:`/archive/neuron-agentic-development/autoport-tutorial` for the archived NxD Inference autoport tutorial (legacy).
- `Neuron Agentic Development GitHub <https://github.com/aws-neuron/neuron-agentic-development>`_ for source code and issue tracker.
