.. meta::
   :description: Command line reference for the Neuron Graph Compiler (neuronx-cc): the compile and list-operators commands, every option, and valid values for Trn2, Trn3, Trn1, and Inf2.
   :keywords: neuronx-cc, CLI reference, compiler options, --target, --auto-cast, --logical-nc-config, --native-int64, NEURON_CC_FLAGS, Trn2, Trn3
   :date-modified: 2026-12-07

.. _neuron-compiler-cli-reference-guide:

Neuron Compiler CLI Reference Guide (``neuronx-cc``)
====================================================

This document describes the command line interface of the Neuron Compiler.

When you use a machine learning framework, such as :ref:`TorchNeuron <about-pytorch-neuron>` or :ref:`JAX NeuronX <jax-neuron-main>`, the framework calls the compiler for you. Use the compiler command line when you do not use a framework, when you customize a framework, or when you want to reproduce a build. To pass these options through a framework, set the ``NEURON_CC_FLAGS`` environment variable. For TorchNeuron, see :ref:`torch-compile-ref`.

.. note::

   The frameworks give the compiler their graph internally. TorchNeuron (eager mode and ``torch.compile(backend="neuron")``) produces StableHLO, and JAX produces XLA HLO.

.. contents:: Table of Contents
  :local:
  :depth: 3

Usage
-----

*Optional parameters are shown in square brackets.*

.. _neuronx-cc-cli:

.. rubric:: Neuron Compiler Command-Line Interface

.. program:: neuronx-cc

.. option:: neuronx-cc <command> [parameters]

Available Commands
------------------

-  ``compile``
-  ``list-operators``

Common parameters for the Neuron CLI:

- ``--help``: Display a usage message of compiler options.
    Use ``neuronx-cc <command> --help`` for information on a specific command.


.. _neuronx-cc-compile:

'compile' Command
-----------------

.. option:: neuronx-cc compile [parameters]

  Compile a model for use on the AWS Machine Learning Accelerator.


  .. code-block:: shell

     neuronx-cc compile <model_files>
     --framework <framework_name>
     --target <instance_family>
     [--model-type <model>]
     [--auto-cast <cast_mode>]
     [--auto-cast-type <data_type>]
     [--activation-funcs-on-gpsimd <func_list>]
     [--native-int64 <mode>]
     [--implicit-integer-downcast <mode>]
     [--distribution-strategy <distribution_type>]
     [--logical-nc-config <shard_degree>], or [--lnc <shard_degree>]
     [--optlevel <opt_level>], or [-O <opt_level>]
     [--enable-mixed-precision-accumulation]
     [--enable-saturate-infinity]
     [--enable-fast-context-switch]
     [--enable-fast-loading-neuron-binaries]
     [--logfile <filename>]
     [--output <filename>]
     [--verbose <level>]


  Parameters
  ~~~~~~~~~~

  - ``<model_files>``: Input containing model specification.
      The number of arguments required varies between frameworks:

      - **XLA**: A local filename of a HLO file (hlo.pb) generated via XLA. See `hlo.proto <https://github.com/tensorflow/tensorflow/blob/73c8e20101ae93e9f5ff0b58f68be0b70eca44c5/tensorflow/compiler/xla/service/hlo.proto>`_ for the .proto description and `inspect-compiled-programs <https://github.com/tensorflow/tensorflow/blob/master/tensorflow/compiler/xla/g3doc/index.md#user-content-inspect-compiled-programs>`_ for more information on how to generate such files.

  - ``--framework <framework_name>``: The format of the input model graph.

    Valid values:

    - ``XLA``

  - ``--target <instance_family>``: Name of the Neuron instance family on which the compiled model will be run.

    Valid values:

    - ``inf2``
    - ``trn1``
    - ``trn1n``
    - ``trn2``
    - ``trn3``

    UltraServer instances do not have a separate target. Use ``trn2`` for Trn2 UltraServers (``trn2u.48xlarge``) and ``trn3`` for Trn3 UltraServers. There is no ``trn2u`` or ``trn3u`` target.

  - ``--model-type <model>``: Permit the compiler to attempt model-specific optimizations based upon type of model being compiled. (Default: ``generic``)

    Valid values:

    - ``generic``: Perform optimizations applicable to all types of inference and training models.
    - ``transformer``: Perform optimizations specific to `Transformer <https://en.wikipedia.org/wiki/Transformer_(machine_learning_model)>`_ models. 
    - ``unet-inference``: Perform optimizations specific to certain `U-Net <https://en.wikipedia.org/wiki/U-Net>`_ model architectures when performing inference. U-Net models often have certain structures that result in excessive performance-impacting data transfers; this option allows the compiler to apply additional memory optimizations to prevent these data transfers and also allows the compiler to map larger normalization operators which would otherwise not successfully execute.

  - ``--auto-cast <cast_mode>``: Controls how the compiler makes tradeoffs between performance and accuracy for FP32 operations. (Default: ``none``)

    Valid values:

    - ``none``: (default) Leave all data types as defined in the model. Do not apply auto-casting data type optimizations.
    - ``matmult``: Only cast FP32 operations that use the Neuron matrix-multiplication engine.
    - ``all``: Cast all FP32 operations to achieve highest performance. This option can potentially lower precision/accuracy.

    A more complete discussion on how to use this option and its arguments is in :ref:`Mixed Precision and Performance-accuracy Tuning for Training <neuronx-cc-training-mixed-precision>`.

    .. note:: If the ``--auto-cast`` option is specified, the ``--auto-cast-type`` compiler flag can be optionally set to define which lower-precision data type the compiler should use.

  - ``--auto-cast-type <data_type>``: When auto-cast mode is enabled, cast the FP32 operators to the lower-precision data type specified by this option. (Default: ``bf16``)

    Valid values:

    - ``bf16``: Cast the FP32 operations selected via the ``--auto-cast`` option to BF16 to achieve highest performance and preserve dynamic range.
    - ``fp16``: Cast the FP32 operations selected via the ``--auto-cast`` option to FP16 to achieve improved performance relative to FP32 and increased precision relative to BF16.
    - ``tf32``: Cast the FP32 operations selected via the ``--auto-cast`` option to TensorFloat-32.
    - ``fp8_e4m3``: Cast the FP32 operations selected via the ``--auto-cast`` option to a signed 8-bit floating point represented as a 4-bit exponent and 3-bit mantissa. 


    .. note:: If multiple competing options are specified then the option right-most on the command line will supercede previous options.

  - ``--activation-funcs-on-gpsimd <func_list>``: Move the listed activation functions from the Scalar Engine to the GPSIMD Engine to improve numerical accuracy, at the cost of higher latency. (Only available on ``trn2`` and ``trn3``.)

    By default, these activation functions run on the Scalar Engine, which evaluates them using piecewise-polynomial (PWP) approximations. The approximations are fast but introduce some inaccuracy. Evaluating a function on the GPSIMD Engine is more accurate but has higher latency, so move only the functions whose accuracy matters for your model.

    Specify either ``All`` to move every supported function, or a space-separated subset of the supported function names.

    Valid values:

    - ``All``: Move every supported activation function to the GPSIMD Engine.
    - A space-separated subset of: ``Silu``, ``Sqrt``, ``Rsqrt``, ``Sigmoid``, ``Exp``, ``Ln``, ``Ln1p``, ``Softplus``.

    *Examples*:

    .. code-block:: shell

      # Move all supported activation functions to the GPSIMD Engine
      neuronx-cc compile model.hlo --framework XLA --target trn3 --activation-funcs-on-gpsimd All

      # Move only a specific subset
      neuronx-cc compile model.hlo --framework XLA --target trn3 --activation-funcs-on-gpsimd Exp Silu

    .. note:: This option is supported only on ``trn2`` and ``trn3``. On other targets, these activation functions always run on the Scalar Engine.

  - ``--native-int64 <mode>``: Controls whether 64-bit integer (``int64``) operations are executed natively or downcast to ``int32``. (Only available on ``trn2`` and later; Default: ``default``)

    Valid values:

    - ``default``: (default) Preserve the current shipped behavior. ``int64`` operations are downcast to ``int32`` for execution, which may lose precision for values outside the signed 32-bit range.
    - ``enabled``: Execute ``int64`` operations natively, preserving full 64-bit precision. A small number of operations cannot run natively on ``int64`` operands — matrix multiplication, scatter-with-compute, all-reduce, and reduce-scatter have no integer datapath at all (they compute in floating point), and integer power has no ``int64`` datapath. For these the compiler falls back to a lossy downcast as permitted by ``--implicit-integer-downcast``, or reports an error if downcasting is not permitted for that operation. Enabling native ``int64`` execution can reduce performance by approximately 20–30% relative to the ``int32`` datapath.
    - ``disabled``: Force ``int64`` operations to be downcast to ``int32``, equivalent to the current default behavior.

    .. note:: Native ``int64`` execution is supported on ``trn2`` and later targets. On earlier targets ``int64`` operations are always downcast to ``int32``.

  - ``--implicit-integer-downcast <mode>``: Selects which operations that lack a native integer datapath are permitted to run by lossily downcasting their operands rather than reporting an error. This applies to both ``int32`` and ``int64`` operands, and is independent of the ``--native-int64`` setting. Matrix multiplication, scatter-with-compute (a scatter that accumulates into the destination, such as ``scatter_add`` or ``index_add``, rather than overwriting it), all-reduce, and reduce-scatter have no integer datapath at all — they compute in floating point, so both ``int32`` and ``int64`` operands are downcast to FP32 (lossy for magnitudes above 2\ :sup:`24`). Integer power (``pow``) runs natively in ``int32``, so only ``int64`` operands require a downcast, to ``int32`` (lossy for magnitudes above 2\ :sup:`31`). (Default: ``default``)

    Valid values:

    - ``default``: (default) Preserve the current shipped behavior, which permits the lossy downcast for all such operations (equivalent to ``all``).
    - ``all``: Permit the lossy downcast for every operation that lacks a native integer datapath.
    - ``none``: Do not permit the downcast for any operation. Operations that would require a lossy downcast report a compilation error (see :ref:`NCC_EVRF035 <error-code-evrf035>`, :ref:`NCC_EVRF060 <error-code-evrf060>`, :ref:`NCC_EVRF061 <error-code-evrf061>`, :ref:`NCC_EVRF062 <error-code-evrf062>`, and :ref:`NCC_EVRF063 <error-code-evrf063>`) instead of silently losing precision.
    - ``<op_list>``: A comma-separated list of operations for which the downcast is permitted (for example, ``dot,pow``). Supported operation names are ``dot``, ``scatter``, ``all_reduce``, ``reduce_scatter``, and ``pow``. Operations not named in the list still report an error.

    .. note:: Operations that already have a native integer datapath are never affected by this option; they always run natively regardless of the value.

  - ``--distribution-strategy <distribution_type>``: Permit the compiler to attempt model-specific optimizations based upon type of model being compiled. (Default: ``generic``)

    Valid values:

    - ``llm-training``: Enable the compiler to perform optimizations applicable to large language model (LLMS) training runs that  shard parameters, gradients, and optimizer states across data-parallel workers. This is equivalent to the previously documented option argument value of ``NEMO``, which will be deprecated in a future release.

  - ``--logical-nc-config <shard_degree>``: Instructs the compiler to shard the input graph across physical NeuronCore accelerators. Possible numeric values are {1, 2}. (Only available on ``trn2`` and ``trn3``; Default: ``2``)

    Valid values:

    - ``1``: instructs the compiler to shard the input graph across 1 physical NeuronCore, i.e., do not perform any input graph sharding.
    - ``2``: [default on ``trn2`` and ``trn3``] instructs the compiler to shard the input graph across 2 physical NeuronCores.

  - ``--optlevel <opt_level>``: Specify the level of optimization the compiler should perform. Possible numeric values are {1, 2, 3}. (Default: ``2``)

    Valid values:

    - ``1``: enables the core performance optimizations in the compiler, while also minimizing compile time.
    - ``2``: [default] provides the best balance between model performance and compile time.
    - ``3``: may provide additional model execution performance but may incur longer compile times and higher host memory usage during model compilation.

    .. note:: This option supercedes, and deprecates, the ``—enable-experimental-O1`` option introduced in an earlier release.

  - ``--enable-mixed-precision-accumulation``: **Enabled by default**. Set to ``true`` by default. Perform intermediate calculations of accumulation operators (such as softmax and layernorm) in FP32 and cast the result to the model-designated datatype. This improves the operator's resulting accuracy.

  - ``--disable-mixed-precision-accumulation``: Disables mixed precision accumulation. Mixed precision accumulation is enabled by default; use this flag to disable it. Disabling mixed precision accumulation may improve performance at the cost of reduced accuracy for certain operators.

  - ``--enable-saturate-infinity``: Convert +/- infinity values to MAX/MIN_FLOAT for compiler-introduced matrix-multiply transpose computations that have a high risk of generating Not-a-Number (NaN) values. There is a potential performance impact during model execution when this conversion is enabled. (Only needed on ``trn1``. The compiler accepts this flag on ``trn2`` and ``trn3`` for compatibility, but it has no effect on the compilation.)

  - ``--enable-fast-context-switch``: Optimize for faster model switching rather than execution latency.
      This option will defer loading some weight constants until the start of model execution. This results in overall faster system performance when your application switches between models frequently on the same Neuron Core (or set of cores).

  - ``--enable-fast-loading-neuron-binaries``: Save the compilation output file in an uncompressed format.
      This creates executable files which are larger in size but faster for the Neuron Runtime to load into memory during model execution.

  - ``--logfile <filename>``: Filename where compiler writes log messages. (Default: “log-neuron-cc.txt”).

  - ``--output <filename>``: Filename where compilation output (NEFF archive) will be recorded. (Default: "file.neff”)

  - ``--verbose <level>``: Specify the level of output produced by the compiler. (Default: ``warning``)

    Valid values:

    - ``info``: Informational messages regarding the progress of model compilation (written to stdout).
    - ``warning``: Diagnostic messages that report model code that is not inherently erroneous but may be risky or suggest there may have been an error (written to stderr).
    - ``error``: The compiler detected a condition causing it not complete the compilation successfully (written to stderr).
    - ``critical``: The compiler encountered an unrecoverable error terminates immediately (written to stderr).
    - ``debug``: Extensive information regarding the compiler's internal execution phases (written to stdout).

  *Example*:
    Compiling an XLA HLO:

    .. code-block:: shell

      neuronx-cc compile bert-model.hlo --framework XLA --target trn2 --model-type transformer --output bert.neff


.. _neuronx-cc-list-operators:

'list-operators' Command
------------------------

.. option:: neuronx-cc list-operators [parameters]

  Returns a newline (‘\\n’) separated list of operators supported by the Neuron Compiler.

  .. code-block:: shell

    neuronx-cc list-operators
    --framework <value>

  Parameters
  ~~~~~~~~~~

  - ``--framework <framework_name>``: Framework in which the operators were registered.

    Valid values:

    - ``XLA``: Operator names will be formatted according to the value used by XLA compiler in XlaBuilder.


  *Example*:

  .. code-block:: shell

    neuronx-cc list-operators —framework XLA
    ...


Compiler Exit Statuses
----------------------

- **0**: Compilation succeeded
- **<>0**: An error occurred during compilation.
