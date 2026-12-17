.. meta::
    :description: Neuron Compiler (neuronx-cc) error code reference. Find the cause and fix for each compiler error code on Trn2, Trn3, Trn1, and Inf2.
    :date-modified: 2026-12-07

.. _ncc-errors-home:

Neuron Compiler Error Codes
============================

This page lists the error codes you can encounter while developing with the Neuron Compiler. For more details on any individual error, click the link for that error code in the table below.

.. list-table::
   :header-rows: 1

   * - Error Code
     - Error Message
     - Recommendation
   * - :ref:`NCC_EARG001 <error-code-earg001>`
     - Unsupported Logical Neuron Core (LNC) configuration.
     - You attempted to use a Logical Neuron Core configuration that is not supported by the target Neuron architecture.
   * - :ref:`NCC_EBIR009 <error-code-ebir009>`
     - A dma_compute with a dynamic access pattern reads more than one source.
     - Use static access patterns for the dma_compute, or combine the sources with a compute instruction such as nisa.tensor_tensor and move the result with nisa.dma_copy.
   * - :ref:`NCC_EBIR023 <error-code-ebir023>`
     - MLP kernel intermediate size exceeds the maximum supported value of 4096.
     - Consider tiling large intermediate tensors in your kernel to stay within the supported limit, or increase tensor parallelism to shard the intermediate dimension across more cores.
   * - :ref:`NCC_EBIR029 <error-code-ebir029>`
     - A dma_compute with a dynamic access pattern uses a scale other than 1.0.
     - Use scales of 1.0 and apply the scale with a compute instruction such as nisa.tensor_scalar, or use static access patterns.
   * - :ref:`NCC_EBIR062 <error-code-ebir062>`
     - A GpSimd TopK instruction's operands are not in the layout the compiler encodes.
     - Put the source tensor first, followed by the index offset register only when index_offset_reg_valid is 1. From a kernel that only calls nki.isa.topk, report it to the Neuron team.
   * - :ref:`NCC_EBVF030 <error-code-ebvf030>`
     - The number of instructions generated exceeds the limit.
     - Partition the model with tensor or pipeline parallelism (``torch.distributed`` on the ``neuron`` backend, or TorchTitan Neuron) so that each rank compiles a smaller graph.
   * - :ref:`NCC_EDVR003 <error-code-edvr003>`
     - Linking subgraphs without a call graph is not supported.
     - Remove ``--disable-internal-call-graph`` from your compiler flags. Linking through a call graph is the default.
   * - :ref:`NCC_EDVR004 <error-code-edvr004>`
     - Linking subgraphs without DRAM allocation is not supported.
     - Remove ``--internal-disable-dram-allocation`` from your compiler flags. DRAM allocation is on by default.
   * - :ref:`NCC_EHCA005 <error-code-ehca005>`
     - The compiler encountered a custom call instruction with a target name that is not recognized.
     - Use a supported custom call target from the list of recognized targets.
   * - :ref:`NCC_EMNK001 <error-code-emnk001>`
     - The graph calls an NKI kernel captured in a format other than NISA (COLZ, BIR or no format), or without its traced NISA file.
     - Re-trace the kernel as NISA and keep its traced ``<hash>/nisa/<func_name>.mlir`` beside the kernel binary or under the launch directory.
   * - :ref:`NCC_EMOD025 <error-code-emod025>`
     - Dynamic shape is not supported. The Neuron compiler requires all tensor dimensions to be statically sized.
     - Recompile the model with fully static input shapes. When compiling via PyTorch torch.compile, set dynamic=False to disable dynamic shape specialization.
   * - :ref:`NCC_ENKI003 <error-code-enki003>`
     - NKI kernel was traced for more NeuronCores than the number of Logical Neuron Cores (LNC) the graph is compiled for.
     - Re-trace the kernel for the compiled LNC, or compile the graph for the LNC the kernel was traced for, so the two match. Set NEURON_LOGICAL_NC_CONFIG or the --lnc flag.
   * - :ref:`NCC_ENKI006 <error-code-enki006>`
     - NKI kernel path starts with ``{nki_cache}`` but is not followed by ``/``.
     - Retrace the model with NKI so the graph carries a well-formed kernel path.
   * - :ref:`NCC_ENKI007 <error-code-enki007>`
     - The default per-user NKI kernel cache directory can be modified by other users.
     - Delete the directory and retrace the model, or set ``NKI_COMPILE_CACHE_URL`` to the directory NKI used when compiling the kernel.
   * - :ref:`NCC_EOCP001 <error-code-eocp001>`
     - A module uses both the legacy float8e4 and the OCP-compliant float8_e4m3fn FP8 E4M3 types.
     - Use only one of the two FP8 E4M3 types in the model and in every kernel it calls.
   * - :ref:`NCC_EOCP002 <error-code-eocp002>`
     - A module compiled for Trn1 or Trn2 contains an OCP-compliant float8_e4m3fn or float8_e4m3fn_x4 tensor.
     - Compile for Trn3 or later, or use the legacy float8_e4m3 type instead of float8_e4m3fn.
   * - :ref:`NCC_EOOM001 <error-code-eoom001>`
     - The combined memory needed for the model's activation tensors exceeds the high-bandwidth memory limit.
     - Reduce the batch size or sequence length, or shard the model with tensor or pipeline parallelism through ``torch.distributed`` on the ``neuron`` backend (DTensor, FSDP2) or TorchTitan Neuron.
   * - :ref:`NCC_EOOM002 <error-code-eoom002>`
     - The combined memory needed for the model's activation tensors exceeds the high-bandwidth memory limit.
     - Reduce the batch size or sequence length, or shard the model with tensor or pipeline parallelism through ``torch.distributed`` on the ``neuron`` backend (DTensor, FSDP2) or TorchTitan Neuron.
   * - :ref:`NCC_ESFH002 <error-code-esfh002>`
     - The compiler encountered a unsigned 64-bit integer constant with a value that cannot be safely converted to 32-bit representation.
     - Try to use uint32 for constants when possible and restructure code to avoid large constants.
   * - :ref:`NCC_ESPP004 <error-code-espp004>`
     - The compiler encountered a data type that is not supported for code generation.
     - Use a supported data type as listed in the Neuron documentation.
   * - :ref:`NCC_ESPP047 <error-code-espp047>`
     - Unsupported 8-bit floating-point data type.
     - The compiler found usage of an unsupported 8-bit floating-point data type. Convert to a supported type like torch.float16.
   * - :ref:`NCC_EUOC002 <error-code-euoc002>`
     - An unsupported operator was used.
     - Try using alternative operators from the full list of supported operators via `neuronx-cc list-operators --framework XLA` to workaround the limitation.
   * - :ref:`NCC_EVRF001 <error-code-evrf001>`
     - An unsupported operator was used.
     - Try using alternative operators from the full list of supported operators to workaround the limitation.
   * - :ref:`NCC_EVRF004 <error-code-evrf004>`
     - Complex data types are not supported on the Neuron device.
     - You cannot use complex data types (such as ``complex64``, ``complex128``, and others) on the Neuron device directly.
   * - :ref:`NCC_EVRF005 <error-code-evrf005>`
     - Unsupported F8E4M3FNUZ, F8E4M3B11FNUZ, or F8E5M2FNUZ data type.
     - The compiler found usage of unsupported 8-bit floating-point data types. Convert to a supported type like torch.float16.
   * - :ref:`NCC_EVRF006 <error-code-evrf006>`
     - The compiler encountered a RNGBitGenerator operation using a random number generation algorithm other than RNG_DEFAULT.
     - Ensure that you are using standard JAX/PyTorch random APIs and not explicitly specifying an RNG algorithm.
   * - :ref:`NCC_EVRF007 <error-code-evrf007>`
     - The number of instructions generated exceeds the limit.
     - Partition the model with tensor or pipeline parallelism (``torch.distributed`` on the ``neuron`` backend, or TorchTitan Neuron) so that each rank compiles a smaller graph.
   * - :ref:`NCC_EVRF009 <error-code-evrf009>`
     - The combined memory needed for the model's activation tensors exceeds the high-bandwidth memory limit.
     - Reduce the batch size or sequence length, or shard the model with tensor or pipeline parallelism through ``torch.distributed`` on the ``neuron`` backend (DTensor, FSDP2) or TorchTitan Neuron.
   * - :ref:`NCC_EVRF010 <error-code-evrf010>`
     - The compiler encountered simultaneous use of input and kernel dilation, which is not supported.
     - If possible, use only input or kernel dilation, not both simultaneously.
   * - :ref:`NCC_EVRF011 <error-code-evrf011>`
     - The compiler encountered strided convolution combined with dilated input, which is not supported.
     - If possible, remove stride or input dilation, or apply upsampling and downsampling separately.
   * - :ref:`NCC_EVRF013 <error-code-evrf013>`
     - TopK does not support integer input tensors (int32, int64).
     - The TopK operation cannot be performed on integer data types.
   * - :ref:`NCC_EVRF015 <error-code-evrf015>`
     - The compiler encountered a custom call instruction with a target name that is not recognized.
     - Use a supported custom call target from the list of recognized targets.
   * - :ref:`NCC_EVRF016 <error-code-evr016>`
     - The scatter-reduce operation cannot perform reduction logic if the data being scattered or the destination tensor is using an integer or boolean data type.
     - Cast your input and source tensors to a floating-point data type (e.g., torch.float32 or torch.bfloat16).
   * - :ref:`NCC_EVRF017 <error-code-evrf017>`
     - Reduce-window operation with base dilation greater than 1 is not supported.
     - Change base dilation to be all 1s or consider manual dilation if necessary.
   * - :ref:`NCC_EVRF018 <error-code-evrf018>`
     - Reduce-window operation with window dilation greater than 1 is not supported.
     - Remove window_dilation or change values to be all 1s, or consider manual dilation if necessary.
   * - :ref:`NCC_EVRF019 <error-code-evrf019>`
     - The compiler encountered a reduce-window operation with more or less than 2 operands.
     - If possible, split multi-operand reduce_window with multiple single-operand reduce_window operations.
   * - :ref:`NCC_EVRF022 <error-code-evrf022>`
     - Shift-right-arithmetic operation on non 32-bit inputs is not supported. Cast the first argument's data type to be S32, U32, or F32.
     - You need to use 32-bit data types for shift operations. Cast inputs to int32, uint32, or float32.
   * - :ref:`NCC_EVRF031 <error-code-evrf031>`
     - The compiler encountered a scatter out-of-bounds error.
     - Ensure that the iota size matches the operand dimension size.
   * - :ref:`NCC_EVRF035 <error-code-evrf035>`
     - Matrix multiplication (dot) does not support 32-bit or 64-bit integer operands on this target.
     - Cast the operands to a floating-point type, or pass ``--implicit-integer-downcast=dot`` to allow the lossy f32 fallback.
   * - :ref:`NCC_EVRF036 <error-code-evrf036>`
     - QuantizeMX custom call has invalid backend_config JSON.
     - Provide a valid JSON object in backend_config.
   * - :ref:`NCC_EVRF037 <error-code-evrf037>`
     - QuantizeMX custom call operand count must be exactly 1 (input tensor).
     - Pass exactly one input tensor as the operand to QuantizeMX.
   * - :ref:`NCC_EVRF038 <error-code-evrf038>`
     - QuantizeMX custom call dim is invalid for input tensor rank.
     - Use the last dimension, or the second-to-last dimension for inputs with rank 2 or greater.
   * - :ref:`NCC_EVRF039 <error-code-evrf039>`
     - QuantizeMX custom call block_size must be 32.
     - Use block_size=32 as required by the OCP MXFP specification.
   * - :ref:`NCC_EVRF040 <error-code-evrf040>`
     - QuantizeMX custom call scale_method is unsupported.
     - Use "EMAX", the only supported scale method.
   * - :ref:`NCC_EVRF041 <error-code-evrf041>`
     - QuantizeMX custom call input type is unsupported.
     - Cast input tensor to BF16 or F16 before quantization.
   * - :ref:`NCC_EVRF042 <error-code-evrf042>`
     - QuantizeMX custom call is malformed.
     - Use a supported logical FP8 dtype and a correctly shaped, U32-packed quantized_data output.
   * - :ref:`NCC_EVRF043 <error-code-evrf043>`
     - ScaledMatmul custom call must have exactly 4 operands.
     - Pass all 4 operands: lhs, rhs, lhs_scale, rhs_scale.
   * - :ref:`NCC_EVRF044 <error-code-evrf044>`
     - ScaledMatmul custom call LHS input type is unsupported.
     - Use the packed U32 quantized data tensor returned by QuantizeMX.
   * - :ref:`NCC_EVRF045 <error-code-evrf045>`
     - ScaledMatmul custom call output type is unsupported.
     - Declare the result as F32 or BF16.
   * - :ref:`NCC_EVRF046 <error-code-evrf046>`
     - ScaledMatmul custom call LHS tensor must have rank >= 2.
     - Reshape the LHS to have at least 2 dimensions.
   * - :ref:`NCC_EVRF047 <error-code-evrf047>`
     - ScaledMatmul custom call RHS tensor must have rank >= 2.
     - Reshape the RHS to have at least 2 dimensions.
   * - :ref:`NCC_EVRF048 <error-code-evrf048>`
     - ScaledMatmul custom call batch dimension mismatch.
     - Ensure the product of LHS and RHS batch dimension sizes match.
   * - :ref:`NCC_EVRF049 <error-code-evrf049>`
     - ScaledMatmul custom call could not parse backend_config.
     - Provide valid JSON with integer values in each dimension array.
   * - :ref:`NCC_EVRF050 <error-code-evrf050>`
     - ScaledMatmul custom call contracting dimension sizes mismatch.
     - Ensure LHS and RHS contracting dimensions have equal size.
   * - :ref:`NCC_EVRF051 <error-code-evrf051>`
     - Data type F8E4M3FN is not supported on TRN1/TRN2.
     - For QuantizeMX, target Trn3 or later without the F8E4M3 conversion flag.
   * - :ref:`NCC_EVRF052 <error-code-evrf052>`
     - Data type F8E4M3 is not supported on hardware newer than Trn3.
     - Use F8E4M3FN instead of F8E4M3.
   * - :ref:`NCC_EVRF053 <error-code-evrf053>`
     - ScaledMatmul custom call contracting dimension overlaps with batch dimension.
     - Ensure batch dimensions and contracting dimensions are disjoint.
   * - :ref:`NCC_EVRF054 <error-code-evrf054>`
     - ScaledMatmul custom call batch dimension index out of bounds.
     - Use dimension indices within valid range (0 <= dim < rank).
   * - :ref:`NCC_EVRF055 <error-code-evrf055>`
     - ScaledMatmul custom call contracting dimension index out of bounds.
     - Use dimension indices within valid range (0 <= dim < rank).
   * - :ref:`NCC_EVRF056 <error-code-evrf056>`
     - Operation gather encountered out of bound indices.
     - Ensure that the iota dimension size is less than or equal to the size of the corresponding operand dimension. Check that your model's max_position_embeddings is >= sequence_length.
   * - :ref:`NCC_EVRF057 <error-code-evrf057>`
     - QuantizeMX custom call must return a tuple with exactly 2 outputs.
     - Declare a 2-element tuple result type (quantized_data, scale).
   * - :ref:`NCC_EVRF058 <error-code-evrf058>`
     - QuantizeMX custom call input dimension must be divisible by 4.
     - Pad or reshape the input so the quantization dimension size is a multiple of 4.
   * - :ref:`NCC_EVRF059 <error-code-evrf059>`
     - Kernel file referenced by AwsNeuronCustomNativeKernel instruction does not exist on the host.
     - Ensure the NKI kernel artifact file exists at the specified path before compilation. Clear the NKI file cache and retrace the model, or copy artifacts into the compiler launch directory.
   * - :ref:`NCC_EVRF060 <error-code-evrf060>`
     - Scatter does not support integer operands on this target; they are converted to f32, which loses precision for values larger than 2^24.
     - Cast the scatter operands to a floating-point type, or pass ``--implicit-integer-downcast=scatter`` to allow the lossy f32 fallback.
   * - :ref:`NCC_EVRF061 <error-code-evrf061>`
     - AllReduce performs its reduction compute in floating point (f32) and does not support 32-bit or 64-bit integer operands on this target.
     - Cast the collective operands to a floating-point type, or pass ``--implicit-integer-downcast=all_reduce`` to allow the lossy f32 fallback.
   * - :ref:`NCC_EVRF062 <error-code-evrf062>`
     - Operation does not support 64-bit integer operands on this target; they are downcast to 32-bit integer, which loses precision for values larger than 2^31.
     - Cast the operands to a supported type, or pass ``--implicit-integer-downcast=pow`` to allow the lossy int64 to int32 fallback.
   * - :ref:`NCC_EVRF063 <error-code-evrf063>`
     - ReduceScatter performs its reduction compute in floating point (f32) and does not support 32-bit or 64-bit integer operands on this target.
     - Cast the collective operands to a floating-point type, or pass ``--implicit-integer-downcast=reduce_scatter`` to allow the lossy f32 fallback.
   * - :ref:`NCC_EVRF064 <error-code-evrf064>`
     - HLO verification failed since the input HLO graph contains an illegal instruction that violates XLA shape constraints.
     - Check the neuronx-cc logs for the specific issue with the HLO, and inspect the reported instruction and ensure all operand shapes are valid.
   * - :ref:`NCC_EVRF065 <error-code-evrf065>`
     - NKI kernel was traced with an unsupported NKI version.
     - Upgrade the installed NKI version and rerun your model to retrace the NKI kernel.
   * - :ref:`NCC_EVRF066 <error-code-evrf066>`
     - NKI kernel is configured with an LNC degree that differs from the LNC degree used by neuronx-cc.
     - Set ``NEURON_LOGICAL_NC_CONFIG`` and remove any bracket syntax at kernel call sites.
   * - :ref:`NCC_EVRF067 <error-code-evrf067>`
     - Kernel path referenced by AwsNeuronCustomNativeKernel instruction starts with ``{nki_cache}`` but is not followed by ``/``.
     - Retrace the model with NKI so the graph carries a well-formed kernel path.
   * - :ref:`NCC_EXCG002 <error-code-excg002>`
     - Numeric conversion to/from float8_e8m0fnu is not supported on this target.
     - Inf2, Trn1, Trn2 and Trn3 do not support a numeric conversion to or from ``float8_e8m0fnu``. Use ``bitcast_convert_type`` to reinterpret the raw bytes, or compute the scale value from the exponent byte in the graph.
   * - :ref:`NCC_EXSP001 <error-code-exsp001>`
     - The combined memory needed for the model's activation tensors exceeds the high-bandwidth memory limit.
     - Reduce the batch size or sequence length, or shard the model with tensor or pipeline parallelism through ``torch.distributed`` on the ``neuron`` backend (DTensor, FSDP2) or TorchTitan Neuron.
   * - :ref:`NCC_EXTP004 <error-code-extp004>`
     - The number of instructions generated exceeds the limit.
     - Partition the model with tensor or pipeline parallelism (``torch.distributed`` on the ``neuron`` backend, or TorchTitan Neuron) so that each rank compiles a smaller graph.

.. toctree::
    :hidden:
    :maxdepth: 1

    EARG001
    EBIR009
    EBIR023
    EBIR029
    EBIR062
    EBVF030
    EDVR003
    EDVR004
    EHCA005
    EMNK001
    EMOD025
    ENKI003
    ENKI007
    EOCP001
    EOCP002
    EOOM001
    EOOM002
    ESFH002
    ESPP004
    ESPP047
    EUOC002
    EVRF001
    EVRF004
    EVRF005
    EVRF006
    EVRF007
    EVRF009
    EVRF010
    EVRF011
    EVRF013
    EVRF015
    EVRF016
    EVRF017
    EVRF018
    EVRF019
    EVRF022
    EVRF031
    EVRF035
    EVRF036
    EVRF037
    EVRF038
    EVRF039
    EVRF040
    EVRF041
    EVRF042
    EVRF043
    EVRF044
    EVRF045
    EVRF046
    EVRF047
    EVRF048
    EVRF049
    EVRF050
    EVRF051
    EVRF052
    EVRF053
    EVRF054
    EVRF055
    EVRF056
    EVRF057
    EVRF058
    EVRF059
    EVRF060
    EVRF061
    EVRF062
    EVRF063
    EVRF064
    EVRF065
    EVRF066
    EVRF067-ENKI006
    EXCG002
    EXSP001
    EXTP004
