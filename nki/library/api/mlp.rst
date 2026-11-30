.. meta::
    :description: MLP kernel implements Multi-Layer Perceptron with optional normalization fusion and quantization.
    :date-modified: 11/30/2026

.. currentmodule:: nkilib.core.mlp

MLP Kernel API Reference
=========================

Implements Multi-Layer Perceptron with optional normalization fusion and quantization support.

The kernel supports:

* Both context encoding (CTE) and token generation (TKG) modes
* Optional normalization fusion (RMSNorm, LayerNorm)
* Various activation functions
* Residual connections via fused addition
* Flexible tensor layouts and column tiling optimizations
* Bias addition for all projections and normalization
* FP8 quantization (static and row-wise, TKG mode only)
* MXFP4/MXFP8 quantization (TKG mode)
* Gate and up projection result clamping
* Optional gate projection skipping
* SBUF output for kernel fusion

Background
-----------

The ``MLP`` kernel is a critical component in transformer architectures, responsible for processing token representations after the attention mechanism. This kernel optimizes the MLP computation by fusing it with optional normalization and supporting various optimizations for both context encoding and token generation scenarios.

.. note::
    This kernel automatically selects between TKG (Token Generation) and CTE (Context Encoding) implementations based on the batch size × sequence length, ensuring optimal performance across different use cases.

API Reference
--------------

**Source code for this kernel API can be found at**: `mlp.py <https://github.com/aws-neuron/nki-library/blob/2.34/src/nkilib_src/nkilib/core/mlp/mlp.py>`_

mlp
^^^

.. py:function:: mlp(hidden_tensor: nl.NkiTensor, gate_proj_weights_tensor: nl.NkiTensor, up_proj_weights_tensor: nl.NkiTensor, down_proj_weights_tensor: nl.NkiTensor, normalization_weights_tensor: nl.NkiTensor | None=None, gate_proj_bias_tensor: nl.NkiTensor | None=None, up_proj_bias_tensor: nl.NkiTensor | None=None, down_proj_bias_tensor: nl.NkiTensor | None=None, normalization_bias_tensor: nl.NkiTensor | None=None, fused_add_tensor: nl.NkiTensor | None=None, store_fused_add_result: bool=False, activation_fn: ActFnType=ActFnType.SiLU, normalization_type: NormType=NormType.NO_NORM, quantization_type: QuantizationType=QuantizationType.NONE, gate_w_scale: nl.NkiTensor | None=None, up_w_scale: nl.NkiTensor | None=None, down_w_scale: nl.NkiTensor | None=None, gate_up_in_scale: nl.NkiTensor | None=None, down_in_scale: nl.NkiTensor | None=None, quant_clipping_bound: float=0.0, output_dtype: nl.DType | None=None, store_output_in_sbuf: bool=False, eps: float=1e-06, skip_gate_proj: bool=False, use_tkg_gate_up_proj_column_tiling: bool=True, use_tkg_down_proj_column_tiling: bool=True, use_tkg_down_proj_optimized_layout: bool=False, use_contiguous_x4_gate_up: bool=False, gate_clamp_upper_limit: float | None=None, gate_clamp_lower_limit: float | None=None, up_clamp_upper_limit: float | None=None, up_clamp_lower_limit: float | None=None, force_cte_mode: bool=False, mode: ComputationMode=ComputationMode.AUTO, sbm: BufferManager | None=None, mx_dummy_scale_hbm: nl.NkiTensor | None=None, transposed_in: bool=False, transposed_out: bool=False, dtype_mode: DtypeMode=DtypeMode.NON_OCP, gate_up_w_layout: MLPGateUpWeightLayout=MLPGateUpWeightLayout.CONTIGUOUS, use_folded_mx_scales: bool=False, lora_gate_A: nl.NkiTensor | None=None, lora_gate_B: nl.NkiTensor | None=None, lora_up_A: nl.NkiTensor | None=None, lora_up_B: nl.NkiTensor | None=None, lora_down_A: nl.NkiTensor | None=None, lora_down_B: nl.NkiTensor | None=None, adapter_ids: nl.NkiTensor | None=None, lora_shared_adapter: bool=False) -> list[nl.NkiTensor]

   MLP (Multi-Layer Perceptron) Kernel implementation.

   Performs the standard MLP computation with support for both context encoding (CTE) and
   token generation (TKG) modes. Automatically selects the appropriate implementation based
   on input dimensions and supports various optimizations.

   :param hidden_tensor: Input hidden states tensor with shape [B, S, H], SBUF layout, or transposed HBM layout [H0, n_prgs, H1_shard, BxS] when transposed_in=True.
   :type hidden_tensor: ``nl.NkiTensor``
   :param gate_proj_weights_tensor: Gate projection weight matrix with shape [H, I].
   :type gate_proj_weights_tensor: ``nl.NkiTensor``
   :param up_proj_weights_tensor: Up projection weight matrix with shape [H, I].
   :type up_proj_weights_tensor: ``nl.NkiTensor``
   :param down_proj_weights_tensor: Down projection weight matrix with shape [I, H].
   :type down_proj_weights_tensor: ``nl.NkiTensor``
   :param normalization_weights_tensor: Normalization weights with shape [1, H].
   :type normalization_weights_tensor: ``Optional[nl.NkiTensor]``
   :param gate_proj_bias_tensor: Bias tensor for gate projection with shape [1, I].
   :type gate_proj_bias_tensor: ``Optional[nl.NkiTensor]``
   :param up_proj_bias_tensor: Bias tensor for up projection with shape [1, I].
   :type up_proj_bias_tensor: ``Optional[nl.NkiTensor]``
   :param down_proj_bias_tensor: Bias tensor for down projection with shape [1, H].
   :type down_proj_bias_tensor: ``Optional[nl.NkiTensor]``
   :param normalization_bias_tensor: Bias tensor for normalization with shape [1, H]. Only applicable for layer normalization.
   :type normalization_bias_tensor: ``Optional[nl.NkiTensor]``
   :param fused_add_tensor: tensor to fuse for the residual connection..
   :type fused_add_tensor: ``Optional[nl.NkiTensor]``
   :param store_fused_add_result: If True, stores the fused_add output to HBM, and the kernel returns both the fused_add output and the MLP output. (default: False)
   :type store_fused_add_result: ``bool``
   :param activation_fn: Activation function type.
   :type activation_fn: ``ActFnType``
   :param normalization_type: Type of normalization.
   :type normalization_type: ``NormType``
   :param quantization_type: Quantization type to use (default: QuantizationType.NONE). Supported values: - QuantizationType.NONE: No quantization - QuantizationType.STATIC: FP8 tensor-wise quantization with 2x perf mode (CTE and TKG) - QuantizationType.STATIC_MX: FP8 tensor-wise quantization with 4x perf mode (CTE) - If using STATIC_MX in CTE mode, the down weights should be swizzled as follows: I, H = w.shape w.reshape((ceil(I / 512), 128, 4, H)).transpose(1, 0, 3, 2).to_x4_dtype() - It expects up and gate weights to be swizzled as well. See gate_up_w_layout for details. - QuantizationType.ROW: FP8 row-wise quantization (CTE and TKG) - QuantizationType.MX: MXFP quantization (MXFP4/MXFP8, TKG only)
   :type quantization_type: ``QuantizationType``
   :param gate_w_scale: Dequantization scales for gate weights. - FP8: Shape [128, I] for row-wise, [128, 1] for tensor-wise quantization - MXFP (TKG only): Scale factors for MXFP quantized weights
   :type gate_w_scale: ``Optional[nl.NkiTensor]``
   :param up_w_scale: Dequantization scales for up weights. - FP8: Shape [128, I] for row-wise, [128, 1] for tensor-wise quantization - MXFP (TKG only): Scale factors for MXFP quantized weights
   :type up_w_scale: ``Optional[nl.NkiTensor]``
   :param down_w_scale: Dequantization scales for down weights. - FP8: Shape [128, I] for row-wise, [128, 1] for tensor-wise quantization - MXFP (TKG only): Scale factors for MXFP quantized weights
   :type down_w_scale: ``Optional[nl.NkiTensor]``
   :param gate_up_in_scale: FP8 dequantization scales for gate and up input. Used for tensor-wise quantization with shape [128, 1]. Defaults to None.
   :type gate_up_in_scale: ``Optional[nl.NkiTensor]``
   :param down_in_scale: FP8 dequantization scales for down input. Used for tensor-wise quantization with shape [128, 1]. Defaults to None.
   :type down_in_scale: ``Optional[nl.NkiTensor]``
   :param quant_clipping_bound: Clipping boundary for context encoding FP8 row quantization (default: 0.0)
   :type quant_clipping_bound: ``float``
   :param output_dtype: Output tensor data type. Defaults to None; if None, the hidden tensor’s dtype is used.
   :param store_output_in_sbuf: If True, stores the output in SBUF instead of HBM, allowing the next layer to read it directly without an additional load operation. This option is only available in TKG mode where output tensor is small enough to fit in SBUF. (default: False)
   :type store_output_in_sbuf: ``bool``
   :param eps: Epsilon value for numerical stability.
   :type eps: ``float``
   :param skip_gate_proj: Skip gate projection
   :type skip_gate_proj: ``bool``
   :param use_tkg_gate_up_proj_column_tiling: If True, uses column tiling for the gate and up projection in TKG mode. (default: True)
   :type use_tkg_gate_up_proj_column_tiling: ``bool``
   :param use_tkg_down_proj_column_tiling: If True, uses column tiling for the down projection in TKG mode. (default: True)
   :type use_tkg_down_proj_column_tiling: ``bool``
   :param use_tkg_down_proj_optimized_layout: If True, the standard down_weight tensor (shape [I, H]) is reinterpreted as [I, lnc, 128, H // (128 * lnc)], then transposed to [I, lnc, H // (128 * lnc), 128]. This layout provides unit-stride weight loading, reducing the matrix multiplication initiation interval. Only applied when `use_tkg_down_proj_column_tiling` is False. (default: False)
   :type use_tkg_down_proj_optimized_layout: ``bool``
   :param gate_clamp_upper_limit: upper bound value to clamp on gate projection results, does not perform clamping if the value is set to None
   :type gate_clamp_upper_limit: ``Optional[float]``
   :param gate_clamp_lower_limit: lower bound value to clamp on gate projection results, does not perform clamping if the value is set to None
   :type gate_clamp_lower_limit: ``Optional[float]``
   :param up_clamp_upper_limit: upper bound value to clamp on up projection results, does not perform clamping if the value is set to None
   :type up_clamp_upper_limit: ``Optional[float]``
   :param up_clamp_lower_limit: lower bound value to clamp on up projection results, does not perform clamping if the value is set to None
   :type up_clamp_lower_limit: ``Optional[float]``
   :param force_cte_mode: If True, forces the use of CTE mode. (default: False)
   :type force_cte_mode: ``bool``
   :param mode: Computation mode to use (default = AUTO) Supported values: - AUTO (default): automatically choose the more performant computation mode. Does not support fused normalization and quantization - PREFILL: use prefill computation mode, does not support fused quantization, but support quantized input. - DECDOE: use decode computation mode, not performant for large T, supported fused normalization and quantization.
   :type mode: ``ComputationMode``
   :param sbm: Optional BufferManager for HBM tensor allocation with consistent naming.
   :type sbm: ``Optional[BufferManager]``
   :param mx_dummy_scale_hbm: Pre-filled HBM tensor of all 127 values used as dummy MX scale tensors for MX matmul operations. When provided, scales are DMA'd from HBM instead of memset, avoiding per-layer memset overhead. Default: ``None``.
   :type mx_dummy_scale_hbm: ``Optional[nl.NkiTensor]``
   :param transposed_in: When True, input is in transposed HBM layout [H0, n_prgs, H1_shard, BxS] instead of [B, S, H]. Enables contiguous per-NC DMA loads. Only supported in TKG mode with NONE, STATIC, or ROW quantization. Not compatible with fused add or SBUF input. (default: False)
   :type transposed_in: ``bool``
   :param transposed_out: When True, output is in transposed HBM layout [H0, n_prgs, H1_shard, BxS] instead of [B, S, H]. Each NC DMAs its shard directly without transpose_store. Only supported in TKG mode. Not compatible with down_proj column tiling or SBUF output. (default: False)
   :type transposed_out: ``bool``
   :param dtype_mode: Explicit FP8 E4M3 dtype selection for TKG STATIC/ROW quantization weight tiles. - ``DtypeMode.NON_OCP`` (default): ``nl.float8_e4m3`` (max=240). - ``DtypeMode.OCP``: ``nl.float8_e4m3fn`` (max=448). TRN3 only. - ``DtypeMode.AUTO``: ``nl.float8_e4m3fn`` on TRN3, ``nl.float8_e4m3`` elsewhere. (default: DtypeMode.NON_OCP)
   :type dtype_mode: ``DtypeMode``
   :param gate_up_w_layout: The layout of gate_proj_weights_tensor and up_proj_weights_tensor (default: CONTIGUOUS) This parameter is required if quantization_type is either MX, ROW_MX, or STATIC_MX. Supported values: - CONTIGUOUS: Use if quantization_type is not one of MX, ROW_MX, or STATIC_MX - H_X4_INNERMOST: One of two alternative MX weight layouts. More optimal if hidden_tensor is already quantized. - H_X4_MIDDLE: One of two alternative MX weight layouts. More optimal if hidden_tensor is not quantized.
   :type gate_up_w_layout: ``MLPGateUpWeightLayout``
   :param use_folded_mx_scales: CTE MX only. When True, gate_w_scale, up_w_scale, and down_w_scale are supplied pre-folded into the physical SBUF layout the kernel consumes, allowing the scales to be loaded with a single large DMA per operand instead of many small quadrant-fold copies: - gate/up: uint8 [128, ceil((H/512)/4), I]. Four H/512 tiles are folded into one 128-partition buffer; tile k occupies partitions (q*32 + (k%4)*4 : +4) for each quadrant q, at buffer index k//4. - down:    uint8 [128, I/512, H]. The 16 scale rows of each I/512 tile are scattered to partitions q*32 : q*32+4 (q in 0..3); the remaining partitions are zero. Producers must emit all three scales folded. (default: False)
   :type use_folded_mx_scales: ``bool``
   :param lora_gate_A: LoRA gate down-projection weights, shape [num_slots, H, rank]. Slot 0 is the reserved zero-base (no-adapter) placeholder; real adapters occupy slots 1+.
   :type lora_gate_A: ``nl.NkiTensor``
   :param lora_gate_B: LoRA gate up-projection weights, shape [num_slots, rank, I].
   :type lora_gate_B: ``nl.NkiTensor``
   :param lora_up_A: LoRA up down-projection weights, shape [num_slots, H, rank].
   :type lora_up_A: ``nl.NkiTensor``
   :param lora_up_B: LoRA up up-projection weights, shape [num_slots, rank, I].
   :type lora_up_B: ``nl.NkiTensor``
   :param lora_down_A: LoRA down down-projection weights, shape [num_slots, I, rank].
   :type lora_down_A: ``nl.NkiTensor``
   :param lora_down_B: LoRA down up-projection weights, shape [num_slots, rank, H]. When any lora_* is provided, each projection adds the adapter delta X @ A[a] @ B[a] (two low-rank matmuls, never the merged A@B). Requires quantization_type=NONE.
   :type lora_down_B: ``nl.NkiTensor``
   :param adapter_ids: Adapter slot id per token, shape [tokens, 1] int32; id 0 selects the zero-base slot (pure base output). Each token uses its own id.
   :type adapter_ids: ``nl.NkiTensor``
   :param lora_shared_adapter: The caller guarantees that every token uses adapter_ids[0], for example a prefill of one request. The CTE path then loads only that adapter, which is faster; with mixed ids the result is wrong. Default False: each token uses its own adapter.
   :type lora_shared_adapter: ``bool``
   :return: The MLP output tensor(s): - HBM output: Tensor with shape [B, S, H]. - HBM transposed output (transposed_out=True): Tensor with shape [H0, n_prgs, H1_shard, BxS]. - SBUF output: Shape depends on the mode setting. - CTE : Not applicable - TKG when `use_tkg_down_proj_column_tiling` is True = [BxS, H] - TKG when `use_tkg_down_proj_column_tiling` is False = [128(p_max), H/128, BxS] - If `store_fused_add_result` is True, returns a list containing both the output and the stored fused output.
   :rtype: ``list[nl.NkiTensor]``

   **Notes**:

   * Automatically dispatches to either CTE or TKG implementation based on batch size and sequence length.
   * Token generation mode (TKG) is used for small batch/sequence dimensions (``batch_size × sequence_length ≤ 96``), while context encoding (CTE) handles larger inputs.
   * Column tiling and tensor layout optimization (``use_tkg_down_proj_optimized_layout``) are valid only in TKG mode.
   * FP8 quantization support is available only in TKG mode.
   * Supported input data types: ``nl.bfloat16``, ``nl.float16``, ``nl.float32``

Implementation Details
-----------------------

The kernel implementation includes several key optimizations:

1. **Dual Implementation Strategy**: Automatically selects between CTE (Context Encoding) and TKG (Token Generation) implementations based on ``batch_size × sequence_length``.

2. **Normalization Fusion**: Optionally fuses RMSNorm or LayerNorm operations with the MLP computation for improved performance.

3. **FP8 Quantization**: Supports FP8 quantization with both static and row-wise dequantization scales. Available only in TKG mode for weights and activations.

4. **Flexible Tensor Layouts**: Supports column tiling optimizations and tensor layout optimizations in TKG mode to improve memory access patterns.

5. **Activation Function Options**: Supports multiple activation functions, including SiLU (Swish), GELU, and ReLU.

6. **Result Clamping**: Provides optional clamping of gate and up projection results with configurable upper and lower bounds.

7. **Gate Projection Skipping**: Allows skipping the gate projection computation when ``skip_gate_proj`` is enabled.

8. **Residual Connection Fusion**: Can incorporate residual connections through fused_add_tensor for improved performance.

9. **SBUF Output Option**: Provides the option to keep output in SBUF for fusion with subsequent operations (TKG mode only).

10. **Bias Addition**: Supports optional bias addition for gate, up, and down projections, as well as for normalization.

11. **Optimized Weight Loading**: In TKG mode, ``use_tkg_down_proj_optimized_layout`` enables unit-stride weight loading to reduce matrix multiplication initiation interval.

12. **Multi-Precision Support**: Supports ``bfloat16``, ``float16``, and ``float32`` input data types for flexible precision requirements.

See Also
--------

* :doc:`QKV Kernel API Reference </nki/library/api/qkv>`
* :doc:`RMSNorm-Quant Kernel API Reference </nki/library/api/rmsnorm-quant>`
