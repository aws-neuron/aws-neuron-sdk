.. meta::
    :description: QKV kernel performs Query-Key-Value projection with optional normalization and RoPE fusion.
    :date-modified: 11/30/2026

.. currentmodule:: nkilib.core.qkv

QKV Kernel API Reference
==================================

Performs Query-Key-Value projection with optional normalization and RoPE fusion.

The kernel supports:

* Optional RMSNorm/LayerNorm fusion
* Multiple output tensor layouts
* Residual connections from previous MLP and attention outputs
* Automatic selection between TKG and CTE implementations based on batch_size * seqlen threshold
* Optional RoPE (Rotary Position Embedding) fusion
* Fused FP8 KV cache quantization
* Block-based KV cache layout support
* MX quantization support (CTE mode only)

Background
-----------

The ``QKV`` kernel is a critical component in transformer architectures, responsible for projecting the input hidden states into query, key, and value representations. This kernel optimizes the projection operation by fusing it with optional normalization and supporting various output layouts to accommodate different transformer implementations.

.. note::
    This kernel automatically selects between TKG (Token Generation) and CTE (Context Encoding) implementations based on sequence length, ensuring optimal performance across different use cases. CTE is used for longer sequences, while TKG is optimized for shorter sequences.

API Reference
--------------

**Source code for this kernel API can be found at**: `qkv.py <https://github.com/aws-neuron/nki-library/blob/2.34/src/nkilib_src/nkilib/core/qkv/qkv.py>`_

qkv
^^^

.. py:function:: qkv(input: nl.NkiTensor, fused_qkv_weights: nl.NkiTensor, output_layout: QKVOutputLayout=QKVOutputLayout.BSD, bias: nl.NkiTensor | None=None, quantization_type: QuantizationType=QuantizationType.NONE, qkv_w_scale: nl.NkiTensor | None=None, qkv_in_scale: nl.NkiTensor | None=None, fused_residual_add: bool | None=False, mlp_prev: nl.NkiTensor | None=None, attention_prev: nl.NkiTensor | None=None, fused_norm_type: NormType=NormType.NO_NORM, gamma_norm_weights: nl.NkiTensor | None=None, layer_norm_bias: nl.NkiTensor | None=None, norm_eps: float=1e-06, hidden_actual: int | None=None, fused_rope: bool | None=False, cos_cache: nl.NkiTensor | None=None, sin_cache: nl.NkiTensor | None=None, k_cos_cache: nl.NkiTensor | None=None, k_sin_cache: nl.NkiTensor | None=None, d_head: int | None=None, num_q_heads: int | None=None, num_kv_heads: int | None=None, k_cache: nl.NkiTensor | None=None, v_cache: nl.NkiTensor | None=None, k_scale: nl.NkiTensor | None=None, v_scale: nl.NkiTensor | None=None, fp8_max: float | None=None, fp8_min: float | None=None, kv_dtype: nl.DType | None=None, use_block_kv: bool=False, transpose_k_cache: bool=False, fp8_packed: bool=False, block_size: int | None=None, slot_mapping: nl.NkiTensor | None=None, store_output_in_sbuf: bool=False, sbm: SbufManager | None=None, use_auto_allocation: bool=False, load_input_with_DMA_transpose: bool=True, is_h_dim_4h_transposed: bool=False, weight_layout: QKVWeightLayout=QKVWeightLayout.CONTIGUOUS, transposed_in: bool=False, qk_norm_pre_rope: QKNormConfig | None=None, qk_norm_post_rope: QKNormConfig | None=None, qk_norm_pre_rope_q_gamma: nl.NkiTensor | None=None, qk_norm_pre_rope_k_gamma: nl.NkiTensor | None=None, qk_norm_post_rope_q_gamma: nl.NkiTensor | None=None, qk_norm_post_rope_k_gamma: nl.NkiTensor | None=None, qk_norm_pre_rope_q_beta: nl.NkiTensor | None=None, qk_norm_pre_rope_k_beta: nl.NkiTensor | None=None, qk_norm_post_rope_q_beta: nl.NkiTensor | None=None, qk_norm_post_rope_k_beta: nl.NkiTensor | None=None, strided_input_config: StridedInputConfig | None=None, output_hbm: nl.NkiTensor | None=None, dtype_mode: DtypeMode=DtypeMode.NON_OCP, q_squared_sum_out: nl.NkiTensor | None=None, k_squared_sum_out: nl.NkiTensor | None=None, v_squared_sum_out: nl.NkiTensor | None=None, lora_q_A: nl.NkiTensor | None=None, lora_k_A: nl.NkiTensor | None=None, lora_v_A: nl.NkiTensor | None=None, lora_qkv_B: nl.NkiTensor | None=None, adapter_ids: nl.NkiTensor | None=None, head_split_kv_cache: bool=False) -> nl.NkiTensor

   QKV (Query, Key, Value) projection kernel with multiple optional fused operations.
    
   Performs matrix multiplication between hidden states and fused QKV weights matrix with optional
   fused operations including residual addition, normalization, bias addition, and RoPE rotation.
   Automatically selects between TKG and CTE implementations based on sequence length.

   :param input: Input hidden states tensor. Shape: [B, S, H] where B=batch, S=sequence_length, H=hidden_dim.
   :type input: ``nl.ndarray``
   :param fused_qkv_weights: Fused QKV weight matrix. Shape: [H, I] where I=fused_qkv_dim=(num_q_heads + 2*num_kv_heads)*d_head.
   :type fused_qkv_weights: ``nl.ndarray``
   :param output_layout: Output tensor layout. QKVOutputLayout.BSD=[B, S, I] or QKVOutputLayout.NBSd=[num_heads, B, S, d_head]. Default: QKVOutputLayout.BSD.
   :type output_layout: ``QKVOutputLayout``
   :param bias: Bias tensor to add to QKV projection output. Shape: [1, I].
   :type bias: ``nl.ndarray``, optional
   :param quantization_type: Type of quantization to apply. Default: QuantizationType.NONE.
   :type quantization_type: ``QuantizationType``
   :param qkv_w_scale: Weight scale tensor for quantization.
   :type qkv_w_scale: ``nl.ndarray``, optional
   :param qkv_in_scale: Input scale tensor for quantization.
   :type qkv_in_scale: ``nl.ndarray``, optional
   :param fused_residual_add: Whether to perform residual addition: input = input + mlp_prev + attention_prev. Default: False.
   :type fused_residual_add: ``bool``, optional
   :param mlp_prev: Previous MLP output tensor for residual addition. Shape: [B, S, H].
   :type mlp_prev: ``nl.ndarray``, optional
   :param attention_prev: Previous attention output tensor for residual addition. Shape: [B, S, H].
   :type attention_prev: ``nl.ndarray``, optional
   :param fused_norm_type: Type of normalization (NO_NORM, RMS_NORM, RMS_NORM_SKIP_GAMMA, LAYER_NORM). Default: NormType.NO_NORM.
   :type fused_norm_type: ``NormType``
   :param gamma_norm_weights: Normalization gamma/scale weights. Shape: [1, H]. Required for RMS_NORM and LAYER_NORM.
   :type gamma_norm_weights: ``nl.ndarray``, optional
   :param layer_norm_bias: Layer normalization beta/bias weights. Shape: [1, H]. Only for LAYER_NORM.
   :type layer_norm_bias: ``nl.ndarray``, optional
   :param norm_eps: Epsilon value for numerical stability in normalization. Default: 1e-6.
   :type norm_eps: ``float``, optional
   :param hidden_actual: Actual hidden dimension for padded tensors (if H contains padding).
   :type hidden_actual: ``int``, optional
   :param fused_rope: Whether to apply RoPE rotation to Query and Key heads after QKV projection. Default: False.
   :type fused_rope: ``bool``, optional
   :param cos_cache: Cosine cache for RoPE. Shape: [B, S, d_head]. Required if fused_rope=True.
   :type cos_cache: ``nl.ndarray``, optional
   :param sin_cache: Sine cache for RoPE. Shape: [B, S, d_head]. Required if fused_rope=True.
   :type sin_cache: ``nl.ndarray``, optional
   :param k_cos_cache: Separate cosine cache for K heads when using QK-norm with separate Q/K RoPE caches. Shape: [B, S, d_head].
   :type k_cos_cache: ``nl.ndarray``, optional
   :param k_sin_cache: Separate sine cache for K heads when using QK-norm with separate Q/K RoPE caches. Shape: [B, S, d_head].
   :type k_sin_cache: ``nl.ndarray``, optional
   :param d_head: Dimension per attention head. Required for QKVOutputLayout.NBSd and RoPE.
   :type d_head: ``int``, optional
   :param num_q_heads: Number of query heads. Required for RoPE.
   :type num_q_heads: ``int``, optional
   :param num_kv_heads: Number of key/value heads. Required for RoPE.
   :type num_kv_heads: ``int``, optional
   :param k_cache: Key cache tensor for fused FP8 KV cache quantization. Shape: ``[B, max_seq_len, kv_dim]``. Required when ``k_scale`` and ``v_scale`` are provided.
   :type k_cache: ``nl.ndarray``, optional
   :param v_cache: Value cache tensor for fused FP8 KV cache quantization. Shape: ``[B, max_seq_len, kv_dim]``. Required when ``k_scale`` and ``v_scale`` are provided.
   :type v_cache: ``nl.ndarray``, optional
   :param k_scale: Key quantization scale for FP8 KV cache quantization. Enables KV output quantization when both ``k_scale`` and ``v_scale`` are provided.
   :type k_scale: ``nl.ndarray``, optional
   :param v_scale: Value quantization scale for FP8 KV cache quantization. Enables KV output quantization when both ``k_scale`` and ``v_scale`` are provided.
   :type v_scale: ``nl.ndarray``, optional
   :param fp8_max: Maximum FP8 value for clamping during KV cache quantization. Defaults to the maximum positive value of ``kv_dtype``.
   :type fp8_max: ``float``, optional
   :param fp8_min: Minimum FP8 value for clamping during KV cache quantization. Defaults to the negative of ``fp8_max``.
   :type fp8_min: ``float``, optional
   :param kv_dtype: Data type for quantized KV cache output. Defaults to the input tensor dtype if not specified.
   :type kv_dtype: ``type``, optional
   :param use_block_kv: Whether to use block-based KV cache layout. When ``True``, requires ``block_size`` and ``slot_mapping``. Default: False.
   :type use_block_kv: ``bool``
   :param transpose_k_cache: Whether to write K cache in transposed layout (head_dim, block_size) for more efficient decode attention. Default: False.
   :type transpose_k_cache: ``bool``
   :param block_size: Number of tokens per block in block KV cache. Required when ``use_block_kv=True``.
   :type block_size: ``int``, optional
   :param slot_mapping: Mapping from token positions to block slots for block KV cache. Required when ``use_block_kv=True``.
   :type slot_mapping: ``nl.ndarray``, optional
   :param store_output_in_sbuf: Whether to store output in SBUF (currently unsupported, must be False). Default: False.
   :type store_output_in_sbuf: ``bool``
   :param sbm: Optional SBUF manager for memory allocation control with pre-specified bounds for SBUF usage.
   :type sbm: ``SbufManager``, optional
   :param use_auto_allocation: Whether to use automatic SBUF allocation. Default: False.
   :type use_auto_allocation: ``bool``
   :param load_input_with_DMA_transpose: Whether to use DMA transpose optimization. Default: True.
   :type load_input_with_DMA_transpose: ``bool``
   :param is_h_dim_4h_transposed: Whether the weight tensor has the H dimension transposed by 4 (MX quantization layout). Default: False.
   :type is_h_dim_4h_transposed: ``bool``
   :param weight_layout: Weight tensor layout. Default: QKVWeightLayout.CONTIGUOUS.
   :type weight_layout: ``QKVWeightLayout``
   :param transposed_in: Whether the input tensor is in transposed layout [B, H, S]. Default: False.
   :type transposed_in: ``bool``
   :param qk_norm_pre_rope: QK-norm configuration to apply before RoPE rotation.
   :type qk_norm_pre_rope: ``QKNormConfig``, optional
   :param qk_norm_post_rope: QK-norm configuration to apply after RoPE rotation.
   :type qk_norm_post_rope: ``QKNormConfig``, optional
   :param qk_norm_pre_rope_q_gamma: Gamma weights for pre-RoPE Q normalization.
   :type qk_norm_pre_rope_q_gamma: ``nl.ndarray``, optional
   :param qk_norm_pre_rope_k_gamma: Gamma weights for pre-RoPE K normalization.
   :type qk_norm_pre_rope_k_gamma: ``nl.ndarray``, optional
   :param qk_norm_post_rope_q_gamma: Gamma weights for post-RoPE Q normalization.
   :type qk_norm_post_rope_q_gamma: ``nl.ndarray``, optional
   :param qk_norm_post_rope_k_gamma: Gamma weights for post-RoPE K normalization.
   :type qk_norm_post_rope_k_gamma: ``nl.ndarray``, optional
   :param qk_norm_pre_rope_q_beta: Beta weights for pre-RoPE Q normalization.
   :type qk_norm_pre_rope_q_beta: ``nl.ndarray``, optional
   :param qk_norm_pre_rope_k_beta: Beta weights for pre-RoPE K normalization.
   :type qk_norm_pre_rope_k_beta: ``nl.ndarray``, optional
   :param qk_norm_post_rope_q_beta: Beta weights for post-RoPE Q normalization.
   :type qk_norm_post_rope_q_beta: ``nl.ndarray``, optional
   :param qk_norm_post_rope_k_beta: Beta weights for post-RoPE K normalization.
   :type qk_norm_post_rope_k_beta: ``nl.ndarray``, optional
   :param strided_input_config: Configuration for strided input access patterns.
   :type strided_input_config: ``StridedInputConfig``, optional
   :param output_hbm: Pre-allocated output tensor in HBM. If provided, the kernel writes output directly to this tensor.

   :param q_squared_sum_out: Optional pre-allocated output receiving the per-token sum of squares of the Q projection (e.g. for QK-norm statistics).

   :param k_squared_sum_out: Optional pre-allocated output receiving the per-token sum of squares of the K projection.

   :param v_squared_sum_out: Optional pre-allocated output receiving the per-token sum of squares of the V projection.
   :type output_hbm: ``nl.ndarray``, optional
   :param lora_q_A: LoRA A for the Q projection, shape [num_slots, H, rank]. By convention slot 0 holds zeros for no adapter (not enforced).
   :type lora_q_A: ``nl.NkiTensor``
   :param lora_k_A: LoRA A for the K projection, shape [num_slots, H, rank]. Defaults to lora_q_A when omitted.
   :type lora_k_A: ``nl.NkiTensor``
   :param lora_v_A: LoRA A for the V projection, shape [num_slots, H, rank]. Defaults to lora_q_A when omitted.
   :type lora_v_A: ``nl.NkiTensor``
   :param lora_qkv_B: Fused LoRA B for Q/K/V, shape [num_slots, rank, fused_qkv_dim]. Required when lora_q_A is provided, QKV then adds the adapter delta X @ {q,k,v}_A[a] @ qkv_B[a] (two low-rank matmuls, never the merged A@B), where X is the normalized input. On the qkv_cte path all tokens use adapter_ids[0] (a prefill batch is one request); on the qkv_tkg path each token uses its own adapter. See qkv_cte and qkv_tkg for the configurations each path supports with LoRA.
   :type lora_qkv_B: ``nl.NkiTensor``
   :param adapter_ids: Adapter slot id per token, shape [tokens, 1] (qkv_tkg requires tokens == B*S), int32 expected. qkv_cte reads only adapter_ids[0]. The id selects the slot index.
   :type adapter_ids: ``nl.NkiTensor``
   :param head_split_kv_cache: Store the block K and V caches head-major as [num_blocks, num_kv_heads, block_size, d_head] instead of [num_blocks, block_size, kv_dim]. qkv_cte only. Requires use_block_kv; mutually exclusive with fp8_packed and transpose_k_cache.
   :type head_split_kv_cache: ``bool``
   :return: QKV projection output tensor with shape determined by output_layout.
   :rtype: ``nl.ndarray``

   **Raises**:

   * **ValueError** – Raised when contract dimension mismatch occurs between ``input`` and ``fused_qkv_weights``.
   * **AssertionError** – Raised when required parameters for fused operations are missing or have incorrect shapes.

Implementation Details
-----------------------

The kernel implementation includes several key optimizations:

1. **Automatic Implementation Selection**: The kernel automatically selects between TKG (Token Generation) and CTE (Context Encoding) implementations based on sequence length. Some features like RoPE fusion and loading input with DMA transpose are only available in CTE mode. TKG mode only supports automatic allocation at the moment.

2. **Fused Operations Support**: 
   
   - **Residual Addition**: Fuses ``input`` + ``mlp_prev`` + ``attention_prev``
   - **Normalization**: Supports RMSNorm, LayerNorm, and ``RMS_NORM_SKIP_GAMMA``
   - **Bias Addition**: Adds bias to QKV projection output
   - **RoPE Fusion**: Applies Rotary Position Embedding to Query and Key heads
   - **FP8 KV Cache Quantization**: Quantizes K and V outputs directly into the KV cache, avoiding a separate quantization step. Enabled when ``k_scale`` and ``v_scale`` are provided. Only supported with BSD output layout.
   - **Block KV Cache**: Supports block-based KV cache layout with indirect addressing via ``slot_mapping`` for variable-length sequences.

3. **Flexible Output Layouts**: Supports BSD (``[B, S, I]``) and NBSd (``[num_heads, B, S, d_head]``) output tensor layouts.

4. **Memory Management**: 
   
   - Optional SBUF manager for controlled memory allocation
   - DMA transpose optimization for weight loading

5. **Hardware Compatibility**: Supports bf16, fp16, and fp32 data types (fp32 inputs are internally converted to bf16).

6. **Constraints**: 
   
   - H must be ≤ 24576 and divisible by 128
   - I must be ≤ 4096
   - For NBSd output: d_head must equal 128
   - FP8 KV cache quantization requires BSD output layout
   - Block KV cache requires ``block_size`` and ``slot_mapping``

