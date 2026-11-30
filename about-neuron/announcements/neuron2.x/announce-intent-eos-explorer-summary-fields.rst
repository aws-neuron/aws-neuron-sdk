.. post:: November 17, 2026
    :language: en
    :tags: announce-intent-eos-explorer-summary-fields

.. _announce-intent-eos-explorer-summary-fields:

Announcing end of support for deprecated Neuron Explorer Summary fields in a future release
-------------------------------------------------------------------------------------------

.. meta::
   :description: Neuron Explorer in Neuron 2.34 deprecates several Summary Parquet fields, which a future release removes.
   :keywords: Neuron Explorer, Parquet, Summary table, deprecation, MBU, HBU, mbu_estimated_percent, Neuron 2.34
   :date-modified: 2026-11-17

In :ref:`Neuron Release 2.34.0 <whats-new-2026-11-30-v2_34>`, Neuron Explorer deprecates the following fields of the ``Summary`` Parquet table. A
future Neuron release removes them. Update tools that read these fields.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Deprecated field
     - Use instead
   * - ``mbu_estimated_percent``
     - ``hbm_mbu_estimated_percent``, which holds the same value, or ``dma_mbu_estimated_percent``
       for the DMA engines
   * - ``hbm_read_bytes`` and ``hbm_write_bytes``
     - ``instruction_hbm_read_bytes`` and ``instruction_hbm_write_bytes``, which hold the same
       values, or the more accurate ``packet_hbm_read_bytes`` and ``packet_hbm_write_bytes``
   * - ``dma_transfer_average_bytes``, ``dma_transfer_time``, ``dma_transfer_count``, and
       ``dma_transfer_total_bytes``
     - ``dma_active_time`` for the time that the DMA engines were busy. For the total bytes
       moved, the sum of ``static_dma_size``, ``software_dynamic_dma_size``, and
       ``hardware_dynamic_dma_size``. For individual packet sizes, the ``DmaPacket`` table. The
       deprecated fields do not cover all DMA traffic, and they are 0 in many profiles.

In Neuron 2.34, the metric that Neuron Explorer previously reported as MBU is now called HBU
(Hardware Bandwidth Utilization), and MBU (Model Bandwidth Utilization) counts only model
traffic. For details, see :ref:`dev-tools-2-34-0-rn` and :ref:`neuron-explorer-profile-schema-reference`.
