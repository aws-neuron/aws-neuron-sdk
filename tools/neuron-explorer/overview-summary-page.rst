.. meta::
    :description: Learn how to use the Neuron Explorer Summary Viewer to quickly identify performance issues, view key metrics, and get actionable optimization recommendations for your profiles.
    :date-modified: 11/18/2026

Summary Viewer
================

The Neuron Explorer Summary Viewer provides a streamlined view of your profile's most critical performance insights, enabling quick identification of issues and optimization opportunities without navigating through detailed data.

.. image:: /tools/images/explorer-summary-page.png

Benefits
--------

Both new and experienced users benefit from this streamlined view of profiling data.

* Identify performance issues quickly
* Understand your profile's most critical metrics at a glance
* Get actionable recommendations for optimization

How to use
-------------

1. **Open your profile** - The Summary Viewer is accessible via the Profile Manager or Neuron Explorer UI.
2. **Examine key metrics** - Review the metrics and graphs to understand your profile's performance characteristics.
3. **Review recommendations** - Start with the **Performance Insights & Recommendations** section. This section highlights the most important performance issues.
4. **Select specific time regions** - Use the "Region Selection" menu to view specific timeslices corresponding to network layers. This helps you drill down into specific sections of your profile. You can generate custom time regions using the "Add Region" button.
5. **Take action** - Apply the recommended optimizations to your model or workload.

Understanding region-level insights
-----------------------------------

When you work with profiles from entire networks or network subgraphs, different regions will have different performance characteristics. The landing page enables performance analysis on a per-layer basis and provides:

* Layer-specific recommendations
* Time-range indication of where problems occur
* More accurate insights for complex profiles

Use the 'Region Selection' menu to navigate between different layers and view their individual performance data.

What the landing page displays
------------------------------

Performance Insights and Recommendations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This section shows 2-4 recommendations to help you improve performance. The profiler analyzes your data and identifies the most important issues to address. The profiler prioritizes recommendations by criticality and shows you the most critical ones first.

Example recommendations
^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Condition
     - Root Cause
     - Recommended Action
   * - Low Model FLOPS relative to Active FLOPS (< 50%)
     - Tensor engine is active but not performing useful matrix operations
     - Ensure instructions use the entire tensor engine and are pipelined correctly
   * - NKI instruction coverage < 50% on tensor, vector, or scalar engine
     - Compiler-generated instructions dominate the engine
     - Write NKI kernel code for the network operations present in that profile section
   * - Active FLOPS throttling detected
     - FLOPS lost due to throttling during active tensor engine periods
     - Investigate the root cause of throttling to recover tensor engine utilization
   * - Transpose FLOPS > 10% of total hardware FLOPS
     - Excessive data movement within the tensor engine
     - Improve memory layout to reduce transpose operations
   * - Collective operation outliers detected
     - Significantly underperforming collective operations relative to their group median
     - Check for overlapping instructions that might be causing delays
   * - Spill reload bytes > 25% of total HBM reads
     - Excessive spill/reload operations consuming memory bandwidth
     - Check for data dependencies causing excessive spill/reload operations

Key Metrics
~~~~~~~~~~~

This section displays tables and graphs that summarize your profile's performance metrics.

.. note::

   With a few exceptions, metric names ending in ``_percent`` are stored as **fractions between 0 and 1**, where ``1.0`` means 100%.
   The Summary Viewer multiplies them by 100 for display, but ``neuron-explorer view --output-format summary-json``,
   ``--output-format summary-text`` and the ``Summary`` Parquet table report the fraction: an
   ``mfu_estimated_percent`` of ``0.378`` is 37.8%. For each metric's definition, unit and range, see the
   :ref:`Profile Parquet Schema Reference <neuron-explorer-profile-schema-reference>`, which labels each
   exception and also covers the ``summary-json`` output.

Compute Performance Statistics
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* **Total Runtime** - Elapsed time in the selected device timeline region (region end minus start), in seconds. For a full timeline that begins at zero, it normally has the same value as the backend Summary-table ``total_time`` field because both use the same duration rule. The card calculates its own value and changes with the selection. For the field definition and a comparison with system-level time metrics, see :ref:`neuron-explorer-time-metrics`.
* **mm_arithmetic_intensity** - The ratio of regular Matrix Multiplication (MATMUL) Floating Point Operations (FLOPs) to total Dynamic Random Access Memory (DRAM) transfer size. This metric helps you determine if your workload is memory-bound or compute-bound.
* **hfu_estimated_percent** - Hardware FLOPs Utilization reflects the Tensor Engine utilization calculated from all Tensor Engine instructions.
* **mfu_estimated_percent** - Model FLOPs Utilization reflects the Tensor Engine utilization for useful compute (matrix multiplications from your model definition).

.. _neuron-explorer-summary-bandwidth-utilization:

Bandwidth Utilization
^^^^^^^^^^^^^^^^^^^^^

This card shows how the bandwidth of the two resources that limit data movement was used: one HBM stack, and the DMA engines of the logical NeuronCore. For each resource it reports two metrics, matching the HFU and MFU split for compute:

* **HBU (Hardware Bandwidth Utilization)** counts every byte the DMA engines move.
* **MBU (Model Bandwidth Utilization)** counts only the traffic the model needs. The HBM stack value leaves out overhead such as spill saves and reloads, repeated loads of the same inputs and weights, instruction fetches, collective transfers, and DMA descriptor reads. The DMA engine value leaves out only spill saves and reloads.

Compare HBU and MBU to tell whether high bandwidth utilization comes from useful model work or from overhead. Compare the HBM stack values with the DMA engine values to find the limiting resource: whichever is closer to 100% is the one limiting data movement. At LNC=1, one physical NeuronCore's DMA engines can move less than an HBM stack serves, so the HBM stack values can stay low even when the DMA engines are saturated. Use the DMA engine values to see how close the NeuronCore is to its data movement limit. High MBU with low MFU suggests a memory-bound workload, and low MBU with high MFU suggests a compute-bound one.

.. note::

   Before Neuron 2.34, MBU stood for Memory Bandwidth Utilization and counted all HBM traffic. That metric is now called HBU, and its calculation changed: it now uses the bytes the DMA packets report and includes instruction fetch, collective, and DMA descriptor traffic. If your scripts or dashboards read MBU from the ``Summary`` Parquet table, read ``hbm_hbu_estimated_percent`` for the closest equivalent. To reproduce the value reported before Neuron 2.34, compute (``instruction_hbm_read_bytes`` + ``instruction_hbm_write_bytes``) / ``total_time`` / ``hbm_ddr_bandwidth``, using ``hbm_ddr_bandwidth`` from the ``Architecture`` table. See the :ref:`Neuron Developer Tools release notes <dev-tools_rn>`.

The card shows the following metrics, with the HBM stack values on the left and the DMA engine values on the right:

* **Total HBM Bytes Available** - The bytes one HBM stack could serve in the selected region (``hbm_ddr_bandwidth`` × the region's duration). This value is the same for LNC=1 and LNC=2. The HBM stack utilization values divide by it.
* **Total DMA Bytes Available** - The bytes the logical NeuronCore's DMA engines could move in the selected region (``dma_ddr_bandwidth`` × ``num_physical_cores`` × the region's duration). The DMA engine utilization values divide by it.
* **HBM Hardware Bandwidth Utilization** (``hbm_hbu_estimated_percent``) - The share of one HBM stack's bandwidth used by every byte the DMA engines read from or wrote to HBM, including spill traffic and DMA descriptor reads. A read and a write each count, so a transfer from HBM to HBM counts twice. The value is capped at 100%: a collective transfer records its size but not which memory it read or wrote, so both ends of each collective transfer count, and the total can exceed what one HBM stack moves in the region.
* **DMA Hardware Bandwidth Utilization** (``dma_hbu_estimated_percent``) - The share of the DMA engines' bandwidth used, counting each byte they moved once, whatever its source and destination. It includes collective and State Buffer to State Buffer transfers and excludes host-device DMAs. In practice it stays somewhat below 100%.
* **HBM Model Bandwidth Utilization** (``hbm_mbu_estimated_percent``) - Like HBM Hardware Bandwidth Utilization, but counting only the HBM traffic the model needs. It leaves out spill saves and reloads, traffic to the temp buffers of the other physical NeuronCore in the logical NeuronCore, repeated loads of inputs and weights that the same function call already loaded, instruction fetches, this NeuronCore's collective transfers, and DMA descriptor reads.
* **DMA Model Bandwidth Utilization** (``dma_mbu_estimated_percent``) - Like DMA Hardware Bandwidth Utilization, but leaving out spill saves and reloads.

The Summary Viewer computes these values from the DMA packets in the selected region, so they change with the selection. It uses each packet's ``contribution_type`` in the ``DmaPacket`` table to tell model traffic from overhead in the HBM stack values. For the **All** region, the HBM stack values and the HBM stack doughnut show the values stored in the ``Summary`` Parquet table instead, so they match ``hbm_hbu_estimated_percent`` and ``hbm_mbu_estimated_percent``. The DMA engine values are always computed from the DMA packets in the region. For field definitions, see the :ref:`Profile Parquet Schema Reference <neuron-explorer-profile-schema-reference>`.

Above the metrics, two doughnut charts break down each resource's bandwidth. Hover over a slice to see its bytes.

**HBM stack** shows how the HBM bandwidth available in the region was used:

* **Model** - Traffic the model needs. This slice alone is HBM Model Bandwidth Utilization.
* **Spill** - The compiler saving intermediate tensors to HBM and loading them back when they don't fit in the State Buffer.
* **Remote Temp Buffer** - Traffic to the temp buffers of the other physical NeuronCore in the logical NeuronCore.
* **Repeated Load** - Inputs and weights read again after the same function call already loaded them.
* **Instruction Fetch** - The engines reading their instructions.
* **Collectives** - This NeuronCore's transfers for collective operations.
* **Descriptor Fetch** - The DMA engines reading their DMA descriptors.
* **Unused** - The rest of Total HBM Bytes Available.

All the used slices together are HBM Hardware Bandwidth Utilization. When that value is capped at 100%, the Model slice keeps its size and the other used slices shrink to fill the rest of the chart.

**DMA engines** shows the bytes the DMA engines moved:

* **Model Traffic** - All DMA traffic except spill traffic. This slice alone is DMA Model Bandwidth Utilization.
* **SBUF Spill Reload** - Bytes reloaded from HBM because of State Buffer spills.
* **SBUF Spill Save** - Bytes saved to HBM because of State Buffer spills.
* **Unused** - The rest of Total DMA Bytes Available.

Model Traffic and the two spill slices together are DMA Hardware Bandwidth Utilization.

.. note::

   For profiles processed with a Neuron Explorer version earlier than Neuron 2.34, the HBM stack doughnut shows a single **HBM Traffic** slice for the **All** region and no breakdown for other regions. To see the full breakdown, process the profile again with the current version.

FLOPs Utilization
^^^^^^^^^^^^^^^^^

For each compute engine (tensor, vector, scalar, gpsimd), displays how well utilized the engine is. You can view all cores simultaneously or select a specific Neuron Core from the dropdown.

Tensor Engine
"""""""""""""

The Tensor engine has a detailed breakdown of how the FLOPs are being used:

* **model_flops**: The percentage of tensor flops spent performing useful matrix operations, contributing to model progress
* **transpose_flops**: The percentage of tensor flops spent performing transpose operations / data movement
* **active_flops** - Percentage of tensor flops that correspond to the active_time of the tensor engine, but where the engine was not effectively utilized.
* **throttled_flops (active and inactive)** - Percentage of FLOPs wasted due to throttling, either during active or inactive tensor engine periods.

There are a few key things to look for in this graph:

1. **model_flops relative to active_flops**. Large differences could indicate that the tensor engine is being poorly utilized with small tensor sizes, or that operations are not being pipelined effectively.
2. **model_flops relative to transpose_flops**. It is desired to have little-to-no ``transpose_flops`` consuming tensor engine utilization. Ideally the ``model_flops`` amount is much larger than the amount of transposes.
3. **active_throttled_flops**: FLOPs lost due to throttling during active periods is undesirable. It is worth identifying the root cause for the throttling if there is indication of this happening.

.. _neuron-explorer-understanding-throttling:

Understanding throttling
""""""""""""""""""""""""

The ``throttled_flops`` portion of the chart, along with the **Active FLOPS Throttling Detected** insight and the device timeline's **Throttling** track, all report the same underlying hardware behavior. This section explains what throttling is, how to read the percentages, and how to reduce it.

**What throttling is and why it occurs**

Throttling is the hardware temporarily limiting how much of the Tensor Engine you can use in order to stay within its power, current, and thermal safety limits. When a limit is approached, the hardware caps the engine's max utilization for a short window, then releases it once conditions allow. Common causes on Trainium and Inferentia are:

* **Peak / delta current (dI/dt)** - rapid current swings when the Tensor Engine ramps up quickly from low utilization. To smooth these swings, the hardware limits the maximum Tensor Engine utilization. This has the largest practical impact on Tensor Engine performance for bursty workloads. On Trn2 and Trn3 the Tensor Engine starts at roughly **50% utilization** of maximum utilization and ramps to full over about the first **~3 microseconds on Trn2** (**~1.6 microseconds on Trn3**) after work begins. If utilization drops below 50% over any such window (~3 microseconds on Trn2, ~1.6 microseconds on Trn3) — for example during an idle gap — the limit re-engages, so the next burst again runs at roughly 50% of maximum Tensor Engine utilization until it ramps back up. Keeping the Tensor Engine at or above 50% utilization avoids this penalty.
* **Thermal design power (TDP) driven limits** - sustained power and thermal pressure that push the chip toward its thermal design power budget.

Neuron Explorer reports throttling as a **hardware utilization limit** reported by the hardware. It tells you *how much* the engine was limited and *when*.

**How to interpret "x% throttling" in a profile**

Internally the hardware reports a *utilization limit* between 0 and 1 (a value of 1.0 means no throttling). The throttling percentage is the inverse of that limit:

   ``throttling % = 1 − utilization_limit``

You will see throttling expressed a few different ways in the Summary Viewer and Device Trace Viewer:

* **Active Throttled %** (FLOPs Utilization chart, Tensor Engine) - the percentage of the Tensor Engine's peak FLOPs (its BF16-adjusted hardware maximum) that throttling made unavailable *while the engine was actively trying to compute*. This is the throttling that costs you real work, and it drives the **Active FLOPS Throttling Detected** insight.
* **Unused Throttled %** (FLOPs Utilization chart, Tensor Engine) - the percentage of peak FLOPs that throttling made unavailable *while the engine was idle anyway*. Because no useful work was happening in those windows, it has little to no performance impact; it is shown only to complete the utilization picture and to make clear that throttling can also occur outside active-compute windows.
* **average_utilization_limit_percent** (Current Selection Summary) - the time-weighted average utilization limit over the selected time range. 1.0 (100%) means no throttling was active; lower values mean the hardware was limited for part of the selection.
* **Throttling track** (Device Trace Viewer timeline) - a step line showing the instantaneous hardware utilization limit over time, so you can locate exactly when throttling occurred. See :doc:`overview-device-profiles`.

When judging impact, focus on **Active Throttled %**. A large Unused Throttled % with a near-zero Active Throttled % generally does not need action.

**Performance impact and mitigation**

Active throttling directly lowers Tensor Engine utilization, which shows up as reduced MFU/HFU. To reduce it:

* **Keep the Tensor Engine busy.** Avoid frequent dips below 50% utilization on the Tensor Engine. On Trn2 and Trn3, keeping the engine at or above 50% utilization prevents the dI/dt ramp penalty described above.
* **Improve pipelining and overlap.** Overlap DMA/data movement with compute so the engine does not stall waiting for inputs, keeping utilization above the dI/dt re-engagement threshold.
* **Reduce sustained power and thermal pressure.** If throttling correlates with long, dense high-power regions rather than post-idle bursts, the cause is more likely a TDP-driven limit. Consider spreading heavy compute rather than running at sustained peak.

See the :ref:`throttling glossary entries <neuron-explorer-throttling-glossary>` for definitions of the underlying terms, and the :ref:`troubleshooting guide <neuron-explorer-troubleshooting>` for a symptom-based checklist.

Other Engines (Scalar, Vector, GpSimd)
"""""""""""""""""""""""""""""""""""""""

These engines do not yet have detailed FLOP utilization breakdowns, they only show the active period of operation for the engine.

* **active_flops** - Percentage of FLOPs when the engine processes at least one instruction (excluding semaphore waits).

NKI Engine Statistics
^^^^^^^^^^^^^^^^^^^^^

This chart shows the instruction count breakdown between NKI-generated instructions and compiler-generated instructions for each compute engine (tensor, vector, scalar). The stacked bar chart helps you understand how much of your workload is running NKI kernel code versus compiler-generated code.

Hovering over a bar displays a detailed breakdown of instruction counts by opcode for that engine and source type.

When NKI instruction coverage is below 50% for a given engine, the Summary Viewer generates a recommendation to write NKI kernel code for the network operations in that profile section.

DMA Utilization
^^^^^^^^^^^^^^^

This chart shows how the DMA engines are being utilized, displayed as a percentage of the total available bandwidth. Two dropdown menus control the chart's aggregation:

* **Outer aggregation** - Choose between viewing data per DMA engine ("All Engines") or per Neuron Core ("Neuron Cores").
* **Inner aggregation** - Choose between grouping by data type or source type:

  * **Data Type** groups transfers into Instruction, IO, Weights, and Dynamic categories.
  * **Source Type** groups transfers into Static (compiler-generated), Software Dynamic (GpSimd-generated), and Hardware Dynamic (DGE hardware-generated) categories.

Each category shows two bar segments: a solid bar representing bandwidth utilization and a striped bar representing active time utilization beyond the bandwidth portion. This helps distinguish between time spent transferring data and time the DMA engine is active but not fully utilizing bandwidth.

Collective Operations Duration
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Displays the duration of each collective operation in the profile, grouped by operation type and size. Two visualization modes are available via a dropdown:

* **Scatter** - Shows individual operation durations as scatter points, with each operation type on a separate row. Hovering over a point displays detailed information including algorithm, operation, duration, start/end timestamps, element count, input/output sizes, and trigger engine. Clicking a point pins the tooltip for easy text selection.
* **Box Plot** - Shows the statistical distribution (min, Q1, median, mean, Q3, max, variance, count) of operation durations per operation type. This is useful for quickly identifying the spread and central tendency of each operation group.

Both modes are useful for identifying outliers in collective runtime, which can be used to investigate specific sections of the profile more deeply. It is possible to filter out datasets by clicking on the datasets in the legend of the graph.

System Information
^^^^^^^^^^^^^^^^^^

Displays metadata about the system and software versions used during profiling:

* Instance Type
* Compiler Version
* Explorer Version
* Driver Version
* Runtime Version
* Collectives Version
* NKI Version

System Profile Summary
======================

When a system profile is loaded, the Summary Viewer automatically switches to the System Profile Summary view. System profiles capture data across multiple devices, processes, and instances, providing a holistic view of distributed workload performance.

Overview
--------

The System Profile Summary provides:

* A high-level overview of the entire system's profiling session
* HBM memory usage trends across logical NeuronCores
* A detailed table of all device profiles with key performance metrics
* The ability to drill down into individual device profiles for detailed analysis

System Overview Card
--------------------

Displays aggregate information about the profiling session:

* **Instances** - Number of unique instances captured in the profile
* **Processes** - Number of unique processes captured
* **System Profile Time** - Elapsed span across system trace events, CPU-utilization samples, host-memory samples, and framework events. The UI computes ``last_ts_ns - first_ts_ns`` from system profile metadata; the current backend stores ``first_ts_ns`` as zero and ``last_ts_ns`` as the elapsed span.
* **Total Device Runtime** - Sum of ``duration_ns`` from all ``nc_exec_running`` system profile events. Each event's duration is computed as the end timestamp minus start timestamp (after device-clock-to-CPU-clock alignment). This is an additive sum — overlapping executions on different NeuronCores are each counted independently.
* **Total Device Profiles** - Number of individual device profiles in the system profile

.. tip::

   System Profile Time and Total Device Runtime measure different things:
   System Profile Time is a single span (last minus first timestamp), while
   Total Device Runtime is an additive sum of individual event durations.
   For detailed definitions, see :ref:`neuron-explorer-time-metrics`.

HBM Memory Usage Chart
-----------------------

A line chart showing HBM memory usage over time. When per-NeuronCore data is available, the chart displays a separate line for each logical NeuronCore (HBM index), color-coded for easy identification. When only aggregate data is available, a single filled area chart shows total HBM usage.

The x-axis shows time (in the profiling session's time domain) and the y-axis shows memory usage in bytes. Hovering over the chart displays the exact timestamp and memory usage for each NeuronCore.

Device Profiles Table
---------------------

A table listing all device profiles captured in the system profile. The table supports:

* **Process filtering** - Use the dropdown to filter profiles by process ID, or select "All Processes" to view everything.
* **Expandable rows** - Click the expand arrow on any row to see additional per-profile metrics including tensor/vector/scalar engine active time percentages, DMA active time, and HBM read/write bytes.
* **Column tooltips** - Hover over column headers to see descriptions of each metric from the profile schema.

Table columns:

* **Profile Name** - Clickable link that navigates to the detailed device profile view
* **LNC** - Logical NeuronCore ID
* **Neuron Cores** - Number of physical NeuronCores used by this profile
* **Total Duration** - Total on-device execution time for this profile's events
* **Calls** - Number of execution events for this profile
* **Duration** - Total profiled time for this device profile
* **MFU** - Model FLOPs Utilization
* **HFU** - Hardware FLOPs Utilization
* **HBU** - Hardware Bandwidth Utilization against one HBM stack (``hbm_hbu_estimated_percent``)
* **MBU** - Model Bandwidth Utilization against one HBM stack (``hbm_mbu_estimated_percent``). Shows ``-`` for profiles processed with a Neuron Explorer version earlier than Neuron 2.34, which don't store Model Bandwidth Utilization.
* **CC Active** - Collective communication active time percentage

Device Profile Detail View
--------------------------

Clicking a device profile name in the table navigates to a detail view that embeds the standard Summary Viewer for that specific device profile. This provides the full set of per-device metrics, charts, and recommendations described in the sections above.

A "Back to System Overview" button at the top returns you to the system-level summary.
