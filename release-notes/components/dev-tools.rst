.. meta::
    :description: Complete release notes for the Neuron Developer Tools component across all AWS Neuron SDK versions.
    :keywords: neuron tools, developer tools, profiler, release notes, neuron explorer, aws neuron sdk
    :date-modified: 2026-11-16

.. _dev-tools_rn:

Component Release Notes for Neuron Developer Tools
==================================================

The release notes for the Neuron Developer Tools. Read them for the details about the changes, improvements, and bug fixes for all release versions of the AWS Neuron SDK.


.. _dev-tools-2-34-0-rn:

Neuron Developer Tools & Neuron Explorer (Neuron 2.34.0 Release)
----------------------------------------------------------------

Date of Release: 11/30/2026

Improvements
~~~~~~~~~~~~

* Introduced the Unified Trace Viewer as a Developer Preview. It shows system, device, and hierarchy events on one clock-synchronized timeline, so you can trace a performance gap from the framework down to the hardware. Use it in place of the System Trace Viewer or Device Trace Viewer, or open a system profile with its linked device profiles to see both together. See :doc:`/tools/neuron-explorer/overview-unified-trace-viewer`.
* Introduced the Dependency Chain Viewer for device events, showing the full dependency chain of a selected instruction, across multiple levels of predecessors and successors, so you can trace a stall to its source without expanding one level at a time. You can also navigate the chain from the keyboard: use the arrow keys or :kbd:`H`, :kbd:`J`, :kbd:`K`, and :kbd:`L` to move between instructions, :kbd:`Space` to show details, and :kbd:`Enter` to append the selected instruction to the chain. See :ref:`neuron-explorer-dependency-chain-viewer`.
* Added Hierarchy Viewer support for the ``nn.Module`` calls and ``record_function`` ranges that launched each device execution in PyTorch device profiles (eager and ``torch.compile``), so you can tell apart repeated calls of the same kernel from different modules. The same calls appear in the Operator Table and in the **Hierarchy** field of the instruction hover. Profile with ``with_stack=True`` or add ``record_function`` ranges, and upload the whole profiling session. See :ref:`neuron-explorer-hierarchy-calling-modules`.
* Added NKI kernel call nodes to the Hierarchy Viewer. Each NKI kernel call appears under the framework operator that contains it. Right-click a kernel call to highlight its instructions in the Device Trace Viewer. The nodes appear only when the model is compiled with ``NKI_DEBUG_INFO=True``. See :ref:`neuron-explorer-hierarchy-nki-kernel-calls`.
* Added ability to link between Hierarchy Viewer and Device Trace events in both directions. Right-click one or more operators in the Hierarchy Viewer to highlight their instructions, and the Device Trace Viewer scrolls to the first one. Click an instruction in the Device Trace Viewer to highlight the operators that contain it. See :ref:`neuron-explorer-hierarchy-nki-kernel-calls`.
* Added support for opening multiple copies of a widget and arranging widgets across multiple layout pages. Saved layouts now preserve every page and widget copy. See :ref:`neuron-explorer-layout-pages`.
* Added widget groups, which control which widgets respond to each other's clicks, selections, and hovers, so you can run independent analyses side by side in one workspace. Each widget's group is shown as a color on its tab and is preserved in saved layouts. See :ref:`neuron-explorer-widget-groups`.
* Added highlight dependencies in trace view (Device or Unified) for DMA transfers and related semaphore updates. Click a DMA transfer to highlight its semaphore updates on the **Semaphore** track, or click a semaphore update to highlight the transfer that produced it. Dynamic (DGE) transfers are linked when the profile is captured with ``--enable-dge-notifs``. See :ref:`neuron-explorer-dma-dependencies`.
* Added Vector Engine utilization metrics. The Device Trace Viewer and Unified Trace Viewer now show **Vector Throughput Utilization** and **Vector Partition Dimension** tracks, and the Summary page reports Vector Throughput Utilization. Use them to spot when the Vector Engine is busy but doing little work per cycle, for example on an operation that uses fewer than 128 partitions. The data is in the ``VectorEngineWork`` Parquet table. See :ref:`neuron-explorer-utv-device-tracks` and :doc:`/tools/neuron-explorer/profile-schema-reference`.
* Added HBU (Hardware Bandwidth Utilization) and changed how MBU (Model Bandwidth Utilization) is calculated, matching the MFU and HFU split for compute. HBU counts all DMA traffic to and from HBM. MBU now counts only the traffic the model needs. It excludes overhead such as spill saves and reloads, repeated loads of the same inputs and weights, instruction fetches, collective transfers, and DMA descriptor reads. Per-DMA-engine MBU excludes only spill traffic. Compare HBU and MBU to tell whether high bandwidth utilization comes from model work or overhead. See :doc:`/tools/neuron-explorer/profile-schema-reference`.
* Added HBU and MBU on the Summary page measured against two limits, shown side by side: the bandwidth of one HBM stack and the bandwidth of the DMA engines. The value closer to 100% shows which resource limits data movement. This matters most at LNC=1, where one NeuronCore's DMA engines can't reach a full HBM stack's bandwidth, so the HBM-stack value can stay low even when the DMA engines are saturated. See :doc:`/tools/neuron-explorer/profile-schema-reference`.
* Added detection of SBUF port contention between the Vector and GpSimd engines. When a Vector instruction and a GpSimd instruction use a shared SBUF read or write port at the same time, the instruction hover flags both. An ``SBUF_READ_PORT_CONTENTION`` or ``SBUF_WRITE_PORT_CONTENTION`` dependency links the two, so you can see when one engine slowed the other. See :doc:`/tools/neuron-explorer/profile-schema-reference`.
* Added view history to all trace viewers, so you can return to an earlier view after zooming in without navigating back manually. Press :kbd:`Z` to go to the previous view and :kbd:`Shift+Z` to go to the next one, or click **View history** in the timeline toolbar to choose from your last five views. See :ref:`neuron-explorer-view-history`.
* Added the option to choose which fields appear in timeline hover tooltips. Open **Settings** > **Hover Options** and select the fields to show for instruction, DMA, and system event tooltips. See :ref:`neuron-explorer-hover-options`.
* Added explanations and tooltips for each system track name, for example what a PyTorch stream or an XU is and why events are split across tracks. In the System Trace Viewer, hover over or click a track name. In the Unified Trace Viewer, click the info icon next to the track name. See :doc:`/tools/neuron-explorer/overview-unified-trace-viewer`.
* ``neuron-ls`` adds a structured JSON output that you select with ``--output-format json``. The output has an ``instance_info`` object (instance type, instance ID, logical NeuronCore configuration, and UltraServer details) and a ``devices`` array. See :ref:`neuron-ls-ug`.

Behavioral Changes
~~~~~~~~~~~~~~~~~~

* Instruction and DMA hover tooltips now show a shorter default set of fields. Fields such as PC, Compiler PC, Hierarchy, and PyTorch Source are hidden by default. To show them again, open **Settings** > **Hover Options** and choose **Select all**. See :ref:`neuron-explorer-hover-options`.
* Removed the **Dependencies** tab from Event Details. Use the Dependency Chain Viewer, which now shows an instruction's full chain of predecessors and successors. See :ref:`neuron-explorer-dependency-chain-viewer`.
* Per-layer (framework node) MFU and HFU values change in this release. On LNC=2 profiles they are about half of their previous values, and for non-BF16 matmuls they now scale with the data type's throughput. See the Bug Fixes section.

Breaking Changes
~~~~~~~~~~~~~~~~

* MBU, reported in the ``mbu_estimated_percent`` field of the ``Summary`` table, now means Model Bandwidth Utilization and counts only model traffic. The metric previously reported as MBU is now called HBU (Hardware Bandwidth Utilization), and its calculation changed: it now uses the bytes the DMA packets report and includes instruction fetch, collective, and DMA descriptor traffic. If your scripts or dashboards read MBU from the Parquet output, read ``hbm_hbu_estimated_percent`` in the ``Summary`` table for the closest equivalent. To reproduce the previous value, compute (``instruction_hbm_read_bytes`` + ``instruction_hbm_write_bytes``) / ``total_time`` / ``hbm_ddr_bandwidth``, using ``hbm_ddr_bandwidth`` from the ``Architecture`` table. See :doc:`/tools/neuron-explorer/profile-schema-reference`.
* In the Parquet output, ``SemaphoreUpdate.id`` is now an ``int64`` row ID, and the semaphore name moved to the new ``semaphore`` column. Update tools that read the semaphore name from ``id``. Profiles processed with earlier versions still open in the Neuron Explorer UI.
* Removed NKI loop iteration variables and the ``KernelIterationVariables`` Parquet table, together with Neuron Explorer support for the deprecated NKI parser frontend, which NKI removes in this release.
* Removed or replaced the following Parquet columns: ``Instruction.tensor_elements`` and ``Instruction.tensor_elements_transpose``; the per-interval element counts ``element_count_per_interval`` and ``transpose_element_count_per_interval`` in the hierarchy tables; and ``DmaPacket.seq_id``, replaced by the ``sequencer`` column, which names the timeline track of the sequencer that issued the DMA. For the complete list of schema changes in this release, see :doc:`/tools/neuron-explorer/profile-schema-reference`.

Software Maintenance Updates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Neuron Explorer no longer maintains the full-profile JSON output (``--output-format json``). Use the Parquet output, which is the default output format. The ``summary-json`` output format is not affected. See :ref:`announce-no-maintain-explorer-json`.
* Neuron 2.34 is the last release to support the Neuron Explorer extension for Visual Studio Code and the AI Recommendation Viewer. Starting with Neuron 2.35, use the Neuron Explorer web UI in your browser, and give your profile's Parquet output to your coding agent with the relevant optimization guide. See :ref:`announce-intent-eos-explorer-vscode-ai-recommendation`.
* Neuron 2.34 is the last release to support exporting timeline events to CSV with **Export to CSV** in the Device Trace Viewer. Starting with Neuron 2.35, use the Parquet output instead. See :ref:`announce-intent-eos-explorer-csv-export`.
* The following ``Summary`` Parquet fields are in maintenance and will be removed in a future release: ``mbu_estimated_percent`` (use ``hbm_mbu_estimated_percent``, which holds the same value, or ``dma_mbu_estimated_percent`` for the DMA engines), and ``hbm_read_bytes`` and ``hbm_write_bytes`` (use ``instruction_hbm_read_bytes`` and ``instruction_hbm_write_bytes`` for the same values, or the more accurate ``packet_hbm_read_bytes`` and ``packet_hbm_write_bytes``). See :doc:`/tools/neuron-explorer/profile-schema-reference`.
* The ``dma_transfer_average_bytes``, ``dma_transfer_time``, ``dma_transfer_count``, and ``dma_transfer_total_bytes`` fields in the ``Summary`` table are in maintenance and will be removed in a future release. They don't cover all DMA traffic (for example, dynamic DMAs captured without DGE notifications) and are 0 in many profiles, so we recommend you stop using them. Instead, use ``dma_active_time`` for the time the DMA engines were busy, the sum of ``static_dma_size``, ``software_dynamic_dma_size``, and ``hardware_dynamic_dma_size`` for the total bytes moved, and the ``DmaPacket`` table for individual packet sizes.

Bug Fixes
~~~~~~~~~

* Fixed per-layer (framework node) MFU and HFU so they match the profile summary and per-instruction values. They previously read up to twice too high at LNC=2, ignored matmul data-type throughput (FP8 read half its real value), and dropped FLOPs from duplicate framework invocations. See :doc:`/tools/neuron-explorer/profile-schema-reference`.
* Fixed the empty **Hierarchy** field in the hover of NKI kernel instructions, and the field showing the first run's path on profiles with several runs.

Known Issues
~~~~~~~~~~~~

* In the Unified Trace Viewer, host and device events can be misaligned for profiles captured with Neuron Runtime versions earlier than 2.33. The viewer shows a warning when a profile lacks host-device clock synchronization. See :ref:`neuron-explorer-utv-clock-sync-warning`.
* DMA-to-semaphore links identify the transfer, not the individual DMA engine that sent each update. When you capture with ``--enable-dge-notifs`` (or ``NEURON_RT_ENABLE_DGE_NOTIFICATIONS=1``), some semaphore notifications can be lost, so a transfer can show fewer updates than engines. On Trn2, don't use this option with ``NEURON_RT_PROFILING_MODE=1`` or ``NEURON_RT_DBG_DROP_EVENTSEM_NOTIF=0``, because the device can hang.
* Per-layer (framework node) MBU, stored in the ``mbu_per_interval`` column of the ``FrameworkNode`` table, leaves out only spill traffic, unlike the Summary's HBM stack MBU, which also leaves out other overhead. Per-layer values don't match the Summary's HBM stack MBU, and there is no per-layer HBU. For the HBM bytes each layer moves, including spill traffic, use ``hbm_transfer_size_per_interval``.


.. _dev-tools-2-33-0-rn:

Neuron Developer Tools & Neuron Explorer (Neuron 2.33.0 Release)
--------------------------------------------------------------------------------------

Date of Release: 10/19/2026

Improvements
~~~~~~~~~~~~~~~

* Added HBM and PyTorch Allocator views to the Memory Viewer for system profiles. The HBM tab shows device memory allocations over time on each HBM and NeuronCore, and the PyTorch Allocator tab shows the PyTorch caching allocator's active memory timeline from a memory snapshot. When a snapshot is included, allocations are attributed to the Python source lines that made them, to support out-of-memory debugging, memory-leak investigation, and device-memory optimization in eager mode. See :ref:`memory-viewer-hbm-pytorch` and :ref:`capture-pytorch-memory-snapshot`.
* Added host-to-device (H2D) and device-to-host (D2H) DMA engine tracks and bidirectional bandwidth plots to device profiles, shown on the same timeline as the compute-engine and DMA-queue tracks so you can correlate host-device transfer traffic with kernel execution. Each transfer event reports its timing, duration, transfer size, and direction. See :doc:`/tools/neuron-explorer/overview-device-profiles`.
* Linked host-to-device and device-to-host transfers to the framework operation that triggered them. In the System Trace Viewer, clicking a transfer draws an arrow back to the originating framework op (for example, ``aten::to``), and clicking a framework op shows the transfers it initiated. See :doc:`/tools/neuron-explorer/overview-system-profiles`.
* Added the full NKI kernel-level call stack to Event Details: selecting a NKI instruction now shows the complete call chain from the NKI kernel function down to that instruction. See :doc:`/tools/neuron-explorer/how-to-link-view-source-code`.
* Added user-defined NKI region annotations: wrap NKI code in ``nl.profiler_region_open(label)`` and ``nl.profiler_region_close()`` to mark a named, nestable region on the device timeline, then choose which regions to highlight in the Region Highlighter. See :doc:`/tools/neuron-explorer/overview-region-highlighter`.
* Added PSUM bank reuse dependency highlighting to the Device Trace Viewer: clicking a matmul instruction now highlights the previous and next instructions that reuse the same PSUM bank, making memory-driven execution dependencies easier to trace. The PSUM bank number is shown in Event Details. See :doc:`/tools/neuron-explorer/overview-device-profiles`.
* Added a ``spill_type`` schema field and coloring option that identify spill save/reload DMAs, the transfers the compiler inserts to move data between on-chip memory (SBUF/PSUM) and HBM when on-chip memory is exhausted. Spill DMAs are now searchable and can be colored separately from regular data-transfer DMAs in the device timeline, making memory-pressure hotspots easier to spot.
* Added per-instruction PSUM and SBUF source and destination information to the On-Chip Memory Viewer. See :doc:`/tools/neuron-explorer/overview-memory-viewer`.
* Added tensor names to DMA events in the SBUF Memory Viewer, so you can see which tensor each transfer moves. See :doc:`/tools/neuron-explorer/overview-memory-viewer`.
* Search in the Device and System Trace Viewers now lets you step through every matching event: use the navigation buttons in Event Details to move between results, and the timeline focuses and highlights each one in turn. See :doc:`/tools/neuron-explorer/overview-device-profiles`.
* Added search and filtering of DMA events by semaphore ID (for example, ``S34``) in device profiles, making it easier to locate the DMAs tied to a given semaphore.
* Collective DMAs now display a descriptive variable value tied to their collective operation (for example, ``all_gather.12`` or ``reduce_scatter.5``) instead of ``unknown``, making collective traffic easier to identify in device profiles. See :doc:`/tools/neuron-explorer/glossary`.
* Added DMA source and destination addresses to the DMA and instruction details in device profiles.
* Added the ``NEURON_RT_INSPECT_DEVICE_PROFILE_NUM_WARMUP`` environment variable to skip warmup executions before device profiling. Set it to N to skip the first N executions of each model and profile the (N+1)-th, so you can profile steady-state behavior without warmup noise. See :doc:`/tools/neuron-explorer/environment-variables`.

Software Maintenance Updates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* We intend to end support for the full-profile JSON output (``--output-format json``) in Neuron 2.34. Users are advised to migrate to the Parquet output for programmatic analysis of full profiles. See :doc:`/tools/neuron-explorer/how-to-analyze-profile-output` and :doc:`/tools/neuron-explorer/profile-schema-reference`, and the Parquet export steps in :doc:`/tools/neuron-explorer/get-started`.

Bug Fixes
~~~~~~~~~

* Fixed LoadWeight highlighting for transpose matmul operations in the Device Trace Viewer, which previously highlighted incorrectly.

Known Issues
~~~~~~~~~~~~

* None reported for this release.

.. _dev-tools-2-32-0-rn:

Neuron Developer Tools & Neuron Explorer (Neuron 2.32.0 Release)
--------------------------------------------------------------------------------------

Date of Release: 08/17/2026

Improvements
~~~~~~~~~~~~~~~

* Added the ``neuron-explorer capture`` CLI reference, which replaces the deprecated ``neuron-profile capture`` command (the interface is unchanged — only the executable name changed), along with guidance on choosing between system and device profile types and on capturing multi-node workloads using environment variables. See :doc:`/tools/neuron-explorer/how-to-profile-workload`.
* Added per-core host CPU utilization visualization to the System Trace Viewer, enabling you to identify host-side CPU bottlenecks and correlate them with runtime and hardware activity. See :doc:`/tools/neuron-explorer/overview-system-profiles`.
* Added the ability to export the current timeline selection to CSV from the Device Trace Viewer's **Export to CSV** button, which writes the events in the visible time range as one file per table. A new how-to page covers programmatically analyzing profile output in both parquet and CSV formats. See :doc:`/tools/neuron-explorer/how-to-analyze-profile-output`.
* Added an explanation of Tensor Engine throttling (covering dI/dt current throttling on Trn2) and documented the automatic **Small DMA transfers** warning that highlights inefficient Descriptor Generation Engine (DGE) transfers in the Device Trace Viewer. See :ref:`neuron-explorer-understanding-throttling` and :ref:`neuron-explorer-small-dma-warning`.
* Added a tutorial for capturing and analyzing system-level and device-level profiles for a vLLM Neuron inference workload on AWS Trainium using Neuron Explorer. See :doc:`/tools/tutorials/performance-profiling-vllm`.
* Updated the UI overview tour page for Neuron Explorer covering the redesigned sidebar navigation (Favorites, Recently Viewed, Recently Uploaded, and Resources), Focus Mode for maximizing timeline workspace, and Notifications. See :doc:`/tools/neuron-explorer/overview-ui-tour`.
* Added an **NKI Version** field to the Summary Viewer's System Information card, which reports the NKI version used to build the profiled workload. See :doc:`/tools/neuron-explorer/overview-summary-page`.
* Added the ability to delete profiles and organize profiles into folders from the Profile Manager. See :doc:`/tools/neuron-explorer/get-started`.

Breaking Changes
~~~~~~~~~~~~~~~~

* None reported for this release.

Bug Fixes
~~~~~~~~~

* None reported for this release.

Known Issues
~~~~~~~~~~~~

* None reported for this release.

.. _dev-tools-2-31-1-rn:

Neuron Developer Tools & Neuron Explorer (Neuron 2.31.1 Release)
--------------------------------------------------------------------------------------

Date of Release: 08/12/2026

* Updated the ``aws-neuron-tools-*`` package from version ``2.31.13`` to ``2.31.15`` for both RPM and Debian distributions.


.. _dev-tools-2-31-0-rn:

Neuron Developer Tools & Neuron Explorer (Neuron 2.31.0 Release)
--------------------------------------------------------------------------------------

Date of Release: 07/07/2026

Improvements
~~~~~~~~~~~~~~~

* Added PyTorch native profiling support in Neuron Explorer, enabling profiling of ``torch.compile`` and eager mode workloads with differences in NEFF generation between the two modes. See :doc:`/tools/neuron-explorer/how-to-profile-workload`.
* Enhanced the System Trace Viewer with source code linking for PyTorch profiles, enabling navigation from trace events to corresponding source code. See :doc:`/tools/neuron-explorer/overview-system-profiles` and :doc:`/tools/neuron-explorer/how-to-link-view-source-code`.
* Updated the default grouping mode in the System Trace Viewer to organize events by instance ID, process ID, and event source, with sub-grouping by thread ID for framework dispatch events, stream ID for device interaction events, Logical NeuronCore for runtime events, and physical NeuronCore for hardware events. See :doc:`/tools/neuron-explorer/overview-system-profiles`.
* Added Profile Comparison (beta) to Neuron Explorer, enabling side-by-side comparison of two or more device profiles to identify performance differences between runs. See :ref:`profile-comparison`.
* Added light mode support in Neuron Explorer, accessible through the Dark/Light Mode Toggle button. See :ref:`neuron-explorer-dark-light-mode`.
* Updated ``nccom-test`` collective op latency values from integer to floating point values, providing more accurate latency measurement. Due to previous integer truncation, new floating point latency results may increase slightly (~0.5 us) for some operations.
* Added profile schema reference page documenting all Neuron Explorer parquet output tables and enums, including field names, types, units, and descriptions, enabling users to reference the output schema without requiring CLI access. See :doc:`/tools/neuron-explorer/profile-schema-reference`.
* Added UI overview tour page for Neuron Explorer, providing a guided walkthrough of all viewers and tools grouped by workflow, a clickable UI navigation map, and support for light and dark mode. See :doc:`/tools/neuron-explorer/overview-ui-tour`.
* Added environment variables reference documenting all variables for Neuron Explorer profiling, capture, debug, filtering, and runtime configuration, including recommended combinations for common scenarios (system-only, full debug, vLLM/inference, distributed). See :doc:`/tools/neuron-explorer/environment-variables`.
* Added troubleshooting guide and FAQ for Neuron Explorer covering error codes, processing failures, capture issues, missing data diagnosis, performance issues, and timing/measurement. See :doc:`/tools/neuron-explorer/troubleshooting`.
* Standardized Neuron Explorer terminology across documentation and added a glossary covering viewers, profile types, UI components, and Neuron-specific acronyms. See :doc:`/tools/neuron-explorer/glossary`.

Breaking Changes
~~~~~~~~~~~~~~~~

* None reported for this release.

Bug Fixes
~~~~~~~~~

* None reported for this release.

Known Issues
~~~~~~~~~~~~

* None reported for this release.

.. _dev-tools-2-30-0-rn:

Neuron Developer Tools & Neuron Explorer (Neuron 2.30.0 Release)
--------------------------------------------------------------------------------------

Date of Release: 05/21/2026

Improvements
~~~~~~~~~~~~~~~

* Implemented Region Highlighter tool in Neuron Explorer which enables users to quickly generate regions of interest for a profile and analyze them. Introduced AnnotationRegion to interact with the existing Annotation feature. See :doc:`/tools/neuron-explorer/overview-region-highlighter`.
* The Neuron Explorer System Trace Viewer now visualizes host-device data transfers, showing ``host_to_device`` and ``device_to_host`` PCIe traffic as both per-transfer event tracks and bandwidth-over-time tracks. For distributed workloads, transfers are aggregated by Instance ID and NeuronCore. See :doc:`/tools/neuron-explorer/overview-system-profiles`.
* Introduced the Dependency Chain Viewer widget in Neuron Explorer for system profiles in Neuron Explorer, enabling you to navigate between upstream and downstream dependent events. See :doc:`/tools/neuron-explorer/overview-system-profiles`.
* Neuron Profiler and Profiler 2.0 (UI and CLI) are no longer supported. Users are asked to migrate to :doc:`Neuron Explorer </tools/neuron-explorer/index>`. For guidance on migration, see :doc:`Neuron Explorer </tools/neuron-explorer/migration-faq>`

Breaking Changes
~~~~~~~~~~~~~~~~

* None reported for this release.

Bug Fixes
~~~~~~~~~

* None reported for this release.

Known Issues
~~~~~~~~~~~~

* None reported for this release.

.. _dev-tools-2-29-0-rn:   

Neuron Developer Tools & Neuron Explorer (Neuron 2.29.0 Release)
--------------------------------------------------------------------------------------

Date of Release: 04/09/2026

Improvements
~~~~~~~~~~~~~~~

* The System Trace Viewer now supports the full suite of Device widgets, enabling multi-device profile analysis. Users can analyze hardware events across all linked Device Profiles within a single System Profile. See :doc:`Neuron Explorer system profiling </tools/neuron-explorer/overview-system-profiles>`.
* Introduced Memory Viewer in Neuron Explorer, enabling you to inspect low-level memory allocation details and usage patterns. See :doc:`Neuron Explorer Memory Viewer </tools/neuron-explorer/overview-memory-viewer>`.
* Neuron Explorer for Visual Studio Code is now available on the Visual Studio Code Extension Marketplace, enabling simpler installation and automatic updates. See :ref:`download-neuron-explorer-vscode`.
* Summary Viewer page in Neuron Explorer now includes system-level profile data, enabling you to view summary metrics for system and device profiles in a single view. See :doc:`Neuron Explorer Summary Viewer </tools/neuron-explorer/overview-summary-page>`.
* System Timeline now supports Neuron device HBM usage, showing a breakdown of memory allocation by usage category (such as tensors, scratchpad), enabling you to debug out-of-memory issues.
* Introduced Box Selection Summary in Neuron Explorer, enabling you to view aggregated device profile information for a selected bounding box region. See :ref:`box-selection-summary`.

Breaking Changes
~~~~~~~~~~~~~~~~

* None reported for this release.

Bug Fixes
~~~~~~~~~

* None reported for this release.

Known Issues
~~~~~~~~~~~~

* None reported for this release.

.. _dev-tools-2-28-0-rn:   

Neuron Developer Tools & Neuron Explorer (Neuron 2.28.0 Release)
--------------------------------------------------------------------------------------

Date of Release: 02/26/2026

Improvements
~~~~~~~~~~~~~~~

* Added system profiling support in Neuron Explorer, enabling you to capture and analyze system-level performance data with drill-down navigation to device profiles. See :doc:`Neuron Explorer system profiling </tools/neuron-explorer/overview-system-profiles>`.
* Added migration guide from Neuron Profiler/Profiler 2.0 to Neuron Explorer. See :ref:`neuron-profiler-migration-guide`.
* Added ability to save and search by tags in Neuron Explorer Profile Manager, allowing you to organize and quickly locate profiles across multiple profiling sessions. See :ref:`Get started with Neuron Explorer <new-neuron-profiler-setup>`.
* Added help pop-up for the ``Device Trace Viewer`` in Neuron Explorer to see shortcuts and dependency color legend. See :doc:`Device Trace Viewer </tools/neuron-explorer/overview-device-profiles>`.
* Introduced ``Tensor Viewer`` in Neuron Explorer, enabling you to quickly identify memory bottlenecks by viewing tensor names, shapes, sizes, and memory usage in a single interface. See :ref:`tensor-viewer-overview`.
* Enhanced data integrity checks in ``nccom-test`` by using pseudo-random data patterns instead of fixed patterns, improving detection of data corruption during collective operations. See *Data Integrity* in the nccom-test documentation.
* Added support for ``alltoallv`` collective operation in ``nccom-test``, enabling benchmarking of variable-sized all-to-all communication patterns. See *AlltoAllV Example* in the nccom-test documentation.

Breaking Changes
~~~~~~~~~~~~~~~~

* The ``neuron-profile analyze`` subcommand is no longer supported.  We recommend migrating to Neuron Explorer.  See :doc:`Get Started with Neuron Explorer </tools/neuron-explorer/get-started>`.

Bug Fixes
~~~~~~~~~

* ``neuron-ls`` now handles concurrent queries correctly. Previously, when multiple processes queried Neuron devices simultaneously, ``neuron-ls`` would fail with a driver error, preventing you from viewing device status.
* Neuron Explorer now correctly calculates PSUM usage for operations spanning multiple partitions. Previously, PSUM usage was underreported, which could lead to incorrect performance optimization decisions.

.. _dev-tools-2-27-0-rn:

Neuron Developer Tools & Neuron Explorer [2.29.0] (Neuron 2.27.0 Release)
-------------------------------------------------------------------------

Date of Release: 12/19/2025

Improvements
~~~~~~~~~~~~~~~

* Introduced Neuron Explorer - A unified profiling suite that replaces Neuron Profiler and Profiler 2.0.
* Four core viewers provide insights into model performance: Hierarchy Viewer, AI Recommendation Viewer, Source Code Viewer, and Summary Viewer.
* Neuron Explorer is available through UI, CLI, and VSCode IDE integration.
* Added fine-grained collective communication support to nccom-test utility.
* New tutorials cover profiling NKI kernels, multi-node training jobs, and vLLM inference workloads.
* Added Trn3 support for neuron-monitor, neuron-top, neuron-ls, and nccom-test.

Breaking Changes
~~~~~~~~~~~~~~~~

* Neuron Profiler and Profiler 2.0 support ends after Neuron 2.28.

Bug Fixes
~~~~~~~~~

* Improved profiling accuracy and reduced overhead.
* Fixed visualization issues in multi-process scenarios.

Known Issues
~~~~~~~~~~~~

* Existing NTFF files are compatible but require reprocessing for new features.
* Neuron Explorer does not support system level profiling at this time.


----

.. _dev-tools-2-26-0-rn:

Neuron Developer Tools [2.26.7.0] (Neuron 2.26.0 Release)
----------------------------------------------------------

Date of Release: 09/18/2025

Improvements
~~~~~~~~~~~~~~~

* Profiler UI now allows selecting multiple semaphore values to display simultaneously for a more comprehensive view of activity.
* System profile grouping default in Perfetto now uses global NeuronCore ID instead of process local NeuronCore ID for better display of multi-process workloads.
* Added warning when system profile events are dropped due to limited buffer space.
* nccom-test support on Trn2 for State Buffer to State Buffer collectives benchmarking for all-reduce, all-gather, and reduce-scatter operations.
* nccom-test will show helpful error message when invalid sizes are used with all-to-all collectives.

Bug Fixes
~~~~~~~~~

* Fixed device memory usage type table and improvement made to stay in sync between runtime and tools versions.
* Fixed system profile crash when processing long-running workloads.
* Fixed display of system profiles in Perfetto to correctly separate rows within the same Logical NeuronCore when using NEURON_LOGICAL_NC_CONFIG=2 on Trn2.


----

.. _dev-tools-2-25-0-rn:

Neuron Developer Tools [2.25.100.0] (Neuron 2.25.0 Release)
------------------------------------------------------------

Date of Release: 07/31/2025

Improvements
~~~~~~~~~~~~~~~

* neuron-ls now shows NeuronCore IDs associated with each Neuron device as well as CPU and NUMA node affinity in both the text and JSON outputs.
* Added a summary metric to device profiles for total_active_time (the amount of time the device was not idle during execution).
* System profiles now show the sync point events that are used to approximate CPU and Neuron device timestamp alignment.
* Removed metrics for defunct processes from Neuron Monitor's Prometheus output to more accurately reflect the current utilization of NeuronCores.

Bug Fixes
~~~~~~~~~

* Fixed issue in Neuron Profiler summary metrics where dma_active_time was larger than expected.
* Fixed type inconsistency for certain event types and attributes in the system profile data that could result in a crash.

Known Issues
~~~~~~~~~~~~

* System profile hardware events may be misaligned due to sync point imprecision.
* System profile events shown in the Neuron Profiler UI for multiprocess workloads are grouped together.


----

.. _dev-tools-2-24-0-rn:

Neuron Developer Tools [2.24.54.0] (Neuron 2.24.0 Release)
-----------------------------------------------------------

Date of Release: 06/24/2025

Improvements
~~~~~~~~~~~~~~~

* Scratchpad memory usage visualization is now available in the Neuron Profiler UI.
* Framework stack traces are now available in the Neuron Profiler UI.
* On-device collectives barriers are now shown in the Neuron Profiler UI.
* HBM throughput visualization over time is now shown in the Neuron Profiler UI.
* Added option to filter the Neuron Cores to capture trace events on.
* Added option to filter the event types recorded when capturing system traces.
* Added a flag to nccom-test to get results in JSON (--report-to-json-file <filename>).
* Added a flag to nccom-test to explicitly show input and output sizes based on the operation (--show-input-output-size).

Bug Fixes
~~~~~~~~~

* Fixed instance id labeling in system profile view for framework events.
* Fixed issue in Neuron Profiler UI where the full data was not shown in the NEFF Nodes tab.


----

.. _dev-tools-2-23-0-rn:

Neuron Developer Tools [2.23.16.0] (Neuron 2.23.0 Release)
-----------------------------------------------------------

Date of Release: 05/19/2025

Improvements
~~~~~~~~~~~~~~~

* Improved Neuron Profiler performance, allowing users to view profile results 5x times faster on average.
* Improved error reporting with timeline support for error signatures via custom notifications in the Neuron Profiler UI.
* Added execution and out-of-bounds (OOB) error tracking in Neuron Profiler JSON outputs.
* Updated the default grouping for system profiles to include process ID.
* Added neuron-monitor companion script for collecting Kubernetes info in EKS.

Bug Fixes
~~~~~~~~~

* Fixed hang during data collection when running nccom-test across multiple instances.
* Fixed certain cases in Neuron Profiler where DMA sizes were always reported as 0 bytes.


----

.. _dev-tools-2-22-0-rn:

Neuron Developer Tools [2.22.66.0] (Neuron 2.22.0 Release)
-----------------------------------------------------------

Date of Release: 04/03/2025

Improvements
~~~~~~~~~~~~~~~

* Added several enhancements to the Neuron Profiler UI, including NeuronCore barrier annotations, a minimal default view to improve initial load performance, usability of updating markers, and better organization of view settings.
* Added new event types in the system profile for Neuron Profiler 2.0 (Beta) related to out-of-bounds execution errors, execution request submission, and model switch overhead.
* Updated system trace output format for Neuron Profiler 2.0 (Beta).

Breaking Changes
~~~~~~~~~~~~~~~~

* neuron-det is no longer supported starting with this release. We recommend customers transition to Neuron Profiler 2.0 (Beta) for debugging runtime hangs and issues in large-scale settings.

Bug Fixes
~~~~~~~~~

* Fixed an issue in the Neuron Profiler UI where dependencies were misaligned in the timeline when highlighted.
* Fixed an issue where instruction dependency IDs were truncated in the Neuron Profiler JSON output.


----

.. _dev-tools-2-21-0-rn:

Neuron Developer Tools [2.20.204.0] (Neuron 2.21.0 Release)
------------------------------------------------------------

Date of Release: 12/20/2024

Improvements
~~~~~~~~~~~~~~~

* Added support for Trn2 instance types.
* Added support for Logical Neuroncores. neuron-top, neuron-monitor, and neuron-ls now display and aggregate information per Logical Neuroncore based on LNC configuration.
* Added Neuron Profile 2.0 (Beta) with system profiles featuring Neuron Runtime API trace and ML framework trace.
* Option to view system and device profiles using the Perfetto UI.
* Support for native JAX and PyTorch profilers.
* Support for distributed workloads in environments such as EKS and ParallelCluster.
* Ability to drill down from high-level system profiles to low-level device profiles.
* Simplified experience for capturing profiles.


----

.. _dev-tools-2-20-0-rn:

Neuron Developer Tools [2.19.0.0] (Neuron 2.20.0 Release)
----------------------------------------------------------

Date of Release: 09/16/2024

Improvements
~~~~~~~~~~~~~~~

* Added support for Neuron Kernel Interface (NKI).
* Updated neuron-profile JSON output to include information regarding instruction dependencies, DMA throughput, and SRAM usage.
* Updated Neuron Profiler UI to display transpose information for DMAs (when applicable).

Bug Fixes
~~~~~~~~~

* Fixed error handling in neuron-top to exit gracefully when passing an unknown argument.

Known Issues
~~~~~~~~~~~~

* None reported for this release.

----

.. _dev-tools-2-19-0-rn:

Neuron Developer Tools [2.18.3.0] (Neuron 2.19.0 Release)
----------------------------------------------------------

Date of Release: 07/03/2024

Improvements
~~~~~~~~~~~~~~~

* Profile captured with Neuron Runtime 2.20+ now includes annotations with additional information such as duration, size, and replica groups around collective operations.
* Running neuron-profile capture for workloads with collectives will now attempt to use the required number of workers if --collectives-workers-per-node or --collectives-worker-count is not set.
* Profiler UI now persists searched information in the URL and provides a summary of the search results.
* Updating sampling approach to show more representative data in the profiler UI when zoomed out.
* Updated groupings for displayed info on click in the profiler UI.
* Added neuron_device_type and neuron_device_memory_size to neuron-monitor's hardware information output.

Bug Fixes
~~~~~~~~~

* Resolved issue where NaN would be seen in the JSON output of neuron-profile and result in parsing errors.
* Resolved inconsistent timeline display issues in profiler UI that depended on when the profile was processed.
* neuron-profile view --output-format summary-text will now display in a fixed order.
* Updated accuracy of pending DMA count in the profiler UI.
* Removed unnecessary calls to exec when capturing memory utilization metrics in neuron-monitor.


----

.. _dev-tools-2-18-0-rn:

Neuron Developer Tools [2.17.1.0] (Neuron 2.18.0 Release)
----------------------------------------------------------

Date of Release: 04/01/2024

Improvements
~~~~~~~~~~~~~~~

* NeuronPerf 1.8.55.0: Minor updates.

Bug Fixes
~~~~~~~~~

* Fixed potential hang during synchronization step in nccom-test.


----

.. _dev-tools-2-17-0-rn:

Neuron Developer Tools [2.17.0.0] (Neuron 2.17.0 Release)
----------------------------------------------------------

Date of Release: 02/13/2024

Improvements
~~~~~~~~~~~~~~~

* Added support to neuron-profile for collective communication operator improvements in Neuron SDK 2.17.
* Optimized count query for sampling in neuron-profile UI for up to 3x faster load performance.
* Introduced warning annotations in neuron-profile UI to automatically highlight potential performance issues.

Bug Fixes
~~~~~~~~~

* Resolved issue of inaccurate execution time reported by neuron-profile as mentioned in Neuron Tools 2.16.1.0 release notes.
* Fixed NaN display errors in the neuron-profile UI.
* Fixed file naming issue when capturing collectives profiles with neuron-profile.


----

.. _dev-tools-2-16-0-rn:

Neuron Developer Tools [2.16.1.0] (Neuron 2.16.0 Release)
----------------------------------------------------------

Date of Release: 12/21/2023

Improvements
~~~~~~~~~~~~~~~

* First release of the Neuron Distributed Event Tracing tool neuron-det to visualize execution for multi-node workloads.
* neuron-profile now has the ability to capture multi-worker jobs.
* Added terminology descriptions to neuron-profile summary statistics.
* Added optional flags to neuron-profile view to change the InfluxDB bucket name (--db-bucket <bucket name>) and profile display name (--display-name <name>).
* NeuronPerf 1.8.15.0: Minor updates.

Bug Fixes
~~~~~~~~~

* Fixed bug where GPSimd summary values were missing in the profile summary.
* Fixed issue in nccom-test to no longer expect Neuron Device 0 in a container environment.
* Fixed issue in nccom-test to no longer require the instance launching nccom-test to be participating in the workload.

Known Issues
~~~~~~~~~~~~

* Execution time reported in neuron-profile is sometimes inaccurate due to a bug in how the time is captured. The bug will be addressed in upcoming Neuron releases.


----

.. _dev-tools-2-15-0-rn:

Neuron Developer Tools [2.15.4.0] (Neuron 2.15.0 Release)
----------------------------------------------------------

Date of Release: 10/26/2023

Improvements
~~~~~~~~~~~~~~~

* Improved visibility of summary stats in the profiler UI with added groupings.
* Added support for alltoall CC operation in nccom-test.

Bug Fixes
~~~~~~~~~

* Fixed bug in neuron-profile that may result in a crash when using the NeuronCore Pipeline feature on Inf1.


----

.. _dev-tools-2-14-0-rn:

Neuron Developer Tools [2.14.6.0] (Neuron 2.14.0 Release)
----------------------------------------------------------

Date of Release: 09/15/2023

Improvements
~~~~~~~~~~~~~~~

* Added legend in neuron-ls to clarify wrap around edges for topology view.
* Improved error messaging when passing invalid arguments to neuron-profile view.
* Profiler output now includes HLO name in addition to framework layer names.
* neuron-profile view now has --output-format json option which will write to a file specified by --output-file <name> (default is ntff.json) instead of writing data to InfluxDB.

Bug Fixes
~~~~~~~~~

* Fixed bug in neuron-profile that incorrectly calculated buffer utilization for more recently compiled NEFFs.
* Fixed bug in neuron-profile where the profile would sometimes include additional idle time while waiting for execution to start.


----

.. _dev-tools-2-13-0-rn:

Neuron Developer Tools [2.13.4.0] (Neuron 2.13.0 Release)
----------------------------------------------------------

Date of Release: 08/28/2023

Improvements
~~~~~~~~~~~~~~~

* --check option of nccom-test now supports more data types (fp16, bf16, (u)int8, (u)int16, and (u)int32 are now supported in addition to fp32).
* NeuronPerf 1.8.7.0: Minor updates.

Bug Fixes
~~~~~~~~~

* Fixed bug in nccom-test that would wait indefinitely for execution to end when running on multiple instances (-N 2 and higher).
* Fixed bug in neuron-profile to prevent a crash during utilization calculation.


----

.. _dev-tools-2-12-0-rn:

Neuron Developer Tools [2.12.2.0] (Neuron 2.12.0 Release)
----------------------------------------------------------

Date of Release: 07/19/2023

Improvements
~~~~~~~~~~~~~~~

* Bumped the max supported profiling NTFF version to version 2 to resolve crashes when postprocessing NTFFs captured with newer versions of the Neuron Runtime Library.
* When viewing profiles captured using Neuron Runtime Library 2.15 or above, please upgrade tools to 2.12.
* This version of Neuron tools remains compatible with NTFF version 1.

Bug Fixes
~~~~~~~~~

* Bug fixes for neuron-profile related to the calculation of some summary stats.


----

.. _dev-tools-2-11-0-rn:

Neuron Developer Tools [2.11.10.0] (Neuron 2.11.0 Release)
-----------------------------------------------------------

Date of Release: 06/14/2023

Improvements
~~~~~~~~~~~~~~~

* nccom-test can now show multiple latency stats in the results table, such as average or percentiles, by specifying the -s option (for example: -s p10 p99 avg p50).
* First public support for neuron-profile as a standalone tool that can be used to profile executions on Neuron Devices.


----

.. _dev-tools-2-10-0-rn:

Neuron Developer Tools [2.10.1.0] (Neuron 2.10.0 Release)
----------------------------------------------------------

Date of Release: 05/01/2023

Improvements
~~~~~~~~~~~~~~~

* Added new Neuron Collectives benchmarking tool, nccom-test, to enable benchmarking sweeps on various Neuron Collective Communication operations.
* Expanded support for Neuron profiling to include runtime setup/teardown times and collapsed execution of NeuronCore engines and DMA.


----

.. _dev-tools-2-9-0-rn:

Neuron Developer Tools [2.9.5.0] (Neuron 2.9.0 Release)
--------------------------------------------------------

Date of Release: 03/28/2023

Improvements
~~~~~~~~~~~~~~~

* Updated neuron-top to show effective FLOPs across all NeuronCores.
* NeuronPerf 1.7.0.0: Adds trn1/inf2 support for PyTorch and TensorFlow 2.x. Uses new IMDSv2 for obtaining instance types.


----

.. _dev-tools-2-8-0-rn:

Neuron Developer Tools [2.8.2.0] (Neuron 2.8.0 Release)
--------------------------------------------------------

Date of Release: 02/24/2023

Improvements
~~~~~~~~~~~~~~~

* Updated neuron-top to show aggregated utilization/FLOPs across all NeuronCores.


----

.. _dev-tools-2-7-0-rn:

Neuron Developer Tools [2.7.2.0] (Neuron 2.7.0 Release)
--------------------------------------------------------

Date of Release: 02/08/2023

Improvements
~~~~~~~~~~~~~~~

* Added support for model FLOPS metrics in both neuron-monitor and neuron-top.


----

.. _dev-tools-2-6-0-rn:

Neuron Developer Tools [2.6.0.0] (Neuron 2.6.0 Release)
--------------------------------------------------------

Date of Release: 12/09/2022

Improvements
~~~~~~~~~~~~~~~

* Added support for profiling with the Neuron Plugin for TensorBoard on TRN1.
* Updated profile post-processing for workloads executed on TRN1.


----

.. _dev-tools-2-5-0-rn:

Neuron Developer Tools [2.5.19.0] (Neuron 2.5.0 Release)
---------------------------------------------------------

Date of Release: 11/07/2022

Improvements
~~~~~~~~~~~~~~~

* Minor bug fixes and improvements.

Bug Fixes
~~~~~~~~~

* Minor bug fixes and improvements.


----

.. _dev-tools-2-5-0-2-rn:

Neuron Developer Tools [2.5.16.0] (Neuron 2.5.0 Release)
---------------------------------------------------------

Date of Release: 10/26/2022

Improvements
~~~~~~~~~~~~~~~

* New neuron-monitor and neuron-top feature: memory utilization breakdown. This new feature provides more details on how memory is being currently used on the Neuron Devices as well as on the host instance.
* neuron-top's UI layout has been updated to accommodate the new memory utilization breakdown feature.
* neuron-monitor's inference_stats metric group was renamed to execution_stats. While the previous release still supported inference_stats, starting this release the name inference_stats is considered deprecated and can't be used anymore.
* NeuronPerf 1.6.0.0: New Evaluation + metrics API. Support map and iterable-type torch datasets. Support custom torch DataLoader args via dataloader_kwargs. New get_report_by_tag utility to identify specific configurations. Python 3.7+ now default from 3.6. Pricing and sizing info updated for inf1 + trn1.

Breaking Changes
~~~~~~~~~~~~~~~~

* neuron-monitor's inference_stats metric group was renamed to execution_stats.

Bug Fixes
~~~~~~~~~

* Fix a rare crash in neuron-top when the instance is under heavy CPU load.
* Fix process names on the bottom tab bar of neuron-top sometimes disappearing for smaller terminal window sizes.
* NeuronPerf: GPU inputs are now moved correctly.


----

.. _dev-tools-2-4-0-rn:

Neuron Developer Tools [2.4.6.0] (Neuron 2.4.0 Release)
--------------------------------------------------------

Date of Release: 10/10/2022

Improvements
~~~~~~~~~~~~~~~

* Added support for both EC2 INF1 and TRN1 platforms. Name of the package changed from aws-neuron-tools to aws-neuronx-tools.
* Added support for ECC counters on Trn1.
* Added version number output to neuron-top.
* Expanded support for longer process tags in neuron-monitor.
* Removed hardware counters from the default neuron-monitor config to avoid sending repeated errors - will add back in future release.
* neuron-ls - Added option neuron-ls --topology with ASCII graphics output showing the connectivity between Neuron Devices on an instance.

Breaking Changes
~~~~~~~~~~~~~~~~

* Package name changed from aws-neuron-tools to aws-neuronx-tools.

Bug Fixes
~~~~~~~~~

* Fix neuron-monitor and neuron-top to show the correct Neuron Device when running in a container where not all devices are present.


----

.. _dev-tools-2-1-0-rn:

Neuron Developer Tools [2.1.4.0] (Neuron 2.1.0 Release)
--------------------------------------------------------

Date of Release: 04/29/2022

Improvements
~~~~~~~~~~~~~~~

* Minor updates.
* NeuronPerf 1.3.0.0: Minor updates.


----

.. _dev-tools-2-0-790-0-rn:

Neuron Developer Tools [2.0.790.0] (Neuron 2.0.0 Release)
----------------------------------------------------------

Date of Release: 03/25/2022

Improvements
~~~~~~~~~~~~~~~

* NeuronPerf 1.2.0.0: Initial release of NeuronPerf. Supports PyTorch, TensorFlow, and Apache MXNet. Supports customizable JSON and CSV reports.

Bug Fixes
~~~~~~~~~

* neuron-monitor: fixed a floating point error when calculating CPU utilization.


----

.. _dev-tools-2-0-623-0-rn:

Neuron Developer Tools [2.0.623.0] (Neuron 2.0.0 Release)
----------------------------------------------------------

Date of Release: 01/20/2022

Improvements
~~~~~~~~~~~~~~~

* neuron-top - Added "all" tab that aggregates all running Neuron processes into a single view.
* neuron-top - Improved startup time to approximately 1.5 seconds in most cases.
* neuron-ls - Removed header message about updating tools from neuron-ls output.

Bug Fixes
~~~~~~~~~

* neuron-top - Reduced single CPU core usage down to 0.7% from 80% on inf1.xlarge when running neuron-top by switching to an event-driven approach for screen updates.


----

.. _dev-tools-2-0-494-0-rn:

Neuron Developer Tools [2.0.494.0] (Neuron 2.0.0 Release)
----------------------------------------------------------

Date of Release: 12/27/2021

Improvements
~~~~~~~~~~~~~~~

* Security related updates related to log4j vulnerabilities.


----

.. _dev-tools-2-0-327-0-rn:

Neuron Developer Tools [2.0.327.0] (Neuron 2.0.0 Release)
----------------------------------------------------------

Date of Release: 11/05/2021

Improvements
~~~~~~~~~~~~~~~

* Updated Neuron Runtime (which is integrated within this package) to libnrt 2.2.18.0 to fix a container issue that was preventing the use of containers when /dev/neuron0 was not present.

Bug Fixes
~~~~~~~~~

* Fixed container issue preventing use of containers when /dev/neuron0 was not present.


----

.. _dev-tools-2-0-277-0-rn:

Neuron Developer Tools [2.0.277.0] (Neuron 2.0.0 Release)
----------------------------------------------------------

Date of Release: 10/27/2021

Improvements
~~~~~~~~~~~~~~~

* Tools now support applications built with Neuron Runtime 2.x (libnrt.so).
* Updates have been made to neuron-ls and neuron-top to significantly improve the interface and utility of information provided.
* Expands neuron-monitor to include additional information when used to monitor latest Frameworks released with Neuron 1.16.0.
* neuron-cli entering maintenance mode as its use is no longer relevant when using ML Frameworks with an integrated Neuron Runtime (libnrt.so).

Breaking Changes
~~~~~~~~~~~~~~~~

* You must update to the latest Neuron Driver (aws-neuron-dkms version 2.1 or newer) for proper functionality of the new runtime library.
* neuron-cli entering maintenance mode.

Known Issues
~~~~~~~~~~~~

* None reported for this release.
