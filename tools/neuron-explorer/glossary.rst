.. meta::
    :description: Glossary of terms used in Neuron Explorer profiling, hardware, metrics, and UI.
    :date-modified: 11/19/2026

.. _neuron-explorer-glossary:

Neuron Explorer Glossary
========================

Definitions of key terms used throughout Neuron Explorer documentation,
the profiling UI, and profile data tables.

.. contents:: On this page
   :local:
   :depth: 2


File types and artifacts
------------------------

NEFF
   Neuron Executable File Format. The compiled binary that runs on NeuronCores.
   Contains the computation graph, instructions, and metadata. Produced by the
   Neuron compiler (``neuronx-cc``).

NTFF
   Neuron Trace File Format. Device-level profiling output captured during
   execution on NeuronCores. Each NTFF is paired with a NEFF for analysis.
   Contains raw hardware event data (instructions, DMA packets, semaphores).

.pb files
   Protocol Buffer files containing system-level trace data:

   - ``trace_info.pb`` — Runtime event trace metadata
   - ``ntrace.pb`` — Neuron runtime trace
   - ``cpu_util.pb`` — CPU utilization data
   - ``host_mem.pb`` — Host memory usage data

kernel_debug_info.json
   Debug metadata inside a NEFF enabling source code linking for NKI kernels.
   Maps hardware instructions to NKI source file and line number. Generated
   when ``NKI_DEBUG_INFO=True`` is set before compilation.

Parquet files
   Columnar data files containing processed profile data. After ingestion,
   Explorer converts raw device profiles (NEFF/NTFF) and system profiles (.pb
   files) into queryable tables (Instruction, DmaPacket, DmaPacketAggregated,
   Summary, etc.).

trace.json
   Framework-level trace (PyTorch/JAX profiler output) showing CPU operations
   and call stacks. Must be in the same directory as system trace files for
   Explorer to display framework events alongside runtime events.


Hardware
--------

NeuronCore (NC)
   A single compute core on a Trainium or Inferentia chip. Contains multiple
   execution engines (DMA, Tensor, Vector, Scalar, Sync, GPSIMD) operating
   in parallel.

VNC (Virtual NeuronCore)
   A logical grouping of physical NeuronCores. Configured via
   ``NEURON_RT_VIRTUAL_CORE_SIZE``. A VNC of size 2 means two physical cores
   act as one logical core.

DMA Engine
   Direct Memory Access engine that moves data between HBM and SBUF.
   Operates independently of compute, enabling data movement to overlap
   with computation (pipelining).

Host-device DMA engine
   DMA engine that moves data between host memory and device HBM, also
   known as a top-level DMA engine. Also fetches instructions and carries
   traffic for some collective operations. Shown in device profiles as the
   ``Host-device DMA-E<N>`` track. See
   :ref:`Host-device DMA tracks <neuron-explorer-host-device-dma>`.

Tensor Engine (TE)
   Systolic array for matrix multiplication. Executes ``MATMUL`` and
   ``LDWEIGHTS`` instructions. Performance depends on tile size alignment
   with hardware dimensions (free dim, partition dim).

Vector Engine (VE)
   Engine for elementwise ops, activations, and reductions. Executes
   ``TENSOR_TENSOR``, ``SCALAR``, and ``REDUCE`` instructions.

Scalar Engine
   Engine for activation functions and DMA coordination.

GPSIMD Engine
   General-Purpose SIMD engine for custom C code and operations not
   supported by other engines.

Sync Engine
   Handles synchronization between engines using semaphores.

SBUF (State Buffer)
   On-chip SRAM. 256 KiB per partition. Data is staged here from HBM
   before compute engines process it. Much faster than HBM but limited
   in capacity.

PSUM (Partial Sum Buffer)
   Accumulator memory for matrix multiplication results. 8 banks.
   Tensor Engine writes partial sums here.

HBM (High Bandwidth Memory)
   Off-chip DRAM with large capacity (e.g., 32 GB per NeuronCore on Trn2).
   Higher latency than SBUF.

NeuronLink
   High-speed interconnect between NeuronCores on the same chip or across
   chips within a node. Used for collective communication.

LNC (Logical NeuronCore)
   A logical NeuronCore identifier used in system profile summaries and
   device profile tables. Represents the logical index of a NeuronCore
   as seen by the runtime. Not to be confused with NeuronLink (which
   is sometimes abbreviated LNC in hardware documentation).

Partition (P)
   A parallel processing lane in SBUF and compute engines. Hardware supports
   up to 128 partitions. Full utilization (P=128) is critical for peak
   performance.

PCIe
   Host-to-device interconnect. Used for Host-to-Device (H2D) and
   Device-to-Host (D2H) data transfers. Appears as transfer tracks in
   system profiles and as host-device DMA tracks in device profiles.

EFA (Elastic Fabric Adapter)
   High-performance network interface for inter-node communication in
   distributed workloads. Relevant for multi-node profiling.


Metrics
-------

MFU (Model FLOPs Utilization)
   Ratio of *useful model FLOPs* to hardware's theoretical peak. "Useful"
   means only FLOPs contributing to the model's mathematical result (excludes
   padding, transposes, overhead). Key measure of hardware effectiveness.

HFU (Hardware FLOPs Utilization)
   Ratio of *total hardware FLOPs* (including overhead) to peak. Always ≥ MFU.
   A gap between HFU and MFU indicates wasted compute (padding, transposes).

HBU (Hardware Bandwidth Utilization)
   Ratio of *all* bytes the DMA engines move, including overhead such as
   spill traffic, instruction fetches, and collective transfers, to the
   available bandwidth. Reported against one HBM stack
   (``hbm_hbu_estimated_percent``) and against the logical NeuronCore's DMA
   engines (``dma_hbu_estimated_percent``). Always ≥ MBU. Before Neuron 2.34,
   this metric was called MBU and was calculated differently. See
   :ref:`neuron-explorer-summary-bandwidth-utilization`.

MBU (Model Bandwidth Utilization)
   Ratio of the bytes the *model needs* to the available bandwidth, leaving
   out overhead such as spill saves and reloads. Reported against one HBM
   stack (``hbm_mbu_estimated_percent``) and against the DMA engines
   (``dma_mbu_estimated_percent``). A gap between HBU and MBU indicates
   bandwidth spent on overhead. Before Neuron 2.34, MBU stood for Memory
   Bandwidth Utilization; see HBU. For what each value leaves out and how to
   compare them, see :ref:`neuron-explorer-summary-bandwidth-utilization`.

mm_arithmetic_intensity
   Ratio of matrix multiplication FLOPs to total HBM transfer bytes.
   Compare against ``peak_flops_bandwidth_ratio`` to classify whether a
   workload is compute-bound or memory-bound.

peak_flops_bandwidth_ratio
   Hardware's theoretical peak FLOPs / peak memory bandwidth. The crossover
   point for classifying workloads as compute-bound (above) or memory-bound
   (below).

adjusted_flops
   FLOPs count adjusted for data type throughput. FP8×FP8 achieves 2x
   throughput of BF16, so a 0.5x multiplier normalizes to peak. For
   mixed-precision (FP8×BF16), execution runs at BF16 speed — multiplier
   should be 1.0x.

raw_flops
   Unadjusted FLOPs count. Literal number of floating-point operations
   executed by hardware.

total_time
   Backend Summary-table field for the duration of device execution, in
   seconds. The profiler compares the runtime-reported duration from explicit
   TPB start/stop notifications in the NTFF with the span of parsed device
   trace notifications and uses the longer duration. If the runtime duration
   is unavailable, it uses the observed trace span. This duration includes
   idle gaps within the measured execution and excludes host-side overhead
   such as host-device data movement and framework processing.

   The device profile Summary Viewer's **Total Runtime** card is calculated
   from the selected timeline region instead of reading this field directly.
   Do not confuse either value with **System Profile Time** or **Total Device
   Runtime** (see below).


.. _neuron-explorer-time-metrics:

Time metrics (understanding the difference)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Neuron Explorer displays several time-related metrics across system and device
profile views. These measure different things and are not directly comparable:

.. list-table::
   :header-rows: 1
   :widths: 25 30 45

   * - Metric
     - Where it appears
     - What it measures
   * - **Total Runtime** card
     - Device profile Summary Viewer
     - Elapsed time in the selected timeline region (region end minus start),
       in seconds. For the full timeline, the region spans the profile's
       reported hardware timeline. For a full timeline that begins at zero,
       the card normally has the same value as ``total_time`` because both use
       the same duration rule. The card does not read that field directly, and
       its value changes with the selection.
   * - **System Profile Time**
     - System Profile Summary → System Overview Card
     - Elapsed span across system trace events, CPU-utilization samples,
       host-memory samples, and framework events. The UI computes
       ``last_ts_ns - first_ts_ns`` from system profile metadata. For profiles
       processed by the current backend, ``first_ts_ns`` is zero and
       ``last_ts_ns`` is already the elapsed span.
   * - **Total Device Runtime**
     - System Profile Summary → System Overview Card
     - Sum of ``duration_ns`` from all ``nc_exec_running`` system profile
       events. Each ``nc_exec_running`` event's ``duration_ns`` is computed
       as ``CPUDurationNs()`` (end timestamp minus start timestamp, after
       device-clock-to-CPU-clock alignment). This is an
       additive sum across all events — overlapping executions on different
       NeuronCores are each counted independently.

**Key difference:** System Profile Time is a single time span (last minus
first timestamp across the session). Total Device Runtime is an additive sum
of individual ``nc_exec_running`` event durations. These two computations
produce different results because they measure different things.

.. _neuron-explorer-throttling-glossary:

Throttling
^^^^^^^^^^

Throttling
   Hardware temporarily limiting the maximum utilization of the Tensor Engine,
   to stay within power, current, and thermal safety limits. Neuron Explorer
   reports throttling as a hardware *utilization limit*; it indicates how much
   and when an engine was limited. See
   :ref:`neuron-explorer-understanding-throttling`.

Utilization limit (K/N)
   The fraction of peak Tensor Engine utilization allowed during a throttling
   event, reported by the hardware as a ratio ``K/N`` between 0 and 1. A value
   of 1.0 means no throttling. Explorer exposes time-weighted averages of Tensor Engine utilization 
   as ``average_utilization_limit_percent`` (Current Selection Summary)
   and ``max_achievable_util_with_throttling_percent`` (ThrottleSummary table).
   The throttling percentage is the inverse of the utilization limit:
   ``throttling % = 1 − utilization_limit``.

dI/dt (delta current) throttling
   On Trn2 and Trn3, a peak-current protection mechanism that limits the maximum utilization of the Tensor
   Engine when ramping up from low utilization. After work begins the engine starts
   at roughly 50% utilization and ramps to full over the first ~3
   microseconds on Trn2 (~1.6 microseconds on Trn3). If utilization drops
   below 50% over any such window (~3 microseconds on Trn2, ~1.6 microseconds
   on Trn3) — for example during an idle gap — the limit re-engages, so the next
   burst again runs at roughly 50% until it ramps back up. Bursty workloads that
   repeatedly leave the Tensor Engine below 50% utilization can therefore be
   dI/dt-throttled.


FLOPs breakdown
^^^^^^^^^^^^^^^

model_flops
   Percentage of Tensor Engine FLOPs performing useful matrix operations.

transpose_flops
   Percentage of Tensor Engine FLOPs performing data movement (transposes).
   Ideally minimal.

active_flops
   Percentage of FLOPs during active periods where the engine was not
   fully utilized (undersized tiles, poor pipelining).

throttled_flops
   Percentage of Tensor Engine FLOPs unavailable due to hardware throttling.
   Split into *active throttled* (FLOPs lost while the engine was actively
   computing — the portion that costs real work) and *unused throttled*
   (throttling during otherwise-idle periods, which has little performance
   impact). Worth investigating when the active throttled portion is
   significant. See :ref:`neuron-explorer-understanding-throttling`.


Memory metrics
^^^^^^^^^^^^^^

weight_queue_bytes
   Total bytes of weight data queued for loading. If much larger than
   ``weight_size_bytes``, weights are being redundantly reloaded.

spill_reload_bytes
   Bytes of spilled data reloaded from HBM back into SBUF. A tensor reloaded
   several times counts once per reload.


Profiling concepts
------------------

Device profile
   Profile of hardware execution on NeuronCores. Per-instruction timing,
   DMA activity, semaphores, engine utilization. Uses device clock
   (cycle-accurate).

System profile
   Profile of runtime/framework activity on host CPU. Framework ops, runtime
   events, CPU overhead. Uses host CPU clock.

Eager mode
   PyTorch execution mode with dynamic graphs. Compiles many small NEFFs
   (potentially hundreds), one per operator. Contrast with compiled/graph
   mode (fewer, larger NEFFs).

Session-based profile
   Captures device activity across an entire runtime session (not just one
   NEFF execution). Required for inference workloads and vLLM.

Multi-rank profile
   Profile from a distributed job with one NEFF/NTFF pair per rank. Enables
   straggler detection and communication bottleneck analysis.

MPMD (Multiple Program Multiple Data)
   Distributed execution where different ranks run different NEFFs. Contrast
   with SPMD where all ranks run the same NEFF.

DGE notifications
   Descriptor Generation Engine notifications that label DMA transfers with tensor
   variable names. Without them, DMAs show ``variable: unknown``.


Timeline events
---------------

nc_exec_running
   Runtime event marking when a NEFF is executing on a NeuronCore. The
   bridge between system and device views — clicking it reveals device
   execution.

kbl_exec_wait
   Runtime event indicating the host is waiting for NeuronCore execution
   to complete. Long durations = host blocked on device.

kmgr_exec_core
   Kernel manager event showing dispatch to a specific NeuronCore.

Framework events (aten ops)
   CPU-side operations from PyTorch (``aten::matmul``, ``aten::linear``,
   etc.) visible in the system timeline.

HLO (High-Level Operations)
   XLA compiler intermediate representation. The Hierarchy Viewer organizes
   execution at this level, between framework ops and hardware instructions.

record_function regions
   Named annotations added via ``torch.profiler.record_function`` (PyTorch)
   or ``jax.profiler.TraceAnnotation`` (JAX). Group related operations in
   the timeline.


UI and viewer terms
-------------------

Device Trace Viewer
   Zoomable timeline showing per-engine hardware instruction execution.
   The primary view for device-level analysis. Instructions are color-coded
   by their associated PyTorch operator.

System Trace Viewer
   Timeline showing runtime API events, framework operations, CPU
   activity, and host-device transfers. Uses host clock. Supports multiple
   grouping modes (CPU vs Device, NeuronCore, Thread, Process, Instance).

Hierarchy Viewer
   Tree-structured view organized by framework layers → HLO operations →
   hardware instructions. Right-clicking an operator highlights all
   corresponding instructions in the Device Trace Viewer.

Source Code Viewer
   Bidirectional linking between hardware instructions and source code.
   Click an instruction → see the source line. Click a source line →
   highlight all associated instructions. Linking to NKI kernel source
   requires ``NKI_DEBUG_INFO=True``.

Summary Viewer
   Single-page performance overview showing key metrics, FLOPs breakdown,
   memory bandwidth, collective operations, and AI-generated recommendations.
   Supports region selection for per-layer analysis.

Tensor Viewer
   Widget displaying tensor information including names, sizes, shapes, and
   memory usage details (SBUF allocation per tensor).

Memory Viewer
   Widget visualizing SBUF memory allocation and usage patterns across
   partitions over time. Shows spill/reload activity and helps identify
   when the working set exceeds on-chip memory.

Region Highlighter
   Widget that automatically identifies optimization regions in profiles
   based on collective operations, hierarchy data, and kernel stack frames.
   Highlights regions of interest without manual annotation.

AI Recommendation Viewer
   Widget providing AI-powered bottleneck analysis and optimization
   recommendations for NKI profiles. Uses Amazon Bedrock (Claude) to analyze
   profile data and source code. Returns top 2-3 ranked recommendations with
   symptoms, suggested optimizations, and expected speedup.

Dependency Chain Viewer
   Widget showing the upstream and downstream dependencies of a clicked
   instruction or system profile event. For instructions, it builds a chain
   of dependencies one step at a time.

Dependency highlighting
   Click an instruction to see predecessors (what it waited for) and
   successors (what waited for it). Shows data flow across engines.

Semaphore
   Hardware synchronization primitive. One engine increments; another waits
   before proceeding.

Annotations
   Named regions on the timeline. User-defined (via record_function) or
   created manually by right-clicking in the Device Trace Viewer. Support
   saving, loading, renaming, and time-difference calculation between markers.

NKI Regions
   Named regions defined in NKI kernel source code with
   ``nki.language.profiler_region_open`` and
   ``nki.language.profiler_region_close``, rather than placed by hand on the
   timeline. They appear in the Region Highlighter alongside automatically
   generated regions, and can be narrowed to a specific call to the kernel or
   to specific loop passes. Requires ``NKI_DEBUG_INFO`` at compile time.

CC box (Collective Communication box)
   Visual marker showing boundaries of a collective operation (AllReduce,
   AllGather, etc.).

Operator Table
   Widget aggregating hardware metrics into framework layers/operations.
   Shows MFU, data moved, time per operator. Rows expand progressively.

Overall Summary
   Metrics across the entire profile.

Current Selection Summary
   Metrics for the currently-visible time window. Updates on zoom.

Box Selection Summary
   Metrics for a rectangular region you select in the Device Trace Viewer.
   Activated via the box selection button or keyboard.

Event Details
   Panel showing full metadata for a selected instruction (opcode,
   operands, timing, source location, dependencies).

NKI Call Stack
   The chain of NKI function calls from the kernel entry point down to a
   selected instruction, shown in Event Details. When the same helper
   function is called from multiple sites, the call stack identifies which
   call site invoked it. Requires ``NKI_DEBUG_INFO`` at compile time.

Profile Manager
   Landing page for uploading, browsing, and managing profiles.

Deep link
   URL preserving the exact view state (time range, zoom, selections,
   color scheme) for sharing. 

Layout Manager
   Save and load custom widget arrangements. Layouts persist across profiles.

flow-id
   A property on system profile events that indicates a dependency
   relationship. Events with matching flow-ids are connected in the
   Dependency Chain Viewer.

System Timeline Grouping Modes
   The System Trace Viewer supports multiple ways to organize events:

   - **CPU vs Device** (default) — groups by event source
   - **NeuronCore** — groups by individual NeuronCore
   - **Thread** — groups by thread identifier
   - **Process** — groups by process identifier
   - **Instance** — groups by EC2 instance

Host-to-Device / Device-to-Host transfers
   PCIe data transfer events visible in the System Trace Viewer. Each
   direction shows a transfer events track (individual transfers) and a
   transfer bandwidth track (throughput over time). Useful for identifying
   PCIe bottlenecks. Device profiles also show host-device DMA
   engine activity; see
   :ref:`Host-device DMA tracks <neuron-explorer-host-device-dma>`.

NKI instruction coverage
   Percentage of instructions on each engine (tensor, vector, scalar)
   that are NKI-generated vs compiler-generated. Shown in the NKI Engine
   Statistics chart. When below 50%, the Summary Viewer recommends writing
   NKI kernel code for those operations.


Collective operations
---------------------

AllReduce
   Reduce a tensor across all ranks and distribute the result back.

AllGather
   Gather tensors from all ranks and concatenate.

ReduceScatter
   Reduce across ranks, scatter different portions to different ranks.

AllToAll / AllToAllV
   Redistribute data between all ranks. "V" = variable-sized messages.

SB2SB (SBUF-to-SBUF)
   Collective mode transferring data directly between SBUF memories
   without HBM staging. Lower latency.

HBM Collectives
   Collectives staged through HBM. Higher capacity, higher latency.

CC-core
   Dedicated NeuronCore or stream for collective communication. Appears
   as separate tracks in the device timeline.

CC Active
   Percentage of time spent in collective communication operations.
   Shown as a column in the System Profile Summary device profiles table.

Collective operation outliers
   Operations whose duration significantly exceeds the group median for
   that operation type and size. The Summary Viewer's collective operations
   chart highlights these as scatter points far from the cluster, indicating
   potential straggler behavior or interference.


DMA categories
--------------

DMA Data Types
   How DMA transfers are categorized by what they carry:

   - **Instruction** — DMA triggered by compute instructions (loads/stores for compute)
   - **IO** — Input/output tensor transfers (model inputs and outputs)
   - **Weights** — Model weight loading from HBM to SBUF
   - **Dynamic** — Runtime-generated transfers not known at compile time

DMA Source Types
   How DMA transfers are categorized by what generated them:

   - **Static** — Compiler-generated transfers (determined at compile time)
   - **Software Dynamic** — GPSIMD-generated transfers (runtime decisions in custom code)
   - **Hardware Dynamic** — DGE (Descriptor Generation Engine) hardware-generated transfers

Spill
   When the working set exceeds SBUF capacity, data is evicted ("spilled")
   to HBM to make room. The evicted data must be reloaded later when needed
   again, consuming HBM bandwidth for non-useful work.

Reload
   Loading previously-spilled data back from HBM into SBUF. Appears as
   ``spill_reload_bytes`` in the ``Summary`` table. A large share of reload
   traffic indicates the working set doesn't fit in on-chip memory.


System profile summary
----------------------

System Overview Card
   Aggregate information about the profiling session: number of instances,
   processes, total system profile time, cumulative device runtime, and
   total device profiles captured.

HBM Memory Usage Chart
   Line chart showing HBM memory usage over time, with a separate line per
   Logical NeuronCore when per-core data is available.

Device Profiles Table
   Table listing all device profiles in a system profile. Columns include
   Profile Name, LNC, Neuron Cores, Total Duration, Calls, Duration, MFU,
   HFU, HBU, MBU, and CC Active. Rows are expandable for per-engine details.


Additional hardware terms
-------------------------

psum_zero
   A flag in Tensor Engine instruction operands indicating whether the
   PSUM accumulator is zeroed before the operation begins. When
   ``psum_zero=1``, the accumulator starts fresh. When ``psum_zero=0``,
   the instruction accumulates onto existing PSUM contents.

fast weight load
   A compiler optimization that preloads weights into SBUF before they
   are needed, hiding load latency behind computation. Not shown as a
   distinct indicator in profiles — visible as overlapping DMA and
   Tensor Engine activity in the timeline.

Profiler overhead
   Additional resource consumption from profiling itself.
   ``ProfileMode.DEVICE`` reserves ~5 GB HBM on Trn2 and Trn3 for hardware
   notifications. DGE notifications add DMA traffic. System profiling
   adds CPU overhead for event recording. Designed to be <2% for
   system-only profiles.


Common instruction opcodes
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Opcode
     - Engine
     - Description
   * - MATMUL
     - Tensor
     - Matrix multiplication
   * - LDWEIGHTS
     - Tensor
     - Load weight data for matmul
   * - TENSOR_TENSOR
     - Vector
     - Elementwise operation between two tensors
   * - SCALAR
     - Vector
     - Scalar operation on tensor elements
   * - REDUCE
     - Vector
     - Reduction (sum, max, etc.)
   * - ACTIVATE
     - Scalar
     - Activation function
   * - DMA_DIRECT2D
     - DMA
     - Direct 2D data transfer
   * - EVENT_SEMAPHORE
     - Sync
     - Semaphore increment or wait
   * - NONZERO_WITH_COUNT
     - GPSIMD
     - Count non-zero elements


DMA packet fields
^^^^^^^^^^^^^^^^^

variable
   Tensor name associated with a DMA transfer. For collective DMAs, shows the
   collective operation the DMA belongs to (for example, ``all_gather.12`` or
   ``reduce_scatter.5``). Shows ``unknown`` when DGE notifications are not
   enabled.

queue_type
   DMA queue classification. ``instruction`` often indicates a collective DMA.

queue_idx
   DMA queue index. ``11`` is commonly associated with collective operations
   (not guaranteed).

DMA direction (src/dst)
   DMA transfers move data between memory regions. The profiler shows
   source and destination addresses but does not currently label them as
   "read" or "write" explicitly. Determine direction from context:
   HBM address → SBUF address = read (load); SBUF → HBM = write (store).

Skipped DMA
   A DMA transfer that was scheduled but not executed (e.g., due to
   conditional logic or runtime-skipped regions). Skipped DMAs do not
   contribute to ``DmaTransferTotalBytes`` in the Summary but their static
   allocation may still appear in ``StaticDmaSize``. This can cause
   ``StaticDmaSize > DmaTransferTotalBytes``.

Unknown opcode
   Instructions showing as "unknown" or "Operation(N)" in the timeline
   indicate the profiler's instruction decoder doesn't recognize the
   opcode. Common examples: ``activate2``, ``select_reduce``,
   ``range_select``, ``NONZERO_WITH_COUNT``. These are typically newer
   instructions added after the profiler version was built. Updating
   ``neuron-explorer`` to the latest SDK version usually resolves this.


Processing status
-----------------

PROCESSING
   Profile uploaded, being converted to viewable Parquet tables.

ERROR_PROCESS_INCOMPLETE
   Processing failed. Common causes: profile too large, malformed artifacts,
   disk space, or NEFF/NTFF UUID mismatch.

No metadata found for system profile
   Upload directory structure doesn't match expected format. Missing
   ``trace_info.pb`` or layout incorrect.
