.. meta::
   :description: Neuron Explorer documentation for performance profiling, debugging, and optimization of ML workloads on AWS Trainium and Inferentia.
   :date-modified: 2026-12-17

.. _neuron-explorer-home:

Neuron Explorer
=================

Neuron Explorer is a suite of tools designed to support ML engineers throughout their development journey on AWS Trainium. Neuron Explorer helps developers maintain context, iterate efficiently, and focus on building and optimizing high-performance models. Developers can access Neuron Explorer from CLI, UI, or inside their IDE through VSCode integration.

Supported hardware
~~~~~~~~~~~~~~~~~~~

* AWS Trainium: trn3 (including Trn3 Gen2, ``trn3en.24xlarge``), trn2, trn1
* AWS Inferentia 2: inf2

Neuron Explorer is not supported on Inf1.

When to use Neuron Explorer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: auto
   :header-rows: 1
   :align: left

   * - Scenario
     - Start with
   * - "My training step is slower than expected"
     - System profile — identify which phase (forward, backward, optimizer, communication) dominates
   * - "My model has low hardware utilization"
     - Device profile — see engine utilization, DMA activity, and idle time
   * - "Collective operations are slow"
     - Multi-worker system profile — compare timing across ranks
   * - "My NKI kernel is underperforming"
     - Device profile with source code linking — correlate instructions to kernel code
   * - "I need to compare before/after an optimization"
     - Capture both, view side-by-side in the summary viewer

Profiling Viewers
--------------------

Neuron Explorer enables ML performance engineers to trace execution from source code down to hardware operations, enabling detailed analysis of model behavior at every layer of the stack. The suite of tools supports both single-node and distributed applications, allowing developers to analyze workloads at scale. 

Getting Started
---------------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card::
      :link: get-started
      :link-type: doc
      :class-card: sd-border-2

      **Get Started**
      :bdg-primary:`quickstart`
      ^^^
      Capture a profile of your Neuron workload, launch Neuron Explorer, and upload your profile for interactive analysis in the browser or VS Code.

   .. grid-item-card::
      :link: how-to-profile-workload
      :link-type: doc
      :class-card: sd-border-2

      **Capture Profiles**
      :bdg-primary:`how-to`
      ^^^
      Learn how to capture profiles using JAX, environment variables, or the CLI.

   .. grid-item-card::
      :link: how-to-profile-pytorch
      :link-type: doc
      :class-card: sd-border-2

      **Capture PyTorch Profiles**
      :bdg-primary:`how-to`
      ^^^
      Capture profiles from PyTorch workloads with ``torch.profiler`` and ``NeuronConfig``.

   .. grid-item-card::
      :link: overview-ui-tour
      :link-type: doc
      :class-card: sd-border-2

      **UI Overview**
      :bdg-info:`overview`
      ^^^
      Guided tour of every viewer and tool in Neuron Explorer, grouped by use case.

Visualization and Analysis
---------------------------

.. grid:: 1
   :gutter: 3

   .. grid-item-card::
      :link: overview-device-profiles
      :link-type: doc
      :class-card: sd-border-2

      **Device Trace Viewer**
      :bdg-info:`overview`
      ^^^
      Explore hardware-level execution with timeline view, operator table, event details, annotations, dependency highlighting, search, and more analysis features.

   .. grid-item-card::
      :link: overview-system-profiles
      :link-type: doc
      :class-card: sd-border-2

      **System Trace Viewer**
      :bdg-info:`overview`
      ^^^
      Explore system-level execution with timeline view and more analysis features.

   .. grid-item-card::
      :link: overview-unified-trace-viewer
      :link-type: doc
      :class-card: sd-border-2

      **Unified Trace Viewer (Developer Preview)**
      :bdg-info:`overview`
      ^^^
      View host and device activity on one clock-synchronized timeline, from framework operations and runtime calls down to instructions, DMA, and collectives.

   .. grid-item-card::
      :link: overview-dependency-chain-viewer
      :link-type: doc
      :class-card: sd-border-2

      **Dependency Chain Viewer**
      :bdg-info:`overview`
      ^^^
      See what an instruction or system event depends on, follow those dependencies back as a chain, and view them highlighted on the timeline.


.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card::
      :link: overview-hierarchy-view
      :link-type: doc
      :class-card: sd-border-2

      **Hierarchy Viewer**
      :bdg-info:`overview`
      ^^^
      Visualize the entire execution from model layers down to hardware execution, supporting interactivity with device viewer and source code linking.

   .. grid-item-card::
      :link: how-to-link-view-source-code
      :link-type: doc
      :class-card: sd-border-2

      **Source Code Viewer**
      :bdg-primary:`how-to`
      ^^^
      Navigate between NKI and PyTorch source code and profile data with bidirectional linking and highlighting.

   .. grid-item-card::
      :link: overview-summary-page
      :link-type: doc
      :class-card: sd-border-2

      **Summary Viewer**
      :bdg-info:`overview`
      ^^^
      Get streamlined performance insights and optimization recommendations with high-level metrics and visualizations.

   .. grid-item-card::
      :link: overview-tensor-viewer
      :link-type: doc
      :class-card: sd-border-2

      **Tensor Viewer**
      :bdg-info:`overview`
      ^^^
      View tensor information, including names, sizes, shapes, and memory usage details.

   .. grid-item-card::
      :link: overview-memory-viewer
      :link-type: doc
      :class-card: sd-border-2

      **Memory Viewer**
      :bdg-info:`overview`
      ^^^
      Analyze memory allocation, usage patterns, and potential inefficiencies across SBUF partitions.

   .. grid-item-card::
      :link: overview-region-highlighter
      :link-type: doc
      :class-card: sd-border-2

      **Region Highlighter**
      :bdg-info:`overview`
      ^^^
      Automatically identify optimization regions in your profiles based on collective operations, hierarchy data, and kernel stack frames.

Optimization guides
-------------------

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card::
      :link: how-to-reduce-host-to-device-transfer-overhead
      :link-type: doc
      :class-card: sd-border-2

      **Reduce host-to-device transfer overhead**
      :bdg-primary:`how-to`
      ^^^
      Find host-to-device copies that leave the device idle, and remove them by keeping buffers on the device.

   .. grid-item-card::
      :link: how-to-reduce-device-to-host-transfer-overhead
      :link-type: doc
      :class-card: sd-border-2

      **Reduce device-to-host transfer overhead**
      :bdg-primary:`how-to`
      ^^^
      Find device-to-host copies that leave the device idle, and reduce results on the device before copying them back.

   .. grid-item-card::
      :link: how-to-reduce-inefficient-dma-transfers
      :link-type: doc
      :class-card: sd-border-2

      **Reduce inefficient DMA transfers**
      :bdg-primary:`how-to`
      ^^^
      Find small, inefficient DMA transfers in a device profile, and move more data per transfer.

Tutorials
----------

.. grid:: 1
   :gutter: 3

   .. grid-item-card::
      :link: /nki/guides/use-neuron-explorer
      :link-type: doc
      :class-card: sd-border-2

      **Profile a NKI Kernel**
      :bdg-primary:`how-to`
      ^^^
      Learn how to profile a NKI kernel with Neuron Explorer.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card::
      :link: /tools/tutorials/performance-profiling-vllm
      :link-type: doc
      :class-card: sd-border-2

      **vLLM Performance**
      :bdg-primary:`tutorial`
      ^^^
      Capture and analyze system-level and device-level profiles for vLLM inference workloads on Trainium.

   .. grid-item-card::
      :link: /torch/guides/memory-profiling-guide
      :link-type: doc
      :class-card: sd-border-2

      **Profile Memory in TorchNeuron**
      :bdg-primary:`how-to`
      ^^^
      Read memory statistics, inspect fragmentation, and record a memory snapshot in TorchNeuron, then open it in the Memory Viewer.

Profile with AI agents
^^^^^^^^^^^^^^^^^^^^^^

:ref:`Neuron Agentic Development <neuron-agentic-development>` provides skills that run inside agentic coding environments such as Claude Code and Kiro. These skills capture Neuron Explorer profiles, analyze the profile data, and work out which operator binds on compute or memory. The tutorials below use vLLM Neuron inference as the example workload; the profiling skill starts and drives the server itself. Each tutorial has a matching deep dive that explains what the skill does and how to interpret its output.

.. grid:: 1 2 3 3
   :gutter: 3

   .. grid-item-card::
      :link: /tools/neuron-agentic-development/tutorials/profiling-vllm-neuron-tutorial
      :link-type: doc
      :class-card: sd-border-2

      **Capture prefill and decode profiles with an agent**
      :bdg-primary:`tutorial`
      ^^^
      Capture separate prefill and decode device profiles from a vLLM Neuron server. Deep dive: :ref:`neuron-framework-profiling-vllm-neuron`.

   .. grid-item-card::
      :link: /tools/neuron-agentic-development/tutorials/profile-analysis-vllm-neuron-tutorial
      :link-type: doc
      :class-card: sd-border-2

      **Analyze a profile with an agent**
      :bdg-primary:`tutorial`
      ^^^
      Localize bottlenecks in a captured profile: session timing, roofline bounds, collectives, and per-component attribution. Deep dive: :ref:`neuron-framework-profile-analysis-vllm-neuron`.

   .. grid-item-card::
      :link: /tools/neuron-agentic-development/tutorials/hardware-entitlement-tutorial
      :link-type: doc
      :class-card: sd-border-2

      **Find the binding operator with an agent**
      :bdg-primary:`tutorial`
      ^^^
      Compute per-operator compute and HBM floors for an LLM inference config before you profile. Deep dive: :ref:`neuron-hardware-entitlement`.


Additional Resources
--------------------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card::
      :link: profile-artifacts
      :link-type: doc
      :class-card: sd-border-2

      **Profile Files**
      :bdg-info:`reference`
      ^^^
      What each captured file (NEFF, NTFF, ``.pb``) contains, which files each profile type needs, and how files are named and paired.

   .. grid-item-card::
      :link: environment-variables
      :link-type: doc
      :class-card: sd-border-2

      **Environment Variables**
      :bdg-info:`reference`
      ^^^
      Which variables each capture method needs, what each variable does, and recommended combinations.

   .. grid-item-card::
      :link: profile-schema-reference
      :link-type: doc
      :class-card: sd-border-2

      **Profile Parquet Schema Reference**
      :bdg-info:`reference`
      ^^^
      Reference for profile output data tables and fields, matching ``neuron-explorer view --show-profile-schema``.

   .. grid-item-card::
      :link: how-to-analyze-profile-output
      :link-type: doc
      :class-card: sd-border-2

      **Analyze Profile Output**
      :bdg-primary:`how-to`
      ^^^
      Query the Parquet tables or export a timeline region to CSV.

.. _download-neuron-explorer-vscode:

Download Neuron Explorer for Visual Studio Code
------------------------------------------------

The Neuron Explorer VSCode extension is available on the Visual Studio Code Extension Marketplace.

To install the extension, open the Extensions view in VSCode by pressing **Ctrl+Shift+X** (Windows/Linux) or **CMD+Shift+X** (MacOS), and search for ``AWS Neuron Explorer``. Select the extension published by **Amazon Web Services** in the sidebar, then click the blue **Install** button.

.. _neuron-explorer-faq:

Neuron Explorer FAQ
-------------------

What can I expect from the Neuron Explorer?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Neuron Explorer provides a comprehensive profiling experience with both device-level and system-level profiling support. Neuron Explorer features an enhanced profiling experience with hierarchical profiling, bidirectional code linking, IDE integration, and more. In future releases, Neuron Explorer will continue to expand with additional profiling viewers and features, debugging capabilities, and enhanced recommendation and analysis tools to support the entire ML development journey on Trainium.

What is the difference between device-level and system-level profiling?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Device-level profiling captures hardware execution data from NeuronCores, including compute engine instructions, DMA operations, and hardware utilization. Use device-level profiling to analyze hardware performance, identify compute or memory bottlenecks, and optimize kernel implementations.

System-level profiling captures software execution data, including framework operations, Neuron Runtime API calls, CPU utilization, and memory usage. Use system-level profiling to analyze framework overhead, identify CPU bottlenecks, and debug runtime issues.

Is Neuron Explorer going to replace Neuron Profiler and Neuron Profiler 2.0?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Yes. Neuron Explorer is the recommended profiling tool and replaces both Neuron Profiler and Profiler 2.0.

Neuron Profiler and Profiler 2.0 reached end of support in the Neuron 2.29 release. They no longer receive updates or technical support, though they remain accessible through the ``neuron-profile`` package in earlier releases. Their user guides are preserved under :ref:`archived-neuron-profiler`. Migrate to Neuron Explorer.

Are my existing profiles compatible with Neuron Explorer?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Yes. Neuron Explorer is backwards compatible with profile data captured using Neuron Profiler or Profiler 2.0. Existing profile files must be reprocessed before viewing in Neuron Explorer, but you do not need to recapture them. See :ref:`new-neuron-profiler-setup`.

For detailed migration guidance, including CLI command mappings and feature comparisons, see the :doc:`migration-faq`.


.. toctree::
   :hidden:
   :maxdepth: 2

   Get started <get-started>
   Capture profiles <how-to-profile-workload>
   Capture PyTorch profiles <how-to-profile-pytorch>
   Viewers <viewers-index>
   Guides and tutorials <optimization-guides-index>
   Reference and troubleshooting <reference-index>
