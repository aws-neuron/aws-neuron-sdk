Guides and tutorials
====================

Step-by-step guides that use Neuron Explorer to identify one kind of performance bottleneck and fix it, and tutorials that profile a complete workload from capture to analysis, by hand or with the :doc:`Neuron Agentic Development </tools/neuron-agentic-development/index>` skills.

Optimization guides
-------------------

Each guide takes one bottleneck from a profile to a fix: how to recognize it, which viewers to use, what the measurements mean, and what improved after the change.

.. grid:: 2
   :gutter: 2

   .. grid-item-card::
      :link: how-to-reduce-host-to-device-transfer-overhead
      :link-type: doc
      :class-card: sd-border-2

      **Reduce host-to-device transfer overhead**
      :bdg-primary:`how-to`
      ^^^
      Find host-to-device copies that leave the device idle in a system profile, and remove them by keeping buffers on the device.

   .. grid-item-card::
      :link: how-to-reduce-device-to-host-transfer-overhead
      :link-type: doc
      :class-card: sd-border-2

      **Reduce device-to-host transfer overhead**
      :bdg-primary:`how-to`
      ^^^
      Find device-to-host copies that leave the device idle in a system profile, and reduce results on the device before copying them back.

   .. grid-item-card::
      :link: how-to-reduce-inefficient-dma-transfers
      :link-type: doc
      :class-card: sd-border-2

      **Reduce inefficient DMA transfers**
      :bdg-primary:`how-to`
      ^^^
      Find small, inefficient DMA transfers in a device profile, and move more data per transfer.

Tutorials and related guides
----------------------------

.. grid:: 2
   :gutter: 2

   .. grid-item-card::
      :link: /nki/guides/use-neuron-explorer
      :link-type: doc
      :class-card: sd-border-2

      **Profile a NKI kernel**
      :bdg-primary:`how-to`
      ^^^
      Capture a device profile of a NKI kernel, link instructions back to the kernel source, and mark kernel phases as NKI regions.

   .. grid-item-card::
      :link: /nki/deep-dives/nki_perf_guide
      :link-type: doc
      :class-card: sd-border-2

      **NKI performance guide**
      :bdg-info:`deep dive`
      ^^^
      How to reason about the performance of a NKI kernel: engine utilization, data movement, and the optimizations that address each bottleneck.

   .. grid-item-card::
      :link: /tools/tutorials/performance-profiling-vllm
      :link-type: doc
      :class-card: sd-border-2

      **Profile a vLLM inference workload**
      :bdg-primary:`tutorial`
      ^^^
      Serve a model with the vLLM Neuron plugin, capture system and device profiles with the built-in profiler interface, and open them in Neuron Explorer.

   .. grid-item-card::
      :link: /vllm-neuron/docs/guides/how-to-profile-workloads
      :link-type: doc
      :class-card: sd-border-2

      **Profile vLLM Neuron workloads**
      :bdg-primary:`how-to`
      ^^^
      Capture profiles on a live vLLM server with the ``/start_profile`` and ``/stop_profile`` endpoints, including iteration control and disaggregated inference.

   .. grid-item-card::
      :link: /tools/neuron-agentic-development/tutorials/profiling-vllm-neuron-tutorial
      :link-type: doc
      :class-card: sd-border-2

      **Capture prefill and decode profiles with an agent**
      :bdg-primary:`tutorial`
      ^^^
      Use the Neuron Agentic Development Profiling skill to capture a vLLM Neuron server's prefill and steady-state decode as separate device and system profiles.

   .. grid-item-card::
      :link: /tools/neuron-agentic-development/tutorials/profile-analysis-vllm-neuron-tutorial
      :link-type: doc
      :class-card: sd-border-2

      **Analyze a profile with an agent**
      :bdg-primary:`tutorial`
      ^^^
      Use the Profile Analysis skill on a capture: which graphs ran, a step's roofline floors and binding engine, its collective share, and which model component is responsible.

.. toctree::
   :hidden:
   :maxdepth: 1

   Reduce host-to-device transfer overhead <how-to-reduce-host-to-device-transfer-overhead>
   Reduce device-to-host transfer overhead <how-to-reduce-device-to-host-transfer-overhead>
   Reduce inefficient DMA transfers <how-to-reduce-inefficient-dma-transfers>
