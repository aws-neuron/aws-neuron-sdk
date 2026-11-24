Viewers
========

Explore the Neuron Explorer interface and choose a viewer for your profiling task.

.. grid:: 2
   :gutter: 2

   .. grid-item-card:: UI overview
      :link: overview-ui-tour
      :link-type: doc
      :class-header: sd-bg-primary sd-text-white

      Guided tour of every viewer and tool in Neuron Explorer, grouped by use case.

   .. grid-item-card:: Device Trace Viewer
      :link: overview-device-profiles
      :link-type: doc
      :class-header: sd-bg-primary sd-text-white

      Explore hardware-level execution with timeline view, operator table, event details, annotations, dependency highlighting, search, and more analysis features.

   .. grid-item-card:: System Trace Viewer
      :link: overview-system-profiles
      :link-type: doc
      :class-header: sd-bg-primary sd-text-white

      Explore system-level execution with timeline view and more analysis features.

   .. grid-item-card:: Unified Trace Viewer (Developer Preview)
      :link: overview-unified-trace-viewer
      :link-type: doc
      :class-header: sd-bg-primary sd-text-white

      View host and device activity on one clock-synchronized timeline, from framework operations and runtime calls down to instructions, DMA, and collectives.

   .. grid-item-card:: Dependency Chain Viewer
      :link: overview-dependency-chain-viewer
      :link-type: doc
      :class-header: sd-bg-primary sd-text-white

      See what an instruction or system event depends on, follow those dependencies back as a chain, and view them highlighted on the timeline.

   .. grid-item-card:: Hierarchy Viewer
      :link: overview-hierarchy-view
      :link-type: doc
      :class-header: sd-bg-primary sd-text-white

      Visualize the entire execution from model layers down to hardware execution, supporting interactivity with device viewer and source code linking.

   .. grid-item-card:: Source Code Viewer
      :link: how-to-link-view-source-code
      :link-type: doc
      :class-header: sd-bg-primary sd-text-white

      Navigate between NKI and PyTorch source code and profile data with bidirectional linking and highlighting.

   .. grid-item-card:: Summary Viewer
      :link: overview-summary-page
      :link-type: doc
      :class-header: sd-bg-primary sd-text-white

      Get streamlined performance insights and optimization recommendations with high-level metrics and visualizations.

   .. grid-item-card:: Tensor Viewer
      :link: overview-tensor-viewer
      :link-type: doc
      :class-header: sd-bg-primary sd-text-white

      View tensor information, including names, sizes, shapes, and memory usage details.

   .. grid-item-card:: Memory Viewer
      :link: overview-memory-viewer
      :link-type: doc
      :class-header: sd-bg-primary sd-text-white

      Analyze memory allocation, usage patterns, and potential inefficiencies across SBUF partitions.

   .. grid-item-card:: Region Highlighter
      :link: overview-region-highlighter
      :link-type: doc
      :class-header: sd-bg-primary sd-text-white

      Automatically identify optimization regions in your profiles based on collective operations, hierarchy data, and kernel stack frames.

   .. grid-item-card:: AI Recommendation Viewer
      :link: overview-ai-recommendations
      :link-type: doc
      :class-header: sd-bg-primary sd-text-white

      Get AI-powered bottleneck analysis and optimization recommendations for NKI profiles.

.. toctree::
   :hidden:
   :maxdepth: 1

   UI overview <overview-ui-tour>
   Device Trace Viewer <overview-device-profiles>
   System Trace Viewer <overview-system-profiles>
   Unified Trace Viewer <overview-unified-trace-viewer>
   Dependency Chain Viewer <overview-dependency-chain-viewer>
   Hierarchy Viewer <overview-hierarchy-view>
   Source Code Viewer <how-to-link-view-source-code>
   Summary Viewer <overview-summary-page>
   Tensor Viewer <overview-tensor-viewer>
   Memory Viewer <overview-memory-viewer>
   Region Highlighter <overview-region-highlighter>
   AI Recommendation Viewer <overview-ai-recommendations>
