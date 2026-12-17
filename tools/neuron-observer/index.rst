.. meta::
   :description: Neuron Observer collects device health, hardware fault, and performance metrics from AWS Trainium clusters.
   :keywords: AWS Neuron, Neuron Observer, Trainium, observability, cluster health, hardware faults, metrics, nobs, EKS
   :date-modified: 2026-12-17
   :content-type-template: _content-types/conceptual-overview.rst

.. _neuron-observer-index:

========================
What is Neuron Observer?
========================

Neuron Observer collects accelerator and system telemetry from AWS Trainium clusters. It reports device health, hardware faults, and performance metrics for each node.

.. note::

   Neuron Observer is in public beta. It is supported on Trainium 2 (Trn2) and Trainium 3 (Trn3, including Trn3 Gen2) instances only. APIs, metric names, and installation steps can change before general availability. During the beta, ``neuron-monitor`` remains fully supported and no migration is required. For more information about ``neuron-monitor``, see the :ref:`neuron-monitor user guide <neuron-monitor-ug>`.

Applies to
----------

- Cluster health monitoring for training and inference workloads on Trainium.
- Trainium 2 (Trn2) and Trainium 3 (Trn3, including Trn3 Gen2, ``trn3en.24xlarge``) instances running on Amazon EKS.

Core capabilities
-----------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Capability
     - Question it answers
     - Example output / detail
   * - Health state
     - Is this device healthy?
     - 3-state classification: ``healthy``, ``unhealthy``, or ``unknown``.
   * - Fault localization and recommended actions
     - Which device is affected, what's wrong, and what should I do?
     - Identifies affected nodes, devices, and fault components, with recommended recovery actions and investigative steps. See :ref:`Device diagnosis <neuron-observer-api-device-diagnosis>`.
   * - Active health check
     - Can I validate device functionality before running workloads or after recovery?
     - Runs on-demand diagnostics on an idle node and reports pass/fail results.
   * - Performance telemetry
     - What accelerator and system signals are available for investigating performance?
     - Utilization, latency, EFA, ECC, runtime, and device metrics.
   * - Lower-level API access
     - Can I access lower-level signals for custom scheduling, debugging, or research?
     - Snapshot API access to lower-level metrics and signals in addition to the default exported metric set.

How does Neuron Observer work?
------------------------------

Neuron Observer runs a daemon on each Trainium node. The daemon updates device health when it receives driver health events and collects other telemetry at a configurable interval. Prometheus can scrape metrics and health gauges from the daemon, or the daemon can send them through OpenTelemetry. The API exposes fault events.

On a single node, the daemon collects telemetry from the Neuron driver, sysfs, procfs, and runtime data, stores the latest snapshot, and exposes it through the HTTP API, the ``nobs`` CLI, and an OpenTelemetry exporter that pushes to a co-located ADOT collector. The ADOT collector sends the metrics to your observability backends.

The daemon runs in a separate DaemonSet pod. If the daemon stops, the training workload continues, but Observer stops collecting and publishing node signals until the daemon recovers.

How you consume Neuron Observer signals
----------------------------------------

Use Prometheus and Grafana, Amazon Managed Service for Prometheus (AMP), or Amazon CloudWatch to consume Neuron Observer signals. Use the API and CLI to integrate health signals into a scheduler, control plane, or debugging workflow.

Further reading
---------------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card::
      :link: /tools/neuron-observer/get-started
      :link-type: doc
      :class-card: sd-border-2

      **Get started**
      :bdg-primary:`quickstart`
      ^^^
      Install Neuron Observer on your Trainium cluster and view your first metrics in Grafana.

   .. grid-item-card::
      :link: /tools/neuron-observer/install-configure
      :link-type: doc
      :class-card: sd-border-2

      **Install and configure**
      :bdg-primary:`how-to`
      ^^^
      Install options, Helm chart components and settings, verification, and upgrades.

   .. grid-item-card::
      :link: /tools/neuron-observer/configure-metrics-export
      :link-type: doc
      :class-card: sd-border-2

      **Configure metrics export**
      :bdg-primary:`how-to`
      ^^^
      Export metrics to Amazon CloudWatch or Amazon Managed Service for Prometheus, or configure Prometheus scraping.

   .. grid-item-card::
      :link: /tools/neuron-observer/configuration-reference
      :link-type: doc
      :class-card: sd-border-2

      **Configuration reference**
      :bdg-info:`reference`
      ^^^
      Look up the Neuron Observer Helm chart values, their types, and defaults.

   .. grid-item-card::
      :link: /tools/neuron-observer/metrics-fault-reference
      :link-type: doc
      :class-card: sd-border-2

      **Metrics and faults**
      :bdg-info:`reference`
      ^^^
      Reference for the metrics and fault events Neuron Observer reports.

   .. grid-item-card::
      :link: /tools/neuron-observer/api-reference
      :link-type: doc
      :class-card: sd-border-2

      **API reference**
      :bdg-info:`reference`
      ^^^
      Reference for the daemon HTTP API: endpoints, request and response fields, errors, and the event stream.

   .. grid-item-card::
      :link: /tools/neuron-observer/health-check
      :link-type: doc
      :class-card: sd-border-2

      **Health check**
      :bdg-info:`reference`
      ^^^
      Reference for the on-demand hardware health check: test suite, outcomes, failure reasons, and limitations.

   .. grid-item-card::
      :link: /tools/neuron-observer/uninstall
      :link-type: doc
      :class-card: sd-border-2

      **Uninstall**
      :bdg-primary:`how-to`
      ^^^
      Remove Neuron Observer and the resources you created for it.

   .. grid-item-card::
      :link: /tools/neuron-observer/troubleshooting-faq
      :link-type: doc
      :class-card: sd-border-2

      **Troubleshooting and FAQs**
      :bdg-info:`troubleshooting`
      ^^^
      Common issues, FAQs, and public beta limitations.

.. toctree::
   :maxdepth: 1
   :hidden:

   Get started </tools/neuron-observer/get-started>
   Install and configure </tools/neuron-observer/install-configure>
   Configure metrics export </tools/neuron-observer/configure-metrics-export>
   Configuration reference </tools/neuron-observer/configuration-reference>
   Metrics and faults </tools/neuron-observer/metrics-fault-reference>
   API reference </tools/neuron-observer/api-reference>
   Health check </tools/neuron-observer/health-check>
   Uninstall </tools/neuron-observer/uninstall>
   Troubleshooting and FAQs </tools/neuron-observer/troubleshooting-faq>
