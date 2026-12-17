.. _neuron-architecture-index:

.. meta::
   :description: Explore the hardware architecture of AWS Neuron instances, including EC2 Trn3, Trn2, Trn1, and Inf2 instances, AWS Trainium, Trainium2, Trainium3, and Inferentia2 chips, and NeuronCore processing units. Learn about system specifications, memory hierarchies, interconnect topologies, and architectural considerations for machine learning workloads.
   :date-modified: 2026-11-16

AWS Neuron architecture guides
==============================

Review and understand the hardware architecture of AWS Neuron instances, including AWS Elastic Compute Cloud (EC2) ``Trn`` and ``Inf`` instance types, AWS Trainium, Trainium2, Trainium3, and Inferentia2 chips, and NeuronCore processing units. The documentation covers system specifications, memory hierarchies, interconnect topologies, and architectural considerations for machine learning workloads.

About Neuron Hardware
----------------------

AWS Neuron hardware consists of custom-designed machine learning accelerators optimized for deep learning workloads. This section covers the architecture and capabilities of AWS Trainium, Trainium2, Trainium3, and Inferentia2 chips, their NeuronCore processing units, and the EC2 instances that host them. Trn3 and Trn2 are the latest platforms for large language model (LLM) training and inference.

Trainium Architecture
----------------------

.. grid:: 2
   :gutter: 2

   .. grid-item-card::
      :link: neuron-hardware/trainium3
      :link-type: doc
      :class-body: sphinx-design-class-title-small
      :class-card: sd-border-2

      **AWS Trainium3**
      :bdg-info:`overview`
      ^^^
      Third-generation training accelerator chip

   .. grid-item-card::
      :link: neuron-hardware/trainium2
      :link-type: doc
      :class-body: sphinx-design-class-title-small
      :class-card: sd-border-2

      **AWS Trainium2**
      :bdg-info:`overview`
      ^^^
      Second-generation training accelerator chip

   .. grid-item-card::
      :link: neuron-hardware/trainium
      :link-type: doc
      :class-body: sphinx-design-class-title-small
      :class-card: sd-border-2

      **AWS Trainium**
      :bdg-info:`overview`
      ^^^
      First-generation training accelerator chip

Inferentia Architecture
------------------------

.. grid:: 2
   :gutter: 2

   .. grid-item-card::
      :link: neuron-hardware/inferentia2
      :link-type: doc
      :class-body: sphinx-design-class-title-small
      :class-card: sd-border-2

      **AWS Inferentia2**
      :bdg-info:`overview`
      ^^^
      Second-generation inference accelerator chip

NeuronCore Architecture
------------------------

NeuronCores are fully-independent heterogenous compute-units that power Trainium, Trainium2, Trainium3, and Inferentia2 chips.

.. grid:: 2
   :gutter: 2

   .. grid-item-card::
      :link: neuron-hardware/neuron-core-v4
      :link-type: doc
      :class-body: sphinx-design-class-title-small
      :class-card: sd-border-2

      **NeuronCore v4**
      :bdg-info:`overview`
      ^^^
      Processing unit architecture for Trainium3

   .. grid-item-card::
      :link: neuron-hardware/neuron-core-v3
      :link-type: doc
      :class-body: sphinx-design-class-title-small
      :class-card: sd-border-2

      **NeuronCore v3**
      :bdg-info:`overview`
      ^^^
      Processing unit architecture for Trainium2

   .. grid-item-card::
      :link: neuron-hardware/neuron-core-v2
      :link-type: doc
      :class-body: sphinx-design-class-title-small
      :class-card: sd-border-2

      **NeuronCore v2**
      :bdg-info:`overview`
      ^^^
      Processing unit architecture for Inferentia2 and Trainium

Neuron AWS EC2 Platform Architecture
-------------------------------------

Overviews of the AWS Inf and Trn instance and UltraServer architectures.

.. grid:: 2
   :gutter: 2

   .. grid-item-card::
      :link: neuron-hardware/trn3-arch
      :link-type: doc
      :class-body: sphinx-design-class-title-small
      :class-card: sd-border-2

      **Trn3 Architecture**
      :bdg-info:`overview`
      ^^^
      Trn3 instance architecture and specifications

   .. grid-item-card::
      :link: neuron-hardware/trn3sr-arch
      :link-type: doc
      :class-body: sphinx-design-class-title-small
      :class-card: sd-border-2

      **Trn3SR Architecture**
      :bdg-info:`overview`
      ^^^
      Trn3SR decode UltraServer and Trainium3SR chip

   .. grid-item-card:: Trn2 Architecture
      :link: neuron-hardware/trn2-arch
      :link-type: doc
      :class-body: sphinx-design-class-title-small
      :class-card: sd-border-2

      **Trn2 Architecture**
      :bdg-info:`overview`
      ^^^
      Trn2 instance architecture and specifications

   .. grid-item-card::
      :link: neuron-hardware/trn1-arch
      :link-type: doc
      :class-body: sphinx-design-class-title-small
      :class-card: sd-border-2

      **Trn1 Architecture**
      :bdg-info:`overview`
      ^^^
      Trn1 instance architecture and specifications

   .. grid-item-card::
      :link: neuron-hardware/inf2-arch
      :link-type: doc
      :class-body: sphinx-design-class-title-small
      :class-card: sd-border-2

      **Inf2 Architecture**
      :bdg-info:`overview`
      ^^^
      Inf2 instance architecture and specifications

Legacy platforms
----------------

Inf1, the first-generation AWS Inferentia chip, NeuronCore-v1, and the Inf1-only NeuronCore
Pipeline feature are retired. Their documentation is archived. See
:ref:`archive-inf1-architecture`.

.. toctree::
   :maxdepth: 1
   :hidden:

   AWS Trainium3 <neuron-hardware/trainium3>
   AWS Trainium2 <neuron-hardware/trainium2>
   AWS Trainium <neuron-hardware/trainium>
   AWS Inferentia2 <neuron-hardware/inferentia2>
   NeuronCore v4 <neuron-hardware/neuron-core-v4>
   NeuronCore v3 <neuron-hardware/neuron-core-v3>
   NeuronCore v2 <neuron-hardware/neuron-core-v2>
   Trn3 Architecture <neuron-hardware/trn3-arch>
   Trn3SR Architecture <neuron-hardware/trn3sr-arch>
   Trn2 Architecture <neuron-hardware/trn2-arch>
   Trn1 Architecture <neuron-hardware/trn1-arch>
   Inf2 Architecture <neuron-hardware/inf2-arch>
