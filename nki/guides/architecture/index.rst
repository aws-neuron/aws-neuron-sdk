.. meta::
    :description: NKI and Neuron Architectures.
    :keywords: NKI, AWS Neuron, Architecture, Trainium, trn3, trn2, trn1, inf2
    :date-modified: 11/20/2026

.. _nki-architecture-guides:

NKI and Neuron Architecture
----------------------------

NKI currently supports the following NeuronDevice generations:

* Trainium3, available on AWS ``trn3`` instances and UltraServers
* Trainium2, available on AWS ``trn2`` instances and UltraServers

The documents below provide an architecture deep dive of each NeuronDevice generation,
with a focus on areas that NKI developers can directly control through kernel implementation.

* :doc:`Trainium3 Architecture Guide </nki/guides/architecture/trainium3_arch>` covers the enhancements in Trainium3 compared to Trainium2.
* :doc:`Trainium2 Architecture Guide </nki/guides/architecture/trainium2_arch>` walks through the architecture enhancements in Trainium2 compared to Trainium/Inferentia2.
* :doc:`Trainium/Inferentia2 Architecture Guide </nki/guides/architecture/trainium_inferentia2_arch>` covers the older Trainium/Inferentia2 generation and the NeuronDevice basics that the Trainium2 and Trainium3 guides build on.
  
The Trainium2 and Trainium3 guides describe the changes from the previous generation. Read the :doc:`Trainium/Inferentia2 Architecture Guide </nki/guides/architecture/trainium_inferentia2_arch>` first for the NeuronDevice basics, then the guide for the generation that your kernels target.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Trainium3 Architecture Guide
      :link: trainium3_arch
      :link-type: ref
      :class-body: sphinx-design-class-title-small

      Latest architecture features and capabilities in Trainium3 devices.

   .. grid-item-card:: Trainium2 Architecture Guide
      :link: trainium2_arch
      :link-type: ref
      :class-body: sphinx-design-class-title-small

      Architecture enhancements and improvements in the Trainium2 generation.

.. grid:: 1
   :gutter: 3

   .. grid-item-card:: Trainium/Inferentia2 Architecture Guide
      :link: trainium_inferentia2_arch
      :link-type: ref
      :class-body: sphinx-design-class-title-small

      Older generation. Foundational architecture guide for understanding NeuronDevice basics.

.. toctree::
   :maxdepth: 1
   :hidden:

   Trainium3 Guide <trainium3_arch>
   Trainium2 Guide <trainium2_arch>
   Trainium/Inferentia2 Guide <trainium_inferentia2_arch>

