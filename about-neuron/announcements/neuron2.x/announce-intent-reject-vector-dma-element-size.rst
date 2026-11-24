.. post:: November 17, 2026
    :language: en
    :tags: announce-intent-reject-vector-dma-element-size

.. _announce-intent-reject-vector-dma-element-size:

Announcing that a future Neuron Runtime release rejects models with mismatched vector DMA element sizes
-------------------------------------------------------------------------------------------------------

.. meta::
   :description: A future Neuron Runtime release rejects models that use vector DMA instructions with different source and destination element sizes. Recompile affected models.
   :keywords: Neuron Runtime, vector DMA, element size, out-of-bounds check, recompile, Neuron 2.34
   :date-modified: 2026-11-17

A future Neuron Runtime release rejects models that use vector DMA instructions whose source and
destination element sizes differ. The runtime cannot apply its out-of-bounds index check to these
instructions. In :ref:`Neuron Release 2.34.0 <whats-new-2026-11-30-v2_34>`, the runtime logs a warning when it loads such a model.

If the runtime logs this warning for your model, compile the model again with the Neuron Compiler
of this release or later. For details, see :ref:`runtime-2-34-0-rn`.
