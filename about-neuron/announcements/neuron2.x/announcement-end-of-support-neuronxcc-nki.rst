.. post:: December 16, 2025
    :language: en
    :tags: announcement-end-of-support-neuronxcc-nki

.. _announcement-end-of-support-neuronxcc-nki:

Announcing End of Support for neuronxcc.nki Namespace Starting with Neuron 2.28
--------------------------------------------------------------------------------

.. note::

   **Update:** The removal of the ``neuronxcc.nki`` namespace was postponed after Neuron 2.28.
   Neuron 2.34 removes the namespace from the ``neuronx-cc`` package. See
   :ref:`announce-removal-neuronxcc-nki-2-34`.

Neuron 2.27 will be the last to include support for the neuronxcc.nki.* namespace. Starting with Neuron 2.28, this namespace will no longer be supported.

The new ``nki.*`` namespace introduces changes to NKI APIs and language constructs. 

Existing kernels using ``neuronxcc.nki.*`` must migrate to the new nki.* namespace. A kernel migration guide is available in the Neuron 2.27 documentation.

See :ref:`the NKI Kernel Migration Guide <nki-migration-guide>` for more information.
