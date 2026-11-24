.. post:: October 16, 2026
    :language: en
    :tags: announce-intent-eos-explorer-json

.. _announce-intent-eos-explorer-json:

Announcing end of support for the Neuron Explorer JSON output format starting with Neuron 2.35
=============================================================================================================

.. meta::
   :description: Neuron 2.34.0 is the last release to support the Neuron Explorer full-profile JSON output (--output-format json). Neuron 2.35 removes it. Migrate to the Parquet output.
   :keywords: Neuron Explorer, JSON output, --output-format json, Parquet, end of support, Neuron 2.34, Neuron 2.35
   :date-modified: 2026-11-17

.. note::

   **Update (November 17, 2026):** This announcement first said that Neuron 2.33.0 was the last
   release to support the JSON output. The end of support moves to the next release. The JSON
   output is still available in Neuron 2.34.0, and Neuron 2.35 removes it.

:ref:`Neuron Release 2.34.0 <whats-new-2026-11-30-v2_34>` is the last release to support the
Neuron Explorer full-profile JSON output (``--output-format json``). Neuron 2.35 removes it.
Migrate to the Parquet output, which gives you a more structured and more performant way to
analyze full profiles programmatically.

For details, see :doc:`/tools/neuron-explorer/how-to-analyze-profile-output` and
:doc:`/tools/neuron-explorer/profile-schema-reference`, and the export guidance in
:doc:`/tools/neuron-explorer/get-started`.
