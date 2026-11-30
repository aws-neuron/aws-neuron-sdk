.. post:: November 30, 2026
    :language: en
    :tags: announce-no-maintain-explorer-json

.. _announce-no-maintain-explorer-json:

Neuron Explorer no longer maintains the JSON output format starting with Neuron 2.34
=====================================================================================

Starting with :ref:`Neuron Release 2.34.0 <neuron-2-34-0-whatsnew>`, Neuron Explorer no longer
maintains the full-profile JSON output (``--output-format json``), as announced in
:ref:`announce-intent-eos-explorer-json`. Use the Parquet output, which gives you a more
structured and faster way to analyze full profiles programmatically. Parquet is the
default output format.

For details, see :doc:`/tools/neuron-explorer/how-to-analyze-profile-output` and
:doc:`/tools/neuron-explorer/profile-schema-reference`, and the export guidance in
:doc:`/tools/neuron-explorer/get-started`.

This change applies only to the full-profile JSON output. It does not affect the
``summary-json`` output format.

You may continue using the JSON output, however Neuron does not recommend this because you will not receive SDK updates or security fixes.
