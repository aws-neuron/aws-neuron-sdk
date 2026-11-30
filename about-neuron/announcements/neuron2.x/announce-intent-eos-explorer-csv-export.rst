.. post:: November 30, 2026
    :language: en
    :tags: announce-intent-eos-explorer-csv-export

.. _announce-intent-eos-explorer-csv-export:

Announcing end of support for CSV export in Neuron Explorer starting with Neuron 2.35
--------------------------------------------------------------------------------------

:ref:`Neuron Release 2.34.0 <neuron-2-34-0-whatsnew>` is the last release to support exporting timeline events to CSV from the Neuron Explorer web UI, using the **Export to CSV** button in the Device Trace Viewer. Starting with Neuron 2.35, use Neuron Explorer Parquet output to analyze profile data outside the web UI.

Why is Neuron making this change?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Parquet output holds the complete profile data, and the web UI reads the same tables, so what you query matches what you see on screen. CSV export covers only the visible time range and a subset of the event tables. By default, it samples events at the timeline's resolution, and the server can truncate a large unsampled export. Focusing on Parquet output gives your scripts and your coding agent one complete source of profile data.

What should I use instead?
~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the Parquet tables that Neuron Explorer writes for every processed profile. Each CSV export file has a matching Parquet table with the same fields:

.. list-table::
    :header-rows: 1
    :widths: 50 50

    * - CSV export file
      - Parquet table
    * - ``Instruction.csv``
      - ``Instruction``
    * - ``DmaPacketAggregated.csv``
      - ``DmaPacketAggregated``
    * - ``DmaPacket.csv``
      - ``DmaPacket``
    * - ``CcInstruction.csv``
      - ``CcInstruction``
    * - ``SemaphoreUpdate.csv``
      - ``SemaphoreUpdate``

To work with one region of a profile in a spreadsheet, filter a Parquet table to the time range you want and write the result to CSV, for example, with ``pandas``.

For details on where Neuron Explorer writes Parquet output and how to query it, see :ref:`neuron-explorer-analyze-profile-output`. For every table and field, see the :ref:`Profile Parquet Schema Reference <neuron-explorer-profile-schema-reference>`.

This change does not affect your existing profiles or Parquet output.

What happens starting with Neuron 2.35?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Neuron will remove the **Export to CSV** button from the Device Trace Viewer in the Neuron Explorer web UI.

To continue using CSV export temporarily, pin your environment to Neuron 2.34. Neuron does not recommend this, because you will not receive SDK updates or security fixes.
