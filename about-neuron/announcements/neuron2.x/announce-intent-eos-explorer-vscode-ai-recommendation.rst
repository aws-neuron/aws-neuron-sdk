.. post:: November 30, 2026
    :language: en
    :tags: announce-intent-eos-explorer-vscode-ai-recommendation

.. _announce-intent-eos-explorer-vscode-ai-recommendation:

Announcing end of support for the Neuron Explorer VS Code extension and AI Recommendation Viewer starting with Neuron 2.35
---------------------------------------------------------------------------------------------------------------------------

:ref:`Neuron Release 2.34.0 <neuron-2-34-0-whatsnew>` is the last release to support the AWS Neuron Explorer extension for Visual Studio Code (VS Code) and the AI Recommendation Viewer. Starting with Neuron 2.35, use the Neuron Explorer web UI for interactive profile analysis. To identify and resolve performance bottlenecks, use your coding agent with Neuron Explorer Parquet output and the Neuron Explorer optimization guides.

Why is Neuron making this change?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Many developers now use coding agents to analyze and optimize their code, and Neuron Explorer is evolving to support this workflow. With Parquet output, a coding agent can query the same profile data that the web UI displays. The Neuron Explorer optimization guides provide a validated workflow for each common bottleneck: the symptom, what to query, the likely cause and fix, and how to verify the result. You can use the guides with the coding agent of your choice.

This change is part of a broader move toward agent-driven performance optimization in Neuron Explorer. You can already use the Neuron Explorer CLI to capture profiles and export Parquet output, either directly or through your coding agent.

What should I use instead?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
    :header-rows: 1
    :widths: 35 65

    * - If you use
      - Use instead
    * - The Neuron Explorer extension for VS Code
      - The Neuron Explorer web UI in your browser. The web UI includes all Neuron Explorer viewers and source code linking. For setup, see :doc:`/tools/neuron-explorer/get-started`.
    * - The AI Recommendation Viewer in the web UI
      - Export your profile as Parquet output, and provide it to your coding agent with the relevant optimization guide. For details, see :doc:`/tools/neuron-explorer/optimization-guides-index` and :ref:`neuron-explorer-analyze-profile-output`.

This change does not affect your existing profiles or Parquet output.

What happens starting with Neuron 2.35?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* The Neuron Explorer extension for VS Code will no longer receive updates, bug fixes, or technical support, and Neuron will remove it from the Visual Studio Code Marketplace. Existing installations of the extension will stop working with Neuron Explorer 2.35 and later.
* Neuron will remove the AI Recommendation Viewer from the Neuron Explorer web UI.

To continue using either feature temporarily, pin your environment to Neuron 2.34. Neuron does not recommend this, because you will not receive SDK updates or security fixes.
