.. post:: December 18, 2026
    :language: en
    :tags: announce-eos-vllm-neuron-mrv1

.. _announce-eos-vllm-neuron-mrv1:

Announcing removal of Model Runner V1 from vLLM Neuron starting in Neuron 2.35
------------------------------------------------------------------------------

:ref:`Neuron Release 2.34.1 <neuron-2-34-1-whatsnew>` is the last release that includes Model Runner V1 (MRv1) in vLLM Neuron. Starting with Neuron Release 2.35, MRv1 is removed and Model Runner V2 (MRv2) is the only model runner. This change aligns with vLLM's recent migration from Model Runner V1 to Model Runner V2.

Models and features that run on MRv1 in Neuron Release 2.34.1 run on MRv2 in Neuron Release 2.35, except CPU sampling, described below.

If you serve or contribute models with the `vLLM Neuron plugin <https://github.com/vllm-project/vllm-neuron>`_, test them on MRv2 with Neuron Release 2.34.1 before you upgrade:

* Remove ``VLLM_USE_V2_MODEL_RUNNER=0`` from your launch commands and scripts. Starting with Neuron Release 2.35, the server fails at startup with this setting.
* To run a configuration on MRv2 that selects MRv1 by default in Neuron Release 2.34.1, set ``VLLM_USE_V2_MODEL_RUNNER=1``. With this setting, Neuron Release 2.34.1 fails at startup when the configuration uses a feature that MRv2 does not serve, which shows how the configuration behaves in Neuron Release 2.35. A few configurations, such as tensor capture, fail this way in Neuron Release 2.34.1 but run in Neuron Release 2.35.
* Check the worker log to confirm the runner. MRv2 logs ``Using the standalone V2 Neuron model runner.`` at startup.

Neuron Release 2.35 removes support for CPU sampling (``on_device_sampling_config`` set to ``null``). Starting with Neuron Release 2.35, a configuration that uses CPU sampling fails at startup.

If your model does not run on MRv2, open an issue in the `vLLM Neuron plugin repository <https://github.com/vllm-project/vllm-neuron/issues>`_.

For the features that MRv2 supports and how the runner is selected in Neuron Release 2.34.1, see :doc:`Model Runner V2 </vllm-neuron/docs/guides/features-guide>`.
