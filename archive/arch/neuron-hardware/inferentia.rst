.. meta::
   :robots: noindex, nofollow
   :description: Archived overview of the first-generation AWS Inferentia chip (Inf1, NeuronCore-v1), a retired Neuron platform.
   :keywords: Inferentia, Inf1, NeuronCore-v1, archived, retired
   :date-modified: 2026-11-16

.. _inferentia-arch:


Inferentia Architecture
-----------------------

.. warning::

   This content is archived and no longer actively maintained. It applies to Inf1
   (NeuronCore-v1), which is a retired platform. For current Neuron hardware, see
   :ref:`Trn2 architecture <aws-trn2-arch>`, :ref:`Trn3 architecture <aws-trn3-arch>`, and
   :ref:`NeuronCore-v4 <neuroncores-v4-arch>`.

At the heart of each Inf1 instance are sixteen Inferentia chips, each with four :ref:`NeuronCore-v1 <neuroncores-v1-arch>`, as depicted
below:

.. image:: /images/inferentia-neurondevice.png



Each Inferentia chip consists of:

+---------------+-------------------------------------------+
| Compute       | Four                                      |  
|               | :ref:`NeuronCore-v1 <neuroncores-v1-arch>`|   
|               | cores, delivering 128 INT8 TOPS and 64    |   
|               | FP16/BF16 TFLOPS                          |  
+---------------+-------------------------------------------+
| Device Memory | 8GiB of device DRAM memory (for storing   |  
|               | parameters and intermediate state), with  | 
|               | 50 GiB/sec of bandwidth                   | 
+---------------+-------------------------------------------+
| NeuronLink    | Enables co-optimization of latency and    |   
|               | throughput via the :ref:`Neuron Core      |
|               | Pipeline <neuroncore-pipeline>`           |  
|               | technology                                |  
+---------------+-------------------------------------------+

