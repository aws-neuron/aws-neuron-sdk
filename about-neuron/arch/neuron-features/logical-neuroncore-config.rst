.. _logical-neuroncore-config:

################################
Logical NeuronCore configuration
################################

Logical NeuronCore configuration (LNC) is a set of compiler and runtime settings for instances powered by AWS Trainium2 that 
determines the number of NeuronCores exposed to your machine learning (ML) applications. LNC configuration works by combining 
the compute and memory resources of multiple physical NeuronCores into a single logical NeuronCore. You can configure these settings 
to reduce the number of worker process needed for training and deployment of large-scale models. 

.. important::

   LNC can only be set to **1** or **2**. These are the only supported values. On Trn2, each chip has 8 physical NeuronCores. With LNC=2 (default), these are grouped into 4 Logical NeuronCores. With LNC=1, all 8 physical cores are treated as individual logical NeuronCores. LNC applies only to Trn2 and Trn3 instances.



.. contents:: Concepts
    :depth: 1
    :local:
    :backlinks: none

===================
Logical NeuronCores
===================

A logical NeuronCore is a grouping of physical NeuronCores that the Neuron Compiler, Neuron Runtime, Neuron Tools, and Frameworks 
handle as a single unified NeuronCore. Every Trainium2 device contains eight physical NeuronCore-v3. 

=============================
Compiler and runtime settings
=============================
 
LNC configuration is controlled with the following runtime and compiler settings:

| **Neuron Runtime**
| The ``NEURON_LOGICAL_NC_CONFIG`` runtime environment variable controls how many physical NeuronCores are grouped to make up a logical NeuronCore.


| **Neuron compiler flags** 
| The ``--logical-nc-config`` or ``-lnc`` command-line options control the degree of model sharding the compiler performs on an input graph. You must compile your Models to use the LNC configuration set by the Neuron Runtime environment variable. AWS Neuron currently doesn't support setting the compiler flag to a different LNC configuration than the Neuron Runtime environment variable. 

=================================
Logical NeuronCore configurations
=================================

AWS Neuron supports the following Logical NeuronCore configurations:

.. tab-set::

    .. tab-item:: LNC = 2

        A Logical NeuronCore configuration (LNC) of two is the default setting on Trainium2 devices. It combines two physical 
        NeuronCore-v3 into a logical NeuronCore with the software id ``NC_V3d``. When you set Logical NeuronCore configuration to 
        two, it directs Trainium2 devices to expose four ``NC_v3d`` to your machine learning applications. On this setting, 
        a ``Trn2.48xlarge`` instance presents 64 available NeuronCores. The following high-level diagram shows a ``Trn2.48xlarge`` 
        instance, connected in a 2D torus topology, with the Logical NeuronCore configuration set to two.

        .. image:: /images/architecture/Trn2/trn2_lnc2.png
            :align: center
            :width: 750

        |

        Trainium2 devices contain four 24GB HBM banks. Each bank is shared by two physical NeuronCore-v3. 
        When LNC=2, the two physical NeuronCores share a single address space. Workers on each of the 
        two physical NeuronCores can access tensors and perform local collective operations without 
        accessing the network. The following diagram shows how a logical NeuronCore is presented to the 
        software under this configuration.

        .. image:: /images/architecture/NeuronCore/lnc_2.png
            :align: center
            :width: 450

        |

        To set the Logical NeuronCore configuration to two, use the following runtime and compiler flag combination:

        | **Runtime environment variable:**
        | ``NEURON_LOGICAL_NC_CONFIG`` = 2

        | **Compiler flag:**
        | ``-lnc`` = 2 
        |

    .. tab-item:: LNC = 1

        When you set the Logical NeuronCore configuration to one, it assigns each physical NeuronCore-v3 to a single logical 
        NeuronCore with the software id ``NC_V3``. This directs Trainium2 devices to expose eight ``NC_v3`` to your machine learning 
        applications. On this setting, a ``Trn2.48xlarge`` instance presents 128 available NeuronCores. 
        The following high-level diagram shows a ``Trn2.48xlarge`` instance, connected in a 2D torus topology, 
        with the Logical NeuronCore configuration set to one.

        .. image:: /images/architecture/Trn2/trn2_lnc1.png
            :align: center
            :width: 750

        |

        Trainium2 devices contain four 24GB HBM banks. Each bank is shared by two physical NeuronCore-v3. 
        When the Logical NeuronCore configuration is set to one, both physical NeuronCores have access to the entire 24GB HBM bank. The following 
        diagram shows how logical NeuronCores are presented to the software under this configuration.

        .. image:: /images/architecture/NeuronCore/lnc_1.png
            :align: center
            :width: 475

        |

        To set the Logical NeuronCore configuration to one, use the following runtime and compiler flag combination:

        | **Runtime environment variable:**
        | ``NEURON_LOGICAL_NC_CONFIG`` = 1

        | **Compiler flag:**
        | ``-lnc`` = 1
        |

.. _lnc-logical-to-physical-mapping:

==============================================================
How logical NeuronCore IDs map to physical NeuronCores
==============================================================

The NeuronCore IDs you pass in ``NEURON_RT_VISIBLE_CORES`` are logical NeuronCore IDs.
The Neuron driver assigns each logical NeuronCore to physical NeuronCores on the same
Neuron device, but not in sequential order. On Trn2 and Trn3, the order is fixed by the
device topology. On Trn2, for example, it gives equal distances between NeuronCores for
2D and 3D parallel layouts.
On Trn1 and Inf2, logical and physical NeuronCore IDs are the same.

For example, on the first Neuron device of a Trn2 instance:

.. tab-set::

    .. tab-item:: LNC = 2

        .. list-table::
           :header-rows: 1

           * - ``NEURON_RT_VISIBLE_CORES``
             - 0
             - 1
             - 2
             - 3
           * - Physical NeuronCores
             - 4, 5
             - 6, 7
             - 2, 3
             - 0, 1
           * - NeuronCore shown in ``neuron-top``
             - NC2
             - NC3
             - NC1
             - NC0

    .. tab-item:: LNC = 1

        .. list-table::
           :header-rows: 1

           * - ``NEURON_RT_VISIBLE_CORES``
             - 0
             - 1
             - 2
             - 3
             - 4
             - 5
             - 6
             - 7
           * - Physical NeuronCore
             - 4
             - 5
             - 6
             - 7
             - 2
             - 3
             - 0
             - 1

Other Neuron devices and instance types use different orders. Don't hardcode this
mapping in scripts or tools. A logical NeuronCore always stays on the same Neuron device,
so you can match logical and physical NeuronCores by device, but use the IDs that
``neuron-ls`` reports when you set ``NEURON_RT_VISIBLE_CORES``.
