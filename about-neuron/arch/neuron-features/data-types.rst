.. meta::
   :description: Data types that each NeuronCore version supports on AWS Neuron: Trn3 (NeuronCore-v4), Trn2 (NeuronCore-v3), Trn1 and Inf2 (NeuronCore-v2), and the retired Inf1 (NeuronCore-v1).
   :keywords: data types, FP8, MXFP8, MXFP4, BF16, FP16, TF32, INT64, auto-cast, NeuronCore-v4, NeuronCore-v3, Trn3, Trn2, AWS Neuron
   :date-modified: 2026-11-16

.. _neuron-data-types:

Data Types
==========

.. contents:: Table of contents
   :local:
   :depth: 2

Introduction
------------

Trainium and Inferentia NeuronDevices include different NeuronCore versions, which support different data types. This page describes the data types that each NeuronCore version supports, starting with the latest platforms, Trn3 (NeuronCore-v4) and Trn2 (NeuronCore-v3). Each NeuronCore version supports all of the data types of the version before it.

.. _neuron-data-types-v4:

Trn3 (NeuronCore v4)
--------------------

Trn3 supports all of the data types available on :ref:`NeuronCore v3<neuron-data-types-v3>`, along with :ref:`automatic type conversion <neuron-data-types-auto-cast>`, rounding-mode, and integer type conversion behaviors, including native execution of 64-bit integers via the ``--native-int64`` option.

In addition, Trn3 supports the microscaling formats MXFP8 and MXFP4 for matrix multiplication.
The NeuronCore-v4 Vector Engine can quantize BF16 and FP16 data into MXFP8. For more
information, see :ref:`neuroncores-v4-arch` and :ref:`trainium3-arch`.

.. _neuron-data-types-v3:

Trn2 (NeuronCore v3)
--------------------

Trn2 supports all of the data types available on :ref:`NeuronCore v2<neuron-data-types-v2>`, along with :ref:`automatic type conversion <neuron-data-types-auto-cast>` and rounding-mode behaviors. In addition, Trn2 adds support for native execution of 64-bit integers (INT64 and UINT64).

Integer Type Conversion
^^^^^^^^^^^^^^^^^^^^^^^^

By default (``--native-int64=disabled``), the compiler downcasts 64-bit integer operations to 32-bit integers, which can lose precision for values outside the signed 32-bit range. To run 64-bit integer operations natively on Trn2 and later and keep their full precision, set ``--native-int64=enabled``. Native ``int64`` execution can be slower than the ``int32`` datapath.

Some operations have no native integer datapath: matrix multiplication, scatter-with-compute, all-reduce, reduce-scatter, and 64-bit integer power. The ``--implicit-integer-downcast`` option controls what the compiler does with them. With the default, ``all``, the compiler runs these operations with a lossy downcast (to FP32, or to 32-bit integers for integer power). With ``none``, the compiler stops and reports an error instead.

See the :ref:`Neuron Compiler CLI Reference Guide<neuron-compiler-cli-reference-guide>` for a description of these options.

.. _neuron-data-types-v2:

Trn1 / Inf2 (NeuronCore v2)
---------------------------

NeuronCore-v2 and later (Trn1, Inf2, Trn2, and Trn3) support the following data types:

* 32 and 16-bit Floating Point (FP32 / FP16)
* TensorFloat-32 (TF32)
* Brain Floating Point (BFloat16)
* 8-bit Floating point with configurable range and precision (cFP8)
* Unsigned 8-bit integer (UINT8)
* 32-bit signed and unsigned integer (INT32 and UINT32)

The layout for these is as follows:

.. raw:: html

  <style type="text/css">table, td, th { border: 1px solid black; padding: 5px; }
  </style>
  <table style="table-layout: fixed; width: 50%; border-spacing:0px;">
  	<tbody>
  		<tr>
  			<th width="20%">Data Type</th>
  			<th width="10%">S</th>
         <th colspan="8">Range</th>
  			<th colspan="23">Precision</th>
  		</tr>
  		<tr>
  			<td>FP32</td>
  			<td bgcolor="#ad3bff">1</td>
  			<td bgcolor="#AFEFA9" colspan="8">8 bits</td>
         <td bgcolor="#FAC49E" colspan="23">23 bits</td>
  		</tr>
  		<tr>
  			<td>TF32</td>
  			<td bgcolor="#ad3bff">1</td>
         <td bgcolor="#AFEFA9" colspan="8">8 bits</td>
  			<td colspan="13" />
  			<td bgcolor="#FAC49E" colspan="10">10 bits</td>
  		</tr>
  		<tr>
  			<td>BF16</td>
  			<td bgcolor="#ad3bff">1</td>
         <td bgcolor="#AFEFA9" colspan="8">8 bits</td>
  			<td style="border-right: 0px" colspan="13" />
  			<td colspan="3" />
  			<td bgcolor="#FAC49E" colspan="7">7 bits</td>
  		</tr>
  		<tr>
  			<td>FP16</td>
  			<td bgcolor="#ad3bff">1</td>
         <td colspan="3" />
  			<td bgcolor="#AFEFA9" colspan="5">5 bits</td>
  			<td colspan="13" />
  			<td bgcolor="#FAC49E" colspan="10">10 bits</td>
      </tr>
      <tr>
  			<td>FP8_e5m2</td>
  			<td bgcolor="#ad3bff">1</td>
         <td colspan="3" />
  			<td bgcolor="#AFEFA9" colspan="5">5 bits</td>
         <td style="border-right: 0px" colspan="18" />
         <td colspan="3" />
  			<td bgcolor="#FAC49E" colspan="2">2 bits</td>
  		</tr>
      <tr>
  			<td>FP8_e4m3</td>
  			<td bgcolor="#ad3bff">1</td>
         <td style="border-right: 0px" colspan="3" />
         <td colspan="1" />
  			<td bgcolor="#AFEFA9" colspan="4">4 bits</td>
         <td style="border-right: 0px" colspan="20" />
  			<td bgcolor="#FAC49E" colspan="3">3 bits</td>
  		</tr>
      <tr>
  			<td>FP8_e3m4</td>
  			<td bgcolor="#ad3bff">1</td>
         <td style="border-right: 0px" colspan="4" />
         <td colspan="1" />
  			<td bgcolor="#AFEFA9" colspan="3">3 bits</td>
         <td style="border-right: 0px" colspan="19" />
  			<td bgcolor="#FAC49E" colspan="4">4 bits</td>
  		</tr>
      <tr>
  			<td>UINT8</td>
  			<td colspan="1" />
  			<td bgcolor="#AFEFA9" colspan="8">8 bits</td>
         <td colspan="23" />
  		</tr>
      <tr>
  			<td>INT32</td>
  			<td bgcolor="#ad3bff">1</td>
  			<td bgcolor="#AFEFA9" colspan="31">31 bits</td>
  		</tr>
      <tr>
  			<td>UINT32</td>
  			<td bgcolor="#AFEFA9" colspan="32">32 bits</td>
  		</tr>
  </table>
  <p/>



.. _neuron-data-types-auto-cast:

Automatic type conversion (auto-cast)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Automatic type conversion means that the Neuron compiler casts FP32 operations in a model to a lower-precision data type, such as BF16, when it compiles the model. Lower precision runs faster and uses less memory, at some cost in accuracy.

By default, the compiler does not cast. It compiles matrix multiplication operations in the data type of the model (``--auto-cast=none``). This default applies starting with ``neuronx-cc`` 2.22.12471.0 (Neuron SDK 2.27.0). Earlier versions cast FP32 matrix multiplications to BF16 by default. To cast FP32 matrix multiplications to BF16, pass ``--auto-cast=matmult --auto-cast-type=bf16``. Accuracy after casting depends on the model, so compare the accuracy of the cast model with the original FP32 model.

The ``--auto-cast`` and ``--auto-cast-type`` options select which operations to cast and the target data type. See the :ref:`Neuron Compiler CLI Reference Guide<neuron-compiler-cli-reference-guide>` for a description of these options.

See :ref:`Mixed Precision and Performance-accuracy Tuning for Training<neuronx-cc-training-mixed-precision>` for more details on supported data types and their properties.

Rounding Modes
^^^^^^^^^^^^^^

Because floating point values are represented by a finite number of bits, they cannot represent all real numbers accurately. Floating point calculations that exceed their defined data type size are rounded. NeuronCore-v2 and later perform a Round-to-Nearest (RNE) algorithm with ties to Even by default. It also provides a new Stochastic Rounding mode. When Stochastic Rounding is enabled, the hardware will round the floating point value up or down using a proportional probability. This could lead to improved model convergence. Use the environment variable ``NEURON_RT_STOCHASTIC_ROUNDING_EN`` to select a rounding mode. See :ref:`neuron-rounding-modes`.

Integer Type Conversion
^^^^^^^^^^^^^^^^^^^^^^^^

On NeuronCore-v2 (Trn1 and Inf2), 64-bit integers are always auto-converted to 32-bit integers. Trn2 and Trn3 can run them natively (see the sections above).

Some operations have no native integer datapath: matrix multiplication, scatter-with-compute, all-reduce, reduce-scatter, and 64-bit integer power. With the default ``--implicit-integer-downcast=all``, the compiler runs these operations with a lossy downcast. With ``--implicit-integer-downcast=none``, the compiler stops and reports an error instead.

.. _neuron-data-types-v1:

Inf1 (NeuronCore v1, retired)
-----------------------------

.. note::

   Inf1 is a retired platform. This section is kept for reference. For Inf1 architecture
   documentation, see :ref:`archive-inf1-architecture`.

Neuron Data-Types
^^^^^^^^^^^^^^^^^

Neuron enables developers to choose from multiple data-types. The
supported data-types are FP32, FP16, and BF16. Developers can
train their models on their platform of choice (e.g. EC2 P3 instances),
and then easily move their trained models to EC2 Inf1 for execution.

.. raw:: html

  <style type="text/css">table, td, th { border: 1px solid black; padding: 5px; }
  </style>
  <table style="table-layout: fixed; width: 50%; border-spacing:0px;">
  	<tbody>
  		<tr>
  			<th width="20%">Data Type</th>
  			<th width="10%">S</th>
         <th colspan="8">Range</th>
  			<th colspan="23">Precision</th>
  		</tr>
  		<tr>
  			<td>FP32</td>
  			<td bgcolor="#ad3bff">1</td>
         <td bgcolor="#AFEFA9" colspan="8">8 bits</td>
  			<td bgcolor="#FAC49E" colspan="23">23 bits</td>
  		</tr>
  		<tr>
  			<td>BF16</td>
  			<td bgcolor="#ad3bff">1</td>
         <td bgcolor="#AFEFA9" colspan="8">8 bits</td>
  			<td style="border-right: 0px" colspan="13" />
  			<td colspan="3" />
  			<td bgcolor="#FAC49E" colspan="7">7 bits</td>
  		</tr>
  		<tr>
  			<td>FP16</td>
  			<td bgcolor="#ad3bff">1</td>
         <td colspan="3" />
         <td bgcolor="#AFEFA9" colspan="5">5 bits</td>
         <td colspan="13" />
  			<td bgcolor="#FAC49E" colspan="10">10 bits</td>
  		</tr>
  	</tbody>
  </table>
  <p/>
