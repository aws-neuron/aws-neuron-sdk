.. meta::
    :description: Hands-on tutorials for AWS Neuron Kernel Interface (NKI), covering matrix operations, normalization techniques, advanced kernels, and distributed computing patterns.
    :keywords: NKI, AWS Neuron, Tutorials, Matrix Multiplication, Normalization
    :date-modified: 2026-10-09

.. _nki-tutorials:

NKI Tutorials
==============

.. toctree::
   :maxdepth: 1
   :hidden:

   Tile-grid fundamentals <tiled-grid-fundamentals>
   Tile-grid indexing and transformations <tiled-grid-selection>
   Block-grid fundamentals <tiled-grid-blocks>
   Software pipelining <tiled-grid-streaming>
   Tiled MLP CTE kernel <tiled-grid-mlp-cte>
   Matrix Multiplication <matrix_multiplication>
   average_pool2d
   transpose2d
   fused_mamba
   kernel-optimization

This section provides hands-on tutorials for the Neuron Kernel Interface (NKI), demonstrating how to write custom kernels for AWS Trainium and Inferentia instances. These tutorials cover fundamental operations, advanced techniques, and distributed computing patterns using NKI.

The full source code of the following tutorials can be also viewed on the 
`nki-samples <https://github.com/aws-neuron/nki-samples/tree/main/src/nki_samples/tutorials/>`_ repository on GitHub.

Tiled-grid programming
----------------------


.. grid:: 1 1 2 2
   :gutter: 2

   .. grid-item-card::
      :link: tiled-grid-fundamentals
      :link-type: doc

      **1. Tile-grid fundamentals**
      ^^^
      Introduction to Tile grid semantics for writing NKI kernels

   .. grid-item-card::
      :link: tiled-grid-selection
      :link-type: doc

      **2. Tile-grid indexing and transformations**
      ^^^
      Advanced topics for Tile grids including support for
      indirect indexing, sharding and transpose

   .. grid-item-card::
      :link: tiled-grid-blocks
      :link-type: doc

      **3. Block-grid fundamentals**
      ^^^
      Introduction to Block grids

   .. grid-item-card::
      :link: tiled-grid-streaming
      :link-type: doc

      **4. Software pipelining**
      ^^^
      Writing efficient kernels by overlapping compute with memory transfers

   .. grid-item-card::
      :link: tiled-grid-mlp-cte
      :link-type: doc

      **5. Tiled MLP CTE kernel**
      ^^^
      End to end MLP kernel using Tile based programming


Basic Operations
----------------

.. grid:: 1 1 2 2
   :gutter: 2

   .. grid-item-card::
      :link: matrix_multiplication
      :link-type: doc

      **Matrix Multiplication**
      ^^^
      Learn the fundamentals of implementing matrix multiplication in your NKI kernels.

   .. grid-item-card::
      :link: transpose2d
      :link-type: doc

      **2D Transpose**
      ^^^
      Implement efficient 2D matrix transpose operations using NKI

   .. grid-item-card::
      :link: average_pool2d
      :link-type: doc

      **Average Pooling 2D**
      ^^^
      Create custom 2D average pooling kernels for computer vision workloads

Advanced Kernels
----------------

.. grid:: 1 1 2 2
   :gutter: 2

   .. grid-item-card::
      :link: fused_mamba
      :link-type: doc

      **Fused Mamba**
      ^^^
      Implement fused Mamba state space model kernels

   .. grid-item-card::
      :link: kernel-optimization
      :link-type: doc

      **Kernel Optimization**
      ^^^
      Learn the recommended workflow for optimizing NKI kernels using profiling and performance analysis
