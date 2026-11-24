.. meta::
    :description: Permute tokens by destination EP rank and dispatch via all-to-all-v.
    :date-modified: 11/30/2026

.. currentmodule:: nkilib.experimental.collectives.a2av_train

Permute A2AV Kernel API Reference
=================================

Permute tokens by destination EP rank and dispatch via all-to-all-v.

Gathers tokens per destination EP rank into a packed send buffer at ``cumsum(send_counts)`` row offsets, builds the ``(4, EP)`` uint32 metadata tensor, then exchanges via ``ncc.all_to_all_v``. The receive-side layout is determined by the runtime (packed cumsum of recv_counts).

Background
-----------

The ``permute_a2av`` kernel is the MoE training dispatch step: it permutes tokens by their destination expert-parallel (EP) rank and exchanges them across ranks via ``ncc.all_to_all_v``.

API Reference
--------------

**Source code for this kernel API can be found at**: `permute_a2av.py <https://github.com/aws-neuron/nki-library/blob/2.34/src/nkilib_src/nkilib/experimental/collectives/a2av_train/permute_a2av.py>`_

permute_a2av
^^^^^^^^^^^^

.. py:function:: permute_a2av(hidden_states: nl.NkiTensor, packed_source_indices: nl.NkiTensor, send_counts: nl.NkiTensor, recv_capacity: int, replica_group: ReplicaGroup, graph_owned_buffers: bool=False, zero_tail: bool=True, given_regroup_indices: nl.NkiTensor=None) -> tuple[nl.NkiTensor, nl.NkiTensor, nl.NkiTensor, nl.NkiTensor, nl.NkiTensor]

   Permute tokens by destination EP rank and dispatch via all-to-all-v.

   :param hidden_states: [N, H]@HBM routed input rows.
   :type hidden_states: ``nl.NkiTensor``
   :param packed_source_indices: [N]@HBM, int32 permutation of source rows in destination-major order. Every entry must be in [0, N), with peer segments defined by send_counts.
   :type packed_source_indices: ``nl.NkiTensor``
   :param send_counts: [1, EP]@HBM, int32/uint32 row counts.
   :type send_counts: ``nl.NkiTensor``
   :param recv_capacity: Static number of rows in the packed receive output. For top-k routing with unique expert IDs and ``L`` local experts per destination rank, a dropless bound is ``global_token_count * min(top_k, L)``. This reduces to ``global_token_count`` when ``L == 1``. Duplicate expert IDs within one token invalidate this bound.
   :type recv_capacity: ``int``
   :param replica_group: EP replica group.
   :type replica_group: ``ReplicaGroup``
   :param graph_owned_buffers: True receives directly into an aligned graph-owned output for NLE == 1. False retains eager staging; unaligned capacities and NLE > 1 retain their copy or gather.
   :type graph_owned_buffers: ``bool``
   :param zero_tail: Zero the rows of ``recv_data`` past the receive count. Callers that never read those rows can pass False to skip zeroing the capacity; the rows past the count in the last partial 128-row tile, and in a few more tiles up to the copy loop's bound (none for an aligned graph-owned output, which skips the copy), are still written with zeros, and the rest are undefined.
   :type zero_tail: ``bool``
   :param given_regroup_indices: int32 ``[recv_capacity]`` permutation returned as ``regroup_indices`` by an earlier call with the same send counts on every rank, such as the forward dispatch of the same routing. With ``NLE > 1`` it replaces building the permutation; the returned ``regroup_indices`` and ``bwmm_counts`` are then int32 ``[1]`` placeholders.
   :type given_regroup_indices: ``nl.NkiTensor``
   :return: [C, H]@HBM. Source-major packed rows followed by deterministic zero padding.
   :return: [4, EP]@HBM, uint32. Send counts/displacements and receive counts/displacements, all measured in elements.
   :rtype: ``tuple[nl.NkiTensor, nl.NkiTensor]``

   **Dimensions**:

   * T: number of local tokens (SP sharded).
   * H: hidden dimension.
   * EP: number of expert-parallel ranks (== replica_group size).

