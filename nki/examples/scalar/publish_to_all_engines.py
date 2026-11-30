"""Publishing a single-engine scalar to every engine, for the NKI scalar deep dive."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np


# NKI_EXAMPLE_SCALAR_PUBLISH_BEGIN
@nki.jit
def publish_to_all_engines(count: nl.NkiTensor):
    count_tile = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=count_tile, src=count)

    # Bound to one sequencer: usable there, but not as a loop bound.
    pinned = nisa.scalar_load(count_tile, engine=nisa.engine.sync) - 1

    published = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.scalar_store(published, pinned, engine=nisa.engine.sync)
    trip_count = nisa.scalar_load(published)   # available on all engines

    counter = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=counter, value=0)

    def body(i):
        n = nisa.scalar_load(counter, engine=nisa.engine.sync)
        nisa.scalar_store(counter, n + 1, engine=nisa.engine.sync)

    nl.fori_loop(0, trip_count, body)

    out = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=counter)
    return out
# NKI_EXAMPLE_SCALAR_PUBLISH_END


if __name__ == "__main__":
    # NKI_EXAMPLE_SCALAR_PUBLISH_RUN_BEGIN
    nki.simulate(publish_to_all_engines)(np.array([[4]], dtype=np.int32))  # [[3]]
    # NKI_EXAMPLE_SCALAR_PUBLISH_RUN_END
