"""Carve a small, structure-preserving subset of tworoom.h5 so we can train the
real LeWM+Sub-JEPA pipeline on this Mac (the full 12GB / 920k frames is both
disk- and compute-prohibitive on MPS).

Selects the first N episodes and copies EVERY dataset, restricted to those
episodes' steps, recomputing episode bookkeeping (ep_offset, ep_idx, id) so the
result is a valid LeWM HDF5 dataset. Pixels are gzip-compressed.

Usage: python build_subset.py <src.h5> <dst.h5> <n_episodes>
"""
import sys
import numpy as np
import hdf5plugin  # noqa: F401 -- registers plugin filters needed to read pixels
import h5py

PER_STEP_KEYS = [
    "action", "distance_to_target", "ep_idx", "id", "observation", "pixels",
    "pos_agent", "pos_target", "proprio", "render_time", "reward",
    "step_idx", "terminated", "truncated",
]


def main():
    src = sys.argv[1]
    dst = sys.argv[2]
    n_ep = int(sys.argv[3])

    with h5py.File(src, "r") as f:
        ep_offset = f["ep_offset"][:]
        ep_len = f["ep_len"][:]
        n_ep = min(n_ep, len(ep_len))

        # steps belonging to the first n_ep episodes (episodes are contiguous)
        sel_len = ep_len[:n_ep]
        start = int(ep_offset[0])
        end = int(ep_offset[n_ep - 1] + ep_len[n_ep - 1])
        assert start == 0, f"expected first ep_offset 0, got {start}"
        total_steps = end - start
        print(f"Subsetting {n_ep} episodes -> {total_steps} steps", flush=True)

        with h5py.File(dst, "w") as g:
            # per-episode bookkeeping
            new_ep_len = sel_len.astype(ep_len.dtype)
            new_ep_offset = np.concatenate([[0], np.cumsum(new_ep_len)[:-1]]).astype(ep_offset.dtype)
            g.create_dataset("ep_len", data=new_ep_len)
            g.create_dataset("ep_offset", data=new_ep_offset)

            for k in PER_STEP_KEYS:
                if k not in f:
                    print(f"  (skip missing {k})")
                    continue
                dset = f[k]
                if k == "pixels":
                    # copy in chunks with compression to keep memory + disk low
                    shp = (total_steps,) + dset.shape[1:]
                    out = g.create_dataset(
                        "pixels", shape=shp, dtype=dset.dtype,
                        chunks=(1,) + dset.shape[1:], compression="gzip", compression_opts=4,
                    )
                    CH = 512
                    for i in range(0, total_steps, CH):
                        j = min(i + CH, total_steps)
                        out[i:j] = dset[start + i:start + j]
                        print(f"    pixels {j}/{total_steps}", end="\r", flush=True)
                    print()
                else:
                    data = dset[start:end]
                    if k == "id":
                        data = np.arange(total_steps, dtype=dset.dtype)
                    g.create_dataset(k, data=data)
                print(f"  wrote {k}", flush=True)

    print(f"Done -> {dst}", flush=True)


if __name__ == "__main__":
    main()
