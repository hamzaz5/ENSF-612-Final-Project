"""Four user-partition movie matrices; exact binary cosine for fixed seed movies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def prepare(folder, positives, probes):
    folder.mkdir(exist_ok=True, parents=True)
    catalog = set()
    files = [folder / f"users-{i}.csv" for i in range(4)]
    for f in files:
        f.write_text("userId,movieId\n")
    for block in pd.read_csv(positives, usecols=["userId", "movieId"], chunksize=400_000):
        catalog.update(block.movieId.unique())
        for i, group in block.groupby(block.userId % 4):
            group.to_csv(files[i], mode="a", index=False, header=False)
    ids = np.asarray(sorted(catalog))
    seeds = pd.read_csv(probes).seed_movie.to_numpy()
    np.savez(folder / "manifest.npz", ids=ids, seeds=seeds)


def worker(args):
    folder, shard = args
    manifest = np.load(folder / "manifest.npz")
    ids, seeds = manifest["ids"], manifest["seeds"]
    frame = pd.read_csv(folder / f"users-{shard}.csv")
    assert (frame.userId % 4 == shard).all()
    user_ids, columns = np.unique(frame.userId, return_inverse=True)
    rows = np.searchsorted(ids, frame.movieId)
    matrix = csr_matrix((np.ones(len(frame), dtype=np.int32), (rows, columns)),
                        shape=(len(ids), len(user_ids)))
    shared = (matrix[np.searchsorted(ids, seeds)] @ matrix.T).toarray()
    np.savez_compressed(folder / f"partial-{shard}.npz", shared=shared,
                        counts=np.diff(matrix.indptr), users=len(user_ids), rows=len(frame))


def reduce(folder, destination):
    manifest = np.load(folder / "manifest.npz")
    ids, seeds = manifest["ids"], manifest["seeds"]
    pieces = [np.load(folder / f"partial-{i}.npz") for i in range(4)]
    counts = sum(p["counts"].astype(np.int64) for p in pieces)
    common = sum(p["shared"] for p in pieces)
    dest = Path(destination)
    dest.mkdir(exist_ok=True,parents=True)
    output = []
    for seed, shared in zip(seeds, common):
        q = np.searchsorted(ids, seed)
        shared[q] = 0
        ix = np.flatnonzero(shared)
        sims = shared[ix] / np.sqrt(counts[q] * counts[ix])
        for rank, k in enumerate(np.lexsort((ids[ix], -sims))[:10], 1):
            output.append((seed, ids[ix[k]], rank, sims[k]))
    pd.DataFrame(output, columns=["seed_movie","movieId","rank","cosine"]).to_csv(dest/"four_shard_neighbours.csv", index=False)
    stats = [{"partition":i,"users":int(p["users"]),"positive_interactions":int(p["rows"])} for i,p in enumerate(pieces)]
    pd.DataFrame(stats).to_csv(dest/"four_shard_sizes.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","worker","reduce","local"])
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--positives",type=Path)
    parser.add_argument("--probes",type=Path)
    parser.add_argument("--results",type=Path)
    parser.add_argument("--shard",type=int,choices=range(4))
    a=parser.parse_args()
    if a.action in ("local","prepare"):
        if not a.positives or not a.probes:parser.error("Supply --positives and --probes")
        prepare(a.work,a.positives,a.probes)
    if a.action=="local":
        with ProcessPoolExecutor(max_workers=4) as pool:
            list(pool.map(worker, [(a.work,i) for i in range(4)]))
    if a.action=="worker":
        if a.shard is None:parser.error("Supply --shard")
        worker((a.work,a.shard))
    if a.action in ("local","reduce"):
        if not a.results:parser.error("Supply --results")
        reduce(a.work,a.results)
