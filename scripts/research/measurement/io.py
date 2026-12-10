"""Load Weaver prediction Parquet files (scores, label, row identity) and check alignment.

Phase II files carry ``__weaver_row_id__``. Phase I files do not. Verified 2026-12-03:
Phase I files are written in the same row order as the stored (unsorted) order of the
row-id files (labels identical row by row; one checkpoint scored in two campaigns gave
bit-identical scores). A positional file therefore borrows row identities from a
reference row-id file, accepted only if its labels equal the reference labels.
"""
import numpy as np

ROW_ID = "__weaver_row_id__"


def load(path):
    import pyarrow.parquet as pq
    names = pq.ParquetFile(path).schema_arrow.names
    cols = ["scores", "_label_"] + ([ROW_ID] if ROW_ID in names else [])
    t = pq.read_table(path, columns=cols)
    s = np.asarray(t.column("scores").combine_chunks().flatten(), dtype=np.float32).reshape(-1, 3)
    ids = np.asarray(t.column(ROW_ID)) if ROW_ID in names else None
    return s, np.asarray(t.column("_label_")), ids


def aligned(paths, reference=None):
    """Return (scores by name, labels, row ids, identity_mode), rows sorted by row id.

    ``reference``: a row-id prediction file whose stored order supplies identities for
    positional files.
    """
    out, ref, modes = {}, None, set()
    ref_y = ref_ids = None
    if reference is not None:
        _, ref_y, ref_ids = load(reference)
    for name, path in paths.items():
        s, y, ids = load(path)
        if ids is None:
            if ref_ids is None or not np.array_equal(y, ref_y):
                raise ValueError(f"{name}: no row ids and no label-identical reference")
            ids = ref_ids
            modes.add("borrowed")
        else:
            modes.add("row_id")
        order = np.argsort(ids, kind="mergesort")
        s, y, ids = s[order], y[order], ids[order]
        if ref is None:
            ref = (y, ids)
        elif not (np.array_equal(ref[0], y) and np.array_equal(ref[1], ids)):
            raise ValueError(f"{name}: rows or labels differ from the first prediction file")
        out[name] = s
    mode = "row_id" if modes == {"row_id"} else "row ids borrowed from a label-identical reference for positional files"
    return out, ref[0], ref[1], mode
