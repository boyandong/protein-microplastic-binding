"""Resumable, polite keep-alive fetcher for condition-resolved DBAASP v3 peptide JSON cards."""
from __future__ import annotations

import argparse
import json
import sqlite3
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
from requests.adapters import HTTPAdapter

EA_DIR = Path(__file__).resolve().parent
AMP_MVP_DIR = EA_DIR.parent
DEFAULT_DB = EA_DIR / "raw" / "dbaasp_cards.sqlite"
QMAP_NPZ = AMP_MVP_DIR / "cache" / "qmap_amp_features.npz"

_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "sess", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4)
        sess.mount("https://", adapter)
        sess.headers.update({"User-Agent": "Mozilla/5.0 (AMP-EA-Research)", "Accept": "application/json"})
        _THREAD_LOCAL.sess = sess
    return sess


def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cards (
            id INTEGER PRIMARY KEY,
            ok INTEGER NOT NULL,
            status_code INTEGER NOT NULL,
            json_zlib BLOB,
            fetched_at REAL NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def build_priority_ids(qmap_npz: Path, mode: str) -> list[int]:
    d = np.load(qmap_npz, allow_pickle=False)
    ids = d["ids"].astype(int)
    y = d["y_log10"]
    has_hc = np.isfinite(y[:, 3])
    te_mask = np.zeros(len(ids), dtype=bool)
    te_mask[d["test_idx_0"]] = True
    tr_mask = d["train_mask_0"].astype(bool)

    tier1_hc_test = ids[te_mask & has_hc].tolist()
    tier1_hc_train = ids[tr_mask & has_hc].tolist()
    tier1_hc_other = ids[(~te_mask) & (~tr_mask) & has_hc].tolist()
    tier2_test_rest = ids[te_mask & (~has_hc)].tolist()
    tier3_train_rest = ids[tr_mask & (~has_hc)].tolist()
    tier4_other = ids[(~te_mask) & (~tr_mask) & (~has_hc)].tolist()

    if mode == "hc50_and_test0":
        ordered = tier1_hc_test + tier1_hc_train + tier1_hc_other + tier2_test_rest
    elif mode == "qmap_all":
        ordered = tier1_hc_test + tier1_hc_train + tier1_hc_other + tier2_test_rest + tier3_train_rest + tier4_other
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Deduplicate while preserving priority order
    seen = set()
    out = []
    for pid in ordered:
        if pid not in seen:
            seen.add(pid)
            out.append(pid)
    return out


def fetch_one(pid: int, timeout: float = 12.0, retries: int = 3) -> tuple[int, int, int, bytes | None]:
    url = f"https://dbaasp.org/peptides/{pid}"
    sess = _get_session()
    last_code = 0
    for attempt in range(retries):
        try:
            r = sess.get(url, timeout=timeout)
            last_code = r.status_code
            if r.status_code == 200 and r.content:
                # Verify minimal JSON integrity before storing compressed blob
                obj = r.json()
                if isinstance(obj, dict) and ("targetActivities" in obj or "sequence" in obj):
                    return pid, 1, 200, zlib.compress(r.content, level=6)
            if r.status_code == 404:
                return pid, 0, 404, None
        except Exception:
            pass
        time.sleep(0.3 * (attempt + 1))
    return pid, 0, last_code, None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--mode", choices=["hc50_and_test0", "qmap_all"], default="hc50_and_test0")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="Max new peptides to fetch this run (0 = all in mode)")
    args = ap.parse_args()

    conn = init_db(args.db)
    done_ok = {row[0] for row in conn.execute("SELECT id FROM cards WHERE ok = 1").fetchall()}

    ordered_ids = build_priority_ids(QMAP_NPZ, args.mode)
    todo = [pid for pid in ordered_ids if pid not in done_ok]
    if args.limit > 0:
        todo = todo[: args.limit]

    print(
        f"DBAASP fetcher mode={args.mode} | target_total={len(ordered_ids)} | already_cached={len(done_ok)} | to_fetch={len(todo)}",
        flush=True,
    )
    if not todo:
        conn.close()
        return

    t0 = time.monotonic()
    ok_cnt = 0
    fail_cnt = 0
    batch_rows: list[tuple[int, int, int, bytes | None, float]] = []

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch_one, pid) for pid in todo]
        for idx, fut in enumerate(as_completed(futs), start=1):
            pid, ok, code, blob = fut.result()
            batch_rows.append((pid, ok, code, blob, time.time()))
            if ok:
                ok_cnt += 1
            else:
                fail_cnt += 1

            if len(batch_rows) >= 150 or idx == len(todo):
                conn.executemany(
                    "INSERT OR REPLACE INTO cards (id, ok, status_code, json_zlib, fetched_at) VALUES (?, ?, ?, ?, ?)",
                    batch_rows,
                )
                conn.commit()
                batch_rows.clear()

            if idx % 300 == 0 or idx == len(todo):
                el = time.monotonic() - t0
                rate = idx / max(el, 1e-3)
                eta = (len(todo) - idx) / max(rate, 1e-3)
                print(
                    f"  Progress {idx}/{len(todo)} ({rate:.1f} cards/s) | ok={ok_cnt} fail={fail_cnt} | elapsed={el:.1f}s | ETA={eta:.0f}s",
                    flush=True,
                )

    total_ok = conn.execute("SELECT COUNT(*) FROM cards WHERE ok = 1").fetchone()[0]
    conn.close()
    print(f"FETCH_DONE ok_this_run={ok_cnt} fail={fail_cnt} total_cached_ok={total_ok}", flush=True)


if __name__ == "__main__":
    main()
