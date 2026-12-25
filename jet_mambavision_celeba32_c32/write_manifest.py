"""Regenerate ``celeba_manifest.tsv`` from the Hugging Face datasets-server API.

Reads the JSON on stdin and writes one tab-separated row per parquet shard::

    <split>\\t<filename>\\t<size_bytes>\\t<url>

It refuses to emit a manifest for an incomplete conversion, because ``fetch_data.sh``
trusts these byte counts as the acceptance test for the corpus.

    curl -4 -s "https://datasets-server.huggingface.co/parquet?dataset=flwrlabs%2Fceleba" \\
        | python3 write_manifest.py > celeba_manifest.tsv
"""

from __future__ import annotations

import json
import sys


def main() -> int:
    record = json.load(sys.stdin)
    pending = record.get("pending") or []
    failed = record.get("failed") or []
    if record.get("partial") or pending or failed:
        raise SystemExit(
            f"refusing to write a manifest: partial={record.get('partial')} "
            f"pending={len(pending)} failed={len(failed)}"
        )
    files = record.get("parquet_files") or []
    if not files:
        raise SystemExit("the API returned no parquet files")
    for row in sorted((f["split"], f["filename"], f["size"], f["url"]) for f in files):
        print("\t".join(str(field) for field in row))
    total = sum(int(f["size"]) for f in files)
    print(f"# {len(files)} files, {total} bytes", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
