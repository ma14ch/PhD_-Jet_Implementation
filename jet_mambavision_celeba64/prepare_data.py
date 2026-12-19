"""Build the paper-protocol memmaps these arms train on.

Three sources, all recorded verbatim in ``meta.json`` next to the outputs:

* ``parquet`` -- a directory of HuggingFace auto-parquet shards holding the
  Chrabaszcz-style pre-downsampled ImageNet-1k build (32x32 and 64x64).  This is
  the corpus JET's protocol asks for ("we use the preprocessed data provided by
  Chrabaszcz et al., 2017 where available"), so **no resizing happens here**: the
  converter only decodes and lays pixels out contiguously.
* ``cifar`` -- the official ``cifar-10-python.tar.gz`` archives, used at their
  native 32x32 resolution ("For CIFAR-10 we use the original dataset resolution").
  The CIFAR-10 *test* split becomes ``val.npy`` because CIFAR-10 has no val split;
  that substitution is written into meta.json rather than passed silently.
* ``celeba`` -- the ``flwrlabs/celeba`` auto-parquet shards.  CelebA frames are
  **218x178**: rectangular and far larger than 32x32, and no pre-downsampled
  CelebA-32 build exists, so this arm cannot inherit the verbatim rule.  The
  resample happens once, here, at build time: ``--crop`` takes a centered square of
  that side out of every frame and ``--expect`` area-resizes it with PIL's BOX
  filter, which is the map ``data._RESAMPLING`` applies to
  ``tf.image.resize(method="AREA")`` -- the filter the pre-downsampled builds were
  made with.  ``train`` -> ``train.npy``, ``valid`` -> ``val.npy``; ``test`` is
  written to ``test.npy`` and appears in **no** config, so it stays a clean holdout.

Output per split: ``<out>/<split>.npy`` as ``uint8 (N, H, W, 3)`` channels-last,
which is exactly what ``data.MemmapImages`` reads.  Nothing is normalised here --
the ``[-1, 1]`` map and the ``U(0, 1/127.5)`` dequantization live in ``data.py``
and are applied identically in training and evaluation.

    python prepare_data.py --kind parquet --src datasets/_raw/imagenet-64 \
        --out datasets/imagenet-1k-64 --expect 64 --expect-train 1281167
    python prepare_data.py --kind cifar --src datasets/_raw/cifar10/cifar-10-python.tar.gz \
        --out datasets/cifar10-32 --expect 32 --expect-train 50000
    python prepare_data.py --kind celeba --src datasets/_raw/celeba \
        --out datasets/celeba-32 --expect 32 --crop 160 --shuffle-seed 0 \
        --expect-train 162770
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pickle
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image

CHUNK = 4096
# Pillow moved the resampling constants onto Image.Resampling in 9.1; the fallback
# is the same one data.py uses.
_RESAMPLING = getattr(Image, "Resampling", Image)


def _decode_chunk(
    payload: tuple[bytes, ...],
    crop: int | None = None,
    size: int | None = None,
    bits: int = 8,
) -> np.ndarray:
    """Decode one chunk of encoded image bytes to uint8 (n, H, W, 3).

    ``crop`` takes a centered square of that side out of the frame and ``size``
    area-resizes the result.  Both stay ``None`` on the pre-downsampled builds,
    where the stored pixels are copied verbatim.  ``bits`` quantizes to
    ``2**bits`` uniform levels **after** the resize, stored back in uint8 space so
    the uint8 reader and the ``/127.5 - 1`` map stay unchanged.
    """
    rows = []
    for raw in payload:
        with Image.open(io.BytesIO(raw)) as handle:
            frame = handle.convert("RGB")
            if crop is not None:
                width, height = frame.size
                if min(width, height) < crop:
                    raise ValueError(
                        f"frame is {width}x{height}, too small for a {crop}px center crop"
                    )
                x0 = (width - crop) // 2
                y0 = (height - crop) // 2
                frame = frame.crop((x0, y0, x0 + crop, y0 + crop))
            if size is not None and frame.size != (size, size):
                frame = frame.resize((size, size), _RESAMPLING.BOX)
            rows.append(np.asarray(frame, dtype=np.uint8))
    stacked = np.stack(rows)
    if bits < 8:
        levels = 2**bits - 1
        scaled = np.rint(stacked.astype(np.float32) * levels / 255.0) * (255.0 / levels)
        stacked = np.rint(scaled).astype(np.uint8)
    return stacked



def _binary_column(chunked):
    """Yield the encoded bytes of an Arrow binary/large_binary/struct<Image> column."""
    import pyarrow as pa

    array = chunked.combine_chunks() if isinstance(chunked, pa.ChunkedArray) else chunked
    if pa.types.is_struct(array.type):
        array = array.field("bytes")
    offsets = array.offsets.to_numpy(zero_copy_only=False).astype(np.int64)
    buffer = array.buffers()[1]
    data = buffer.to_pybytes() if buffer.nbytes < 2**31 else None
    if data is None:  # >2 GiB page: read slice by slice instead of materialising
        view = memoryview(buffer)
        return [
            bytes(view[int(offsets[i]) : int(offsets[i + 1])])
            for i in range(len(offsets) - 1)
        ]
    return [data[int(offsets[i]) : int(offsets[i + 1])] for i in range(len(offsets) - 1)]


def _iter_parquet_chunks(shard: Path, column: str):
    """Yield lists of encoded image bytes, one list per row group slice."""
    import pyarrow.parquet as pq

    handle = pq.ParquetFile(shard)
    for batch in handle.iter_batches(batch_size=CHUNK, columns=[column]):
        col = batch.column(column)
        try:
            # _binary_column returns the whole batch as one list of byte strings.
            yield _binary_column(col)
        except Exception:  # noqa: BLE001 - fall back to the reference decoder
            yield [
                item["bytes"] if isinstance(item, dict) else item
                for item in col.to_pylist()
            ]


def build_from_parquet(
    src: Path,
    out_dir: Path,
    expect: int,
    workers: int,
    splits: dict[str, list[Path]] | None = None,
    crop: int | None = None,
    shuffle_seed: int | None = None,
    bits: int = 8,
) -> dict:
    """Lay the encoded images of ``splits`` out as ``<out>/<split>.npy``.

    ``splits`` maps an output split name to its shard list; the default is the
    ImageNet mirror layout (``data/train-*.parquet``, ``data/val-*.parquet``).
    ``crop`` is the centered-square side; because a crop only ever appears on a
    source that is larger than the target, it also turns on the area-resize to
    ``expect``.  With ``crop=None`` both stay off and the pixels are copied.

    ``shuffle_seed`` scatters source row *j* to a seeded output position instead of
    keeping file order.  CelebA is stored **grouped by identity** (its first 16
    ``test`` rows are the same person), and ``train.py`` reads ``train[:N]`` for the
    minitrain column and ``val[:N]`` under ``max_val_images`` -- on an identity-ordered
    corpus those prefixes are a handful of people, not a sample of the dataset.  The
    permutation only reorders rows; nothing about the corpus content changes, and the
    seed is recorded in ``meta.json``.
    """
    if splits is None:
        splits = {
            "train": sorted(src.glob("data/train-*.parquet")),
            "val": sorted(src.glob("data/val-*.parquet")),
        }
    if not splits.get("train") or not splits.get("val"):
        raise SystemExit(f"expected train and val shards under {src}")
    import pyarrow.parquet as pq

    worker = partial(
        _decode_chunk, crop=crop, size=(expect if crop else None), bits=bits
    )
    meta: dict[str, dict] = {}
    for split, shards in splits.items():
        counts = [pq.ParquetFile(s).metadata.num_rows for s in shards]
        total = int(sum(counts))
        target = out_dir / f"{split}.npy"
        print(f"[{split}] {len(shards)} shards, {total} rows -> {target}", flush=True)
        array = np.lib.format.open_memmap(
            target, mode="w+", dtype=np.uint8, shape=(total, expect, expect, 3)
        )
        if shuffle_seed is None:
            slot = None
        else:
            perm = np.random.default_rng(int(shuffle_seed)).permutation(total)
            slot = np.empty(total, dtype=np.int64)
            slot[perm] = np.arange(total)  # source row j -> output row slot[j]
        offset = 0
        started = time.time()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for shard, shard_rows in zip(shards, counts):
                pending: list[list[bytes]] = []
                pending_rows = 0

                def flush():
                    nonlocal offset, pending, pending_rows
                    if not pending:
                        return
                    for decoded in pool.map(worker, pending):
                        rows = int(decoded.shape[0])
                        if slot is None:
                            array[offset : offset + rows] = decoded
                        else:
                            array[slot[offset : offset + rows]] = decoded
                        offset += rows
                    pending, pending_rows = [], 0

                for payload in _iter_parquet_chunks(shard, "image"):
                    pending.append(payload)
                    pending_rows += len(payload)
                    if pending_rows >= CHUNK * 4:
                        flush()
                flush()
                print(
                    f"  {shard.name}: {offset}/{total} "
                    f"({offset / max(1e-6, time.time() - started):.0f} img/s)",
                    flush=True,
                )
        array.flush()
        if offset != total:
            raise SystemExit(f"{split}: decoded {offset} images but the shards hold {total}")
        meta[split] = {"images": total, "shards": [s.name for s in shards]}
        del array
    return meta


# CelebA ships an official `valid` split, so the held-out column keeps its real
# name here (unlike CIFAR-10, where `test` has to stand in for a missing val).
CELEBA_SPLITS = {"train": "train", "val": "valid", "test": "test"}


def celeba_shards(src: Path) -> dict[str, list[Path]]:
    """Shard lists for the ``flwrlabs/celeba`` layout, ``<src>/<split>/*.parquet``."""
    splits: dict[str, list[Path]] = {}
    for target, source in CELEBA_SPLITS.items():
        shards = sorted((src / source).glob("*.parquet"))
        if not shards:
            raise SystemExit(f"no parquet shards under {src / source}")
        splits[target] = shards
    return splits


CIFAR_TRAIN_MEMBERS = [
    "cifar-10-batches-py/data_batch_%d" % i for i in range(1, 6)
]
CIFAR_VAL_MEMBERS = ["cifar-10-batches-py/test_batch"]


def build_from_cifar(src: Path, out_dir: Path, expect: int) -> dict:
    shapes = {"train": 0, "val": 0}
    meta: dict[str, dict] = {}
    with tarfile.open(src, "r:gz") as tar:
        members = {m.name.rstrip("/"): m for m in tar.getmembers()}
        for split, names in (("train", CIFAR_TRAIN_MEMBERS), ("val", CIFAR_VAL_MEMBERS)):
            rows = []
            for name in names:
                if name not in members:
                    raise SystemExit(f"{name} missing from {src}")
                blob = tar.extractfile(members[name]).read()  # type: ignore[union-attr]
                # The official CIFAR-10 archives are Python-2 pickles, so str keys
                # arrive as bytes; accept either form instead of re-encoding blindly.
                record = pickle.loads(blob, encoding="bytes")
                raw = record[b"data"] if b"data" in record else record["data"]
                data = np.asarray(raw, dtype=np.uint8)  # (n, 3072) row-major
                data = data.reshape(-1, 3, expect, expect).transpose(0, 2, 3, 1)
                rows.append(data)
                print(f"  {name}: {data.shape[0]} images", flush=True)
            array = np.concatenate(rows, axis=0)
            target = out_dir / f"{split}.npy"
            np.save(target, array)
            shapes[split] = int(array.shape[0])
            meta[split] = {"images": shapes[split], "members": names}
            del array
    return meta


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=["parquet", "cifar", "celeba"], required=True)
    parser.add_argument("--src", required=True, help="parquet dir, cifar tar.gz, or celeba dir")
    parser.add_argument("--out", required=True, help="output dataset directory")
    parser.add_argument("--expect", type=int, required=True, help="target pixels per side")
    parser.add_argument(
        "--crop",
        type=int,
        default=None,
        help="centered square side to crop before the area-resize (required for --kind celeba)",
    )
    parser.add_argument("--expect-train", type=int, default=None)
    parser.add_argument(
        "--bits",
        type=int,
        default=8,
        choices=list(range(1, 9)),
        help="uniform quantization depth applied after the resize (8 = no quantization)",
    )
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=None,
        help="scatter rows with a seeded permutation so train[:N] is a sample, not a prefix",
    )
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = parser.parse_args()

    if args.kind == "celeba" and not args.crop:
        raise SystemExit(
            "--kind celeba needs --crop: CelebA frames are 218x178, so a 32x32 memmap "
            "only exists after a centered square crop and an area-resize"
        )
    if args.kind == "celeba" and args.shuffle_seed is None:
        raise SystemExit(
            "--kind celeba needs --shuffle-seed: CelebA rows are grouped by identity, "
            "and an identity-ordered train.npy makes the train[:N] minitrain column "
            "measure a handful of people instead of the dataset"
        )

    src = Path(args.src).expanduser().resolve()
    out_dir = Path(args.out).expanduser()
    if not out_dir.is_absolute():
        out_dir = Path(__file__).resolve().parents[1] / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    if args.kind == "parquet":
        meta = build_from_parquet(src, out_dir, args.expect, args.workers, bits=args.bits)
    elif args.kind == "celeba":
        meta = build_from_parquet(
            src,
            out_dir,
            args.expect,
            args.workers,
            bits=args.bits,
            splits=celeba_shards(src),
            crop=args.crop,
            shuffle_seed=args.shuffle_seed,
        )
    else:
        meta = build_from_cifar(src, out_dir, args.expect)

    for split, entry in meta.items():
        path = out_dir / f"{split}.npy"
        array = np.load(path, mmap_mode="r")
        # Full-array statistics, accumulated in blocks: a 2000-image sample shifts
        # the CIFAR mean by ~1.4 levels, which is too much for a provenance record.
        total = np.zeros(3, dtype=np.float64)
        count = 0
        lo, hi = np.uint8(255), np.uint8(0)
        block = 8192
        for start in range(0, array.shape[0], block):
            view = np.asarray(array[start : start + block], dtype=np.uint8)
            flat = view.reshape(-1, 3)
            total += flat.sum(axis=0, dtype=np.float64)
            count += flat.shape[0]
            lo = min(int(lo), int(view.min()))
            hi = max(int(hi), int(view.max()))
        entry.update(
            {
                "file": path.name,
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
                "pixel_min": int(lo),
                "pixel_max": int(hi),
                "pixel_mean": round(float(total.mean()), 4),
                "channel_mean_rgb": [round(float(v), 4) for v in total / count],
            }
        )
        print(
            f"{split}: shape={entry['shape']} mean_rgb={entry['channel_mean_rgb']} "
            f"range=[{entry['pixel_min']},{entry['pixel_max']}] sha={entry['sha256'][:12]}",
            flush=True,
        )
    if args.expect_train and meta["train"]["images"] != args.expect_train:
        raise SystemExit(
            f"train split has {meta['train']['images']} images, expected {args.expect_train}"
        )

    notes = {
        "parquet": (
            "pixels are copied verbatim from the source decode; no resize and no "
            "augmentation. uint8 (N,H,W,3) channels-last."
        ),
        "cifar": (
            "official CIFAR-10 archives at native 32x32; the CIFAR-10 test split "
            "is used as the held-out val split because CIFAR-10 has no validation split."
        ),
        "celeba": (
            f"flwrlabs/celeba JPEG frames are 218x178: each is center-cropped to "
            f"{args.crop}x{args.crop} and area-resized (PIL BOX = "
            "tf.image.resize(method='AREA')) to the target. Resampling happens once "
            "here, never at train time. No augmentation. Rows are scattered by a "
            "seeded permutation because CelebA is stored grouped by identity, so an "
            "unshuffled train[:N] would be a few people rather than a sample. "
            "test.npy is built but is in no config -- it stays a clean holdout."
            + (
                f" Pixels are then uniformly quantized to {2**args.bits} levels "
                f"({args.bits} bits/subpixel, step {255 / (2**args.bits - 1):.4f} in "
                "uint8 space) and stored back as uint8, so meta.json must be read "
                "together with loss.dequant_scale = (2**bits - 1)/2."
                if args.bits < 8
                else ""
            )
        ),
    }
    record = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
        "build_seconds": round(time.time() - started, 1),
        "kind": args.kind,
        "source": str(src),
        "target_size": args.expect,
        "crop": args.crop,
        "quantize_bits": args.bits,
        "resample": "BOX" if args.crop else None,
        "shuffle_seed": args.shuffle_seed,
        "source_split_names": CELEBA_SPLITS if args.kind == "celeba" else None,
        "note": notes[args.kind],
        "splits": meta,
    }
    (out_dir / "meta.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {out_dir / 'meta.json'} in {record['build_seconds']}s")


if __name__ == "__main__":
    sys.exit(main())
