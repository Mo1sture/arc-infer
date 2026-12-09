#!/usr/bin/env python3
"""Fetch safetensors headers via HTTP range requests from the public HF repo.

Only the first N bytes of each shard are needed (8-byte header length + JSON
header). Writes scripts/data/converter/hf-metadata/shard_headers.json with
{name: {dtype, shape, data_offsets}} for every tensor + provenance stamp.
"""
import json
import os
import struct
import sys
import urllib.request

REPO = "Qwen/Qwen4-35B-A3B"
BASE = f"https://huggingface.co/{REPO}/resolve/main/"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "hf-metadata", "shard_headers.json")
HDR_BYTES = 4 * 1024 * 1024  # generous: header JSON for ~45 tensors/shard


def fetch_range(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}",
                                               "User-Agent": "arc-infer-converter/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main():
    idx_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "hf-metadata", "model.safetensors.index.json")
    with open(idx_path) as f:
        idx = json.load(f)
    shards = sorted(set(idx["weight_map"].values()))
    print(f"{len(shards)} shards", file=sys.stderr)
    out = {"provenance": {
        "repo": REPO,
        "method": "HTTP Range requests (bytes=0..4Mi) per shard; safetensors "
                  "header = u64 LE length + JSON {name: {dtype, shape, data_offsets}}",
        "fetched_utc": None,
        "index_total_size": idx["metadata"]["total_size"],
    }, "tensors": {}}
    import datetime
    for i, sh in enumerate(shards):
        blob = fetch_range(BASE + sh, 0, HDR_BYTES - 1)
        (hlen,) = struct.unpack("<Q", blob[:8])
        hdr = json.loads(blob[8:8 + hlen].decode("utf-8"))
        hdr.pop("__metadata__", None)
        for name, meta in hdr.items():
            out["tensors"][name] = {"dtype": meta["dtype"], "shape": meta["shape"],
                                    "shard": sh,
                                    "data_offsets": meta["data_offsets"]}
        print(f"[{i+1}/{len(shards)}] {sh}: {len(hdr)} tensors (hdr {hlen} B)",
              file=sys.stderr)
    out["provenance"]["fetched_utc"] = datetime.datetime.now(
        datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out["provenance"]["tensor_count"] = len(out["tensors"])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {os.path.abspath(OUT)} ({len(out['tensors'])} tensors)",
          file=sys.stderr)


if __name__ == "__main__":
    main()