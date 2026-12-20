"""Check whether exact normalized MusicCaps captions cross manifest partitions."""
import argparse
import json
from pathlib import Path

import pandas as pd

from music_detector.acquire import metadata_download
from music_detector.data import file_digest, read_manifest

REVISION = "0a51889b340037bb75a9a0858af2e4ece21f7f89"
URL = f"https://huggingface.co/datasets/google/MusicCaps/resolve/{REVISION}/musiccaps-public.csv"
DIGEST = "8cc109ac507b5e5aed8ea73a5c8f897a9d0793f7397427e000adf4c05f6021c7"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="+", type=Path)
    parser.add_argument("--captions", type=Path, default=Path("data/research/upstream/musiccaps-public.csv"))
    args = parser.parse_args()
    metadata_download(URL, args.captions)
    if file_digest(args.captions) != DIGEST:
        raise ValueError("The MusicCaps caption file differs from the verified upstream revision")
    musiccaps = pd.read_csv(args.captions)
    lookup = (musiccaps.set_index("ytid").caption.astype("string").str.casefold()
              .str.replace(r"\s+", " ", regex=True).str.strip())
    failed = False
    for path in args.manifest:
        data = read_manifest(path)
        clips = data[data.dataset_source.eq("FakeMusicCaps")].copy()
        clips["caption"] = clips.source_group_id.str.removeprefix("musiccaps:").map(lookup)
        known = clips[clips.caption.notna() & clips.caption.ne("")]
        groups = known.groupby("caption")
        report = {
            "manifest": str(path), "upstream_revision": REVISION,
            "tracks_checked": len(known), "unmatched_tracks": len(clips) - len(known),
            "exact_caption_clusters_crossing_splits": int(groups.split.nunique().gt(1).sum()),
            "captions_shared_by_distinct_ids": int(groups.source_group_id.nunique().gt(1).sum()),
        }
        print(json.dumps(report))
        failed |= bool(report["unmatched_tracks"] or report["exact_caption_clusters_crossing_splits"])
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
