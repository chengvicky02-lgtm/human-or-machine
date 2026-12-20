"""Fetch individually sampled members of published research archives."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass, asdict, fields
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import threading
import zipfile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SONICS_REV = "3788dca9f9f11ad92e9097ef4b58eee247661e7f"
SONICS = f"https://huggingface.co/datasets/awsaf49/sonics/resolve/{SONICS_REV}"
FMA = "https://os.unil.cloud.switch.ch/fma"
CAPS = "https://zenodo.org/records/15063698/files/FakeMusicCaps.zip?download=1"
CAPS_NAMES = {
    "musicgenmedium": "MusicGen", "musicldm": "MusicLDM", "audioldm2": "AudioLDM2",
    "stableaudioopen": "StableAudioOpen", "mustango": "Mustango",
}
MAX_MEMBER = 40 * 1024**2
MAX_RANGE = 100 * 1024**2
_thread = threading.local()


def session():
    if not hasattr(_thread, "session"):
        _thread.session = requests.Session()
        retry = Retry(total=4, status_forcelist=(429, 500, 502, 503, 504),
                      backoff_factor=1, respect_retry_after_header=True)
        _thread.session.mount("https://", HTTPAdapter(max_retries=retry))
    return _thread.session


def byte_range(url, start, end=None):
    header = f"bytes={start}-{end}" if end is not None else f"bytes={start}"
    with session().get(url, headers={"Range": header}, stream=True, timeout=(12, 60)) as r:
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""))
        if r.status_code != 206 or not match:
            raise OSError(f"Invalid range response {r.status_code} for {url}")
        first, last, size = map(int, match.groups())
        if (start < 0 and first != max(0, size + start)) or (start >= 0 and first != start):
            raise OSError(f"Unexpected range start from {url}: {first}")
        if last - first + 1 > MAX_RANGE or (end is not None and last != end):
            raise OSError(f"Unexpected range length from {url}")
        block = r.content
        if len(block) != last - first + 1:
            raise OSError(f"Truncated range for {url}")
        return block, size


class RemoteArchive(io.RawIOBase):
    """Seekable, bounded HTTP reader for ZIP central directories and members."""

    def __init__(self, url):
        self.url = url
        self.tail, self.size = byte_range(url, -65536)
        self.position = 0
        self.cache = (self.size - len(self.tail), self.tail)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        origins = {os.SEEK_SET: 0, os.SEEK_CUR: self.position, os.SEEK_END: self.size}
        self.position = origins[whence] + offset
        if self.position < 0:
            raise OSError("Cannot seek before start")
        return self.position

    def read(self, count=-1):
        if count < 0:
            count = self.size - self.position
        start = self.position
        end = min(self.size, start + count)
        if end <= start:
            return b""
        cached_at, cached = self.cache
        if start >= cached_at and end <= cached_at + len(cached):
            block = cached[start - cached_at:end - cached_at]
        else:
            last = min(self.size, max(end, start + 131072)) - 1
            cached, _ = byte_range(self.url, start, last)
            self.cache = (start, cached)
            block = cached[:end - start]
        self.position = end
        return block


@dataclass(frozen=True)
class Song:
    archive: str
    member: str
    sample_id: str
    track_id: str
    source_group_id: str
    label: int
    generator: str
    dataset_source: str
    genre: str = ""
    language: str = ""
    license: str = ""
    generator_version: str = ""
    upstream_bitrate: str = ""


def index_zip(url):
    with zipfile.ZipFile(RemoteArchive(url)) as archive:
        return archive.infolist()


def read_zip(url, member, max_uncompressed=MAX_MEMBER):
    with zipfile.ZipFile(RemoteArchive(url)) as archive:
        info = archive.getinfo(member)
        if info.file_size > max_uncompressed or info.compress_size > MAX_RANGE:
            raise ValueError(f"Archive member exceeds size limit: {member}")
        return archive.read(info)


def atomic(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_bytes(data)
    temp.replace(path)


def metadata_download(url, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".part")
    with session().get(url, stream=True, timeout=(15, 90)) as r:
        r.raise_for_status()
        with pending.open("wb") as f:
            for block in r.iter_content(chunk_size=1024 * 1024):
                f.write(block)
    pending.replace(path)


def list_sonics(root, workers):
    urls = [f"{SONICS}/fake_songs/part_{i:02d}.zip" for i in range(1, 11)]
    with ThreadPoolExecutor(workers) as pool:
        indices = list(pool.map(index_zip, urls))
    metadata = root / "upstream" / "sonics_fake_songs.csv"
    metadata_download(f"{SONICS}/fake_songs.csv", metadata)
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        rows = {r["filename"]: r for r in csv.DictReader(stream)}
    songs = []
    for url, members in zip(urls, indices, strict=True):
        for info in members:
            stem = PurePosixPath(info.filename).stem
            row = rows.get(stem)
            if info.is_dir() or not row or row["source"] not in {"suno", "udio"}:
                continue
            track = f"sonics:{stem}"
            # SONICS filenames share a prompt ID across generated takes.
            if not row["id"]:
                continue
            group = f"sonics:prompt:{row['id']}"
            songs.append(Song(url, info.filename, track, track, group, 1, row["source"],
                              "SONICS", row.get("genre", ""), "en", "CC BY-NC 4.0",
                              row.get("algorithm", ""), row.get("bit_rate", "")))
    return songs


def list_fma(root):
    url = f"{FMA}/fma_small.zip"
    metadata = root / "upstream" / "fma_tracks.csv"
    if not metadata.exists():
        atomic(metadata, read_zip(f"{FMA}/fma_metadata.zip", "fma_metadata/tracks.csv",
                                  max_uncompressed=270 * 1024**2))
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        lines = csv.reader(stream)
        column = list(zip(next(lines), next(lines)))
        next(lines)  # index-name row
        idx = {pair: i for i, pair in enumerate(column)}
        rows = {
            row[0]: row for row in lines
            if row and row[idx["set", "subset"]] == "small"
        }
    songs = []
    for info in index_zip(url):
        member = PurePosixPath(info.filename)
        if member.suffix.lower() != ".mp3" or not member.stem.isdigit():
            continue
        track_number = str(int(member.stem))
        row = rows.get(track_number)
        if not row:
            continue
        license_url = row[idx["track", "license"]]
        if not re.search(r"(creativecommons\.org/|CC BY|^CC0\b|Attribution|Public Domain)",
                         license_url, flags=re.I):
            continue
        artist = row[idx["artist", "id"]] or track_number
        track = f"fma:{track_number}"
        songs.append(Song(url, info.filename, track, track, f"fma:artist:{artist}", 0,
                          "human", "FMA", row[idx["track", "genre_top"]], "", license_url))
    return songs


def list_caps():
    songs = []
    for info in index_zip(CAPS):
        member = PurePosixPath(info.filename)
        if member.suffix.lower() != ".wav" or member.parts[0] == "__MACOSX":
            continue
        variants = [re.sub("[^a-z0-9]", "", p.lower()) for p in member.parts[:-1]]
        keys = [key for key in CAPS_NAMES if key in variants]
        source = re.fullmatch(r"(.{11})(?:_\d+(?:\.\d+)?)?", member.stem)
        if len(keys) != 1 or not source:
            continue
        source_id = source.group(1)
        track = f"caps:{keys[0]}:{member.stem}"
        songs.append(Song(CAPS, info.filename, track, track, f"musiccaps:{source_id}",
                          1, CAPS_NAMES[keys[0]], "FakeMusicCaps", license="CC BY-NC 4.0"))
    return songs


def audio_path(song, root):
    name = song.sample_id.replace(":", "_")
    return root / "raw" / song.dataset_source / (name + PurePosixPath(song.member).suffix.lower())


def fetch(song, root, info, size):
    path = audio_path(song, root)
    if path.exists() and path.stat().st_size == info.file_size:
        return {**asdict(song), "file_path": path.as_posix()}
    # ZIP local names and extra fields may differ in length from central-directory fields.
    import struct
    first = info.header_offset
    end = min(size - 1, first + 30 + 8192 + info.compress_size - 1)
    if info.compress_size > MAX_MEMBER - 9000:
        raise ValueError(f"Archive member exceeds size limit: {song.member}")
    raw, _ = byte_range(song.archive, first, end)
    if raw[:4] != b"PK\x03\x04":
        raise OSError(f"Invalid ZIP member header: {song.member}")
    local = 30 + sum(struct.unpack_from("<HH", raw, 26))
    if local + info.compress_size > len(raw):
        raw, _ = byte_range(song.archive, first + local, first + local + info.compress_size - 1)
        local = 0
    compressed = raw[local:local + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        data = compressed
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        import zlib
        data = zlib.decompress(compressed, -15)
    else:
        data = read_zip(song.archive, song.member)
    if len(data) != info.file_size or zipfile.crc32(data) & 0xFFFFFFFF != info.CRC:
        raise OSError(f"Archive member failed ZIP CRC check: {song.member}")
    atomic(path, data)
    return {**asdict(song), "file_path": path.as_posix()}


def select(songs, quota, rng):
    # Spread sampling across distinct prompts/artists before drawing more from any group.
    groups = defaultdict(list)
    for song in sorted(songs, key=lambda item: item.sample_id):
        groups[song.source_group_id].append(song)
    locations = list(groups.values())
    rng.shuffle(locations)
    for location in locations:
        rng.shuffle(location)
    count = min(quota + max(4, quota // 12), len(songs))
    selected = []
    while locations and len(selected) < count:
        remaining = []
        for location in locations:
            selected.append(location.pop())
            if len(selected) == count:
                return selected
            if location:
                remaining.append(location)
        locations = remaining
    return selected


def load_index(url):
    stream = RemoteArchive(url)
    with zipfile.ZipFile(stream) as archive:
        return url, ({item.filename: item for item in archive.infolist()}, stream.size)


def write_inventory(root, rows):
    with (root / "inventory.csv.part").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (root / "inventory.csv.part").replace(root / "inventory.csv")


def replay(receipt, root, storage, workers):
    root.mkdir(parents=True, exist_ok=True)
    storage = root if storage is None else storage
    allowed = {CAPS, f"{FMA}/fma_small.zip"} | {
        f"{SONICS}/fake_songs/part_{i:02d}.zip" for i in range(1, 11)
    }
    with receipt.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("The replay receipt is empty")
    samples = []
    missing = set()
    for row in rows:
        song = Song(**{field.name: int(row[field.name]) if field.name == "label" else row[field.name]
                       for field in fields(Song)})
        if (song.archive not in allowed or not re.fullmatch(r"[a-zA-Z0-9_:\-]+", song.sample_id)
                or song.dataset_source not in {"FMA", "FakeMusicCaps", "SONICS"}
                or not re.fullmatch(r"[0-9a-f]{64}", row["checksum"])):
            raise ValueError(f"Unrecognized archive identity for {song.sample_id}")
        samples.append((song, row["checksum"]))
        if not audio_path(song, storage).exists():
            missing.add(song.archive)
    with ThreadPoolExecutor(workers) as pool:
        indices = dict(pool.map(load_index, sorted(missing)))

        def verify(item):
            song, expected = item
            path = audio_path(song, storage)
            if not path.exists():
                index, size = indices[song.archive]
                fetch(song, storage, index[song.member], size)
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Replay checksum differs for {song.sample_id}")
            return {**asdict(song), "file_path": path.as_posix()}

        inventory = list(pool.map(verify, samples))
    write_inventory(root, inventory)
    print(f"Verified {len(inventory)} exact audio files against the receipt.", flush=True)


def download(root, human, per_generator, caps_per_generator, workers, seed, storage=None):
    root.mkdir(parents=True, exist_ok=True)
    storage = root if storage is None else storage
    with ThreadPoolExecutor(3) as pool:
        real = pool.submit(list_fma, storage)
        synthetic = pool.submit(list_sonics, storage, min(4, workers))
        caps = pool.submit(list_caps) if caps_per_generator else None
        songs = real.result() + synthetic.result() + (caps.result() if caps else [])
    buckets = defaultdict(list)
    for song in songs:
        buckets[song.generator].append(song)
    quota = dict(human=human, suno=per_generator, udio=per_generator)
    if caps_per_generator:
        quota.update(dict.fromkeys(CAPS_NAMES.values(), caps_per_generator))
    if any(not buckets[g] for g, n in quota.items() if n):
        raise ValueError(f"A requested generator has no unambiguous indexed members: {dict(Counter(s.generator for s in songs))}")
    rng = random.Random(seed)
    selected = {g: select(buckets[g], n, rng) for g, n in quota.items() if n}
    needed = {s.archive for group in selected.values() for s in group}
    with ThreadPoolExecutor(workers) as pool:
        indices = dict(pool.map(load_index, sorted(needed)))
    failures = []
    rows = []
    def acquire(song):
        index, size = indices[song.archive]
        try:
            return fetch(song, storage, index[song.member], size), None
        except (OSError, ValueError, requests.RequestException, zipfile.BadZipFile, KeyError) as exc:
            return None, {"sample_id": song.sample_id, "error": str(exc)}
    with ThreadPoolExecutor(workers) as pool:
        for name, group in selected.items():
            count = 0
            for first in range(0, len(group), workers):
                for row, failure in pool.map(acquire, group[first:first + workers]):
                    if failure:
                        failures.append(failure)
                    elif count < quota[name]:
                        rows.append(row)
                        count += 1
                if count >= quota[name]:
                    break
            print(f"{name}: {count}/{quota[name]} selected, {len(buckets[name])} indexed", flush=True)
    payload = {"indexed": dict(Counter(s.generator for s in songs)), "requested": quota,
               "downloaded": dict(Counter(r["generator"] for r in rows)), "failures": failures}
    atomic(root / "acquisition.json", json.dumps(payload, indent=2).encode())
    if not rows:
        raise RuntimeError("No audio downloaded. See acquisition.json.")
    write_inventory(root, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/research"))
    parser.add_argument("--storage", type=Path, help="Reuse a previous run's raw audio and upstream indexes")
    parser.add_argument("--replay", type=Path, help="Reacquire a frozen selection and check its hashes")
    parser.add_argument("--human", type=int, default=400)
    parser.add_argument("--per-generator", type=int, default=200)
    parser.add_argument("--caps-per-generator", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.replay is not None:
        replay(args.replay, args.root, args.storage, args.workers)
    else:
        download(args.root, args.human, args.per_generator, args.caps_per_generator,
                 args.workers, args.seed, args.storage)


if __name__ == "__main__":
    main()
