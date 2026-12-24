"""Install the verified Pilot detector weights from GitHub or a saved archive."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "configs/runtime-v1.json").read_text(encoding="utf-8"))
URL = "https://github.com/chengvicky02-lgtm/human-or-machine/releases/download/runtime-v1/"
NOTICE = "docs/third_party/AST-LICENSE.txt"
WEIGHTS = {
    f"results/{run}/checkpoints/{filename}"
    for run in ("pilot", "codec_matched_training_pilot")
    for filename in ("mfcc.joblib", "cnn.pt", "frozen_ast.joblib", "tuned_ast.pt")
}


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(target):
    size = 0
    with urlopen(URL + SPEC["archive"], timeout=90) as response, target.open("xb") as out:
        while block := response.read(1024 * 1024):
            size += len(block)
            if size > SPEC["size"]:
                raise ValueError("Download exceeded the recorded archive size.")
            out.write(block)


def install(archive, root=ROOT):
    if archive.stat().st_size != SPEC["size"] or digest(archive) != SPEC["sha256"]:
        raise ValueError("Archive size or SHA-256 mismatch. No weights installed.")
    if set(SPEC["files"]) != WEIGHTS | {NOTICE}:
        raise ValueError("Unexpected runtime manifest.")
    with ZipFile(archive) as bundle:
        if sorted(bundle.namelist()) != sorted(SPEC["files"]):
            raise ValueError("Unexpected archive members.")
        pending = {}
        for name, expected in SPEC["files"].items():
            destination = root / name
            if destination.resolve() != destination.absolute():
                raise ValueError(f"Refusing a linked path at {name}")
            with bundle.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Invalid archive member {name}")
            if destination.exists():
                if digest(destination) != expected:
                    raise FileExistsError(f"Refusing to replace {name}. Use a clean checkout.")
            else:
                pending[name] = destination
        for name, destination in pending.items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as out:
                out.write(bundle.read(name))
    print("Verified eight Pilot checkpoints and the AST notice.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use an existing runtime-v1 ZIP.")
    args = parser.parse_args()
    if args.archive:
        install(args.archive)
    else:
        with TemporaryDirectory() as temp:
            archive = Path(temp) / SPEC["archive"]
            print(f"Downloading {SPEC['archive']} from GitHub Releases...")
            download(archive)
            install(archive)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Runtime setup failed. {error}") from None
