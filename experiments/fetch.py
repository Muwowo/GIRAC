"""Install verified policy weights and trajectories from the GitHub release."""

import argparse
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from experiments import ROOT

BASE = "https://github.com/Muwowo/GIRAC/releases/download/v0.2.0"
SHA256 = {
    "nns": "82638b168ab54a24b6b6aed93312e96a71473ea33e6dca4b8560517fe7160782",
    "steam": "f8f0820689bfcc7a6a56dc93242c48d2dd0f7346769643b19c76c3743f086e52",
    "traces": "c4b4f89830778302bc9c1cc066308ca266c0c8a8d8dbabb075d1829d669449ca",
}


def install(name, archive):
    with archive.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != SHA256[name]:
            raise ValueError(f"Checksum mismatch for {archive.name}")
    with ZipFile(archive) as files:
        for member in files.namelist():
            path = ROOT / member
            if not path.resolve().is_relative_to(ROOT / "data"):
                raise ValueError(f"Unexpected archive entry: {member}")
            if path.exists() and path.read_bytes() != files.read(member):
                raise FileExistsError(f"Local file differs from release: {path}")
        files.extractall(ROOT)
        print(f"{name}: verified {len(files.namelist())} files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "bundles", nargs="*", metavar="BUNDLE", help="nns, steam, traces (default: all)"
    )
    parser.add_argument("--from-dir", type=Path, help="Install previously downloaded ZIP files")
    args = parser.parse_args()
    names = args.bundles or list(SHA256)
    if unknown := set(names).difference(SHA256):
        parser.error(f"Unknown bundle: {', '.join(sorted(unknown))}")
    with TemporaryDirectory() as tmp:
        for name in names:
            archive = (args.from_dir or Path(tmp)) / f"{name}.zip"
            if not args.from_dir:
                print(f"Downloading {archive.name} ...", flush=True)
                with (
                    urlopen(f"{BASE}/{archive.name}", timeout=120) as response,
                    archive.open("wb") as out,
                ):
                    copyfileobj(response, out)
            install(name, archive)


if __name__ == "__main__":
    main()
