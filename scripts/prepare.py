"""Prepare the author's fixed code and only the time-split files needed on this host."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import urllib.parse
import urllib.request
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PIN = "2b039927ceb4c7654131d7ac7c43ea124b49d240"
UPSTREAM = "https://github.com/blondered/transformer_benchmark.git"
PUBLIC = "https://disk.yandex.ru/d/v7yUTbJXYvd0kA"
SPLITS = json.loads((ROOT / "references/splits.json").read_text(encoding="utf8"))
DATASETS = {"A": ("kion_r", "ml_20m", "beeradvocate_r"), "B": ("ml_20m",)}
AUDIT = ROOT / "data_audit"


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT / "upstream"), *args], text=True).strip()


def check_code():
    if not (ROOT / "upstream/.git").exists() or git("rev-parse", "HEAD") != PIN:
        raise RuntimeError(f"Expected upstream/ at {PIN}. Use a fresh checkout.")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Local upstream edits detected. Keep them separate from the pinned checkout.")


def digest(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(name, archive, expected):
    query = urllib.parse.urlencode({"public_key": PUBLIC, "limit": 100})
    url = "https://cloud-api.yandex.net/v1/disk/public/resources?" + query
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            entries = json.load(r)["_embedded"]["items"]
        item = next(x for x in entries if x["name"] == archive.name)
        if item["sha256"] != expected or not item["file"].startswith("https://"):
            raise ValueError("Unexpected metadata")
        tmp = archive.with_suffix(".zip.part")
        with urllib.request.urlopen(item["file"], timeout=180) as r, tmp.open("wb") as f:
            shutil.copyfileobj(r, f)
        with tmp.open("rb") as f:
            if digest(f) != expected:
                raise ValueError("Bad archive")
        tmp.replace(archive)
    except Exception as exc:
        # Do not expose temporary download links in the console.
        raise RuntimeError(f"{name}: {type(exc).__name__}. Download {archive.name} from {PUBLIC} into {archive.parent} and retry.") from None


def prepare(name, cache, verify_only):
    info = SPLITS[name]
    archive = cache / (name + ".zip")
    if not archive.exists() and not verify_only:
        fetch(name, archive, info["archive_sha256"])
    with archive.open("rb") as f:
        if digest(f) != info["archive_sha256"]:
            raise ValueError(f"Archive hash mismatch: {archive.name}")
    with ZipFile(archive) as z:
        for part in ("train", "holdout"):
            rel = f"{name}/time_split/{part}.csv"
            dest = ROOT / "upstream/data" / rel
            temp = dest.with_suffix(".csv.part")
            if verify_only:
                with z.open(rel) as r:
                    got = digest(r)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                file = dest if dest.exists() else temp
                if file == temp:
                    with z.open(rel) as r, temp.open("wb") as w:
                        shutil.copyfileobj(r, w)
                with file.open("rb") as f:
                    got = digest(f)
            if got != info[part]["sha256"]:
                raise ValueError(f"Split hash mismatch: {rel}")
            if not verify_only and file == temp:
                temp.replace(dest)
            print("SHA-256 OK", rel, flush=True)
    if not verify_only:
        filename = "audit.json" if name == "beeradvocate_r" else name + "_time_split.json"
        (AUDIT / filename).write_text(json.dumps(info, indent=2), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=DATASETS)
    parser.add_argument("--cache", type=Path, default=AUDIT)
    parser.add_argument("--verify-only", action="store_true", help="Offline check of cached ZIPs without extraction")
    args = parser.parse_args()
    if not args.verify_only:
        for d in [AUDIT, args.cache, ROOT / "runs", ROOT / "env", ROOT / "logs"]:
            d.mkdir(exist_ok=True, parents=True)
        if not (ROOT / "upstream").exists():
            subprocess.run(["git", "clone", "--no-checkout", UPSTREAM, "upstream"], cwd=ROOT, check=True)
            git("checkout", "--detach", PIN)
        check_code()
    for name in DATASETS[args.host]:
        prepare(name, args.cache, args.verify_only)


if __name__ == "__main__":
    main()
