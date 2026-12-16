"""Rebuild the original dev, test, and diagnostic splits from the UN corpus and verify them byte
for byte. Downloads MAGPIE and TIDE when the local copies are missing."""
import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from idiom_study.__main__ import lexicon
from idiom_study.corpus import prepare, sha256
from idiom_study.evaluation import freeze

MAGPIE_URL = (
    "https://raw.githubusercontent.com/hslh/magpie-corpus/"
    "7fa677b82b9a772dfa54bbdd0fb414412d73db3b/MAGPIE_filtered_split_typebased.jsonl"
)
TIDE_URL = "https://raw.githubusercontent.com/jaechan-repo/mt-ambiguity/master/TIDE.csv"
UN_FILES = {
    "UNv1.0.en-fr.en": "ba248f85048cd87bf6ee9940c8432b7c033195d8f8601b0a7a1130134cc64922",
    "UNv1.0.en-fr.fr": "0d849b209ca9a6dedcf66f70039bdb19fe49a15574029b70946a3f2e5a429a16",
    "UNv1.0.en-fr.ids": "756d62e6e225057caf639d37b33ff77a20afc4481eacccaf00dce1b1cfca8245",
}
SPLITS = {
    "dev.jsonl": "4c59e0e1a32927549caa59e0571ae86e53cd9af32a9791d89fc45b14de0f9f9d",
    "test.jsonl": "e1e0d33920d545e7ab9080f6d5bc7d11f9704fa4a9b96a2e50669217554f9092",
    "diagnostic.jsonl": "9d5725e415dc7cbf6239e8bb037f9e3e3d6dfd7605bcb856be55910217e8e0f0",
}


def check_hash(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"{path} differs from the file used for the original study")


def study_asset(path, url, expected, workdir):
    """Return a hash-checked copy of an input, downloading into workdir when path is missing."""
    if not path.is_file():
        path = workdir / path.name
        with urlopen(url, timeout=60) as response, path.open("wb") as stream:
            shutil.copyfileobj(response, stream)
    check_hash(path, expected)
    return path


def main():
    parser = argparse.ArgumentParser(description="Reproduce the original UN and TIDE evaluation splits")
    parser.add_argument("--corpus", type=Path, default=Path("data/en-fr"),
                        help="Directory with the aligned UN v1.0 en, fr, and ids files")
    parser.add_argument("--out", type=Path, default=Path("data/reproduced-split"),
                        help="New directory for the reproduced splits")
    args = parser.parse_args()
    for name in UN_FILES:
        if not (args.corpus / name).is_file():
            parser.error(f"Missing UN corpus file {args.corpus / name}")
    if args.out.exists():
        parser.error(f"Output directory already exists: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="reproduce-split-", dir=args.out.parent) as temp:
        workdir = Path(temp)
        staged = workdir / "split"
        magpie = study_asset(Path("data/idioms/magpie.jsonl"), MAGPIE_URL,
                            "9b85f321d5afae9361b4c0aaa1f9ef61cbb7257a10712f1f9c839ab91ae5a4c8", workdir)
        tide = study_asset(Path("data/idioms/TIDE.csv"), TIDE_URL,
                           "bc5a502a56879da466774d1fa01400e7ff79a3830856582606ba77a48d3fb34d", workdir)

        lexicon_path = workdir / "lexicon.tsv"
        lexicon(argparse.Namespace(magpie=magpie, lexicon=lexicon_path))
        check_hash(lexicon_path, "1d06440ec28bd80ab26be022b55333f83d519c84856032061fc4deb495ca0495")

        print("Rebuilding corpus splits with seed 42.", flush=True)
        prepare(argparse.Namespace(out=staged, corpus=args.corpus, lexicon=lexicon_path,
                                   memory=1_000_000, dev=100, test=200, audit=40, candidates=120, seed=42))
        manifest_path = staged / "corpus.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["files"] != UN_FILES:
            raise ValueError("The UN corpus file hashes differ from the original study")
        (staged / lexicon_path.name).write_bytes(lexicon_path.read_bytes())
        manifest["lexicon"]["path"] = str(args.out / lexicon_path.name)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        freeze(argparse.Namespace(out=staged, labels=staged / "source-review.csv", tide=tide, seed=42))
        for name, expected in SPLITS.items():
            check_hash(staged / name, expected)
        staged.rename(args.out)
    print(f"Verified byte-for-byte: {', '.join(SPLITS)} in {args.out}")


if __name__ == "__main__":
    main()
