"""Import selected network parameters from a local archive without extracting unrelated files."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "CrossReg_R70_R74/"


def digest(path):
    with path.open("rb") as fd:
        h = hashlib.sha256()
        for buf in iter(lambda: fd.read(1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest()


def install(archive, profile):
    checks = json.loads((ROOT / "configs/evaluation.json").read_text())["weights"]
    if profile == "train":
        initial = json.loads((ROOT / "training/continuation.json").read_text())
        files = {"training/replay_768.pt": initial["init"]}
    else:
        excluded = {"R70": "geotransformer-3dmatch.pth.tar", "R74": "native.pt"}.get(profile)
        files = {"weights/" + k: sha for k, sha in checks.items() if k != excluded}

    with ZipFile(archive) as bundle, tempfile.TemporaryDirectory(dir=ROOT) as temp:
        ready = []
        for relative, expected in files.items():
            target = ROOT / relative
            if target.exists():
                if digest(target) != expected:
                    raise FileExistsError(f"Move the conflicting checkpoint before importing: {target}")
                print("Verified", relative)
                continue
            staged = Path(temp) / target.name
            member = bundle.getinfo(PREFIX + relative)
            if member.file_size > 128 * 1024 * 1024:
                raise ValueError(f"Oversized checkpoint: {relative}")
            with bundle.open(member) as src, staged.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if digest(staged) != expected:
                raise ValueError(f"Unexpected SHA-256 for {relative}")
            ready.append((staged, target))
        for staged, target in ready:
            target.parent.mkdir(parents=True, exist_ok=True)
            staged.replace(target)
            print("Installed", target.relative_to(ROOT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--profile", choices=["R70", "R74", "both", "train"], default="both")
    opts = parser.parse_args()
    install(opts.archive, opts.profile)
