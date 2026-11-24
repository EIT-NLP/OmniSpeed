"""Correct Decord 0.6.0's wheel tag without changing its Python/native code.

The published Linux wheel's filename says py3-none, but WHEEL says cp36-cp36m.
Decord uses ctypes, not a CPython extension. See dmlc/decord issue #366.
"""
from importlib.metadata import distribution
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def main() -> None:
    correct = "Tag: py3-none-manylinux2010_x86_64"
    if correct in distribution("decord").read_text("WHEEL"):
        return
    with tempfile.TemporaryDirectory(prefix="omnispeed-decord-") as temporary:
        folder = Path(temporary)
        subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps",
                        "--only-binary=:all:", "--dest", temporary, "decord==0.6.0"], check=True)
        downloaded = folder / "decord-0.6.0-py3-none-manylinux2010_x86_64.whl"
        with zipfile.ZipFile(downloaded) as archive:
            tags = archive.read("decord-0.6.0.dist-info/WHEEL").decode()
            unpacked = folder / "unpacked"
            archive.extractall(unpacked)
        assert "Tag: cp36-cp36m-manylinux2010_x86_64" in tags, tags
        (unpacked / "decord-0.6.0.dist-info/WHEEL").write_text(tags.replace(
            "Tag: cp36-cp36m-manylinux2010_x86_64", correct
        ))
        # The published RECORD also contains stale metadata entries. wheel pack
        # regenerates RECORD while retaining the Python files and shared libraries.
        repaired = folder / "repaired"
        repaired.mkdir()
        subprocess.run([sys.executable, "-m", "wheel", "pack", str(unpacked),
                        "--dest-dir", str(repaired)], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps",
                        "--force-reinstall", str(repaired / downloaded.name)], check=True)


if __name__ == "__main__":
    main()
