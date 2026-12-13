"""Download standalone Tectonic LaTeX engine (if absent) and compile paper/main.tex -> paper/main.pdf."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

TECTONIC_RELEASE_API = "https://api.github.com/repos/tectonic-typesetting/tectonic/releases/latest"


def ensure_tectonic(tools_dir: Path) -> Path:
    in_path = shutil.which("tectonic")
    if in_path:
        return Path(in_path)
    local_exe = tools_dir / "tectonic.exe"
    if local_exe.exists():
        return local_exe

    tools_dir.mkdir(parents=True, exist_ok=True)
    print(f"[pdf] Querying latest Tectonic Windows release from {TECTONIC_RELEASE_API}...", flush=True)
    req = urllib.request.Request(TECTONIC_RELEASE_API, headers={"User-Agent": "neurosim-pdf-builder/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        rel = json.loads(resp.read().decode("utf-8"))

    assets = [a for a in rel.get("assets", []) if "x86_64-pc-windows-msvc.zip" in a.get("name", "")]
    if not assets:
        raise RuntimeError("Could not find x86_64-pc-windows-msvc.zip asset in Tectonic release.")

    dl_url = assets[0]["browser_download_url"]
    print(f"[pdf] Downloading {assets[0]['name']}...", flush=True)
    with urllib.request.urlopen(urllib.request.Request(dl_url, headers={"User-Agent": "neurosim-pdf-builder/1.0"}), timeout=120) as resp:
        raw_zip = resp.read()

    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        for member in zf.namelist():
            if member.endswith("tectonic.exe"):
                local_exe.write_bytes(zf.read(member))
                print(f"[pdf] Extracted {local_exe}", flush=True)
                return local_exe

    raise RuntimeError("tectonic.exe not found inside release archive.")


def compile_paper(repo_root: Path) -> Path:
    tectonic = ensure_tectonic(repo_root / ".tools")
    paper_dir = repo_root / "paper"
    tex_path = paper_dir / "main.tex"
    pdf_path = paper_dir / "main.pdf"
    log_path = paper_dir / "main.log"

    print(f"[pdf] Compiling {tex_path} with {tectonic}...", flush=True)
    proc = subprocess.run(
        [str(tectonic), "--keep-logs", "main.tex"],
        cwd=str(paper_dir),
        capture_output=True,
        text=True,
    )
    print(proc.stdout, flush=True)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Tectonic compilation failed with code {proc.returncode}")

    if log_path.exists():
        log_text = log_path.read_text(encoding="utf-8", errors="ignore")
        warnings = [
            ln for ln in log_text.splitlines()
            if any(k in ln for k in ("Warning:", "Overfull", "Undefined"))
        ]
        print(f"[pdf] Log diagnostics count: {len(warnings)}", flush=True)
        for w in warnings[:25]:
            print(f"  {w}", flush=True)
        log_path.unlink(missing_ok=True)

    for aux_ext in (".aux", ".bbl", ".blg", ".out"):
        (paper_dir / f"main{aux_ext}").unlink(missing_ok=True)

    if not pdf_path.exists():
        raise RuntimeError(f"Expected output missing: {pdf_path}")
    print(f"[pdf] Compiled cleanly: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)", flush=True)
    return pdf_path


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    compile_paper(repo_root)


if __name__ == "__main__":
    main()
