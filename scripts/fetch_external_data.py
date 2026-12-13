"""Fetch open Steingroever et al. (2015) Many-Labs IGT dataset & cache GPT-2 / Mamba-130M."""

from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from pathlib import Path

OSF_ROOT_URL = "https://api.osf.io/v2/nodes/8t7rm/files/osfstorage/"
TARGET_FILES = ("choice_100.csv", "wi_100.csv", "lo_100.csv", "index_100.csv")

ATTRIBUTION_TEXT = """# Many-Labs Iowa Gambling Task Dataset (Steingroever et al., 2015)

- **Title:** Data from 617 Healthy Participants Performing the Iowa Gambling Task: A "Many Labs" Collaboration
- **Authors:** Steingroever, H., Fridberg, D. J., Horstmann, A., Kjome, K. L., Kumari, V., Lane, S. D., Maia, T. V., McClelland, J. L., Pachur, T., Premkumar, P., Stout, J. C., Wetzels, R., & Wagenmakers, E.-J.
- **Journal:** *Journal of Open Psychology Data*, 3(1): e5 (2015)
- **DOI:** `10.5334/jopd.ak`
- **Source Repository:** OSF Node `8t7rm` (`https://osf.io/8t7rm/`)
- **License:** CC-BY 4.0

These CSV files (`choice_100.csv`, `wi_100.csv`, `lo_100.csv`, `index_100.csv`; N = 504 participants completing 100 trials) are used unmodified as external empirical validation benchmarks in Extended Study 7 of `neurosim`.
"""


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "neurosim-fetcher/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _walk_osf(url: str, out: dict[str, str]) -> None:
    next_url: str | None = url
    while next_url:
        payload = _fetch_json(next_url)
        for item in payload.get("data", []):
            attrs = item.get("attributes", {})
            kind = attrs.get("kind")
            name = attrs.get("name", "")
            if kind == "folder":
                sub_url = item.get("relationships", {}).get("files", {}).get("links", {}).get("related", {}).get("href")
                if sub_url:
                    _walk_osf(sub_url, out)
            elif kind == "file" and (name in TARGET_FILES or name.endswith(".zip")):
                dl_url = item.get("links", {}).get("download")
                if dl_url and name not in out:
                    out[name] = dl_url
        next_url = payload.get("links", {}).get("next")


def download_steingroever_igt(dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    attr_path = dest_dir / "ATTRIBUTION.md"
    attr_path.write_text(ATTRIBUTION_TEXT, encoding="utf-8")

    missing = [f for f in TARGET_FILES if not (dest_dir / f).exists()]
    if not missing:
        print(f"[fetch] Steingroever 2015 CSVs already present in {dest_dir}", flush=True)
        return

    print(f"[fetch] Querying OSF v2 API for {TARGET_FILES}...", flush=True)
    urls: dict[str, str] = {}
    _walk_osf(OSF_ROOT_URL, urls)

    # Check if OSF packages the CSVs inside an archive (IGTdataSteingroever2014.zip)
    zip_urls = {k: v for k, v in urls.items() if k.endswith(".zip")}
    if any(f not in urls for f in TARGET_FILES) and zip_urls:
        zip_name, zip_url = next(iter(zip_urls.items()))
        print(f"[fetch] Downloading archive {zip_name} from {zip_url}...", flush=True)
        req = urllib.request.Request(zip_url, headers={"User-Agent": "neurosim-fetcher/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw_zip = resp.read()
        with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
            members = {Path(m).name: m for m in zf.namelist()}
            for fname in TARGET_FILES:
                if fname not in members:
                    raise RuntimeError(f"{fname} not found inside {zip_name} (sample: {list(members.keys())[:20]})")
                target = dest_dir / fname
                target.write_bytes(zf.read(members[fname]))
                print(f"[fetch] Extracted {fname} ({target.stat().st_size / 1024:.1f} KB)", flush=True)
        return

    for fname in TARGET_FILES:
        if fname not in urls:
            raise RuntimeError(f"Could not locate {fname} in OSF node 8t7rm (found: {list(urls.keys())})")
        target = dest_dir / fname
        req = urllib.request.Request(urls[fname], headers={"User-Agent": "neurosim-fetcher/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            target.write_bytes(resp.read())
        print(f"[fetch] Downloaded {fname} ({target.stat().st_size / 1024:.1f} KB)", flush=True)


def cache_pretrained_models() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    for model_id in ("openai-community/gpt2", "state-spaces/mamba-130m-hf"):
        print(f"[fetch] Caching tokenizer & weights for {model_id}...", flush=True)
        AutoTokenizer.from_pretrained(model_id)
        AutoModelForCausalLM.from_pretrained(model_id)
        print(f"[fetch] Cached {model_id} successfully.", flush=True)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    download_steingroever_igt(repo_root / "data" / "external" / "steingroever2015")
    cache_pretrained_models()
    print("[fetch] All external data & pretrained weights cached cleanly.", flush=True)


if __name__ == "__main__":
    main()
