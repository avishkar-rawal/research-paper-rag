"""Download the papers from arXiv. Run this once; papers you already have are skipped."""

import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent
PAPERS = json.loads((ROOT / "papers.json").read_text(encoding="utf-8"))
PDF_DIR = ROOT / "data" / "pdf"


def main():
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    for paper in PAPERS:
        path = PDF_DIR / f"{paper['id']}.pdf"
        if path.exists():
            print(f"have it   {paper['title']}")
            continue

        request = urllib.request.Request(
            f"https://arxiv.org/pdf/{paper['arxiv']}", headers={"User-Agent": "Mozilla/5.0"}
        )
        content = urllib.request.urlopen(request, timeout=60).read()
        if not content.startswith(b"%PDF"):
            raise RuntimeError(f"{paper['title']}: arXiv did not send a PDF, try again later")

        path.write_bytes(content)
        print(f"saved     {paper['title']}")
        time.sleep(3)  # arXiv asks scripts to go slowly


if __name__ == "__main__":
    main()
