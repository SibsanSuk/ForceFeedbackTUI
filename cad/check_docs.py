"""Check the documents before a commit: every relative link must exist, and the pages
written for this project must follow the writing rules (no long dashes, no emoji, none
of the listed words).

    .venv/bin/python cad/check_docs.py        (from the repo root)
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STYLE = ["README.md", "cad/ASSEMBLY.md", "cad/DESIGN_LOG.md", "cad/versions"]   # DESIGN.md: links only
BANNED = {"long dash": "[\u2013\u2014]", "emoji": "[\u2600-\u27bf\U0001f300-\U0001faff\ufe0f]",
          "banned word": "ผลคือ"}
SKIP = {".venv", ".git", "build", "node_modules"}


def main():
    bad = 0
    mds = [p for p in ROOT.rglob("*.md") if not SKIP & set(p.relative_to(ROOT).parts)]
    for md in mds:
        text = md.read_text()
        rel = md.relative_to(ROOT).as_posix()
        for target in re.findall(r"\]\(([^)\s]+)\)", text):
            if re.match(r"[a-z]+:|#", target):
                continue
            if not (md.parent / target.split("#")[0]).exists():
                print(f"BROKEN LINK  {rel}: {target}")
                bad += 1
        if any(rel == s or rel.startswith(s + "/") for s in STYLE):
            for n, line in enumerate(text.splitlines(), 1):
                for what, pat in BANNED.items():
                    if re.search(pat, line):
                        print(f"STYLE  {rel}:{n}: {what}")
                        bad += 1
    print(f"{len(mds)} documents checked, {bad} problems")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
