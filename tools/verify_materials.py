"""Read-only verification of the 18 official A-problem files in MATERIALS.csv."""
from pathlib import Path
import csv
import hashlib
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "MATERIALS.csv"
EXPECTED = 18


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    problems = []
    if len(rows) != EXPECTED:
        problems.append(f"row count {len(rows)} != {EXPECTED}")
    if len({row["stored_path"] for row in rows}) != len(rows):
        problems.append("duplicate stored_path")
    for row in rows:
        path = ROOT / row["stored_path"]
        if not path.is_file():
            problems.append(f"missing {row['stored_path']}")
            continue
        if path.stat().st_size != int(row["bytes"]):
            problems.append(f"size {row['stored_path']}")
        if sha256(path) != row["sha256"]:
            problems.append(f"sha256 {row['stored_path']}")
    pdf = ROOT / "problem/statement/2026_APMCM_Problem_A.pdf"
    if pdf.read_bytes()[:5] != b"%PDF-":
        problems.append("problem PDF header")
    tar = ROOT / "problem/data/attachment1/raw/Attachment1_Model_Training_Dataset.tar"
    with tar.open("rb") as stream:
        if stream.read(512)[257:262] != b"ustar":
            problems.append("attachment tar header")
    for docx in ["templates/summary-sheet.docx", "templates/control-sheet.docx"]:
        if (ROOT / docx).read_bytes()[:2] != b"PK":
            problems.append(f"docx header {docx}")
    if problems:
        print("FAIL")
        for problem in problems:
            print(" -", problem)
        return 1
    print(f"OK: {len(rows)} official files, {sum(int(r['bytes']) for r in rows):,} bytes, hashes match")
    print("categories:", sorted({row["category"] for row in rows}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
