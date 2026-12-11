#!/usr/bin/env python3
from pathlib import Path
import csv
import sys

ROOT = Path(__file__).resolve().parent
REQUIRED = [
    "README.md", "system-charter.yaml", "artifact-registry.csv",
    "integrated-trace.csv", "failure-and-repair.md",
    "feedback-responsibility-plan.md", "written-defense-template.md",
    "video-plan.md", "AI-USE.md", "submission-checklist.md",
]

errors = []
for name in REQUIRED:
    if not (ROOT / name).exists():
        errors.append(f"missing required file: {name}")

registry = ROOT / "artifact-registry.csv"
if registry.exists():
    with registry.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        errors.append("artifact-registry.csv has no artifact rows")
    else:
        required_fields = {"artifact_id", "version", "status", "owner", "location"}
        for index, row in enumerate(rows, start=2):
            missing = sorted(field for field in required_fields if not row.get(field, "").strip())
            if missing:
                errors.append(f"artifact-registry.csv row {index} missing: {', '.join(missing)}")
            location = row.get("location", "").strip()
            if location and not location.startswith(("http://", "https://")) and not (ROOT / location).exists():
                errors.append(f"artifact-registry.csv row {index} unresolved location: {location}")

for path in ROOT.rglob("*"):
    if path.is_file() and any(token in path.name.lower() for token in (".env", "secret", "credential", "private_key")):
        errors.append(f"possible secret-bearing filename: {path.relative_to(ROOT)}")

if errors:
    print("FINAL PORTFOLIO VALIDATION: FAIL")
    for error in errors:
        print(f"- {error}")
    sys.exit(1)

print("FINAL PORTFOLIO VALIDATION: PASS")
print("Structural checks passed. This does not verify the truth of project claims.")

