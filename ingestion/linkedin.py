import csv
import io
import zipfile
from pathlib import Path

from ingestion.models import RawPost

_CANDIDATE_FILES = ("shares.csv", "posts.csv")


def _parse_csv_content(content: str) -> list[RawPost]:
    posts = []
    try:
        reader = csv.DictReader(io.StringIO(content))
        for i, row in enumerate(reader):
            try:
                # Column name varies by export version
                text = (
                    row.get("ShareCommentary")
                    or row.get("share_commentary")
                    or row.get("Commentary")
                    or ""
                ).strip()

                if not text:
                    continue

                timestamp = (
                    row.get("Date")
                    or row.get("date")
                    or row.get("Timestamp")
                    or ""
                ).strip()

                posts.append(RawPost(
                    text=text,
                    source="linkedin",
                    timestamp=timestamp,
                    post_type="post",
                    metadata={k: v for k, v in row.items() if k not in ("ShareCommentary", "Date")},
                ))
            except Exception as e:
                print(f"  [linkedin] skipping row {i}: {e}")
    except Exception as e:
        print(f"  [linkedin] CSV parse error: {e}")
    return posts


def parse_linkedin_export(zip_path: str) -> list[RawPost]:
    """Parse a LinkedIn data export .zip file."""
    try:
        with zipfile.ZipFile(zip_path) as z:
            names_lower = {n.lower(): n for n in z.namelist()}
            target = None
            for candidate in _CANDIDATE_FILES:
                if candidate in names_lower:
                    target = names_lower[candidate]
                    break
                # also check nested paths
                for lower_name, real_name in names_lower.items():
                    if lower_name.endswith("/" + candidate):
                        target = real_name
                        break
                if target:
                    break

            if not target:
                print(f"  [linkedin] no shares/posts CSV found. Files: {list(z.namelist())}")
                return []

            content = z.read(target).decode("utf-8", errors="replace")
            return _parse_csv_content(content)
    except Exception as e:
        print(f"  [linkedin] failed to open archive {zip_path}: {e}")
        return []


def parse_linkedin_csv(csv_path: str) -> list[RawPost]:
    """Parse an already-extracted LinkedIn CSV file."""
    try:
        content = Path(csv_path).read_text(encoding="utf-8", errors="replace")
        return _parse_csv_content(content)
    except Exception as e:
        print(f"  [linkedin] failed to read {csv_path}: {e}")
        return []
