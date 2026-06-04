import re
from pathlib import Path

from ingestion.models import RawPost

_WHATSAPP_PATTERN = re.compile(
    r"(\d+/\d+/\d+,\s*\d+:\d+\s*[AP]M)\s*-\s*(.+?):\s*(.+)"
)


def parse_text_file(file_path: str) -> list[RawPost]:
    """Split a plain text file on double newlines; each paragraph = one RawPost."""
    posts = []
    try:
        content = Path(file_path).read_text(encoding="utf-8", errors="replace")
        paragraphs = re.split(r"\n{2,}", content)
        for para in paragraphs:
            text = para.strip()
            if text:
                posts.append(RawPost(
                    text=text,
                    source="text",
                    timestamp="",
                    post_type="note",
                    metadata={},
                ))
    except Exception as e:
        print(f"  [text] failed to read {file_path}: {e}")
    return posts


def parse_whatsapp_export(file_path: str, owner_name: str = "Abdul Momin") -> list[RawPost]:
    """Parse a WhatsApp chat export; only keep messages sent by owner_name."""
    posts = []
    try:
        content = Path(file_path).read_text(encoding="utf-8", errors="replace")
        for i, line in enumerate(content.splitlines()):
            line = line.strip()
            if not line:
                continue
            match = _WHATSAPP_PATTERN.match(line)
            if not match:
                continue
            try:
                timestamp, sender, text = match.group(1), match.group(2).strip(), match.group(3).strip()
                if sender.lower() != owner_name.lower():
                    continue
                if text in ("<Media omitted>", "This message was deleted"):
                    continue
                posts.append(RawPost(
                    text=text,
                    source="whatsapp",
                    timestamp=timestamp,
                    post_type="message",
                    metadata={"sender": sender},
                ))
            except Exception as e:
                print(f"  [whatsapp] skipping line {i}: {e}")
    except Exception as e:
        print(f"  [whatsapp] failed to read {file_path}: {e}")
    return posts
