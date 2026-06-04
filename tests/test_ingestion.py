import os
import tempfile

from ingestion.pipeline import detect_and_parse, get_ingestion_stats

# --- plain text ---
with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
    f.write("yooo just deployed the PPE detector\n\n")
    f.write("fine-tuning whisper was harder than i thought tbh\n\n")
    f.write("clip embeddings handle this way better than yolo for this case")
    tmp = f.name

posts = detect_and_parse(tmp)
os.unlink(tmp)

assert len(posts) == 3, f"expected 3 posts, got {len(posts)}"
assert posts[0].source == "text", f"expected source='text', got {posts[0].source!r}"
assert "PPE" in posts[0].text, f"expected 'PPE' in first post, got {posts[0].text!r}"
print(f"[OK] parsed {len(posts)} posts from text file")
print(f"Stats: {get_ingestion_stats()}")

# --- whatsapp ---
wa_content = (
    "12/31/23, 11:45 PM - Abdul Momin: just pushed the new model to prod\n"
    "12/31/23, 11:46 PM - someone else: nice!\n"
    "12/31/23, 11:47 PM - Abdul Momin: latency dropped 40ms too\n"
)
with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
    f.write(wa_content)
    tmp_wa = f.name

wa_posts = detect_and_parse(tmp_wa)
os.unlink(tmp_wa)

assert len(wa_posts) == 2, f"expected 2 whatsapp posts, got {len(wa_posts)}"
assert wa_posts[0].source == "whatsapp"
assert "prod" in wa_posts[0].text
print(f"[OK] parsed {len(wa_posts)} posts from whatsapp export")

print("\nAll tests passed.")
