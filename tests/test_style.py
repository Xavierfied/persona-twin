import sys
import os
sys.stdout.reconfigure(encoding="utf-8")

from ingestion.pipeline import save_ingested
from ingestion.models import RawPost
from style.extractor import extract_style, refresh_style_profile
from style.prompt_builder import build_style_block

test_posts = [
    RawPost("yooo just deployed the PPE detector, YOLOv8 goes crazy",
            "twitter", "", "tweet", {}),
    RawPost("tbh fine-tuning whisper was harder than i thought lol",
            "twitter", "", "tweet", {}),
    RawPost("clip embeddings handle this case way better than pure yolo ngl",
            "twitter", "", "tweet", {}),
    RawPost("been heads down on the BPO QA pipeline, LoRA makes it actually feasible",
            "linkedin", "", "post", {}),
    RawPost("just pushed the f1 livery detector, took forever but its actually working",
            "linkedin", "", "post", {}),
]
save_ingested(test_posts)

profile = refresh_style_profile()
print("Style profile:")
print(f"  avg length:       {profile['metrics']['avg_message_length_words']} words")
print(f"  informal markers: {profile['informal_markers']}")
print(f"  descriptors:      {profile['descriptors']}")

block = build_style_block()
print("\nStyle block injected into prompt:")
print(block)

assert "write" in block.lower() or "voice" in block.lower(), \
    f"expected 'write' or 'voice' in block, got: {block[:200]}"
print("\n[OK] style block generated successfully")
