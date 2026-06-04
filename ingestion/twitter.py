import json
import re
import zipfile
from pathlib import Path

from ingestion.models import RawPost


def _parse_tweets_data(data: list) -> list[RawPost]:
    posts = []
    for entry in data:
        try:
            tweet = entry.get("tweet", entry)
            text = tweet.get("full_text", "").strip()

            if not text:
                continue
            if text.startswith("RT "):
                continue
            if text.startswith("@"):
                continue

            post_type = "reply" if tweet.get("in_reply_to_user_id") else "tweet"
            posts.append(RawPost(
                text=text,
                source="twitter",
                timestamp=tweet.get("created_at", ""),
                post_type=post_type,
                metadata={
                    "id": tweet.get("id_str", ""),
                    "favorite_count": tweet.get("favorite_count", 0),
                    "retweet_count": tweet.get("retweet_count", 0),
                },
            ))
        except Exception as e:
            print(f"  [twitter] skipping malformed entry: {e}")
    return posts


def _load_tweets_js(content: str) -> list:
    content = content.strip()
    # Strip the JS variable assignment prefix
    content = re.sub(r"^window\.YTD\.tweets\.\w+\s*=\s*", "", content)
    return json.loads(content)


def parse_twitter_archive(zip_path: str) -> list[RawPost]:
    """Parse a Twitter/X archive .zip file."""
    try:
        with zipfile.ZipFile(zip_path) as z:
            tweet_files = [n for n in z.namelist() if "tweets" in n and n.endswith(".js")]
            if not tweet_files:
                tweet_files = [n for n in z.namelist() if "tweets" in n]
            if not tweet_files:
                print("  [twitter] no tweets file found in archive")
                return []

            posts = []
            for name in tweet_files:
                try:
                    content = z.read(name).decode("utf-8")
                    data = _load_tweets_js(content)
                    posts.extend(_parse_tweets_data(data))
                except Exception as e:
                    print(f"  [twitter] failed to parse {name}: {e}")
            return posts
    except Exception as e:
        print(f"  [twitter] failed to open archive {zip_path}: {e}")
        return []


def parse_twitter_json(json_path: str) -> list[RawPost]:
    """Parse an already-extracted tweets .js or .json file."""
    try:
        content = Path(json_path).read_text(encoding="utf-8")
        try:
            data = _load_tweets_js(content)
        except json.JSONDecodeError:
            data = json.loads(content)
        return _parse_tweets_data(data)
    except Exception as e:
        print(f"  [twitter] failed to parse {json_path}: {e}")
        return []
