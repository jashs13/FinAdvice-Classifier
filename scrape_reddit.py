"""
Scrapes Reddit posts and comments using Selenium + in-browser JS fetch.
Run: python3 scrape_reddit.py
Requires: pip install selenium
"""

import csv
import time
import json
from datetime import datetime
import undetected_chromedriver as uc

OUT_FILE = "raw_data.csv"
FIELDNAMES = ["id", "subreddit", "type", "post_title", "text",
              "author", "upvotes", "num_comments", "url", "collected_at", "label"]

SUBREDDITS = [
    ("personalfinance", 200),
    ("investing",       100),
    ("wallstreetbets",  100),
]


def make_driver():
    opts = uc.ChromeOptions()
    driver = uc.Chrome(options=opts, version_main=149)
    return driver


def js_fetch(driver, url):
    """Use browser's own JS fetch so session cookies are included automatically."""
    script = f"""
    const response = await fetch("{url}", {{
        headers: {{ "Accept": "application/json" }}
    }});
    return await response.text();
    """
    result = driver.execute_async_script(f"""
    var callback = arguments[arguments.length - 1];
    fetch("{url}", {{ headers: {{ "Accept": "application/json" }} }})
        .then(r => r.text())
        .then(t => callback(t))
        .catch(e => callback("ERROR: " + e));
    """)
    if result.startswith("ERROR"):
        raise Exception(result)
    return json.loads(result)


def scrape_subreddit(driver, subreddit, target):
    # First navigate to subreddit so cookies are set
    print(f"  Opening r/{subreddit}...")
    driver.get(f"https://www.reddit.com/r/{subreddit}/")
    time.sleep(4)

    all_posts = []
    seen_ids  = set()

    for sort, tf in [("hot", None), ("top", "month"), ("top", "week")]:
        after = None
        for page in range(3):
            url = f"https://www.reddit.com/r/{subreddit}/{sort}.json?limit=100&raw_json=1"
            if after:
                url += f"&after={after}"
            if tf:
                url += f"&t={tf}"

            print(f"  [{subreddit}] {sort} {tf or ''} page {page+1}...")
            try:
                data = js_fetch(driver, url)
            except Exception as e:
                print(f"    Error: {e}")
                break

            children = data["data"]["children"]
            for p in children:
                d = p["data"]
                pid = d["id"]
                text = d.get("selftext", "").strip()
                if pid in seen_ids or len(text) < 100 or d.get("num_comments", 0) < 10:
                    continue
                seen_ids.add(pid)
                all_posts.append({
                    "id":           pid,
                    "subreddit":    subreddit,
                    "type":         "post",
                    "post_title":   d["title"],
                    "text":         text,
                    "author":       d.get("author", ""),
                    "upvotes":      d.get("score", 0),
                    "num_comments": d.get("num_comments", 0),
                    "url":          "https://reddit.com" + d.get("permalink", ""),
                    "collected_at": datetime.utcnow().isoformat(),
                    "label":        ""
                })

            after = data["data"].get("after")
            if not after:
                break
            time.sleep(2)

        if len(all_posts) >= target:
            break

    print(f"  [{subreddit}] Posts collected: {len(all_posts)}")

    # Fetch comments from top posts
    top_posts    = sorted(all_posts, key=lambda x: x["upvotes"], reverse=True)[:40]
    all_comments = []

    for i, post_row in enumerate(top_posts):
        if len(all_posts) + len(all_comments) >= target:
            break
        url = f"https://www.reddit.com/r/{subreddit}/comments/{post_row['id']}.json?limit=25&sort=top&raw_json=1"
        print(f"  [{subreddit}] Comments {i+1}/{len(top_posts)}: {post_row['post_title'][:50]}...")
        try:
            driver.get(url)
            time.sleep(2)
            try:
                pre = driver.find_element("tag name", "pre")
                data = json.loads(pre.text)
            except Exception:
                body_text = driver.find_element("tag name", "body").text
                data = json.loads(body_text)
            for c in data[1]["data"]["children"]:
                if c["kind"] != "t1":
                    continue
                cd = c["data"]
                body = cd.get("body", "").strip()
                if len(body) < 100 or cd.get("score", 0) < 10:
                    continue
                all_comments.append({
                    "id":           cd["id"],
                    "subreddit":    subreddit,
                    "type":         "comment",
                    "post_title":   post_row["post_title"],
                    "text":         body,
                    "author":       cd.get("author", ""),
                    "upvotes":      cd.get("score", 0),
                    "num_comments": "",
                    "url":          "https://reddit.com" + cd.get("permalink", ""),
                    "collected_at": datetime.utcnow().isoformat(),
                    "label":        ""
                })
        except Exception as e:
            print(f"    Error: {e}")
        time.sleep(2)

    print(f"  [{subreddit}] Comments collected: {len(all_comments)}")
    return all_posts + all_comments


def main():
    driver = make_driver()

    # Open Reddit first so you can log in if needed
    print("Opening Reddit... please make sure you're logged in.")
    driver.get("https://www.reddit.com")
    time.sleep(5)  # Wait for page to load; log in manually if prompted

    all_data = []
    try:
        for subreddit, target in SUBREDDITS:
            print(f"\nScraping r/{subreddit} (target: {target})...")
            records = scrape_subreddit(driver, subreddit, target)
            all_data.extend(records)
            print(f"  r/{subreddit} total: {len(records)}")
            time.sleep(3)
    finally:
        driver.quit()

    print(f"\nGrand total: {len(all_data)} records")

    with open(OUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(all_data)

    print(f"Saved to {OUT_FILE}")


if __name__ == "__main__":
    main()
