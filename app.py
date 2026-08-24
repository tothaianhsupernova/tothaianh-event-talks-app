import html
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from bs4 import BeautifulSoup
from flask import Flask, jsonify, render_template, request
import requests

app = Flask(__name__)

FEED_URL = "https://docs.cloud.google.com/feeds/bigquery-release-notes.xml"
CATEGORY_EMOJIS = {
    "Feature": "🚀",
    "Change": "🔄",
    "Announcement": "📢",
    "Deprecated": "⚠️",
    "Issue": "🛠️",
    "Security": "🔒",
    "General": "📌"
}

def clean_text_for_tweet(soup_or_text, max_len=180):
    """Generate a clean single-paragraph summary for tweet composition."""
    if hasattr(soup_or_text, "get_text"):
        raw_text = soup_or_text.get_text(separator=" ", strip=True)
    else:
        raw_text = str(soup_or_text)
    
    # Clean up whitespace
    cleaned = re.sub(r"\s+", " ", raw_text).strip()
    if len(cleaned) > max_len:
        # Cut at word boundary
        cutoff = cleaned[:max_len].rsplit(" ", 1)[0]
        return cutoff + "..."
    return cleaned

def parse_release_feed():
    """Fetch and parse the BigQuery Atom feed into structured JSON."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko)"
    }
    response = requests.get(FEED_URL, headers=headers, timeout=12)
    response.raise_for_status()

    root = ET.fromstring(response.content)
    ns = {"atom": "http://www.w3.org/2005/Atom"}

    feed_title = root.findtext("atom:title", default="BigQuery - Release notes", namespaces=ns)
    feed_updated = root.findtext("atom:updated", default="", namespaces=ns)
    
    entries_list = []
    total_updates_count = 0

    for entry_idx, entry in enumerate(root.findall("atom:entry", ns)):
        date_title = entry.findtext("atom:title", default="Release Note", namespaces=ns)
        entry_updated = entry.findtext("atom:updated", default="", namespaces=ns)
        entry_id = entry.findtext("atom:id", default=f"entry-{entry_idx}", namespaces=ns)
        
        link_elem = entry.find("atom:link", ns)
        entry_link = link_elem.attrib.get("href", "https://docs.cloud.google.com/bigquery/docs/release-notes") if link_elem is not None else "https://docs.cloud.google.com/bigquery/docs/release-notes"
        
        content_elem = entry.find("atom:content", ns)
        raw_html = content_elem.text if content_elem is not None else ""
        
        # Parse HTML into sub-sections by <h3> tags
        soup = BeautifulSoup(raw_html, "html.parser")
        items = []
        current_cat = "Feature"
        current_tags = []

        for child in soup.children:
            if child.name == "h3":
                if current_tags:
                    sub_soup = BeautifulSoup("".join(str(c) for c in current_tags), "html.parser")
                    summary = clean_text_for_tweet(sub_soup)
                    item_id = f"{entry_idx}_{len(items)}"
                    items.append({
                        "item_id": item_id,
                        "category": current_cat,
                        "category_emoji": CATEGORY_EMOJIS.get(current_cat, "📌"),
                        "html_content": "".join(str(c) for c in current_tags),
                        "text_summary": summary,
                        "link": entry_link,
                        "date": date_title
                    })
                    current_tags = []
                current_cat = child.get_text().strip() or "Feature"
            elif child.name:
                current_tags.append(child)

        if current_tags:
            sub_soup = BeautifulSoup("".join(str(c) for c in current_tags), "html.parser")
            summary = clean_text_for_tweet(sub_soup)
            item_id = f"{entry_idx}_{len(items)}"
            items.append({
                "item_id": item_id,
                "category": current_cat,
                "category_emoji": CATEGORY_EMOJIS.get(current_cat, "📌"),
                "html_content": "".join(str(c) for c in current_tags),
                "text_summary": summary,
                "link": entry_link,
                "date": date_title
            })

        # If no <h3> tags were present, create a single item
        if not items and raw_html.strip():
            summary = clean_text_for_tweet(soup)
            items.append({
                "item_id": f"{entry_idx}_0",
                "category": "General",
                "category_emoji": "📌",
                "html_content": raw_html,
                "text_summary": summary,
                "link": entry_link,
                "date": date_title
            })

        total_updates_count += len(items)

        entries_list.append({
            "entry_index": entry_idx,
            "title": date_title,
            "updated": entry_updated,
            "link": entry_link,
            "id": entry_id,
            "items": items
        })

    return {
        "success": True,
        "feed_title": feed_title,
        "feed_updated": feed_updated,
        "total_dates": len(entries_list),
        "total_updates": total_updates_count,
        "fetched_at": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
        "entries": entries_list
    }

@app.route("/")
def index():
    """Render main application page."""
    return render_template("index.html")

@app.route("/api/feed")
def get_feed():
    """API endpoint to fetch fresh BigQuery release notes."""
    try:
        data = parse_release_feed()
        return jsonify(data)
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route("/api/health")
def health():
    return jsonify({"status": "healthy"})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=True)
