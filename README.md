# BigQuery Release Notes & Tweet Broadcaster 🚀

A Python Flask and vanilla JavaScript web application that fetches live Google Cloud BigQuery release notes from the official Atom feed (`https://docs.cloud.google.com/feeds/bigquery-release-notes.xml`), renders them in a clean dashboard, and enables sharing/tweeting individual or batch updates directly to X (Twitter).

---

## Features

- **Live Atom Feed Ingestion**: Fetches and parses official BigQuery release notes into categorized update cards (`Feature`, `Change`, `Announcement`, `Deprecated`, `Issue`, `Security`).
- **One-Click Refresh with Spinner**: Asynchronously refreshes the feed without full page reload.
- **Select & Tweet Updates**:
  - Individual "Tweet" action on every update card.
  - Multi-select batch mode to combine multiple updates into a single tweet.
  - Interactive Tweet Composer modal with real-time character counter (280 limit indicator) and multiple formatting styles (*Catchy*, *Concise*, *Technical*).
  - Direct integration with Twitter/X web intent URL (`https://twitter.com/intent/tweet`).
- **Interactive Search & Filtering**: Instant search and category filter pills with live counts.
- **Modern Vanilla UI**: Pure CSS & Vanilla JS (no heavy frameworks), dark/light theme toggle, Google Cloud design palette, responsive on mobile/desktop.

---

## Quick Start

### 1. Set Up Virtual Environment

```bash
cd /Users/tothaianh/tothaianh-event-talks-app
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Application

```bash
python app.py
```

Then open your browser at: **`http://127.0.0.1:5001`**

---

## File Structure

```
├── app.py                     # Flask backend (feed ingestion, parsing & REST API)
├── templates/
│   └── index.html             # Vanilla HTML5 semantic structure
├── static/
│   ├── css/
│   │   └── style.css          # Vanilla CSS (responsive, dark/light mode, custom spinner)
│   └── js/
│       └── app.js             # Vanilla JS (feed fetching, modal composer, Twitter intent)
├── requirements.txt           # Python dependencies
└── .gitignore                 # Configured git ignore patterns
```
