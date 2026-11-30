"""Build the installable web app (PWA) for GitHub Pages into docs/.

app/index.html is the page source (also published as a private claude.ai
artifact, which wraps it in a document skeleton). This script wraps it into
a full HTML document with the web-app manifest, home-screen icons and a
service worker, and copies the data files.

Updates: the service worker fetches the page and data network-first, so an
installed app shows the newest forecast whenever it is online (no reinstall);
the last copy is kept for offline use. Bump nothing by hand: the cache name
includes a build stamp.

usage: python -m scripts.build_site      (then commit docs/ and push)
Icons: node scripts/render_icons.js  (needs Playwright; writes docs/icons/)
"""
import json
import shutil
import time

from f1model.db import ROOT

SRC = ROOT / "app"
OUT = ROOT / "docs"
NAME = "Paddock Predictor"


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "data").mkdir(exist_ok=True)
    src = (SRC / "index.html").read_text()
    cut = src.index("</style>") + len("</style>")
    head, body = src[:cut], src[cut:]
    stamp = time.strftime("%Y%m%d%H%M%S")
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#151112">
<meta name="description" content="Race forecasts, driver cards and seat swaps from a lap-by-lap race model.">
<link rel="manifest" href="manifest.webmanifest">
<link rel="icon" href="icons/icon-192.png">
<link rel="apple-touch-icon" href="icons/apple-touch-icon.png">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="Paddock">
{head}
<style>:root{{padding:env(safe-area-inset-top,0px) 0 env(safe-area-inset-bottom,0px)}}</style>
</head>
<body>
{body}
<script>
if ("serviceWorker" in navigator) addEventListener("load", () => navigator.serviceWorker.register("sw.js").catch(() => {{}}));
</script>
</body>
</html>
"""
    (OUT / "index.html").write_text(page)
    for f in (SRC / "data").glob("*.json"):
        shutil.copy(f, OUT / "data" / f.name)
    manifest = {
        "name": NAME, "short_name": "Paddock", "start_url": "./", "scope": "./",
        "display": "standalone", "background_color": "#151112", "theme_color": "#151112",
        "description": "Race forecasts, driver cards and seat swaps from a lap-by-lap race model.",
        "icons": [{"src": "icons/icon-192.png", "sizes": "192x192", "type": "image/png"},
                  {"src": "icons/icon-512.png", "sizes": "512x512", "type": "image/png"},
                  {"src": "icons/icon-maskable-512.png", "sizes": "512x512", "type": "image/png",
                   "purpose": "maskable"}]}
    (OUT / "manifest.webmanifest").write_text(json.dumps(manifest, indent=1))
    files = ["./", "index.html", "manifest.webmanifest"] + \
        [f"data/{f.name}" for f in sorted((OUT / "data").glob("*.json"))]
    (OUT / "sw.js").write_text(f"""// Network-first: always try the newest page and data, fall back to the last copy offline.
const CACHE = "paddock-{stamp}";
const FILES = {json.dumps(files)};
self.addEventListener("install", e => {{ e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES)).then(() => self.skipWaiting())); }});
self.addEventListener("activate", e => {{ e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim())); }});
self.addEventListener("fetch", e => {{
  if (e.request.method !== "GET" || new URL(e.request.url).origin !== location.origin) return;
  e.respondWith(fetch(e.request).then(r => {{ const copy = r.clone(); caches.open(CACHE).then(c => c.put(e.request, copy)); return r; }})
    .catch(() => caches.match(e.request).then(r => r || caches.match("index.html"))));
}});
""")
    (OUT / ".nojekyll").write_text("")
    print(f"built docs/ ({len(files)} cached files, stamp {stamp})")


if __name__ == "__main__":
    main()
