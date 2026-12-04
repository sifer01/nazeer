"""Release check against a running Nazeer that holds the demo cases: python scripts/smoke.py http://127.0.0.1:8000

Standard library only. Exits with an error at the first check that fails.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")


def call(path: str, body: dict | None = None) -> tuple[int, str]:
    data = json.dumps(body).encode() if body else None
    request = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def check(name: str, passed: bool) -> None:
    print(("ok   " if passed else "FAIL ") + name, flush=True)
    if not passed:
        sys.exit(1)


def wait_for(path: str, ready, seconds: int = 180) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if ready(*call(path)):
                return True
        except OSError:
            pass
        time.sleep(2)
    return False


search = "/search?" + urllib.parse.urlencode({"q": "retired partner tax", "jurisdiction": "demo"})
check("database is ready", wait_for("/ready", lambda status, _: status == 200))
check("demo cases are loaded", wait_for(search, lambda status, text: status == 200 and json.loads(text)["hits"] != []))
check("search finds the right case", json.loads(call(search)[1])["hits"][0]["id"] == "SYN 2016 107")
for mode in ("lexical", "vector", "reranked"):
    check(f"{mode} search answers", call(f"{search}&mode={mode}")[0] == 200)
status, text = call(
    "/answers", {"question": "Is a retired partner liable for tax earned after retirement?", "jurisdiction": "demo"}
)
check("answers with a quote", status == 200 and json.loads(text)["claims"] != [])
status, text = call("/answers", {"question": "What is the best recipe for lentil soup?", "jurisdiction": "demo"})
check("refuses what it cannot answer", status == 200 and json.loads(text)["answered"] is False)
check("rejects bad input", call("/search?q=ab")[0] == 422)
check("serves the page", "<title>Nazeer</title>" in call("/")[1])
status, text = call("/metrics")
check("exports metrics", status == 200 and "nazeer_http_requests_total" in text and "retired" not in text)
