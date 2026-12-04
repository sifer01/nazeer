"""The search page in a real browser, with stand-in services so that no database or model is needed.

pip install -e ".[browser]" && playwright install chromium
Set NAZEER_BROWSER_CHANNEL=msedge (or chrome) to use an installed browser instead.
"""

import os
import socket
import threading
from datetime import date

import pytest
import uvicorn

from nazeer.api.app import answer_service, app, search_service
from nazeer.application.answer import Answer, Claim, Refusal
from nazeer.data.writers import WriterUnavailable
from nazeer.domain.jurisdictions import JURISDICTIONS
from nazeer.domain.models import SearchResult

playwright = pytest.importorskip("playwright.sync_api")
expect = playwright.expect
pytestmark = pytest.mark.browser

MARKUP = "<img src=x onerror=\"document.title='pwned'\">"
PASSAGE = f"The tenant stopped paying.\n\nA refusal must be proved by lawful tender. {MARKUP} " + "x" * 300
HIT = SearchResult("SYN 1", f"A v. B {MARKUP}", "Court", date(2020, 1, 31), "demo", "source", PASSAGE, 1.0)
QUOTE = "A refusal must be proved by lawful tender."


class Search:
    def __init__(self):
        self.calls = []

    def search(self, query, mode, limit, jurisdiction=None):
        self.calls.append((query, mode.value, jurisdiction))
        return [HIT]


class Answers:
    def answer(self, question, jurisdiction=None):
        if question.startswith("refuse"):
            return Answer(refusal=Refusal.WEAK_EVIDENCE)
        if question.startswith("broken"):
            raise WriterUnavailable("secret internal detail")
        text = f"Refusal needs proof. {MARKUP}" if question.startswith("written") else QUOTE
        return Answer((Claim(text, QUOTE, HIT),))


@pytest.fixture(scope="module")
def url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, lifespan="off", log_level="critical"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        thread.join(0.05)
        assert thread.is_alive(), "server did not start"
    yield f"http://127.0.0.1:{port}/"
    server.should_exit = True
    thread.join(5)


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        launched = p.chromium.launch(channel=os.environ.get("NAZEER_BROWSER_CHANNEL"))
        yield launched
        launched.close()


@pytest.fixture
def search():
    fake = Search()
    app.dependency_overrides[search_service] = lambda: fake
    app.dependency_overrides[answer_service] = Answers
    yield fake
    app.dependency_overrides.clear()


@pytest.fixture
def page(browser, url, search):
    context = browser.new_context()
    opened = context.new_page()
    errors = []
    opened.on("pageerror", lambda e: errors.append(str(e)))
    opened.goto(url)
    expect(opened.locator("#jurisdiction option")).to_have_count(len(JURISDICTIONS) + 1)  # plus "All"
    yield opened
    assert errors == []
    context.close()


def ask(page, question, button="Answer with citations"):
    page.get_by_label("Question or search terms").fill(question)
    page.get_by_role("button", name=button).click()


def test_search_sends_the_chosen_jurisdiction_and_ranking(page, search):
    page.get_by_label("Jurisdiction").select_option("pk")
    page.get_by_label("Ranking").select_option("lexical")
    ask(page, "land law", "Search")
    expect(page.locator("#status")).to_have_text("1 judgment")
    expect(page.locator("#results .meta")).to_contain_text("31 January 2020")
    assert search.calls == [("land law", "lexical", "pk")]


def test_enter_key_searches(page, search):
    page.get_by_label("Question or search terms").fill("land law")
    page.keyboard.press("Enter")
    expect(page.locator("#results article")).to_have_count(1)
    expect(page.locator("#answer")).to_be_empty()


def test_quotes_are_labelled_as_quotes_and_marked_in_their_passage(page):
    ask(page, "tenant refusal")
    expect(page.locator("#answer h2")).to_have_text("Closest quotes")
    page.locator("#answer summary").click()
    expect(page.locator("#answer mark")).to_have_text(QUOTE)


def test_written_claims_are_labelled_as_model_output(page):
    ask(page, "written claim")
    expect(page.locator("#answer h2")).to_have_text("Answer")
    expect(page.locator("#answer")).to_contain_text("Written by a language model")


def test_refusal_and_model_failure_are_explained(page):
    ask(page, "refuse this")
    expect(page.locator("#answer h2")).to_have_text("No answer")
    ask(page, "broken model")
    expect(page.locator("#status")).to_have_text("The answer model is unavailable. Search still works.")
    expect(page.locator("#results article")).to_have_count(1)
    expect(page.locator("body")).not_to_contain_text("secret internal detail")


def test_markup_in_judgments_and_claims_stays_text(page):
    ask(page, "written claim")
    expect(page.locator("#results h3")).to_contain_text("<img src=x")
    expect(page.locator("#answer li > p")).to_contain_text("<img src=x")
    expect(page.locator("main img")).to_have_count(0)
    expect(page).to_have_title("Nazeer")


def test_short_input_is_not_sent(page, search):
    ask(page, "ab", "Search")
    expect(page.locator("#results article")).to_have_count(0)
    assert search.calls == []


def test_narrow_screen_does_not_scroll_sideways(page):
    page.set_viewport_size({"width": 360, "height": 740})
    ask(page, "tenant refusal")
    expect(page.locator("#results article")).to_have_count(1)
    page.locator("#answer summary").click()  # the passage under a claim has to wrap too
    expect(page.locator("#answer mark")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
