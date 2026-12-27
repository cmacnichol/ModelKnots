"""A browser for the web app, as far as a test needs one. It fills in and sends the forms that are
on a page, so a form that lacks something fails a test."""

import re
import time
from dataclasses import dataclass, field
from html.parser import HTMLParser
from urllib.parse import unquote

import httpx

NEVER_CLOSED = {"meta", "link", "input", "path", "circle", "polyline", "option", "br", "rect"}
"""Or not always."""


@dataclass
class Form:
    action: str
    method: str
    values: list[tuple[str, str]] = field(default_factory=list)
    """What it would send as it is."""
    offers: list[tuple[str, str]] = field(default_factory=list)
    """What one can tick or choose."""
    buttons: dict[str, tuple[str, str] | None] = field(default_factory=dict)
    """What each sends besides, by the text on it."""
    disabled: set[str] = field(default_factory=set)
    fields: set[str] = field(default_factory=set)
    takes_files: bool = False


class Page(HTMLParser):
    def __init__(self, answer: httpx.Response) -> None:
        super().__init__()
        self.code = answer.status_code
        self.path = unquote(answer.request.url.raw_path.decode())
        self.html = answer.text
        self.links: dict[str, str] = {}
        """Where each leads, by its text."""
        self.forms: list[Form] = []
        self.tips: list[str] = []
        self._words: list[str] = []
        self._open: list[tuple[str, dict[str, str | None], int]] = []
        self._select = ""
        self.feed(answer.text)
        self.text = " ".join(" ".join(self._words).split())

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if "data-tip" in attrs:
            self.tips.append(attrs["data-tip"])
        if tag == "form":
            self.forms.append(Form(attrs.get("action", self.path.partition("?")[0]),
                                   attrs.get("method", "get")))
            self.forms[-1].takes_files = attrs.get("enctype") == "multipart/form-data"
        elif tag in ("input", "select", "textarea") and "name" in attrs and "form" not in attrs:
            # One that names a form belongs to that and not to the one around it.
            self._field(tag, attrs)
        elif tag == "option" and self._select and "disabled" not in attrs:
            form = self.forms[-1]
            offer = (self._select, attrs["value"])
            form.offers.append(offer)
            # A browser sends the first of them when none is selected.
            is_first = self._select not in dict(form.values)
            if is_first or "selected" in attrs:
                form.values = [each for each in form.values if each[0] != self._select] + [offer]
        if tag not in NEVER_CLOSED:
            self._open.append((tag, attrs, len(self._words)))

    def handle_startendtag(self, tag, attributes):
        self.handle_starttag(tag, attributes)
        self.handle_endtag(tag)

    def _field(self, tag, attrs):
        form = self.forms[-1]
        form.fields.add(attrs["name"])
        kind = attrs.get("type", "text")
        if tag == "select":
            self._select = attrs["name"]
        elif kind in ("checkbox", "radio"):
            form.offers.append((attrs["name"], attrs["value"]))
            if "checked" in attrs:
                form.values.append((attrs["name"], attrs["value"]))
        elif kind != "file":
            form.values.append((attrs["name"], attrs.get("value") or ""))

    def handle_endtag(self, tag):
        if tag in NEVER_CLOSED:
            return
        started, attrs, at = self._open.pop()
        assert started == tag, f"<{started}> ends with </{tag}>"
        text = " ".join(" ".join(self._words[at:]).split())
        if tag == "textarea" and "name" in attrs:
            values = self.forms[-1].values
            values[values.index((attrs["name"], ""))] = (attrs["name"], "".join(self._words[at:]))
        if tag == "a":
            self.links[text] = attrs["href"]
        elif tag == "select":
            self._select = ""
        elif tag == "button" and attrs.get("type") != "button" and "form" not in attrs:
            form = self.forms[-1]
            sends = (attrs["name"], attrs["value"]) if "name" in attrs else None
            form.buttons[text] = sends
            if "disabled" in attrs:
                form.disabled.add(text)

    def handle_data(self, data):
        if not self._open or self._open[-1][0] not in ("script", "style"):
            self._words.append(data)

    @property
    def rows(self) -> list[str]:
        """What the rows of its one list say."""
        [found] = re.findall(r'<ul class="rows">(.*?)</ul>', self.html, re.DOTALL)
        return [
            " ".join(re.sub(r"<[^>]+>", " ", row).split())
            for row in re.findall(r"<li>(.*?)</li>", found, re.DOTALL)
        ]

    def form(self, button: str) -> Form:
        [found] = [form for form in self.forms if button in form.buttons]
        return found


class Browser:
    def __init__(self, address: str) -> None:
        self.address = address
        self.client = httpx.Client(base_url=address, follow_redirects=True, timeout=30)

    def get(self, path: str) -> Page:
        return Page(self.client.get(path))

    def post(self, path: str, values, **more) -> Page:
        """A form, sent from a page of the web app."""
        kept: dict[str, list[str]] = {}
        for name, value in values:
            kept.setdefault(name, []).append(value)
        sent = self.client.post(path, data=kept, headers={"Origin": self.address}, **more)
        return Page(sent)

    def press(self, page: Page, button: str, file: tuple[str, bytes] | None = None, **filled):
        """The page after it. `filled` is what the user has put into the fields, with a list for
        what can be ticked more than once."""
        form = page.form(button)
        assert button not in form.disabled, f"{button} cannot be pressed"
        values = [each for each in form.values if each[0] not in filled]
        for name, new in filled.items():
            assert name in form.fields, f"the form has no {name}"
            offered = [value for each, value in form.offers if each == name]
            for value in new if isinstance(new, list) else [new]:
                assert not offered or value in offered, f"{value} is none of {offered}"
                values.append((name, value))
        if sends := form.buttons[button]:
            values.append(sends)
        if form.method == "get":
            return Page(self.client.get(form.action, params=values))
        files = {"file": file or ("", b"")} if form.takes_files else None
        return self.post(form.action, values, files=files)

    def compare(self, first: str, second: str) -> Page:
        form = self.get("/compare").form("Compare")
        assert [name for name, _ in form.values] == ["with", "with"]
        return Page(self.client.get(form.action, params=[("with", first), ("with", second)]))

    def wait_for(self, text: str, seconds: float = 60) -> Page:
        """The page with what is going on, once it says this."""
        end = time.monotonic() + seconds
        while text not in (page := self.get("/live")).text:
            assert time.monotonic() < end, page.text
            time.sleep(0.05)
        return page

    def close(self) -> None:
        self.client.close()
