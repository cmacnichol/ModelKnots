// Every page works without this, except that it then has no tips, no search and no copying, and that
// "Browse models" has only the filters that style.css can do and closing it always keeps the picks.
"use strict";

const all = (what, within = document) => [...within.querySelectorAll(what)];

const theme = document.getElementById("theme");
if (theme) {
  theme.hidden = false;
  theme.addEventListener("click", () => {
    const root = document.documentElement;
    const isDark = root.dataset.theme
      ? root.dataset.theme === "dark"
      : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = isDark ? "light" : "dark";
    localStorage.setItem("theme", root.dataset.theme);
  });
}

// On a narrow screen, the page one is on may be outside the part of the bar that shows.
const here = document.querySelector(".bar nav [aria-current]");
if (here) here.parentElement.scrollLeft = here.offsetLeft - here.parentElement.offsetLeft - 16;

document.getElementById("provider")?.addEventListener("change", (event) => event.target.form.submit());

all("[data-back]").forEach((link) => link.addEventListener("click", (event) => {
  // What was filled in is still there on the page before.
  if (history.length > 1) {
    event.preventDefault();
    history.back();
  }
}));

const filter = document.getElementById("filter");
if (filter) {
  filter.hidden = false;
  filter.addEventListener("input", () => {
    const words = filter.value.toLowerCase().split(/\s+/);
    all("tbody tr").forEach((row) => {
      const text = row.textContent.toLowerCase();
      row.hidden = !words.every((word) => text.includes(word));
    });
  });
}

// All models to choose from. The page has a box for some of them as well, so the two go together.
const browse = document.getElementById("browse");
if (browse) {
  const opener = document.getElementById("open-browse");
  const boxes = all('[name="model"]', browse.closest("form"));
  const rows = all(".offer", browse).map((row) => ({
    row, names: row.dataset.names.toLowerCase(), facts: JSON.parse(row.dataset.facts),
  }));
  const search = document.getElementById("search");
  const matching = document.getElementById("matching");
  const list = document.getElementById("picked");
  let picked = [];

  const ticked = (some) => [...new Set(some.filter((box) => box.checked).map((box) => box.value))];
  const within = boxes.filter((box) => browse.contains(box));

  const show = () => {
    boxes.forEach((box) => { box.checked = picked.includes(box.value); });
    list.hidden = !picked.length;
    list.lastElementChild.replaceChildren(...picked.map((name) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "plain small";
      button.textContent = name;
      button.setAttribute("aria-label", `Remove ${name}`);
      button.addEventListener("click", () => {
        const at = picked.indexOf(name);
        picked = picked.filter((each) => each !== name);
        show();
        const left = list.lastElementChild.children;
        (left[Math.min(at, left.length - 1)] ?? opener).focus();
      });
      return button;
    }));
  };
  // Those that are picked still stay in their order.
  const pick = (names) => {
    picked = [...picked.filter((name) => names.includes(name)), ...names.filter((name) => !picked.includes(name))];
    show();
  };

  const narrow = () => {
    const words = search.value.toLowerCase().split(/\s+/);
    const chosen = (name) => browse.querySelector(`[name="${name}"]:checked`)?.value;
    const kind = chosen("show"), source = chosen("source");
    const facts = all("[data-fact]", browse).filter((select) => select.value);
    let count = 0;
    rows.forEach(({ row, names, facts: own }) => {
      row.hidden = !(
        words.every((word) => names.includes(word))
        && (!kind || row.dataset.show === kind) && (!source || row.dataset.source === source)
        && facts.every((select) => own[select.dataset.fact]?.includes(select.value))
      );
      count += !row.hidden;
    });
    if (rows.length) document.getElementById("no-match").hidden = count > 0;
    matching.textContent = `${count} of ${rows.length} match, ${ticked(within).length} picked`;
  };

  all("[data-script]", browse).forEach((each) => { each.hidden = false; });
  browse.addEventListener("input", narrow);
  document.getElementById("filters").addEventListener("reset", () => setTimeout(narrow));
  boxes.filter((box) => !browse.contains(box)).forEach((box) => box.addEventListener("change", () => {
    pick(box.checked ? [...picked, box.value] : picked.filter((name) => name !== box.value));
  }));

  opener.addEventListener("click", () => {
    browse.returnValue = "";
    show();
    narrow();
  });
  // Esc leaves no value, and so counts as Cancel.
  browse.addEventListener("close", () => {
    if (browse.returnValue === "done") pick(ticked(within));
    else show();
  });
  if (!("commandForElement" in HTMLButtonElement.prototype)) {
    opener.addEventListener("click", () => browse.showModal());
    all('[command="close"]', browse).forEach((button) => {
      button.addEventListener("click", () => browse.close(button.value));
    });
  }
  // A browser fills in again what was ticked before, when one comes back to the page.
  addEventListener("pageshow", () => pick(ticked(boxes)));
}

function copying(within) {
  all("[data-copy]", within).forEach((button) => {
    if (!navigator.clipboard) return; // Not without https, except on this computer.
    button.hidden = false;
    button.addEventListener("click", async () => {
      await navigator.clipboard.writeText(document.getElementById(button.dataset.copy).textContent);
      button.textContent = "Copied";
      setTimeout(() => { button.textContent = "Copy"; }, 1500);
    });
  });
}
copying(document);

// The tips of a chart
const tip = document.createElement("div");
tip.className = "tip";
tip.hidden = true;
document.body.append(tip);
all("[data-tip]").forEach((mark) => {
  mark.setAttribute("aria-label", mark.dataset.tip);
  const show = () => {
    tip.textContent = mark.dataset.tip;
    tip.hidden = false;
    const at = (mark.querySelector("circle, .cross") ?? mark).getBoundingClientRect();
    const own = tip.getBoundingClientRect();
    const left = Math.min(Math.max(8, at.left + at.width / 2 - own.width / 2), innerWidth - own.width - 8);
    const above = at.top - own.height - 10;
    tip.style.left = `${left + scrollX}px`;
    tip.style.top = `${(above < 8 ? at.bottom + 10 : above) + scrollY}px`;
  };
  const hide = () => { tip.hidden = true; };
  mark.addEventListener("pointerenter", show);
  mark.addEventListener("pointerleave", hide);
  mark.addEventListener("focus", show);
  mark.addEventListener("blur", hide);
});

// What is going on
const live = document.getElementById("live");
if (live) {
  const toTheEnd = () => {
    const output = document.getElementById("terminal");
    output.scrollTop = output.scrollHeight;
  };
  const text = (state) => state.lines.join("\n");
  const look = async () => {
    try {
      const answer = await fetch("/live.json");
      if (answer.status === 401) return location.reload();
      const state = await answer.json();
      const output = document.getElementById("terminal");
      const isAtTheEnd = output.scrollHeight - output.scrollTop - output.clientHeight < 40;
      if (output.textContent !== text(state)) output.textContent = text(state);
      if (isAtTheEnd) toTheEnd();
      // Other buttons belong to it then.
      if (state.phase !== live.dataset.phase) return location.reload();
    } catch {
      // The service may be starting again.
    }
    setTimeout(look, 1000);
  };
  toTheEnd();
  if (live.dataset.over === "0") look();
}
