// Before anything is drawn, so that the page does not change its colours in front of the user.
(() => {
  const chosen = localStorage.getItem("theme");
  if (chosen) document.documentElement.dataset.theme = chosen;
})();
