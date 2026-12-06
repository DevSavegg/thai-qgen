/* Runs before the first paint (loaded synchronously in <head>): applies a remembered light or
   dark choice so the page never flashes the other scheme. Auto leaves data-theme unset and the
   CSS media query picks the tokens. External file, so the Content-Security-Policy needs no
   script hash. */
(function (root) {
  "use strict";
  root.className = root.className.replace("no-js", "js");
  try {
    var choice = window.localStorage.getItem("qgen-theme");
    if (choice === "light" || choice === "dark") { root.setAttribute("data-theme", choice); }
  } catch { /* storage blocked: Auto */ }
})(document.documentElement);
