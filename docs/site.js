// ml-with-rattle site: a copy button on every code block, and the star count on the GitHub button.
(function () {
  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(text);
    return new Promise(function (resolve, reject) {
      var area = document.createElement("textarea");
      area.value = text; area.setAttribute("readonly", ""); area.style.position = "fixed"; area.style.top = "-1000px";
      document.body.appendChild(area); area.select();
      try { document.execCommand("copy") ? resolve() : reject(); } catch (e) { reject(e); }
      document.body.removeChild(area);
    });
  }
  function addCopyButtons() {
    document.querySelectorAll("pre").forEach(function (pre) {
      if (pre.parentNode.classList && pre.parentNode.classList.contains("codeblock")) return;
      var wrap = document.createElement("div");
      wrap.className = "codeblock";
      pre.parentNode.insertBefore(wrap, pre);
      wrap.appendChild(pre);
      var button = document.createElement("button");
      button.type = "button"; button.className = "copy"; button.textContent = "Copy";
      button.setAttribute("aria-label", "Copy this code to the clipboard");
      button.addEventListener("click", function () {
        var code = pre.querySelector("code") || pre;
        copyText(code.innerText.replace(/\n$/, "")).then(function () {
          button.textContent = "Copied"; button.classList.add("done");
          setTimeout(function () { button.textContent = "Copy"; button.classList.remove("done"); }, 1600);
        }, function () { button.textContent = "Select and copy"; });
      });
      wrap.appendChild(button);
    });
  }
  function fillStars() {
    var els = document.querySelectorAll(".stars");
    if (!els.length || !window.fetch) return;
    fetch("https://api.github.com/repos/ZW471/ml-with-rattle").then(function (r) { return r.ok ? r.json() : null; }).then(function (d) {
      if (!d || typeof d.stargazers_count !== "number") return;
      var n = d.stargazers_count;
      var text = "\u2605 " + (n >= 1000 ? (n / 1000).toFixed(1).replace(/\.0$/, "") + "k" : n);
      els.forEach(function (el) { el.textContent = text; });
    }).catch(function () {});
  }
  // The menus open on hover and focus through CSS; a tap or click toggles them for touch screens.
  function menus() {
    var all = document.querySelectorAll(".menu");
    all.forEach(function (menu) {
      var button = menu.querySelector(".menu-button");
      button.addEventListener("click", function (event) {
        event.stopPropagation();
        var open = menu.classList.toggle("open");
        all.forEach(function (other) { if (other !== menu) { other.classList.remove("open"); other.querySelector(".menu-button").setAttribute("aria-expanded", "false"); } });
        button.setAttribute("aria-expanded", open ? "true" : "false");
      });
    });
    document.addEventListener("click", function () { all.forEach(function (menu) { menu.classList.remove("open"); menu.querySelector(".menu-button").setAttribute("aria-expanded", "false"); }); });
    document.addEventListener("keydown", function (event) { if (event.key === "Escape") all.forEach(function (menu) { menu.classList.remove("open"); }); });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", function () { addCopyButtons(); fillStars(); menus(); });
  else { addCopyButtons(); fillStars(); menus(); }
})();
