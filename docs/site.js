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
    var el = document.getElementById("stars");
    if (!el || !window.fetch) return;
    fetch("https://api.github.com/repos/ZW471/ml-with-rattle").then(function (r) { return r.ok ? r.json() : null; }).then(function (d) {
      if (!d || typeof d.stargazers_count !== "number") return;
      var n = d.stargazers_count;
      el.textContent = "\u2605 " + (n >= 1000 ? (n / 1000).toFixed(1).replace(/\.0$/, "") + "k" : n);
    }).catch(function () {});
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", function () { addCopyButtons(); fillStars(); });
  else { addCopyButtons(); fillStars(); }
})();
