"""Guide bridge: lets the AI Builder Labs site walk a learner through this playground ("missions").

The site embeds the playground in an iframe and talks to it with postMessage. The bridge only accepts messages from
aibuilderlabs.in and localhost, and it can only do harmless things: open a tab, point at a control, and say whether
the text on screen matches what the step expects. It never reads password boxes (the API keys).

Messages the site sends: {aibl: "guide", action, ...}
  hello                          -> replies {aibl: "guide-ready", tabs: [...]}
  tab      {name}                -> opens the tab whose title contains name
  point    {target, tip}         -> scrolls to the control and outlines it (target: {label} | {button} | {text})
  clear                          -> removes the outline
  check    {id, spec}            -> replies {aibl: "guide-result", id, ok}
                                    spec: {tab?, text?: regex on the open tab, label?, value?: regex on its value, min?, max?}, or a list (all)
The bridge also reports what the learner does: {aibl: "guide-event", kind: "click"|"change"|"tab", name, label}.
"""

BRIDGE_JS = r"""
(function () {
  if (window.__aiblGuide) return; window.__aiblGuide = 1;
  var OK = /^(https:\/\/(www\.)?aibuilderlabs\.in|http:\/\/(localhost|127\.0\.0\.1)(:\d+)?)$/;
  var parent_ = null, box = null, tipEl = null, target = null;
  function norm(s) { return (s || '').replace(/\s+/g, ' ').trim().toLowerCase(); }
  function visible(el) { return el && el.offsetParent !== null; }
  function tabButtons() {
    return Array.prototype.slice.call(document.querySelectorAll('button[role="tab"], .overflow-dropdown button'));
  }
  function tabNames() { return tabButtons().map(function (b) { return b.textContent.trim(); }); }
  function panel() {
    var ps = Array.prototype.slice.call(document.querySelectorAll('[role="tabpanel"]')).filter(visible);
    return ps[ps.length - 1] || document.body;
  }
  function send(m) { if (parent_) parent_.src.postMessage(Object.assign({ aibl: '' }, m), parent_.origin); }
  function openTab(name) {
    var b = tabButtons().find(function (x) { return norm(x.textContent).indexOf(norm(name)) >= 0; });
    if (b) { b.click(); return true; }
    return false;
  }
  function blockOf(el) { return el.closest('.block, .form, button') || el; }
  function find(t) {
    if (!t) return null;
    var root = t.global ? document.body : panel();
    var want = norm(t.label || t.button || t.text);
    var els;
    if (t.button) {
      els = Array.prototype.slice.call(root.querySelectorAll('button')).filter(visible);
      return els.find(function (b) { return norm(b.textContent) === want; }) ||
             els.find(function (b) { return norm(b.textContent).indexOf(want) >= 0; }) || null;
    }
    if (t.label) {
      var pick = function (sel) {
        var c = Array.prototype.slice.call(root.querySelectorAll(sel)).filter(function (e) {
          return visible(e) && e.children.length <= 2; });
        return c.find(function (e) { return norm(e.textContent) === want; }) ||
               c.find(function (e) { return norm(e.textContent).indexOf(want) === 0; });
      };
      var hit = pick('[data-testid="block-info"]') || pick('label, .label-wrap, .label > p');
      return hit ? blockOf(hit) : null;
    }
    var w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT), n;
    while ((n = w.nextNode())) {
      if (norm(n.nodeValue).indexOf(want) >= 0 && visible(n.parentElement)) return blockOf(n.parentElement);
    }
    return null;
  }
  function place() {
    if (!box || !target) return;
    var r = target.getBoundingClientRect();
    box.style.left = (r.left + scrollX - 6) + 'px'; box.style.top = (r.top + scrollY - 6) + 'px';
    box.style.width = (r.width + 12) + 'px'; box.style.height = (r.height + 12) + 'px';
    if (tipEl) {
      var below = r.bottom + 64 < innerHeight;
      tipEl.style.left = Math.max(8, Math.min(r.left + scrollX, scrollX + innerWidth - 328)) + 'px';
      tipEl.style.top = (below ? r.bottom + scrollY + 12 : r.top + scrollY - 12 - tipEl.offsetHeight) + 'px';
    }
    requestAnimationFrame(place);
  }
  function clear() {
    if (box) box.remove(); if (tipEl) tipEl.remove(); box = tipEl = target = null;
  }
  function point(t, tip) {
    clear();
    var el = find(t); if (!el) return false;
    target = el;
    el.scrollIntoView({ block: 'center', behavior: 'smooth' });
    box = document.createElement('div'); box.className = 'aibl-guide-box'; document.body.appendChild(box);
    if (tip) { tipEl = document.createElement('div'); tipEl.className = 'aibl-guide-tip'; tipEl.textContent = tip;
               document.body.appendChild(tipEl); }
    place(); return true;
  }
  function valueOf(el) {
    var i = el.querySelector('input:not([type=password]):not([type=checkbox]):not([type=radio]), textarea');
    var vals = [];
    if (i) vals.push(i.value);
    el.querySelectorAll('input[type=checkbox]:checked, input[type=radio]:checked').forEach(function (c) {
      vals.push((c.closest('label') || c).textContent.trim()); });
    return vals.join(' | ');
  }
  function check(s) {
    if (Array.isArray(s)) return s.every(check);
    if (s.tab) {
      var on = document.querySelector('button[role="tab"][aria-selected="true"]');
      if (!on || norm(on.textContent).indexOf(norm(s.tab)) < 0) return false;
    }
    if (s.label || s.button) {
      var el = find(s); if (!el) return false;
      if (s.value && !new RegExp(s.value, 'i').test(valueOf(el))) return false;
      var num = parseFloat(valueOf(el));
      if (s.min !== undefined && !(num >= s.min)) return false;
      if (s.max !== undefined && !(num <= s.max)) return false;
      if (s.text && !new RegExp(s.text, 'i').test(el.innerText)) return false;
      return true;
    }
    if (s.text) return new RegExp(s.text, 'i').test(panel().innerText);
    return true;
  }
  window.__aiblGuide = { find: find, check: check, openTab: openTab, point: point, clear: clear };
  window.addEventListener('message', function (e) {
    var m = e.data;
    if (!m || m.aibl !== 'guide' || !OK.test(e.origin)) return;
    parent_ = { src: e.source, origin: e.origin };
    try {
      if (m.action === 'hello') send({ aibl: 'guide-ready', tabs: tabNames() });
      else if (m.action === 'tab') send({ aibl: 'guide-done', id: m.id, ok: openTab(m.name) });
      else if (m.action === 'point') send({ aibl: 'guide-done', id: m.id, ok: point(m.target, m.tip) });
      else if (m.action === 'clear') clear();
      else if (m.action === 'check') send({ aibl: 'guide-result', id: m.id, ok: check(m.spec || {}) });
    } catch (err) { send({ aibl: 'guide-result', id: m.id, ok: false, error: String(err) }); }
  });
  function labelNear(el) {
    var b = el.closest('.block'); if (!b) return '';
    var l = b.querySelector('[data-testid="block-info"], label span, .label-wrap');
    return l ? l.textContent.trim().slice(0, 120) : '';
  }
  document.addEventListener('click', function (e) {
    var b = e.target.closest && e.target.closest('button'); if (!b) return;
    var kind = b.getAttribute('role') === 'tab' ? 'tab' : 'click';
    send({ aibl: 'guide-event', kind: kind, name: b.textContent.trim().slice(0, 120), label: labelNear(b) });
  }, true);
  document.addEventListener('change', function (e) {
    if (e.target.type === 'password') return;
    send({ aibl: 'guide-event', kind: 'change', label: labelNear(e.target) });
  }, true);
})();
"""

CSS = """
.aibl-guide-box{position:absolute;z-index:9999;pointer-events:none;border:3px solid #f59e0b;border-radius:12px;
  box-shadow:0 0 0 4000px rgba(15,23,42,.18),0 0 18px rgba(245,158,11,.8);animation:aiblpulse 1.4s ease-in-out infinite}
.aibl-guide-tip{position:absolute;z-index:10000;max-width:320px;background:#111827;color:#fff;padding:8px 12px;
  border-radius:10px;font:600 14px/1.35 system-ui;box-shadow:0 6px 20px rgba(0,0,0,.25);pointer-events:none}
@keyframes aiblpulse{0%,100%{box-shadow:0 0 0 4000px rgba(15,23,42,.18),0 0 10px rgba(245,158,11,.6)}
  50%{box-shadow:0 0 0 4000px rgba(15,23,42,.18),0 0 26px rgba(245,158,11,1)}}
"""

HEAD = f"<style>{CSS}</style><script>{BRIDGE_JS}</script>"
