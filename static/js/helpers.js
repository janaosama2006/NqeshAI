'use strict';
// دوال مساعدة وأيقونات
// text is always added as plain text, never as HTML
function el(tag, props = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith('on')) n.addEventListener(k.slice(2), v); else n[k] = v;
  }
  n.append(...kids.filter(x => x !== null && x !== undefined && x !== false));
  return n;
}
const ICONS = {
 cap:'<path d="M2 9l10-5 10 5-10 5z"/><path d="M6 11v5c0 1.5 3 3 6 3s6-1.5 6-3v-5"/><path d="M22 9v6"/>',
 home:'<path d="M3 11l9-8 9 8"/><path d="M5 10v10h14V10"/>', up:'<path d="M12 16V5"/><path d="M7 9l5-5 5 5"/><path d="M4 19h16"/>',
 mic:'<rect x="9" y="3" width="6" height="12" rx="3"/><path d="M5 11a7 7 0 0 0 14 0"/><path d="M12 18v3"/>',
 file:'<path d="M6 3h8l5 5v13H6z"/><path d="M14 3v5h5"/>', chart:'<path d="M4 20V10"/><path d="M10 20V4"/><path d="M16 20v-7"/><path d="M22 20H2"/>',
 gear:'<circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M5 5l2 2M17 17l2 2M19 5l-2 2M7 17l-2 2"/>',
 out:'<path d="M9 4H4v16h5"/><path d="M16 8l4 4-4 4"/><path d="M20 12H9"/>', folder:'<path d="M3 6h7l2 2h9v11H3z"/>',
 star:'<path d="M12 3l2.7 5.6 6.1.9-4.4 4.3 1 6.1L12 17l-5.4 2.9 1-6.1L3.2 9.5l6.1-.9z"/>', trend:'<path d="M3 17l6-6 4 4 8-8"/><path d="M15 7h6v6"/>',
 check:'<path d="M5 12l5 5 9-10"/>', trash:'<path d="M4 7h16"/><path d="M9 7V4h6v3"/><path d="M6 7l1 13h10l1-13"/>',
 mail:'<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3 7l9 6 9-6"/>', lock:'<rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>',
 user:'<circle cx="12" cy="8" r="4"/><path d="M4 21c0-4 4-6 8-6s8 2 8 6"/>', sound:'<path d="M4 9v6h4l5 4V5L8 9z"/><path d="M16 9a4 4 0 0 1 0 6"/>', bulb:'<path d="M9 18h6"/><path d="M10 21h4"/><path d="M12 3a6 6 0 0 0-4 10c1 1 1 2 1 3h6c0-1 0-2 1-3a6 6 0 0 0-4-10z"/>'
};
function icon(name, size = 22) {
  const s = el('span', { style: 'display:inline-grid;line-height:0' });
  s.innerHTML = `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${ICONS[name]}</svg>`;
  return s;
}
function svgBox(html) { const d = el('div'); d.innerHTML = html; return d; } // html built only from numbers and fixed strings
function btn(text, onclick, cls = '', ic) { return el('button', { type: 'button', className: 'btn ' + cls, onclick }, ic ? icon(ic, 18) : null, text); }
function toast(m) {
  const b = document.getElementById('toast');
  b.textContent = m; b.hidden = false; clearTimeout(b.timer);
  b.timer = setTimeout(() => { b.hidden = true; }, 6000);
}
async function run(button, label, task) {
  const old = button.textContent; button.disabled = true; button.textContent = label;
  try { await task(); } catch (e) { toast(e.message || t('err')); }
  finally { button.disabled = false; button.textContent = old; }
}
const fmtDate = s => String(s || '').slice(0, 10);
const level = v => t('lv')[v >= 85 ? 0 : v >= 70 ? 1 : v >= 55 ? 2 : 3];
const tagCls = v => v >= 70 ? 'good' : v >= 50 ? 'mid' : 'low';

