'use strict';
// القائمة الجانبية والإطار العام
const root = document.getElementById('root');
let USER = null;
function mount(...n) { stopAudio(); root.replaceChildren(...n); window.scrollTo(0, 0); }
const NAV = [['dashboard', 'home'], ['upload', 'up'], ['interview', 'mic'], ['reports', 'file'], ['analytics', 'chart'], ['settings', 'gear']];
function shell(active, ...content) {
  const side = el('aside', { className: 'side' }, el('div', { className: 'logo' }, icon('cap', 34), 'Nqesh'),
    ...NAV.map(([k, ic]) => el('button', { className: 'nav' + (k === active ? ' on' : ''), type: 'button', onclick: () => go(k) }, icon(ic, 20), t(k))),
    el('div', { className: 'grow' }),
    el('button', { className: 'nav', type: 'button', onclick: async () => { await api('/logout', { method: 'POST' }); USER = null; boot(); } }, icon('out', 20), t('logout')));
  const top = el('div', { className: 'top' },
    el('button', { className: 'chip', type: 'button', onclick: () => { setUI(UI === 'ar' ? 'en' : 'ar'); go(active); } }, UI === 'ar' ? 'EN' : 'عربي'),
    el('span', { textContent: USER.name }), el('div', { className: 'avatar', textContent: [...USER.name][0] || '?' }));
  mount(el('div', { className: 'shell' }, side, el('main', { className: 'main' }, top, ...content)));
}
const ROUTES = {};
function go(k) { Promise.resolve(ROUTES[k]()).catch(e => toast(e.message || t('err'))); }
const head = (title, sub) => el('div', {}, el('h1', { textContent: title }), sub ? el('p', { className: 'muted', textContent: sub }) : null);