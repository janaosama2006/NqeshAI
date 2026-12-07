'use strict';
// لوحة التحكم
function lineChart(points) {
  const W = 520, H = 170, px = 36, n = points.length, X = i => n === 1 ? W / 2 : px + i * (W - px - 14) / (n - 1), Y = v => 12 + (100 - v) / 100 * (H - 40);
  let g = '';
  [0, 25, 50, 75, 100].forEach(v => { g += `<line x1="${px}" x2="${W - 8}" y1="${Y(v)}" y2="${Y(v)}" stroke="#e4defa"/><text x="${px - 6}" y="${Y(v) + 4}" font-size="11" fill="#6b6890" text-anchor="end">${v}</text>`; });
  const path = points.map((p, i) => `${i ? 'L' : 'M'}${X(i)} ${Y(p.v)}`).join(' ');
  const dots = points.map((p, i) => `<circle cx="${X(i)}" cy="${Y(p.v)}" r="4.5" fill="#5b3fd6"/><text x="${X(i)}" y="${Y(p.v) - 10}" font-size="11" font-weight="700" fill="#3b2398" text-anchor="middle">${Math.round(p.v)}</text><text x="${X(i)}" y="${H - 8}" font-size="11" fill="#6b6890" text-anchor="middle">${p.l}</text>`).join('');
  return svgBox(`<svg viewBox="0 0 ${W} ${H}" width="100%" role="img">${g}<path d="${path}" fill="none" stroke="#7c5cff" stroke-width="2.5" stroke-linejoin="round"/>${dots}</svg>`);
}
function donut(parts) {
  const total = parts.reduce((a, p) => a + p.n, 0) || 1, R = 46, C = 2 * Math.PI * R;
  let off = 0, arcs = '';
  parts.forEach(p => { const len = p.n / total * C; arcs += `<circle r="${R}" cx="60" cy="60" fill="none" stroke="${p.c}" stroke-width="16" stroke-dasharray="${len} ${C - len}" stroke-dashoffset="${-off}"/>`; off += len; });
  const legend = el('div', { className: 'legend' }, ...parts.map(p => { const i = el('i'); i.style.background = p.c; return el('div', {}, i, `${p.l} ${Math.round(p.n / total * 100)}%`); }));
  const box = el('div', { className: 'row', style: 'justify-content:center;gap:20px' }, svgBox(`<svg width="120" height="120" viewBox="0 0 120 120" style="transform:rotate(-90deg)">${arcs}</svg>`), legend);
  return box;
}
function topicParts(topics) {
  const v = Object.values(topics);
  return [{ l: t('strengths'), n: v.filter(x => x >= 70).length, c: '#17a870' }, { l: t('s_imp'), n: v.filter(x => x >= 50 && x < 70).length, c: '#e8a317' }, { l: t('weaknesses'), n: v.filter(x => x < 50).length, c: '#d64545' }];
}
const finished = st => st.sessions.filter(s => s.score !== null);
function bot() {
  return svgBox('<svg width="130" height="120" viewBox="0 0 130 120"><rect x="30" y="30" width="70" height="58" rx="22" fill="#fff"/><rect x="40" y="42" width="50" height="30" rx="12" fill="#2a1a6e"/><circle cx="55" cy="57" r="5" fill="#7cf"/><circle cx="75" cy="57" r="5" fill="#7cf"/><rect x="60" y="14" width="10" height="16" rx="4" fill="#fff"/><circle cx="65" cy="12" r="6" fill="#ffd36e"/><rect x="18" y="48" width="10" height="22" rx="5" fill="#cbbdff"/><rect x="102" y="48" width="10" height="22" rx="5" fill="#cbbdff"/><rect x="45" y="92" width="40" height="14" rx="7" fill="#cbbdff"/></svg>');
}
ROUTES.dashboard = async () => {
  const [st, projects] = await Promise.all([api('/stats'), api('/projects')]);
  const done = finished(st), avg = done.length ? Math.round(done.reduce((a, s) => a + s.score, 0) / done.length) : null;
  const imp = done.length > 1 ? Math.round(done.at(-1).score - done[0].score) : null;
  const stat = (ic, v, l) => el('div', { className: 'card stat' }, el('div', { className: 'ico' }, icon(ic)), el('div', {}, el('b', { textContent: v }), el('span', { className: 'muted', textContent: l })));
  const qa = (ic, k) => el('button', { className: 'qa', type: 'button', onclick: () => go(k) }, el('div', { className: 'ico' }, icon(ic)), t(k));
  const acts = [...projects.map(p => ({ d: p.created_at, text: `${t('act_uploaded')}: ${p.title}`, tag: null })),
    ...done.map(s => ({ d: s.created_at, text: `${t('act_done')}: ${s.title}`, tag: Math.round(s.score) }))].sort((a, b) => b.d.localeCompare(a.d)).slice(0, 5);
  shell('dashboard',
    el('div', { className: 'stack' },
      el('div', { className: 'hero' }, el('div', {}, el('h1', { textContent: t('hero_t') }), el('p', { textContent: t('hero_s') }), btn(t('start_btn'), () => go('interview'))), bot()),
      el('div', { className: 'grid g4' }, stat('folder', st.projects, t('s_projects')), stat('mic', done.length, t('s_done')), stat('star', avg === null ? '–' : avg + '%', t('s_avg')),
        stat('trend', imp === null ? '–' : (imp > 0 ? '+' : '') + imp + '%', t('s_imp'))),
      el('div', { className: 'grid g2' },
        el('div', { className: 'stack' },
          el('div', { className: 'card' }, el('h2', { textContent: t('quick'), style: 'margin-bottom:12px' }), el('div', { className: 'grid g4' }, qa('up', 'upload'), qa('mic', 'interview'), qa('file', 'reports'), qa('chart', 'analytics'))),
          el('div', { className: 'card' }, el('h2', { textContent: t('perf'), style: 'margin-bottom:10px' }),
            done.length ? el('div', { className: 'row', style: 'align-items:center' }, el('div', { style: 'flex:2;min-width:260px' }, lineChart(done.slice(-6).map((s, i) => ({ v: s.score, l: t('sess_n')(i + 1) })))),
              el('div', { style: 'flex:1;min-width:200px' }, donut(topicParts(st.topics)))) : el('p', { className: 'muted', textContent: t('no_perf') }))),
        el('div', { className: 'stack' },
          el('div', { className: 'card' }, el('div', { className: 'row between' }, el('h2', { textContent: t('recent') }), el('button', { className: 'chip', type: 'button', onclick: () => go('reports') }, t('see_all'))),
            ...(acts.length ? acts.map(a => el('div', { className: 'item' }, el('div', {}, el('div', { textContent: a.text, dir: 'auto' }), el('span', { className: 'muted', textContent: fmtDate(a.d) })), a.tag === null ? null : el('span', { className: 'tag ' + tagCls(a.tag), textContent: a.tag + '%' })))
              : [el('p', { className: 'muted', textContent: t('no_act') })])),
          el('div', { className: 'card' }, el('h2', { textContent: t('ready_t') }), el('p', { className: 'muted', textContent: t('ready_s'), style: 'margin:6px 0 12px' }), btn(t('start_now'), () => go('upload')))))));
};

