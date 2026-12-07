'use strict';
// التقرير والتقارير والتحليلات والإعدادات
function gauge(v) {
  const R = 60, C = 2 * Math.PI * R, color = v >= 70 ? '#17a870' : v >= 50 ? '#e8a317' : '#d64545';
  const g = el('div', { className: 'gauge' }, svgBox(`<svg width="170" height="170" viewBox="0 0 170 170"><circle cx="85" cy="85" r="${R}" fill="none" stroke="#e4defa" stroke-width="14"/><circle cx="85" cy="85" r="${R}" fill="none" stroke="${color}" stroke-width="14" stroke-linecap="round" stroke-dasharray="${C * v / 100} ${C}"/></svg>`),
    el('div', { className: 'v', textContent: Math.round(v) + '%' }));
  return g;
}
function meter(label, v) {
  const b = el('span'); b.style.width = Math.max(0, Math.min(100, v)) + '%';
  return el('div', { className: 'meter' }, el('div', { className: 't' }, el('span', { textContent: label }), el('b', { textContent: Math.round(v) + '%' })), el('div', { className: 'bar' }, b));
}
const list = (title, items) => items && items.length ? el('div', { style: 'margin-top:10px' }, el('h3', { textContent: title }), el('ul', { className: 'plain' }, ...items.map(i => el('li', { textContent: i, dir: 'auto' })))) : null;
function reportView(s) {
  const r = s.report, crit = [['accuracy', 'acc'], ['relevance', 'rel'], ['completeness', 'comp']];
  const details = s.questions.map(q => { const e = q.evaluation;
    return el('details', {}, el('summary', { dir: 'auto', textContent: `${q.parent_id ? t('fup') : ''}${q.text} (${e ? Math.round(e.score) : t('not_ans')})` }), el('p', { className: 'muted', textContent: q.examiner }),
      q.answer ? el('p', { className: 'pre', dir: 'auto', textContent: t('your_ans') + q.answer }) : null,
      q.transcript && q.transcript !== q.answer ? el('p', { className: 'muted pre', dir: 'auto', textContent: t('before_edit') + q.transcript }) : null,
      e && e.feedback ? el('p', { dir: 'auto', textContent: e.feedback }) : null, e ? list(t('strengths'), e.strengths) : null, e ? list(t('weaknesses'), e.weaknesses) : null,
      e && e.model_answer ? el('p', { className: 'pre', dir: 'auto', textContent: t('model') + e.model_answer }) : null,
      q.evidence ? el('p', { className: 'muted pre', dir: 'auto', textContent: t('from_proj') + q.evidence }) : null); });
  shell('reports', el('div', { className: 'stack' },
    el('div', { className: 'row between' }, head(t('ev_t'), t('ev_s')), el('div', { className: 'row noprint' }, btn(t('download'), () => { document.querySelectorAll('details').forEach(d => { d.open = true; }); window.print(); }), btn(t('back'), () => go('reports'), 'ghost'))),
    el('div', { className: 'grid g2' },
      el('div', { className: 'card', style: 'text-align:center' }, gauge(r.overall), el('h3', { textContent: t('overall'), style: 'margin-top:10px' }), el('span', { className: 'tag ' + tagCls(r.overall), textContent: level(r.overall) }), el('p', { className: 'muted', textContent: t('answered')(r.answered, r.total), style: 'margin-top:8px' })),
      el('div', { className: 'card' }, el('h2', { textContent: t('breakdown') }), ...crit.map(([k, n]) => meter(t(n), r.criteria[k] ?? 0)))),
    el('div', { className: 'card' }, el('h2', { textContent: t('fb') }), el('div', { className: 'bubble pre', dir: 'auto', textContent: r.summary }), list(t('strengths'), r.strengths), list(t('weaknesses'), r.weaknesses), list(t('recs'), r.recommendations),
      el('p', { className: 'muted', textContent: t('disclaimer'), style: 'margin-top:12px' })),
    Object.keys(r.by_topic).length ? el('div', { className: 'card' }, el('h2', { textContent: t('bytopic') }), ...Object.entries(r.by_topic).map(([k, v]) => meter(k, v ?? 0))) : null,
    el('div', { className: 'card' }, el('h2', { textContent: t('details') }), ...details)));
}

ROUTES.reports = async () => {
  const st = await api('/stats');
  const rows = st.sessions.slice().reverse().map(s => el('div', { className: 'item' }, el('div', {}, el('div', { textContent: s.title, dir: 'auto', style: 'font-weight:600' }), el('span', { className: 'muted', textContent: fmtDate(s.created_at) })),
    el('div', { className: 'row' }, s.score === null ? el('span', { className: 'muted', textContent: t('unfinished') }) : el('span', { className: 'tag ' + tagCls(s.score), textContent: Math.round(s.score) + '%' }),
      btn(t('open'), async () => { try { interviewView(await api('/sessions/' + s.id)); } catch (e) { toast(e.message); } }, 'ghost'))));
  shell('reports', el('div', { className: 'stack', style: 'max-width:760px' }, head(t('rep_t'), t('rep_s')), el('div', { className: 'card' }, ...(rows.length ? rows : [el('p', { className: 'muted', textContent: t('no_rep') })]))));
};
ROUTES.analytics = async () => {
  const st = await api('/stats'), done = finished(st), topics = Object.entries(st.topics).sort((a, b) => b[1] - a[1]);
  const strong = topics.filter(x => x[1] >= 70).slice(0, 4).map(x => x[0]), weak = topics.filter(x => x[1] < 70).reverse().slice(0, 4).map(x => x[0]);
  shell('analytics', el('div', { className: 'stack' }, head(t('an2_t'), t('an2_s')),
    el('div', { className: 'grid g2' },
      el('div', { className: 'card' }, el('h2', { textContent: t('trend'), style: 'margin-bottom:10px' }), done.length ? lineChart(done.slice(-8).map((s, i) => ({ v: s.score, l: t('sess_n')(i + 1) }))) : el('p', { className: 'muted', textContent: t('no_perf') })),
      el('div', { className: 'card' }, el('h2', { textContent: t('good_t') }), list('', strong) || el('p', { className: 'muted', textContent: '–' }), el('h2', { textContent: t('areas'), style: 'margin-top:16px' }), list('', weak) || el('p', { className: 'muted', textContent: '–' }))),
    el('div', { className: 'banner2', textContent: '🏆 ' + t('keep') })));
};
ROUTES.settings = () => {
  const sel = el('select', { onchange: () => { setUI(sel.value); go('settings'); } }, el('option', { value: 'ar', textContent: 'العربية' }), el('option', { value: 'en', textContent: 'English' })); sel.value = UI;
  shell('settings', el('div', { className: 'stack', style: 'max-width:560px' }, head(t('settings')),
    el('div', { className: 'card' }, el('h3', { textContent: t('st_acc') }), el('p', { textContent: USER.name }), el('label', { className: 'l', textContent: t('st_ui') }), sel,
      MOCK ? el('div', { style: 'margin-top:16px' }, el('p', { className: 'muted', textContent: t('st_demo') }), el('div', { style: 'margin-top:10px' }, btn(t('st_clear'), () => { if (confirm(t('del_confirm'))) { try { localStorage.removeItem('mdb'); } catch {} location.reload(); } }, 'danger'))) : null)));
};