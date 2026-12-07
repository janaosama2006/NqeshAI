'use strict';
// رفع المشروع وشاشة التحليل
const fmtSize = b => b > 1048576 ? (b / 1048576).toFixed(1) + ' MB' : Math.max(1, Math.round(b / 1024)) + ' KB';
ROUTES.upload = () => {
  let files = [];
  const input = el('input', { type: 'file', multiple: true, hidden: true, onchange: () => { add([...input.files]); input.value = ''; } });
  const list = el('div'), title = el('input', { placeholder: t('pname') });
  const lang = el('select', {}, el('option', { value: 'ar', textContent: T.ar.arabic }), el('option', { value: 'en', textContent: 'English' }));
  lang.value = UI;
  const count = el('select', {}, ...[3, 5, 7, 10].map(n => el('option', { value: n, textContent: n, selected: n === 5 })));
  const paint = () => list.replaceChildren(...files.map((f, i) => el('div', { className: 'fileitem' }, icon('file', 20), el('span', { className: 'n', textContent: f.name }), el('span', { className: 'muted', textContent: fmtSize(f.size) }),
    el('button', { className: 'iconbtn', type: 'button', title: t('del'), onclick: () => { files.splice(i, 1); paint(); } }, icon('trash', 18)))));
  const add = fs => { files = files.concat(fs).slice(0, 11); paint(); };
  const drop = el('div', { className: 'drop', ondragover: e => { e.preventDefault(); drop.classList.add('over'); }, ondragleave: () => drop.classList.remove('over'),
    ondrop: e => { e.preventDefault(); drop.classList.remove('over'); add([...e.dataTransfer.files]); } },
    icon('up', 40), el('p', { textContent: t('drag'), style: 'font-weight:700;margin:8px 0 2px' }), el('p', { className: 'muted', textContent: t('or') }),
    el('div', { style: 'margin:8px 0' }, btn(t('choose'), () => input.click())), el('p', { className: 'muted', textContent: t('formats') }), input);
  const next = btn(t('next'), () => {
    if (!files.length) return toast(t('pick_files'));
    if (files.length > 10) return toast(t('too_many'));
    if (files.some(f => f.size > 15 * 1048576)) return toast(t('too_big'));
    analyze(files, title.value, lang.value, Number(count.value));
  });
  shell('upload', el('div', { className: 'stack', style: 'max-width:760px' }, head(t('up_t'), t('up_s')),
    el('div', { className: 'card' }, drop, el('h3', { textContent: t('files'), style: 'margin-top:18px' }), list,
      el('label', { className: 'l', textContent: t('pname') }), title, el('div', { className: 'grid g2', style: 'gap:12px' }, el('div', {}, el('label', { className: 'l', textContent: t('lang_l') }), lang), el('div', {}, el('label', { className: 'l', textContent: t('count_l') }), count)),
      el('p', { className: 'muted', textContent: t('priv'), style: 'margin:14px 0' }), next)));
};

async function analyze(files, title, lang, count) {
  const steps = [t('st1'), t('st2'), t('st3')], bar = el('span'), nodes = steps.map((s, i) => el('div', { className: 'step' }, el('i', { textContent: i + 1 }), s));
  const paint = done => { nodes.forEach((n, i) => { n.className = 'step' + (i < done ? ' done' : i === done ? ' on' : ''); n.firstChild.textContent = i < done ? '✓' : i + 1; }); bar.style.width = Math.round(done / 3 * 100) + '%'; };
  shell('upload', el('div', { className: 'card center' }, el('div', { className: 'ring' }, el('span', { textContent: 'AI' })), el('h1', { textContent: t('an_t') }), el('p', { className: 'muted', textContent: t('an_s') }),
    el('div', { className: 'steps' }, ...nodes), el('div', { className: 'bar' }, bar)));
  paint(0);
  try {
    const form = new FormData(); form.append('title', title); files.forEach(f => form.append('files', f));
    const p = await api('/projects', { method: 'POST', body: form }); paint(1);
    const s = await api(`/projects/${p.id}/sessions`, { method: 'POST', body: { lang, count } }); paint(2);
    interviewView(s);
  } catch (e) { toast(e.message || t('err')); ROUTES.upload(); }
}