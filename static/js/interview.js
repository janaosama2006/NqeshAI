'use strict';
// اختيار المشروع وجلسة المناقشة
ROUTES.interview = async () => {
  const projects = await api('/projects');
  if (!projects.length) return shell('interview', el('div', { className: 'card center' }, el('p', { textContent: t('no_proj') }), el('div', { style: 'margin-top:14px' }, btn(t('go_upload'), () => go('upload')))));
  let chosen = projects[0].id;
  const info = el('div'), lang = el('select', {}, el('option', { value: 'ar', textContent: 'العربية' }), el('option', { value: 'en', textContent: 'English' })); lang.value = UI;
  const count = el('select', {}, ...[3, 5, 7, 10].map(n => el('option', { value: n, textContent: n, selected: n === 5 })));
  const pick = el('select', { onchange: () => { chosen = +pick.value; show(); } }, ...projects.map(p => el('option', { value: p.id, textContent: p.title })));
  const show = async () => {
    try {
      const p = await api('/projects/' + chosen);
      info.replaceChildren(el('p', { className: 'pre', dir: 'auto', textContent: p.analysis.summary }),
        p.analysis.technologies.length ? el('p', {}, el('b', { textContent: t('techs') + ': ' }), p.analysis.technologies.join(' · ')) : null,
        p.analysis.topics.length ? el('p', {}, el('b', { textContent: t('topics') + ': ' }), p.analysis.topics.join(' · ')) : null,
        p.truncated ? el('p', { className: 'muted', textContent: t('trunc') }) : null);
    } catch (e) { toast(e.message); }
  };
  const start = btn(t('start_int'), () => run(start, t('preparing'), async () => interviewView(await api(`/projects/${chosen}/sessions`, { method: 'POST', body: { lang: lang.value, count: Number(count.value) } }))));
  const del = btn(t('del'), () => { if (confirm(t('del_confirm'))) run(del, t('wait'), async () => { await api('/projects/' + chosen, { method: 'DELETE' }); go('interview'); }); }, 'danger');
  shell('interview', el('div', { className: 'stack', style: 'max-width:760px' }, head(t('pick_t')),
    el('div', { className: 'card' }, pick, el('div', { style: 'margin:14px 0' }, info), el('div', { className: 'grid g2', style: 'gap:12px' }, el('div', {}, el('label', { className: 'l', textContent: t('lang_l') }), lang), el('div', {}, el('label', { className: 'l', textContent: t('count_l') }), count)),
      el('div', { className: 'row', style: 'margin-top:18px' }, start, del))));
  show();
};

function interviewView(s) {
  if (s.finished) return reportView(s);
  const fin = btn(t('finish'), () => run(fin, t('finishing'), async () => reportView(await api(`/sessions/${s.id}/finish`, { method: 'POST' }))), 'ghost');
  const q = s.current;
  if (!q) return shell('interview', el('div', { className: 'card center' }, el('h2', { textContent: t('no_more') }), el('div', { style: 'margin-top:14px' }, fin)));

  let transcript = '', started = Date.now();
  const heights = Array.from({ length: 44 }, (_, i) => 8 + Math.round(Math.abs(Math.sin(i * 1.7) * Math.cos(i * .6)) * 40));
  const wave = el('div', { className: 'wave' }, ...heights.map((h, i) => { const b = el('i'); b.style.setProperty('--h', h + 'px'); b.style.setProperty('--d', (i % 9) * .08 + 's'); return b; }));
  const clock = el('span', { className: 'timer', textContent: '00:00' });
  const answer = el('textarea', { rows: 5, dir: 'auto', maxLength: 8000, placeholder: t('ans_ph') });
  const status = el('p', { className: 'muted', style: 'text-align:center;min-height:1.5em' });
  const micLabel = el('p', { className: 'muted', textContent: t('tap'), style: 'text-align:center' });
  const mic = el('button', { className: 'mic', type: 'button', title: t('tap') }, icon('mic', 32));
  const send = btn(t('send'), () => submit(send, false)), skip = btn(t('skip'), () => submit(skip, true), 'ghost');
  const setRec = on => { mic.classList.toggle('rec', on); wave.classList.toggle('live', on); micLabel.textContent = on ? t('stop') : t('tap'); };

  mic.onclick = async () => {
    if (rec) return rec.stop();
    window.speechSynthesis?.cancel();
    if (MOCK) { // no server: use the browser's own speech recognition
      const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SR) return toast(t('no_stt'));
      const r = new SR(); r.lang = s.lang === 'ar' ? 'ar-EG' : 'en-US'; r.continuous = true; r.interimResults = false;
      r.onresult = e => { answer.value = [...e.results].map(x => x[0].transcript).join(' '); transcript = answer.value; };
      r.onend = () => { rec = null; setRec(false); }; r.onerror = () => toast(t('mic_fail'));
      rec = r; setRec(true); r.start(); return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true }), mr = new MediaRecorder(stream), chunks = []; let sec = 0;
      const timer = setInterval(() => { sec++; status.textContent = t('rec_sec')(sec); if (sec >= 180 && mr.state === 'recording') mr.stop(); }, 1000);
      mr.ondataavailable = e => chunks.push(e.data);
      mr.onstop = async () => {
        clearInterval(timer); stream.getTracks().forEach(x => x.stop()); const cancelled = mr.cancelled; if (rec === mr) rec = null; setRec(false);
        if (cancelled) return;
        status.textContent = t('converting'); send.disabled = true;
        try {
          const fd = new FormData(); fd.append('audio', await toWav(new Blob(chunks, { type: mr.mimeType })), 'answer.wav');
          transcript = (await api(`/sessions/${s.id}/transcribe`, { method: 'POST', body: fd })).transcript; answer.value = transcript; status.textContent = t('review');
        } catch (e) { status.textContent = ''; toast(e.message || t('err')); }
        send.disabled = false;
      };
      rec = mr; setRec(true); mr.start();
    } catch { toast(t('mic_fail')); }
  };
  function submit(b, skipIt) {
    run(b, t('evaluating'), async () => {
      if (rec) throw new Error(t('stop_first'));
      if (!skipIt && !answer.value.trim()) throw new Error(t('empty_ans'));
      interviewView(await api(`/sessions/${s.id}/answer`, { method: 'POST', body: { question_id: q.id, answer: answer.value, transcript, skip: skipIt } }));
    });
  }
  const tip = k => el('li', {}, icon('check', 16), t(k));
  shell('interview', el('div', { className: 'stack' },
    el('div', { className: 'row between' }, head(t('ss_t'), t('ss_s')), clock),
    el('div', { className: 'split' },
      el('div', { className: 'card' }, wave, el('div', { className: 'qbox' }, el('p', { className: 'muted', textContent: t('q_of')(Math.min(s.answered + 1, s.total), s.total) + ' · ' + q.examiner + (q.followup ? ' · ' + t('followup') : '') }),
        el('p', { className: 'q', dir: 'auto', textContent: q.text }),
        el('div', { style: 'margin-top:10px' }, btn(t('listen'), () => speak(q.text, s.lang), 'ghost', 'sound'))),
        mic, micLabel, status, el('div', { style: 'margin-top:8px' }, answer), el('div', { className: 'row', style: 'margin-top:12px' }, send, skip, s.answered ? fin : null)),
      el('div', { className: 'card' }, el('h3', { textContent: t('tips'), style: 'margin-bottom:6px' }), el('ul', { className: 'tips', style: 'padding:0;margin:0' }, tip('tip1'), tip('tip2'), tip('tip3'))))));
  // the timer starts after shell() because shell() calls stopAudio(), which clears any running timer
  tick = setInterval(() => { const sec = Math.floor((Date.now() - started) / 1000); clock.textContent = String(Math.floor(sec / 60)).padStart(2, '0') + ':' + String(sec % 60).padStart(2, '0'); }, 1000);
  speak(q.text, s.lang);
}