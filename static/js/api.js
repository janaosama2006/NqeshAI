'use strict';
// الاتصال بالخادم، ووضع مستقل بدون خادم
let MOCK = false, SERVER_DEMO = false;   // MOCK = no server reachable: demo data kept in this browser
/* ---------- real server (FastAPI backend) ---------- */
const API_BASE = String(window.NQESH_API ?? 'http://127.0.0.1:8000').replace(/\/$/, '');
const tok = {
  get() { try { return localStorage.getItem('nqesh_token'); } catch { return null; } },
  set(v) { try { v ? localStorage.setItem('nqesh_token', v) : localStorage.removeItem('nqesh_token'); } catch {} }
};
let lastSpeech = null;   // speech metrics from /transcribe, sent back together with the (edited) transcript

// one request. A network failure throws a TypeError, which boot() uses to fall back to the local demo mode.
async function raw(path, { method = 'GET', body, form, auth = true } = {}) {
  const headers = {};
  if (auth && tok.get()) headers.Authorization = 'Bearer ' + tok.get();
  let payload = form;
  if (body) { headers['Content-Type'] = 'application/json'; payload = JSON.stringify(body); }
  const res = await fetch(API_BASE + path, { method, headers, body: payload });
  if (res.status === 204) return null;
  const data = await res.json().catch(() => ({}));
  if (res.status === 401 && auth && tok.get()) {          // expired or invalid token
    tok.set(null);
    if (USER) { USER = null; toast(t('session_exp')); boot(); }
  }
  if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : t('err'));
  return data;
}

const isAr = s => /[؀-ۿ]/.test(s || '');
const projOut = p => ({ id: p.id, title: p.title, created_at: p.created_at || '', files: p.filename ? p.filename.split(', ') : [], truncated: false,
  analysis: p.analysis || { summary: '', technologies: [], topics: [], gaps: [] }, sessions: [] });
const reportOf = r => { const st = r.stats || {}, d = st.dimensions || {};
  return { overall: r.overall_score, level: r.level, answered: r.answered_count, total: r.total_questions,
    criteria: { accuracy: d.accuracy ?? 0, relevance: d.relevance ?? 0, completeness: d.completeness ?? 0 },
    by_topic: st.by_section || {}, summary: r.summary || '', strengths: r.strengths || [], weaknesses: r.weaknesses || [], recommendations: r.recommendations || [] }; };
const detailsOf = r => (r.details || []).map(x => ({ text: x.question, examiner: x.asked_by || '', answer: x.transcript, transcript: null, evidence: '',
  parent_id: x.is_followup ? 1 : null, evaluation: { score: x.overall, feedback: x.feedback || '', strengths: [], weaknesses: [], model_answer: '' } }));

// the screens expect one "state" object per session
async function stateOf(id) {
  const s = await raw('/sessions/' + id), qs = s.questions || [];
  const st = { id: s.id, project_id: s.project_id, lang: isAr((qs[0] || {}).text) ? 'ar' : 'en' };
  if (s.status === 'completed') { const r = await raw(`/sessions/${id}/report`); return { ...st, finished: true, report: reportOf(r), questions: detailsOf(r) }; }
  const cur = qs.find(q => q.id === s.current_question_id);
  return { ...st, finished: false, total: s.num_questions, answered: qs.filter(q => q.answered && !q.is_followup).length,
    current: cur ? { id: cur.id, text: cur.text, topic: cur.section || '', examiner: cur.asked_by || '', followup: !!cur.is_followup } : null };
}

async function http(path, o = {}) {
  const m = o.method || 'GET', body = o.body;
  let x;
  if (path === '/me') {
    if (!tok.get()) return { user: null };
    try { const u = await raw('/me'); return { user: { name: u.full_name || u.username } }; }
    catch (e) { if (e instanceof TypeError) throw e; return { user: null }; }
  }
  if (path === '/register') {
    const name = body.name.trim(), base = (body.email.split('@')[0].replace(/[^\w.-]/g, '') || 'user').slice(0, 40).padEnd(3, '0');
    for (let i = 0; ; i++) {       // the backend needs a unique username: take it from the email
      try { await raw('/register', { method: 'POST', auth: false, body: { username: i ? base + Math.floor(Math.random() * 900 + 100) : base, email: body.email, password: body.password, full_name: name } }); break; }
      catch (e) { if (i < 3 && /Username is already taken/i.test(e.message)) continue; throw e; }
    }
    return http('/login', { method: 'POST', body: { email: body.email, password: body.password } });
  }
  if (path === '/login') {
    const f = new URLSearchParams({ username: body.email, password: body.password });
    const r = await raw('/login', { method: 'POST', auth: false, form: f });
    tok.set(r.access_token); return { ok: true };
  }
  if (path === '/logout') { tok.set(null); return { ok: true }; }
  if (path === '/stats') { const r = await raw('/stats'); return { projects: r.projects, topics: r.topics, strengths: [], weaknesses: [],
    sessions: r.sessions.map(s => ({ id: s.id, project_id: s.project_id, title: s.title, lang: '', created_at: s.created_at || '', score: s.score })) }; }
  if (path === '/projects' && m === 'GET') return (await raw('/projects')).map(projOut);
  if (path === '/projects' && m === 'POST') return projOut(await raw('/projects', { method: 'POST', form: body }));
  if ((x = path.match(/^\/projects\/(\d+)$/))) {
    if (m === 'DELETE') { await raw(path, { method: 'DELETE' }); return { ok: true }; }
    return projOut(await raw(path));
  }
  if ((x = path.match(/^\/projects\/(\d+)\/sessions$/))) {
    const s = await raw(path, { method: 'POST', body: { difficulty: 'mixed', num_questions: body.count } });   // language follows the document
    return stateOf(s.id);
  }
  if ((x = path.match(/^\/sessions\/(\d+)(\/\w+)?$/))) {
    const id = x[1];
    if (!x[2]) return stateOf(id);
    if (x[2] === '/transcribe') { const r = await raw(path, { method: 'POST', form: body }); lastSpeech = r.speech || null; return { transcript: r.transcript }; }
    if (x[2] === '/answer') {
      const f = new FormData();
      if (body.skip) f.append('skip', 'true');
      else { f.append('text', body.answer); if (lastSpeech && body.transcript) f.append('speech', JSON.stringify(lastSpeech)); }
      lastSpeech = null;
      await raw(`/sessions/${id}/questions/${body.question_id}/answer`, { method: 'POST', form: f });
      return stateOf(id);
    }
    if (x[2] === '/finish') { await raw(path, { method: 'POST' }); return stateOf(id); }
  }
  throw new Error('Not found');
}
const api = (p, o) => MOCK ? mockApi(p, o || {}) : http(p, o);

/* local mock: everything lives in localStorage and nothing leaves the browser */
const mdb = {
  load() { try { return JSON.parse(localStorage.getItem('mdb')) || { users: [], projects: [], sessions: [], uid: null, n: 1 }; } catch { return { users: [], projects: [], sessions: [], uid: null, n: 1 }; } },
  save(d) { try { localStorage.setItem('mdb', JSON.stringify(d)); } catch { throw new Error('Browser storage is full or blocked'); } }
};
const STOPWORDS = new Set(['the','and','for','with','this','that','from','are','return','import','self','const','function']);
function keywords(text) {
  const c = {};
  (text.match(/\b[A-Za-z][A-Za-z+#.]{2,}[A-Za-z+#]\b/g) || []).forEach(w => { if (!STOPWORDS.has(w.toLowerCase())) c[w] = (c[w] || 0) + 1; });
  const k = Object.entries(c).sort((a, b) => b[1] - a[1]).slice(0, 10).map(x => x[0]);
  return k.length ? k : ['Project'];
}
function mockState(d, s) {
  const qs = d.sessions.find(x => x.id === s.id).questions.slice().sort((a, b) => a.pos - b.pos);
  const st = { id: s.id, project_id: s.project_id, lang: s.lang, demo: true, finished: !!s.report };
  if (s.report) { st.report = s.report; st.questions = qs.map(q => ({ ...q, examiner: T[s.lang].ex[q.ex] })); return st; }
  const cur = qs.find(q => !q.evaluation);
  st.answered = qs.filter(q => q.evaluation).length; st.total = qs.filter(q => !q.parent_id).length;
  st.current = cur ? { id: cur.id, text: cur.text, topic: cur.topic, examiner: T[s.lang].ex[cur.ex], followup: !!cur.parent_id } : null;
  return st;
}
async function mockApi(path, o) {
  const d = mdb.load(), m = o.method || 'GET', me = d.users.find(u => u.id === d.uid);
  const auth = () => { if (!me) throw new Error(t('bad_login')); return me; };
  const own = id => { const p = d.projects.find(x => x.id === +id && x.uid === auth().id); if (!p) throw new Error('Not found'); return p; };
  const ownS = id => { const s = d.sessions.find(x => x.id === +id); own(s ? s.project_id : -1); return s; };
  let r;
  if (path === '/me') return { user: me && { name: me.name }, demo: true };
  if (path === '/register') {
    const b = o.body;
    if (!b.name.trim() || !b.email.includes('@') || b.password.length < 8) throw new Error(t('short_pw'));
    if (d.users.some(u => u.email === b.email.toLowerCase())) throw new Error(t('exists'));
    const u = { id: d.n++, name: b.name.trim(), email: b.email.toLowerCase(), pw: b.password }; // local demo only
    d.users.push(u); d.uid = u.id; mdb.save(d); return { ok: true };
  }
  if (path === '/login') {
    const u = d.users.find(x => x.email === o.body.email.toLowerCase() && x.pw === o.body.password);
    if (!u) throw new Error(t('bad_login'));
    d.uid = u.id; mdb.save(d); return { ok: true };
  }
  if (path === '/logout') { d.uid = null; mdb.save(d); return { ok: true }; }
  if (path === '/projects' && m === 'GET') return d.projects.filter(p => p.uid === auth().id).reverse().map(p => ({ id: p.id, title: p.title, created_at: p.created_at }));
  if (path === '/projects' && m === 'POST') {
    auth();
    const files = o.body.getAll('files');
    let text = '';
    for (const f of files) {
      if (!/\.(txt|md|csv|json|py|js|ts|java|c|cpp|cs|php|html|css|sql|kt|go|rs|dart)$/i.test(f.name)) throw new Error(t('mock_only'));
      text += `\n===== ${f.name} =====\n` + (await f.text()).slice(0, 60000);
    }
    if (text.trim().length < 200) throw new Error('Not enough text in the files');
    const k = keywords(text);
    const p = { id: d.n++, uid: me.id, title: o.body.get('title') || files[0].name, text, files: files.map(f => f.name), created_at: new Date().toISOString(),
      analysis: { summary: text.trim().split('\n').slice(1, 4).join(' ').slice(0, 300), technologies: k.slice(0, 6), topics: k.slice(0, 5), gaps: [] } };
    d.projects.push(p); mdb.save(d);
    return { id: p.id, title: p.title, files: p.files, truncated: false, analysis: p.analysis, sessions: [] };
  }
  let x;
  if ((x = path.match(/^\/projects\/(\d+)$/))) {
    const p = own(x[1]);
    if (m === 'DELETE') { d.projects = d.projects.filter(q => q.id !== p.id); d.sessions = d.sessions.filter(s => s.project_id !== p.id); mdb.save(d); return { ok: true }; }
    return { id: p.id, title: p.title, files: p.files, truncated: false, analysis: p.analysis, sessions: [] };
  }
  if ((x = path.match(/^\/projects\/(\d+)\/sessions$/))) {
    const p = own(x[1]), { lang, count } = o.body, k = keywords(p.text), tpl = ['q1', 'q2', 'q3', 'q4'];
    const s = { id: d.n++, project_id: p.id, lang, created_at: new Date().toISOString(), report: null, questions: [] };
    for (let i = 0; i < count; i++) s.questions.push({ id: d.n++, parent_id: null, pos: i + 1, ex: i % 3, topic: k[i % k.length], text: T[lang][tpl[i % 4]](k[i % k.length]), key_points: [k[i % k.length]], evidence: '', answer: null, transcript: null, evaluation: null });
    d.sessions.push(s); mdb.save(d); return mockState(d, s);
  }
  if ((x = path.match(/^\/sessions\/(\d+)(\/\w+)?$/))) {
    const s = ownS(x[1]);
    if (!x[2]) return mockState(d, s);
    if (x[2] === '/transcribe') throw new Error(t('no_stt'));
    if (x[2] === '/answer') {
      const b = o.body, cur = s.questions.filter(q => !q.evaluation).sort((a, c) => a.pos - c.pos)[0];
      if (!cur || b.question_id !== cur.id || s.report) throw new Error('Refresh the page');
      let ev;
      if (b.skip) ev = { criteria: { accuracy: 0, understanding: 0, completeness: 0, clarity: 0 }, score: 0, feedback: '', strengths: [], weaknesses: [], model_answer: '', followup: '' };
      else {
        if (!b.answer.trim()) throw new Error(t('empty_ans'));
        const base = Math.min(7, Math.floor(b.answer.trim().split(/\s+/).length / 5)), hit = cur.key_points.some(k => b.answer.toLowerCase().includes(k.toLowerCase())), v = Math.min(10, base + (hit ? 2 : 0));
        ev = { criteria: { accuracy: v, understanding: v, completeness: v, clarity: v }, score: v * 10, feedback: T[s.lang].demo_fb, strengths: [], weaknesses: [], model_answer: '', followup: v * 10 < 60 ? T[s.lang].fq(cur.topic) : '' };
      }
      cur.answer = b.skip ? '' : b.answer; cur.transcript = b.transcript || null; cur.evaluation = ev;
      if (!b.skip && !cur.parent_id && s.questions.filter(q => q.parent_id).length < 2 && ev.followup)
        s.questions.push({ ...cur, id: d.n++, parent_id: cur.id, pos: cur.pos + .5, text: ev.followup, answer: null, transcript: null, evaluation: null });
      mdb.save(d); return mockState(d, s);
    }
    if (x[2] === '/finish') {
      if (!s.report) {
        const done = s.questions.filter(q => q.evaluation), mains = done.filter(q => !q.parent_id);
        if (!done.length) throw new Error(t('empty_ans'));
        const sc = mains.map(q => { const f = done.find(y => y.parent_id === q.id); return f ? Math.max(q.evaluation.score, q.evaluation.score * .7 + f.evaluation.score * .3) : q.evaluation.score; });
        const avg = a => a.length ? Math.round(a.reduce((p, c) => p + c, 0) / a.length * 10) / 10 : null, topics = {};
        mains.forEach((q, i) => (topics[q.topic] = topics[q.topic] || []).push(sc[i]));
        const cr = k => avg(done.map(q => q.evaluation.criteria[k] * 10));
        const overall = avg(sc) || 0;
        s.report = { overall, level: '', answered: mains.length, total: s.questions.filter(q => !q.parent_id).length,
          criteria: { accuracy: cr('accuracy'), relevance: cr('understanding'), completeness: cr('completeness') },
          by_examiner: {}, by_topic: Object.fromEntries(Object.entries(topics).map(([k, v]) => [k, avg(v)])),
          summary: T[s.lang].demo_sum, strengths: [], weaknesses: [], recommendations: [T[s.lang].demo_rec] };
        mdb.save(d);
      }
      return mockState(d, s);
    }
  }
  if (path === '/stats') {
    const ps = d.projects.filter(p => p.uid === auth().id), ss = d.sessions.filter(s => ps.some(p => p.id === s.project_id)), topics = {};
    ss.filter(s => s.report).forEach(s => Object.entries(s.report.by_topic).forEach(([k, v]) => (topics[k] = topics[k] || []).push(v)));
    return { projects: ps.length, topics: Object.fromEntries(Object.entries(topics).map(([k, v]) => [k, v.reduce((a, b) => a + b, 0) / v.length])), strengths: [], weaknesses: [],
      sessions: ss.map(s => ({ id: s.id, project_id: s.project_id, title: ps.find(p => p.id === s.project_id).title, lang: s.lang, created_at: s.created_at, score: s.report ? s.report.overall : null })) };
  }
  throw new Error('Not found');
}