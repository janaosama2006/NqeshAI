'use strict';
// تسجيل الدخول وإنشاء حساب
function authView() {
  let reg = false;
  const name = el('input', { autocomplete: 'name', placeholder: t('fullname') });
  const email = el('input', { type: 'email', autocomplete: 'email', placeholder: t('email'), required: true });
  const pw = el('input', { type: 'password', autocomplete: 'current-password', placeholder: t('password'), required: true });
  const pw2 = el('input', { type: 'password', autocomplete: 'new-password', placeholder: t('confirm') });
  const f = (ic, inp) => el('div', { className: 'field' }, icon(ic, 18), inp);
  const nameF = f('user', name), pw2F = f('lock', pw2);
  const title = el('h1'), sub = el('p', { className: 'muted' }), sw = el('button', { type: 'button' });
  const submit = el('button', { type: 'submit', className: 'btn wide', style: 'margin-top:18px' });
  const swText = el('p', { className: 'switch' }); swText.append(el('span'), ' ', sw);
  const paint = () => {
    nameF.hidden = pw2F.hidden = !reg; name.required = pw2.required = reg;
    title.textContent = reg ? t('create_acc') : t('welcome'); sub.textContent = reg ? t('join_sub') : t('signin_sub');
    submit.textContent = reg ? t('signup') : t('signin'); swText.firstChild.textContent = reg ? t('have_acc') : t('no_acc'); sw.textContent = reg ? t('signin') : t('signup');
  };
  sw.onclick = () => { reg = !reg; paint(); };
  const form = el('form', { onsubmit: e => {
    e.preventDefault();
    if (reg && pw.value !== pw2.value) return toast(t('pw_mismatch'));
    run(submit, t('wait'), async () => { await api(reg ? '/register' : '/login', { method: 'POST', body: { name: name.value, email: email.value, password: pw.value } }); await boot(); });
  } }, nameF, f('mail', email), f('lock', pw), pw2F, submit);
  paint();
  const toggle = el('button', { className: 'chip', type: 'button', style: 'margin-bottom:16px', onclick: () => { setUI(UI === 'ar' ? 'en' : 'ar'); authView(); } }, UI === 'ar' ? 'EN' : 'عربي');
  mount(el('div', { className: 'auth' },
    el('div', { className: 'brandpane' }, icon('cap', 90), el('div', { className: 'name', textContent: 'Nqesh' }), el('p', { textContent: t('tag') }),
      el('div', { className: 'dots' }, el('span', { textContent: t('prepare') }), '•', el('span', { textContent: t('practice') }), '•', el('span', { textContent: t('excel') }))),
    el('div', { className: 'formpane' }, el('div', { className: 'formbox' }, toggle, title, sub, form, swText))));
}