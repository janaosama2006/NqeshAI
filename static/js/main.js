'use strict';
// نقطة البداية
async function boot() {
  document.getElementById('fallback')?.remove();
  setUI(UI);
  MOCK = false;
  try {
    await raw('/ai/status', { auth: false });                 // is the server reachable?
    const me = await http('/me'); USER = me.user;
  } catch (e) {
    if (!(e instanceof TypeError)) { toast(e.message); return; }
    MOCK = true; toast(t('no_server'));                       // no server: local demo mode
    USER = (await mockApi('/me', {})).user;
  }
  document.querySelectorAll('.banner').forEach(b => b.remove());
  if (SERVER_DEMO && !MOCK) document.body.prepend(el('div', { className: 'banner', textContent: t('demo_srv') }));
  if (!USER) return authView();
  go('dashboard');
}
boot();