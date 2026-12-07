'use strict';
// تسجيل الصوت ونطق الأسئلة
let rec = null, tick = null;
function stopAudio() {
  if (window.speechSynthesis) speechSynthesis.cancel();
  if (rec) { rec.cancelled = true; try { rec.stop(); } catch {} rec = null; }
  clearInterval(tick);
}
function speak(text, lang) {
  if (!window.speechSynthesis) return toast(t('no_tts'));
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text); u.lang = lang === 'ar' ? 'ar-EG' : 'en-US';
  const v = speechSynthesis.getVoices(), voice = v.find(x => x.lang === u.lang) || v.find(x => x.lang.startsWith(lang));
  if (voice) u.voice = voice; else if (v.length) toast(t('no_voice'));
  speechSynthesis.speak(u);
}
// recording is converted to mono 16kHz WAV so it works the same on every browser
async function toWav(blob) {
  const ctx = new AudioContext(), dec = await ctx.decodeAudioData(await blob.arrayBuffer()); await ctx.close();
  const rate = 16000, off = new OfflineAudioContext(1, Math.ceil(dec.duration * rate), rate), src = off.createBufferSource();
  src.buffer = dec; src.connect(off.destination); src.start();
  const smp = (await off.startRendering()).getChannelData(0), v = new DataView(new ArrayBuffer(44 + smp.length * 2));
  const w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, 'RIFF'); v.setUint32(4, 36 + smp.length * 2, true); w(8, 'WAVE'); w(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, 'data'); v.setUint32(40, smp.length * 2, true);
  smp.forEach((s, i) => v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, s)) * 0x7fff, true));
  return new Blob([v], { type: 'audio/wav' });
}
