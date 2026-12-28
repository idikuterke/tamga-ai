"use strict";
const $ = (s) => document.querySelector(s);
// Küçük harf = ince ya da tek biçimli, Shift = kalın.
const TUS = {
  a: "vowel_a_e", e: "vowel_a_e", "ı": "vowel_i_i", i: "vowel_i_i", o: "vowel_o_u", u: "vowel_o_u", "ö": "vowel_oe_ue", "ü": "vowel_oe_ue",
  b: ["b_front", "b_back"], g: ["g_front", "g_back"], d: ["d_front", "d_back"], y: ["y_front", "y_back"], k: ["k_front", "k_back"],
  l: ["l_front", "l_back"], n: ["n_front", "n_back"], r: ["r_front", "r_back"], s: ["s_front", "s_back"], t: ["t_front", "t_back"],
  z: "z_nopolar", m: "m_nopolar", p: "p_nopolar", "ç": "c_nopolar", "ş": "sh_nopolar", c: "ny_nopolar", "ğ": "ng_nopolar",
  q: "syllable_ok", w: "syllable_oek", x: "syllable_ik", j: "syllable_ic", v: "cluster_ld", h: "cluster_nd", f: "cluster_nc",
};
const tusAdi = {};
for (const [t, v] of Object.entries(TUS)) {
  if (Array.isArray(v)) { tusAdi[v[0]] = t; tusAdi[v[1]] = "Shift+" + t; }
  else tusAdi[v] = tusAdi[v] ? tusAdi[v] + "/" + t : t;
}
const tuval = $("#tuval"), cx = tuval.getContext("2d"), yakin = $("#yakin"), yc = yakin.getContext("2d");
const OZEL = { harf_degil: ["Harf değil", "#ff7b6b"], ayirici: ["Söz ayracı", "#d79bff"], okunamiyor: ["Okunamıyor", "#f1b84c"] };
let siniflar = [], durum = null, kayit = null, resim = null, islenmis = null;
let gor = { o: 1, x: 0, y: 0 }, secili = null, mod = "sec", gizle = false, is = null, gecmis = [];
let sigik = true, kirli = false, yolda = null, zaman = null, kilitli = false, sayac = 0, yukleme = 0;
let tahminHazir = false, tahminAc = false, tahminNo = 0, sonTahmin = null, sonTahminAnahtar = "";

async function al(u, sec) {
  const r = await fetch(u, sec), d = await r.json();
  if (!r.ok) throw Object.assign(new Error(d.hata || r.status), { kod: r.status });
  return d;
}

/* --- döndürme: kutular hep özgün fotoğraf koordinatında saklanır --- */
const don90 = () => kayit.aci % 180 !== 0;
const gen = () => (don90() ? resim.height : resim.width), yuk = () => (don90() ? resim.width : resim.height);
function ileri(b) { // özgün -> görünen
  const W = resim.width, H = resim.height, { x, y, w, h } = b;
  return { 0: { x, y, w, h }, 90: { x: H - y - h, y: x, w: h, h: w }, 180: { x: W - x - w, y: H - y - h, w, h }, 270: { x: y, y: W - x - w, w: h, h: w } }[kayit.aci];
}
function ters(b) { // görünen -> özgün
  const W = resim.width, H = resim.height, { x, y, w, h } = b;
  return { 0: { x, y, w, h }, 90: { x: y, y: H - x - w, w: h, h: w }, 180: { x: W - x - w, y: H - y - h, w, h }, 270: { x: W - y - h, y: x, w: h, h: w } }[kayit.aci];
}
function resimCiz(c) {
  c.save();
  const W = resim.width, H = resim.height;
  if (kayit.aci === 90) c.translate(H, 0); else if (kayit.aci === 180) c.translate(W, H); else if (kayit.aci === 270) c.translate(0, W);
  c.rotate((kayit.aci * Math.PI) / 180);
  c.drawImage(islenmis, 0, 0);
  c.restore();
}
function isle() {
  if (!resim) return;
  islenmis = document.createElement("canvas");
  islenmis.width = resim.width; islenmis.height = resim.height;
  const c = islenmis.getContext("2d");
  c.filter = `brightness(${$("#parlaklik").value}%) contrast(${$("#kontrast").value}%)` + ($("#ters").checked ? " invert(1)" : "");
  c.drawImage(resim, 0, 0);
  ciz();
}

/* --- çizim --- */
const gorunur = (b) => !(gizle && !b.etiket);
function ciz() {
  const r = tuval.getBoundingClientRect(), p = devicePixelRatio || 1;
  if (tuval.width !== Math.round(r.width * p) || tuval.height !== Math.round(r.height * p)) { tuval.width = Math.round(r.width * p); tuval.height = Math.round(r.height * p); }
  cx.setTransform(p, 0, 0, p, 0, 0);
  cx.clearRect(0, 0, r.width, r.height);
  if (!resim || !islenmis) return;
  cx.save(); cx.translate(gor.x, gor.y); cx.scale(gor.o, gor.o); resimCiz(cx); cx.restore();
  for (const b of kayit.kutular) {
    if (!gorunur(b)) continue;
    const g = ekran(ileri(b)), s = b === secili;
    cx.lineWidth = s ? 3 : 1.5;
    cx.setLineDash(b.etiket ? [] : [5, 3]);
    cx.strokeStyle = s ? "#ffffff" : !b.etiket ? "#5ac8fa" : OZEL[b.etiket]?.[1] || "#6fe06f";
    cx.strokeRect(g.x, g.y, g.w, g.h);
    if (s) { cx.setLineDash([]); cx.lineWidth = 1; cx.strokeStyle = "#0a4f86"; cx.strokeRect(g.x - 2, g.y - 2, g.w + 4, g.h + 4); }
    const c = siniflar.find((c) => c.id === b.etiket);
    if (c && g.h > 12) {
      cx.setLineDash([]); cx.fillStyle = "#111d"; cx.fillRect(g.x, g.y - 22, 30, 21);
      cx.fillStyle = "#9df09d"; cx.font = '18px "Eski Turk"'; cx.textAlign = "center"; cx.fillText(c.harfler[0], g.x + 15, g.y - 5);
    }
  }
  cx.setLineDash([]);
  if (secili) { cx.fillStyle = "#fff"; for (const [hx, hy] of tutamaklar(ekran(ileri(secili)))) cx.fillRect(hx - 4, hy - 4, 8, 8); }
  if (is && is.tur === "ciz") { const g = ekran(is.kutu); cx.strokeStyle = "#fff"; cx.lineWidth = 2; cx.strokeRect(g.x, g.y, g.w, g.h); }
  yakinCiz();
}
const ekran = (b) => ({ x: b.x * gor.o + gor.x, y: b.y * gor.o + gor.y, w: b.w * gor.o, h: b.h * gor.o });
const tutamaklar = (g) => [[g.x, g.y], [g.x + g.w / 2, g.y], [g.x + g.w, g.y], [g.x + g.w, g.y + g.h / 2], [g.x + g.w, g.y + g.h], [g.x + g.w / 2, g.y + g.h], [g.x, g.y + g.h], [g.x, g.y + g.h / 2]];
function yakinCiz() {
  yc.clearRect(0, 0, 180, 180);
  if (!secili) { $("#secim").textContent = "Kutu seçili değil"; tahminTemizle(); return; }
  const b = ileri(secili), o = 180 / (Math.max(b.w, b.h) * 1.3);
  yc.save(); yc.translate(90 - (b.x + b.w / 2) * o, 90 - (b.y + b.h / 2) * o); yc.scale(o, o); resimCiz(yc); yc.restore();
  const c = siniflar.find((c) => c.id === secili.etiket);
  $("#secim").textContent = (c ? `${c.ses.join("/")} (${c.id})` : OZEL[secili.etiket]?.[0] || "Etiketsiz") + ` · ${secili.w}×${secili.h} px`;
  varyantGoster();
  tahminGuncelle();
}

function tahminTemizle() {
  sonTahmin = null;
  sonTahminAnahtar = "";
  const k = $("#tahmin-kutu"), liste = $("#tahmin-liste"), baslik = $("#tahmin-baslik");
  if (!k) return;
  if (tahminAc && tahminHazir) {
    k.hidden = false;
    if (baslik) baslik.textContent = "Model önerisi açık (mobilenet_v2) · tahmin için bir kutu seç veya çiz";
    if (liste) liste.textContent = "";
  } else {
    k.hidden = true;
  }
}

async function tahminGuncelle() {
  const k = $("#tahmin-kutu"), liste = $("#tahmin-liste"), baslik = $("#tahmin-baslik");
  if (!k || !tahminAc || !tahminHazir || !secili || !kayit) return tahminTemizle();
  if (is) return;
  const anahtar = `${kayit.foto}|${kayit.aci}|${secili.id}|${secili.x},${secili.y},${secili.w},${secili.h}`;
  if (anahtar === sonTahminAnahtar) return;
  sonTahminAnahtar = anahtar;
  const no = ++tahminNo;
  k.hidden = false;
  baslik.textContent = "Model önerisi · tahmin ediliyor…";
  liste.textContent = "";
  try {
    const d = await al("/api/tahmin", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ foto: kayit.foto, aci: kayit.aci, kutu: { x: secili.x, y: secili.y, w: secili.w, h: secili.h } }),
    });
    if (no !== tahminNo || !tahminAc) return;
    const ilk3 = (d.top5 || []).slice(0, 3);
    sonTahmin = ilk3.length ? ilk3[0].id : null;
    baslik.textContent = `Model önerisi (${d.arch || ""}) · Tab: ilkini onayla`;
    liste.textContent = "";
    ilk3.forEach((it, idx) => {
      const btn = document.createElement("button");
      if (idx === 0) btn.className = "ilk";
      const c = siniflar.find((s) => s.id === it.id);
      const glif = document.createElement("span");
      glif.className = "th-harf";
      glif.textContent = c ? c.harfler[0] : (it.id === "harf_degil" ? "∅" : "?");
      const ad = document.createElement("span");
      ad.textContent = c ? c.ses.join("/") : (OZEL[it.id]?.[0] || it.id);
      const yz = document.createElement("span");
      yz.className = "th-yuzde";
      yz.textContent = `%${Math.round(it.olasilik * 100)}` + (idx === 0 ? " (Tab)" : "");
      btn.title = `${it.id} · %${(it.olasilik * 100).toFixed(1)}`;
      btn.append(glif, ad, yz);
      btn.onclick = () => { btn.blur(); etiketle(it.id); };
      liste.append(btn);
    });
  } catch (h) {
    if (no !== tahminNo) return;
    sonTahmin = null;
    baslik.textContent = "Model önerisi alınamadı: " + h.message;
  }
}

/* --- görünüm --- */
function sigdir() {
  const r = tuval.getBoundingClientRect();
  gor.o = Math.min(r.width / gen(), r.height / yuk()) * 0.98;
  sigik = true;
  gor.x = (r.width - gen() * gor.o) / 2; gor.y = (r.height - yuk() * gor.o) / 2;
  ciz();
}
function yakinlas(k, px, py) {
  sigik = false;
  const o = Math.min(20, Math.max(0.03, gor.o * k));
  gor.x = px - ((px - gor.x) * o) / gor.o; gor.y = py - ((py - gor.y) * o) / gor.o; gor.o = o;
  ciz();
}
function goster(b) { // seçili kutu ekranda ve okunur boyda olsun
  sigik = false;
  const r = tuval.getBoundingClientRect(), v = ileri(b);
  if (Math.max(v.w, v.h) * gor.o < 45) gor.o = 70 / Math.max(v.w, v.h);
  const g = ekran(v);
  if (g.x < 20 || g.y < 30 || g.x + g.w > r.width - 20 || g.y + g.h > r.height - 20) { gor.x = r.width / 2 - (v.x + v.w / 2) * gor.o; gor.y = r.height / 2 - (v.y + v.h / 2) * gor.o; }
}

/* --- düzenleme --- */
function anlik() { gecmis.push(JSON.stringify([kayit.kutular, kayit.aci])); if (gecmis.length > 200) gecmis.shift(); }
function geriAl() {
  if (!gecmis.length || kilitli) return;
  [kayit.kutular, kayit.aci] = JSON.parse(gecmis.pop()); secili = null; degisti();
}
function degisti() { kirli = true; kayitYaz("Kaydediliyor…", "bekliyor"); clearTimeout(zaman); zaman = setTimeout(kaydet, 350); ciz(); sayaclar(); }
function sirali() { // görünen yönde satır satır, sağdan sola
  const l = kayit.kutular.filter(gorunur).map((b) => ({ b, g: ileri(b) })).sort((p, q) => p.g.y + p.g.h / 2 - q.g.y - q.g.h / 2);
  const m = l.map((k) => k.g.h).sort((a, b) => a - b)[l.length >> 1] || 1, satir = [];
  for (const k of l) { const c = k.g.y + k.g.h / 2, s = satir[satir.length - 1]; if (s && c - s.c < m * 0.6) { s.k.push(k); s.c = (s.c * (s.k.length - 1) + c) / s.k.length; } else satir.push({ c, k: [k] }); }
  return satir.flatMap((s) => s.k.sort((p, q) => q.g.x - p.g.x).map((k) => k.b));
}
function ilerle(yon, yalnizBos) {
  const l = sirali(); if (!l.length) return;
  let i = l.indexOf(secili);
  if (i < 0) i = yon > 0 ? -1 : 0;
  for (let n = 0; n < l.length; n++) { i = (i + yon + l.length) % l.length; if (!yalnizBos || !l[i].etiket) { secili = l[i]; goster(secili); ciz(); return; } }
  ciz();
}
function etiketle(e) {
  if (kilitli) return;
  if (!secili) return kayitYaz("Önce bir kutu seç (Boşluk: sıradaki öneri)", "bekliyor");
  anlik();
  if (secili.etiket !== (e || null)) { secili.etiket = e || null; }
  degisti();
  if (e && mod === "sec") ilerle(1, true);
}
function sil() {
  if (!secili || kilitli) return;
  anlik(); const l = sirali(), i = l.indexOf(secili);
  kayit.kutular = kayit.kutular.filter((b) => b !== secili); secili = l[i + 1] || null; degisti();
}
function artikSil() { // D'nin dedektör verisi etiketsiz kutulu fotoğrafı atlar; bitirirken artıklar tek tuşla gider
  if (!kayit || kilitli) return;
  const n = kayit.kutular.filter((b) => !b.etiket).length; if (!n) return kayitYaz("Etiketsiz kutu yok");
  anlik(); kayit.kutular = kayit.kutular.filter((b) => b.etiket); secili = null; degisti(); kayitYaz(n + " etiketsiz kutu silindi (Ctrl+Z geri alır)", "bekliyor");
}
function modSec(m) { mod = m; $("#b-sec").classList.toggle("acik", m === "sec"); $("#b-ciz").classList.toggle("acik", m === "ciz"); tuval.style.cursor = m === "ciz" ? "crosshair" : "default"; }
function dondur() { if (!kayit || kilitli) return; anlik(); kayit.aci = (kayit.aci + 90) % 360; degisti(); sigdir(); }
function gizleDegis() { gizle = !gizle; $("#b-gizle").classList.toggle("acik", gizle); if (secili && !gorunur(secili)) secili = null; ciz(); }

/* --- fare --- */
const sinirla = (v, a, b) => Math.min(b, Math.max(a, v));
function konum(e) { const r = tuval.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top; return { px, py, x: (px - gor.x) / gor.o, y: (py - gor.y) / gor.o }; }
tuval.addEventListener("pointerdown", (e) => {
  if (!resim || kilitli) return;
  tuval.focus(); tuval.setPointerCapture(e.pointerId);
  const k = konum(e);
  if (e.button === 1 || e.button === 2 || e.altKey) { is = { tur: "kaydir", k, gx: gor.x, gy: gor.y }; e.preventDefault(); return; }
  if (secili) {
    const i = tutamaklar(ekran(ileri(secili))).findIndex(([x, y]) => Math.abs(x - k.px) < 8 && Math.abs(y - k.py) < 8);
    if (i >= 0) { is = { tur: "boyut", i, k, ilk: ileri(secili), once: JSON.stringify([kayit.kutular, kayit.aci]) }; return; }
  }
  if (mod === "ciz") { is = { tur: "ciz", k, kutu: { x: k.x, y: k.y, w: 0, h: 0 } }; return; }
  const vur = kayit.kutular.filter(gorunur).filter((b) => { const g = ileri(b); return k.x >= g.x && k.x <= g.x + g.w && k.y >= g.y && k.y <= g.y + g.h; }).sort((a, b) => a.w * a.h - b.w * b.h);
  if (vur.length) { secili = vur.includes(secili) ? secili : vur[0]; is = { tur: "tasi", k, ilk: ileri(secili), once: JSON.stringify([kayit.kutular, kayit.aci]) }; }
  else { secili = null; is = { tur: "kaydir", k, gx: gor.x, gy: gor.y }; }
  ciz();
});
tuval.addEventListener("pointermove", (e) => {
  if (!is) return;
  const k = konum(e), W = gen(), H = yuk();
  if (is.tur === "kaydir") { sigik = false; gor.x = is.gx + k.px - is.k.px; gor.y = is.gy + k.py - is.k.py; }
  else if (is.tur === "ciz") {
    const x = sinirla(k.x, 0, W), y = sinirla(k.y, 0, H), x0 = sinirla(is.k.x, 0, W), y0 = sinirla(is.k.y, 0, H);
    is.kutu = { x: Math.min(x, x0), y: Math.min(y, y0), w: Math.abs(x - x0), h: Math.abs(y - y0) };
  } else {
    const b = { ...is.ilk }, dx = k.x - is.k.x, dy = k.y - is.k.y;
    if (is.tur === "tasi") { b.x = sinirla(b.x + dx, 0, W - b.w); b.y = sinirla(b.y + dy, 0, H - b.h); }
    else {
      let sol = b.x, ust = b.y, sag = b.x + b.w, alt = b.y + b.h;
      if ([0, 6, 7].includes(is.i)) sol = sinirla(sol + dx, 0, sag - 5);
      if ([2, 3, 4].includes(is.i)) sag = sinirla(sag + dx, sol + 5, W);
      if ([0, 1, 2].includes(is.i)) ust = sinirla(ust + dy, 0, alt - 5);
      if ([4, 5, 6].includes(is.i)) alt = sinirla(alt + dy, ust + 5, H);
      b.x = sol; b.y = ust; b.w = sag - sol; b.h = alt - ust;
    }
    if (is.oynadi || Math.hypot(k.px - is.k.px, k.py - is.k.py) > 3) { is.oynadi = true; Object.assign(secili, ters(b)); }
  }
  ciz();
});
function tamsayi(b) {
  const x = Math.round(b.x), y = Math.round(b.y);
  return { x, y, w: Math.min(Math.round(b.w), resim.width - x), h: Math.min(Math.round(b.h), resim.height - y) };
}
function birak() {
  const s = is; is = null; if (!s) return;
  if (s.tur === "ciz") {
    if (s.kutu.w > 5 && s.kutu.h > 5) {
      anlik(); secili = { id: "e" + Date.now().toString(36) + (sayac++).toString(36), ...tamsayi(ters(s.kutu)), kaynak: "elle", etiket: null };
      kayit.kutular.push(secili); degisti();
    }
  } else if (s.oynadi) { gecmis.push(s.once); Object.assign(secili, tamsayi(secili)); degisti(); }
  ciz();
}
tuval.addEventListener("pointerup", birak);
tuval.addEventListener("pointercancel", birak);
tuval.addEventListener("contextmenu", (e) => e.preventDefault());
tuval.addEventListener("wheel", (e) => { e.preventDefault(); if (!resim) return; const k = konum(e); yakinlas(Math.exp(-e.deltaY * 0.0015), k.px, k.py); }, { passive: false });

/* --- klavye --- */
addEventListener("keydown", (e) => {
  if (!kayit || !resim || is) return;
  if (e.target instanceof HTMLSelectElement || e.target instanceof HTMLInputElement && e.target.type !== "checkbox" && e.target.type !== "range") return;
  if (e.key === "Tab" && !e.ctrlKey && !e.metaKey && !e.altKey && !e.shiftKey && tahminAc && secili && sonTahmin) { e.preventDefault(); return etiketle(sonTahmin); }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); return geriAl(); }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const t = e.key, r = tuval.getBoundingClientRect();
  const k = {
    1: () => modSec("sec"), 2: () => modSec("ciz"), 3: gizleDegis, 4: dondur, 5: sigdir, 0: () => etiketle("harf_degil"), 7: () => etiketle("ayirici"), ":": () => etiketle("ayirici"), 9: () => etiketle("okunamiyor"), 8: () => etiketle(""),
    Delete: sil, Backspace: sil, Enter: () => ilerle(1, false), PageDown: () => fotoAtla(1), PageUp: () => fotoAtla(-1), Escape: () => { secili = null; ciz(); },
    "+": () => yakinlas(1.25, r.width / 2, r.height / 2), "-": () => yakinlas(0.8, r.width / 2, r.height / 2),
    ArrowLeft: () => ilerle(1, false), ArrowRight: () => ilerle(-1, false), " ": () => ilerle(1, true),
  }[t];
  if (k) {
    if ((t === "Enter" || t === " ") && e.target.matches("button, input, a")) return; // odaktaki düğme kendi işini yapsın
    if (t.startsWith("Arrow") && e.target.matches("input")) return;
    e.preventDefault(); return k();
  }
  if (t.length !== 1) return;
  const c = TUS[t.toLocaleLowerCase("tr-TR")];
  if (c) { e.preventDefault(); etiketle(Array.isArray(c) ? c[e.shiftKey ? 1 : 0] : c); }
});

/* --- kayıt --- */
function kayitYaz(m, s) { const k = $("#kayit"); k.textContent = m; k.className = s || ""; }
async function kaydet() {
  clearTimeout(zaman);
  if (yolda) { await yolda; }
  if (!kirli || kilitli) return;
  kirli = false;
  const k = kayit;
  yolda = (async () => {
    try {
      const d = await al("/api/foto/" + encodeURIComponent(k.foto), { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ surum: k.surum, aci: k.aci, bitti: k.bitti, kutular: k.kutular.map(({ id, x, y, w, h, etiket, varyant }) => ({ id, x, y, w, h, etiket, varyant: varyant || null })) }) });
      k.surum = d.surum;
      if (!kirli) kayitYaz("Kaydedildi " + d.guncelleme.slice(11, 19));
    } catch (h) {
      kirli = true;
      if (h.kod === 409) { kilitli = true; kayitYaz("Kaydedilemedi: " + h.message, "hata"); }
      else { kayitYaz("Kaydedilemedi, yeniden denenecek: " + h.message, "hata"); zaman = setTimeout(kaydet, 3000); }
    }
  })();
  await yolda; yolda = null;
}
addEventListener("beforeunload", (e) => { if (kirli || yolda) e.preventDefault(); });

/* --- listeler --- */
function sayaclar() {
  const f = durum.foto.find((f) => f.id === kayit.foto), say = {};
  let harf = 0;
  for (const b of kayit.kutular) if (b.etiket && !OZEL[b.etiket]) { harf++; say[b.etiket] = (say[b.etiket] || 0) + 1; }
  f.harf = harf; f.etiketsiz = kayit.kutular.filter((b) => !b.etiket).length; f.bitti = kayit.bitti; f.say = say;
  listele();
}
function listele() {
  const harf = durum.foto.reduce((t, f) => t + f.harf, 0);
  $("#toplam").textContent = harf; $("#hedef").textContent = durum.hedef; $("#cubuk").max = durum.hedef; $("#cubuk").value = harf;
  for (const f of durum.foto) {
    const d = document.getElementById("f-" + f.id);
    d.classList.toggle("acik", !!kayit && kayit.foto === f.id); d.classList.toggle("bitti", f.bitti);
    d.lastChild.textContent = `${f.harf} harf · ${f.etiketsiz} öneri`;
  }
  for (const c of siniflar) {
    const n = (durum.diger[c.id] || 0) + (kayit ? durum.foto.find((f) => f.id === kayit.foto).say?.[c.id] || 0 : 0), d = document.getElementById("s-" + c.id);
    d.classList.toggle("yok", !n); d.querySelector(".alt").textContent = `${tusAdi[c.id]} · ${n}`;
  }
}
function kurListe() {
  const kap = $("#fotolar"); kap.textContent = ""; let g = null;
  for (const f of durum.foto) {
    if (f.grup !== g) { g = f.grup; const h = document.createElement("h2"); h.textContent = g; kap.append(h); }
    const b = document.createElement("button"), s = document.createElement("small");
    b.id = "f-" + f.id; b.append(f.baslik, s); b.onclick = () => { b.blur(); ac(f.id); }; kap.append(b);
  }
  const sk = $("#siniflar");
  for (const c of siniflar) {
    const b = document.createElement("button"), h = document.createElement("span"), s = document.createElement("span"), a = document.createElement("span");
    b.id = "s-" + c.id; h.className = "harf"; h.textContent = c.harfler[0]; s.className = "ses"; a.className = "alt";
    s.textContent = c.ses.join("/") + (c.uyum === "back" ? " kalın" : c.uyum === "front" ? " ince" : "");
    b.title = `${c.id} · biçimler: ${c.harfler.join(" ")}`; b.append(h, s, a); b.onclick = () => { b.blur(); etiketle(c.id); }; sk.append(b);
  }
}
function fotoAtla(n) { const l = durum.foto, i = l.findIndex((f) => f.id === kayit.foto); ac(l[(i + n + l.length) % l.length].id); }
async function ac(id) {
  const no = ++yukleme;
  if (kirli || yolda) { await kaydet(); if (kirli) { if (!kilitli) kayitYaz("Önceki değişiklik kaydedilemedi; fotoğraf değiştirilmedi", "hata"); return; } }
  if (no !== yukleme) return;
  const [yeniKayit, yeniDurum, r] = await Promise.all([al("/api/foto/" + encodeURIComponent(id)), al("/api/durum"),
    new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => no(new Error("fotoğraf açılamadı")); i.src = "/gorsel/" + encodeURIComponent(id); })]);
  if (no !== yukleme) return;
  kayit = yeniKayit; durum = yeniDurum; resim = r; secili = null; gecmis = [];
  const bu = {}; for (const b of kayit.kutular) if (b.etiket) bu[b.etiket] = (bu[b.etiket] || 0) + 1;
  durum.diger = {}; for (const [k, n] of Object.entries(durum.sinif)) durum.diger[k] = n - (bu[k] || 0);
  $("#bitti").checked = kayit.bitti;
  const f = durum.foto.find((f) => f.id === id);
  if (f.sayfa) {
    const a = document.createElement("a");
    a.href = f.sayfa; a.target = "_blank"; a.rel = "noreferrer"; a.textContent = "Kaynak sayfa";
    $("#kunye").replaceChildren(`${f.baslik} · ${f.ortam} · ${f.yazar} · ${f.lisans} · ${f.en}×${f.boy} · `, a);
  } else {
    $("#kunye").textContent = `${f.baslik} · ${f.ortam} · ${f.lisans} · ${f.en}×${f.boy} · Yerel arşiv`;
  }
  localStorage.setItem("sonFoto", id);
  kayitYaz(kayit.surum ? "Önceki kayıt yüklendi" : "Yeni fotoğraf");
  isle(); sigdir(); sayaclar();
  document.getElementById("f-" + id).scrollIntoView({ block: "nearest" });
}
(async () => {
  try {
    let td = { hazir: false };
    [siniflar, durum, td] = await Promise.all([al("/api/siniflar"), al("/api/durum"), al("/api/tahmin/durum").catch(() => ({ hazir: false }))]);
    tahminHazir = !!td.hazir;
    const ta = $("#tahmin-ac");
    if (ta) {
      ta.disabled = !tahminHazir;
      ta.checked = tahminHazir && localStorage.getItem("tahminAc") !== "0";
      tahminAc = ta.checked;
      ta.parentElement.title = tahminHazir ? `Ön-tahmin modeli: ${td.model || ""} (otomatik kaydetmez)` : "Tahmin modeli bulunamadı";
      ta.onchange = (e) => { tahminAc = e.target.checked; localStorage.setItem("tahminAc", tahminAc ? "1" : "0"); e.target.blur(); sonTahminAnahtar = ""; if (tahminAc) tahminGuncelle(); else tahminTemizle(); };
    }
    durum.diger = durum.sinif;
    await document.fonts.load('24px "Eski Turk"', siniflar[0].harfler[0]);
    $("#kim").textContent = "Etiketleyen: " + durum.etiketleyen + (durum.etiketleyen === "TEST" ? " (deneme kipi, gerçek kayıt değil)" : "");
    $("#kim").classList.toggle("test", durum.etiketleyen === "TEST");
    const eksik = siniflar.filter((c) => !tusAdi[c.id]); if (eksik.length) throw new Error("tuşu olmayan sınıf: " + eksik.map((c) => c.id));
    kurListe(); modSec("sec"); listele();
    if (!durum.foto.length) return kayitYaz("Fotoğraf yok", "hata");
    const son = localStorage.getItem("sonFoto");
    await ac(durum.foto.some((f) => f.id === son) ? son : durum.foto[0].id);
  } catch (h) { kayitYaz("Açılamadı: " + h.message, "hata"); }
})();
$("#b-sec").onclick = () => modSec("sec"); $("#b-ciz").onclick = () => modSec("ciz"); $("#b-gizle").onclick = gizleDegis; $("#b-sil").onclick = sil;
$("#b-geri").onclick = geriAl; $("#b-artik").onclick = (e) => { e.target.blur(); artikSil(); }; $("#b-don").onclick = dondur; $("#b-sigdir").onclick = sigdir;
for (const i of ["#kontrast", "#parlaklik", "#ters"]) $(i).onchange = (e) => { e.target.blur(); isle(); };
$("#bitti").onchange = (e) => { kayit.bitti = e.target.checked; e.target.blur(); degisti(); };
for (const b of document.querySelectorAll("#ozel button")) b.onclick = () => { b.blur(); etiketle(b.dataset.etiket); };
for (const b of document.querySelectorAll("#arac button")) b.addEventListener("click", () => b.blur());
addEventListener("resize", () => (resim && sigik ? sigdir() : ciz()));

// Varyant biçim: kutu okunduğu sınıfla etiketlenir, biçim ayrıca not edilir (ör. Irk Bitig'de ş biçimli ince r).
const VARYANT_TEMEL = ["ırk-bitig: ş-biçimli r²", "ırk-bitig: ök-biçimli op/up"];
function varyantGoster() {
  const s = $("#varyant"); if (!s) return;
  const bilinen = new Set(VARYANT_TEMEL);
  if (kayit) for (const b of kayit.kutular) if (b.varyant) bilinen.add(b.varyant);
  s.innerHTML = "";
  for (const [v, t] of [["", "— varyant yok —"], ...[...bilinen].map((v) => [v, v]), ["+", "+ yeni varyant…"]]) { const o = document.createElement("option"); o.value = v; o.textContent = t; s.append(o); }
  const uygun = secili && secili.etiket && !OZEL[secili.etiket];
  s.disabled = !uygun; s.value = uygun ? secili.varyant || "" : "";
}
function varyantSec(v) {
  if (!secili || kilitli) return;
  if (v === "+") { v = (prompt("Varyant adı (ör. ırk-bitig: ş-biçimli r²)") || "").trim().slice(0, 60); if (!v) return varyantGoster(); }
  if ((secili.varyant || "") === v) return;
  anlik(); secili.varyant = v || null; degisti(); yakinCiz();
}
$("#varyant").onchange = (e) => { varyantSec(e.target.value); e.target.blur(); };
