
import React, { useState, useRef, useEffect, useCallback, useMemo } from "react";
import {
  IconMediaRecord, IconMediaStop, IconMediaPlay, IconMicrophone, IconMusicNotes,
  IconArchivePlus, IconDownload, IconFileDownload, IconPrint, IconTrash, IconEraser,
  IconArrowRotateAnticlockwise, IconSparkle, IconKeyboard4, IconArrowUp, IconArrowDown,
  IconChart2, IconMusicPlayer, IconMoon,
} from "nucleo-sharp";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell, LineChart, Line } from "recharts";
import { motion } from "framer-motion";

/* ============================================================
 * 效能導向共用層
 * ============================================================ */

// ---------- 音樂常數（模組級，避免每次渲染重建） ----------
const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const ABC_NAMES = ["C", "^C", "D", "^D", "E", "F", "^F", "G", "^G", "A", "^A", "B"];
const KS_MAJ = [6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88];
const KS_MIN = [6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17];
const FIFTHS_MAJ = { C:0, G:1, D:2, A:3, E:4, B:5, "F#":6, Db:-5, Ab:-4, Eb:-3, Bb:-2, F:-1 };
const FIFTHS_MIN = { A:0, E:1, B:2, "F#":3, "C#":4, "G#":5, Eb:-3, Bb:-2, F:-1, C:-4, G:-5, D:2 };
const DUR_OPTIONS = [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4];
const DUR_LABELS = { 4: "全音符", 3: "附點二分音符", 2: "二分音符", 1.5: "附點四分音符", 1: "四分音符", 0.75: "附點八分音符", 0.5: "八分音符", 0.25: "十六分音符" };
const DOTTED_BASE = { 0.75: 0.5, 1.5: 1, 3: 2 };
const STEP = 7;
const STORE_KEY = "piano-score-writer-v3";

function freqToMidi(f) {
  if (!f || f < 40 || f > 4200) return null;
  const m = Math.round(69 + 12 * Math.log2(f / 440));
  return m >= 21 && m <= 108 ? m : null;
}
function midiToFreq(m) { return 440 * Math.pow(2, (m - 69) / 12); }
function midiToName(m) { return NOTE_NAMES[((m % 12) + 12) % 12] + (Math.floor(m / 12) - 1); }
function isBlack(m) { return NOTE_NAMES[((m % 12) + 12) % 12].includes("#"); }
function midiToAbc(m) {
  const p = ((m % 12) + 12) % 12, oct = Math.floor(m / 12) - 1;
  const s = ABC_NAMES[p];
  if (oct === 4) return s;
  if (oct === 5) return s + "'";
  if (oct > 5) return s + "'".repeat(oct - 5);
  if (oct === 3) return s + ",";
  return s + ",".repeat(4 - oct);
}
function quantize(beats) {
  let best = 1, diff = Infinity;
  for (let i = 0; i < DUR_OPTIONS.length; i++) {
    const d = DUR_OPTIONS[i];
    const dd = Math.abs(Math.log2(beats / d));
    if (dd < diff) { diff = dd; best = d; }
  }
  return best;
}
function staffY(midi) { return 0 - (midi - 64) * (STEP / 2); }
function median(arr) {
  const a = [...arr].sort((x, y) => x - y);
  return a[Math.floor(a.length / 2)];
}

// ---------- 共用音訊環境（單例 AudioContext，取代逐次建立） ----------
let _audioCtx = null;
function ensureAudioCtx() {
  if (!_audioCtx || _audioCtx.state === "closed") {
    _audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  }
  return _audioCtx;
}
function toneAt(ctx, freq, durSec, gain = 0.25) {
  const o = ctx.createOscillator();
  const g = ctx.createGain();
  o.type = "triangle";
  o.frequency.value = freq;
  g.gain.setValueAtTime(gain, ctx.currentTime);
  g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + durSec);
  o.connect(g); g.connect(ctx.destination);
  o.start(); o.stop(ctx.currentTime + durSec);
  return o;
}

// ---------- 音高偵測引擎（緩衝區與表格重用，零每幀配置） ----------
const PitchEngine = (() => {
  let dsBuf = null;           // 降採樣緩衝
  let corrBuf = null;         // 自相關緩衝
  let medBuf = null;          // 中位數暫存
  const hist = [];             // 平滑窗
  // FFT 快取（依大小）
  const fftCache = {};
  const result = { freq: -1, rms: 0, midi: null, pitches: [], conf: 0 };

  function fftMag(src, n) {
    let c = fftCache[n];
    if (!c) {
      const bitrev = new Uint32Array(n);
      for (let i = 1, j = 0; i < n; i++) {
        let bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        bitrev[i] = j;
      }
      const cos = new Float32Array(n / 2), sin = new Float32Array(n / 2);
      for (let i = 0; i < n / 2; i++) { cos[i] = Math.cos(-2 * Math.PI * i / n); sin[i] = Math.sin(-2 * Math.PI * i / n); }
      const win = new Float32Array(n);
      for (let i = 0; i < n; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1));
      c = fftCache[n] = { bitrev, cos, sin, win, re: new Float32Array(n), im: new Float32Array(n), mag: new Float32Array(n / 2) };
    }
    const { bitrev, cos, sin, win, re, im, mag } = c;
    for (let i = 0; i < n; i++) { re[i] = src[i] * win[i]; im[i] = 0; }
    void bitrev;
    // 位元反轉重排（雙指標）
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { const tr = re[i]; re[i] = re[j]; re[j] = tr; const ti = im[i]; im[i] = im[j]; im[j] = ti; }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const half = len >> 1, step = n / len;
      for (let i = 0; i < n; i += len) {
        for (let k = 0; k < half; k++) {
          const tw = (k * step) % n;
          const cr = cos[tw], ci = sin[tw];
          const ar = re[i + k + half] * cr - im[i + k + half] * ci;
          const ai = re[i + k + half] * ci + im[i + k + half] * cr;
          const br = re[i + k], bi = im[i + k];
          re[i + k] = br + ar; im[i + k] = bi + ai;
          re[i + k + half] = br - ar; im[i + k + half] = bi - ai;
        }
      }
    }
    const h = n >> 1;
    for (let i = 0; i < h; i++) mag[i] = Math.hypot(re[i], im[i]);
    return mag;
  }

  // 單音：自相關（限定延遲窗 + 拋物線內插）
  function detect(frame, sr) {
    const N = frame.length;
    let rms = 0;
    for (let i = 0; i < N; i++) rms += frame[i] * frame[i];
    rms = Math.sqrt(rms / N);
    result.freq = -1; result.rms = rms; result.midi = null; result.conf = 0;
    if (rms < 0.008) return result;

    const th = 0.2 * rms;
    let t = 0, s = N - 1;
    while (t < N && frame[t] < th) t++;
    while (s > 0 && frame[s] < th) s--;
    const n = s - t + 1;
    if (n < 64) return result;

    // 降採樣 x2（就地寫入重用緩衝）
    if (!dsBuf || dsBuf.length < (n >> 1) + 2) dsBuf = new Float32Array((n >> 1) + 2);
    const m = n >> 1;
    for (let i = 0; i < m; i++) dsBuf[i] = frame[t + (i << 1)];
    const dsr = sr / 2;
    const minLag = Math.max(2, Math.floor(dsr / 1400));
    const maxLag = Math.min(m - 2, Math.floor(dsr / 55));
    if (maxLag <= minLag) return result;

    if (!corrBuf || corrBuf.length < maxLag + 2) corrBuf = new Float32Array(maxLag + 2);
    for (let lag = minLag; lag <= maxLag; lag++) {
      let sum = 0;
      const lim = m - lag;
      for (let i = 0; i < lim; i++) sum += dsBuf[i] * dsBuf[i + lag];
      corrBuf[lag] = sum;
    }
    let d = minLag;
    while (d < maxLag && corrBuf[d] > corrBuf[d + 1]) d++;
    let maxval = 0, T0 = -1;
    for (let i = d; i <= maxLag; i++) {
      if (corrBuf[i] > maxval) { maxval = corrBuf[i]; T0 = i; }
    }
    if (T0 < minLag || maxval <= 0) return result;

    // 八度誤判防護：自相關全域最大可能落在真正週期之兩倍（低八度誤判，常見於
    // 強二次諧波或振幅調變之鋼琴音色）。若半週期之自相關強度達最大值九成
    // 以上且為局部峰，則真正週期為其一半（音高上修八度），最多連續修正兩階
    for (let guard = 0; guard < 2; guard++) {
      const h = Math.round(T0 / 2);
      if (h < minLag + 1 || h + 1 > maxLag) break;
      if (corrBuf[h] >= 0.9 * maxval && corrBuf[h] >= corrBuf[h - 1] && corrBuf[h] >= corrBuf[h + 1]) { T0 = h; }
      else break;
    }

    const denom = corrBuf[T0 - 1] + corrBuf[T0 + 1] - 2 * corrBuf[T0];
    const better = denom !== 0 ? T0 + 0.5 * (corrBuf[T0 - 1] - corrBuf[T0 + 1]) / denom : T0;
    const freq = dsr / better;
    if (freq < 55 || freq > 1400) return result;
    let e0 = 0;
    const lim2 = m - T0;
    for (let i = 0; i < lim2; i++) e0 += dsBuf[i] * dsBuf[i];
    if (e0 > 0 && maxval / e0 < 0.3) return result;
    result.freq = freq;
    result.midi = freqToMidi(freq);
    result.conf = e0 > 0 ? Math.min(1, maxval / e0) : 0;
    return result;
  }

  // 複音：FFT 諧波積 + 貪婪選取
  function detectChords(frame, sr) {
    const N = frame.length;
    let rms = 0;
    for (let i = 0; i < N; i++) rms += frame[i] * frame[i];
    rms = Math.sqrt(rms / N);
    result.pitches.length = 0; result.rms = rms; result.freq = -1;
    if (rms < 0.012) return result;

    // Hann 窗內建於 fftMag。使用完整 4096 取樣框（即時麥克風與離線轉譯皆為 fftSize 4096），
    // 頻率解析度由 sr/2048 提升至 sr/4096（48kHz 下約 11.7Hz），低音（C2 以下約 5–6 bin）可辨；
    // 框長不足時回退 2048 保持相容
    const n = N >= 4096 ? 4096 : 2048;
    const mag = fftMag(frame, n);
    const binHz = sr / n;
    let avg = 0;
    for (let i = 0; i < n / 2; i++) avg += mag[i];
    avg /= (n / 2);
    const gate = avg * 4.4;
    const used = result.pitches;
    for (let midi = 33; midi <= 84 && used.length < 3; midi++) {
      const f0 = midiToFreq(midi);
      if (f0 * 6 > sr / 2) break;
      let s = 0;
      for (let h = 1; h <= 6; h++) {
        const bin = Math.round((f0 * h) / binHz);
        let peak = 0;
        const b1 = bin - 1, b2 = bin + 1;
        if (b1 >= 0 && b1 < mag.length && mag[b1] > peak) peak = mag[b1];
        if (bin >= 0 && bin < mag.length && mag[bin] > peak) peak = mag[bin];
        if (b2 < mag.length && mag[b2] > peak) peak = mag[b2];
        s += peak / Math.sqrt(h);
      }
      if (s < gate) continue;
      let dup = false;
      for (let i = 0; i < used.length; i++) {
        const d = Math.abs(used[i] - midi);
        if (d === 0 || d === 12 || d === 1) { dup = true; break; }
      }
      if (!dup) used.push(midi);
    }
    return result;
  }

  function pushHist(midi, size = 5) {
    hist.push(midi);
    if (hist.length > size) hist.shift();
    if (!medBuf || medBuf.length < hist.length) medBuf = new Float32Array(hist.length);
    return median(hist);
  }
  function resetHist() { hist.length = 0; }
  return { detect, detectChords, pushHist, resetHist };
})();

// ---------- 樂曲分析 ----------
function analyzeKey(notes) {
  if (notes.length < 3) return null;
  const dur = new Array(12).fill(0);
  for (let i = 0; i < notes.length; i++) dur[((notes[i].midi % 12) + 12) % 12] += notes[i].beats;
  let total = 0;
  for (let i = 0; i < 12; i++) total += dur[i];
  if (total <= 0) return null;
  const norm = dur.map(d => d / total);
  const corr = (a, b) => {
    let ma = 0, mb = 0;
    for (let i = 0; i < 12; i++) { ma += a[i]; mb += b[i]; }
    ma /= 12; mb /= 12;
    let num = 0, da = 0, db = 0;
    for (let i = 0; i < 12; i++) {
      num += (a[i] - ma) * (b[i] - mb);
      da += (a[i] - ma) ** 2;
      db += (b[i] - mb) ** 2;
    }
    return da && db ? num / Math.sqrt(da * db) : 0;
  };
  let best = null;
  for (let tonic = 0; tonic < 12; tonic++) {
    const rot = norm.map((_, i) => norm[(i - tonic + 12) % 12]);
    const cM = corr(rot, KS_MAJ), cm = corr(rot, KS_MIN);
    const t = NOTE_NAMES[tonic];
    if (!best || cM > best.score) best = { name: t, mode: "major", score: cM, fifths: FIFTHS_MAJ[t] ?? 0, full: t + " 大調" };
    if (cm > best.score) best = { name: t, mode: "minor", score: cm, fifths: FIFTHS_MIN[t] ?? 0, full: t + " 小調" };
  }
  return best;
}
function abcKey(best) {
  return best ? `K:${best.mode === "minor" ? best.name + "m" : best.name}` : "K:C";
}
function analyzeMeter(notes) {
  const melodic = notes.filter(n => !n.grace);
  if (melodic.length < 4) return { meter: "4/4", confidence: "資料不足", scores: null };
  const onsets = [];
  let acc = 0;
  for (let i = 0; i < melodic.length; i++) { onsets.push(acc); acc += quantize(melodic[i].beats); }
  const total = acc;
  const score = (per) => {
    let s = 0;
    for (let i = 0; i < melodic.length; i++) {
      const pos = onsets[i] % per;
      const q = quantize(melodic[i].beats);
      if (pos === 0) s += 1 + q * 0.3;
      else if (pos === per / 2) s += 0.5;
      if (pos !== 0 && pos + q > per) s -= 1;
    }
    return s / Math.max(1, Math.ceil(total / per));
  };
  const s3 = score(3), s4 = score(4);
  // 6/8 複合拍：同為三拍（四分音符）週期，惟強弱位不同 —
  // 弾拍落於 0 與 1.5（附點四分中點），樂句多為八分音符級（半拍位起音）與附點四分時值
  let s68 = 0, mid = 0, halfBeat = 0, dottedQ = 0;
  for (let i = 0; i < melodic.length; i++) {
    const pos = onsets[i] % 3;
    const q = quantize(melodic[i].beats);
    if (pos === 0) s68 += 1 + q * 0.3;
    else if (Math.abs(pos - 1.5) < 0.01) { s68 += 0.7; mid++; }
    if (Math.abs(pos * 2 - Math.round(pos * 2)) < 0.01 && pos % 1 !== 0) halfBeat++;
    if (q === 1.5) dottedQ++;
    if (pos !== 0 && pos + q > 3) s68 -= 1;
  }
  s68 = s68 / Math.max(1, Math.ceil(total / 3))
    + 0.35 * (mid / melodic.length)
    + 0.25 * (halfBeat / melodic.length)
    + 0.3 * (dottedQ / melodic.length);
  const entries = [["3/4", s3], ["4/4", s4], ["6/8", s68]];
  entries.sort((a, b) => b[1] - a[1]);
  const diff = entries[0][1] - entries[1][1];
  return {
    meter: entries[0][0],
    confidence: diff < 0.3 ? "尚難判斷（各拍號得分相近）" : diff < 1 ? "可信" : "高度可信",
    scores: { "3/4": Math.round(s3 * 10) / 10, "4/4": Math.round(s4 * 10) / 10, "6/8": Math.round(s68 * 10) / 10 },
  };
}
function beatsPerBarOf(meter) { return meter === "3/4" || meter === "6/8" ? 3 : 4; }
function analyzeRange(notes) {
  if (!notes.length) return null;
  let lo = 127, hi = 0, black = 0;
  for (let i = 0; i < notes.length; i++) {
    const m = notes[i].midi;
    if (m < lo) lo = m;
    if (m > hi) hi = m;
    if (isBlack(m)) black++;
  }
  return { lo, hi, span: hi - lo, blackRatio: Math.round(100 * black / notes.length) };
}

// ---------- 獨創：和弦即時命名 ----------
const CHORD_TEMPLATES = [
  { name: "maj", iv: [0, 4, 7] },
  { name: "m", iv: [0, 3, 7] },
  { name: "dim", iv: [0, 3, 6] },
  { name: "aug", iv: [0, 4, 8] },
  { name: "sus4", iv: [0, 5, 7] },
  { name: "7", iv: [0, 4, 7, 10] },
  { name: "maj7", iv: [0, 4, 7, 11] },
  { name: "m7", iv: [0, 3, 7, 10] },
  { name: "m7♭5", iv: [0, 3, 6, 10] },
  { name: "6", iv: [0, 4, 7, 9] },
];
function chordName(midis) {
  if (!midis || midis.length < 2) return null;
  const pcs = [...new Set(midis.map(m => ((m % 12) + 12) % 12))].sort((a, b) => a - b);
  if (pcs.length < 2) return null;
  // 每個音級皆嘗試為根音
  for (const root of pcs) {
    for (const t of CHORD_TEMPLATES) {
      if (t.iv.length < pcs.length) continue;
      const set = new Set(t.iv.map(i => (root + i) % 12));
      let ok = pcs.every(p => set.has(p));
      if (ok && set.size >= pcs.length) return NOTE_NAMES[root] + t.name;
    }
  }
  // 未匹配：回報音程集合
  return pcs.map(p => NOTE_NAMES[p]).join(" ");
}

// ---------- 獨創：和聲進行與終止式分析（零算力規則式） ----------
const ROM_DEG_MAJ = ["I", "ii", "iii", "IV", "V", "vi", "vii°"];
const ROM_DEG_MIN = ["i", "ii°", "III", "iv", "v", "VI", "VII"];
function matchChordBest(pcs) {
  // 每音級試根音，偏好精確組合（避免子集合誤配，如 A-C-E 誤配 C6）
  let best = null;
  for (const root of pcs) {
    for (const t of CHORD_TEMPLATES) {
      if (t.iv.length < pcs.length) continue;
      const set = new Set(t.iv.map(i => (root + i) % 12));
      if (!pcs.every(p => set.has(p))) continue;
      const exact = set.size === pcs.length;
      const score = (exact ? 100 : 0) - t.iv.length;
      if (!best || score > best.score) best = { root, quality: t.name, score };
    }
  }
  return best ? { root: best.root, quality: best.quality, name: NOTE_NAMES[best.root] + best.quality } : null;
}
function romanNumeral(root, quality, tonic, mode) {
  const d = ((root - tonic) % 12 + 12) % 12;
  const scale = mode === "minor" ? [0, 2, 3, 5, 7, 8, 10] : [0, 2, 4, 5, 7, 9, 11];
  const table = mode === "minor" ? ROM_DEG_MIN : ROM_DEG_MAJ;
  let deg = scale.indexOf(d), acc = "";
  if (deg === -1) { // 非調內根音：就近音級加升降前綴（等距偏上側記降）
    let lo = 0; for (let i = 0; i < 7; i++) if (scale[i] <= d) lo = i;
    const below = scale[lo], above = scale[(lo + 1) % 7];
    if (above - d <= d - below && above - d >= 0) { deg = (lo + 1) % 7; acc = "♭"; } else { deg = lo; acc = "♯"; }
  }
  // 和聲小調：大三和弦位於屬音且和弦內含導音（tonic+11）→ 記 V
  if (mode === "minor" && deg === 2 && ["maj", "7", "maj7"].includes(quality)) {
    const iv = CHORD_TEMPLATES.find(t => t.name === quality).iv;
    if (iv.some(i => (root + i) % 12 === (tonic + 11) % 12)) return quality === "maj" ? "V" : "V" + "7";
  }
  const base = table[deg];
  const upper = ["maj", "aug", "7", "maj7", "6", "sus4"].includes(quality);
  let out = upper ? base.toUpperCase() : base.toLowerCase();
  if ((quality === "dim" || quality === "m7♭5") && !out.includes("°")) out += "°";
  if (quality === "sus4") out = base.toUpperCase() + "sus4";
  if (["7", "maj7", "m7", "m7♭5"].includes(quality)) out += "7";
  return acc + out;
}
function analyzeHarmony(notes, keyInfo, beatsPerBar) {
  if (!notes.length || !keyInfo) return { chords: [], cadences: [] };
  const tonic = NOTE_NAMES.indexOf(keyInfo.name);
  const ev = []; let acc = 0;
  for (const n of notes) {
    const dur = Math.max(0.25, Math.round(n.beats * 4) / 4);
    if (!n.grace) ev.push({ start: acc, end: acc + dur, midi: n.midi });
    acc += dur;
  }
  const total = acc, bars = Math.max(1, Math.ceil(total / beatsPerBar));
  const tonicRom = keyInfo.mode === "minor" ? "i" : "I";
  // 每小節聚合發聲音級，命名和弦並合併相鄰同和弦
  const chords = [];
  for (let b = 0; b < bars; b++) {
    const s = b * beatsPerBar, e = s + beatsPerBar;
    const pcs = [...new Set(ev.filter(x => x.start < e && x.end > s).map(x => x.midi % 12))].sort((x, y) => x - y);
    const c = pcs.length >= 3 ? matchChordBest(pcs) : null;
    if (!c) continue;
    const rom = romanNumeral(c.root, c.quality, tonic, keyInfo.mode);
    const prev = chords[chords.length - 1];
    if (prev && prev.root === c.root && prev.quality === c.quality) prev.bars[1] = b + 1;
    else chords.push({ root: c.root, quality: c.quality, name: c.name, rom, bars: [b + 1, b + 1] });
  }
  // 終止式掃描：樂句點（每兩小節）與曲尾
  const cadences = [];
  for (let i = 1; i < chords.length; i++) {
    const A = chords[i - 1], B = chords[i];
    if ((B.bars[0] - 1) % 2 !== 0 && i !== chords.length - 1) continue;
    const five = /^V7?$/.test(A.rom), four = /^IV$/.test(A.rom);
    if (five && B.rom === tonicRom) cadences.push({ bar: B.bars[0], label: "正格終止（V–I）" });
    else if (four && B.rom === tonicRom) cadences.push({ bar: B.bars[0], label: "教會終止（IV–I）" });
    else if (five && /^(vi|VI)$/.test(B.rom)) cadences.push({ bar: B.bars[0], label: "騙終止（V–vi）" });
    else if (i === chords.length - 1 && five) cadences.push({ bar: B.bars[0], label: "半終止（止於 V）" });
  }
  return { chords, cadences };
}

// ---------- 獨創：轉調偵測與旋律輪廓分析（零算力規則式） ----------
function keyRelationOf(global, local) {
  const gt = NOTE_NAMES.indexOf(global.name), lt = NOTE_NAMES.indexOf(local.name);
  if (global.name === local.name) return global.mode === local.mode ? null : "平行大小調";
  if (global.mode !== local.mode && ((global.mode === "major" && lt === (gt + 9) % 12) || (global.mode === "minor" && lt === (gt + 3) % 12))) return "關係大小調";
  if (lt === (gt + 7) % 12) return "屬調";
  if (lt === (gt + 5) % 12) return "下屬調";
  return "遠系轉調";
}
function detectModulations(notes, beatsPerBar, globalKey) {
  if (!notes.length || !globalKey) return [];
  const ev = []; let acc = 0;
  for (const n of notes) { if (n.grace) continue; ev.push({ start: acc, n }); acc += Math.max(0.25, Math.round(n.beats * 4) / 4); }
  const total = acc, bars = Math.ceil(total / beatsPerBar);
  if (bars < 8) return []; // 至少八小節才掃描
  const win = 8 * beatsPerBar, step = 4 * beatsPerBar;
  const segs = [];
  for (let s = 0; s + win * 0.5 <= total; s += step) {
    const winNotes = ev.filter(x => x.start >= s && x.start < s + win).map(x => x.n);
    if (winNotes.length < 8) continue;
    const k = analyzeKey(winNotes);
    if (!k || k.score < 0.5) continue;
    // 小調候選為遠系而其關係大調為近系時，採關係大調（大小調共用音級內容）
    let key = k;
    if (k.mode === "minor") {
      const relMaj = { ...k, name: NOTE_NAMES[(NOTE_NAMES.indexOf(k.name) + 3) % 12], mode: "major", full: NOTE_NAMES[(NOTE_NAMES.indexOf(k.name) + 3) % 12] + " 大調" };
      if (relMaj.name !== k.name && keyRelationOf(globalKey, k) === "遠系轉調" && keyRelationOf(globalKey, relMaj) !== "遠系轉調" && keyRelationOf(globalKey, relMaj) !== null) key = relMaj;
    }
    const rel = keyRelationOf(globalKey, key);
    if (!rel) continue;
    const fromBar = Math.floor(s / beatsPerBar) + 1, toBar = Math.min(bars, Math.floor((s + win) / beatsPerBar));
    const prev = segs[segs.length - 1];
    if (prev && prev.key.name === key.name && prev.key.mode === key.mode) prev.toBar = toBar;
    else segs.push({ fromBar, toBar, key, rel });
  }
  return segs.filter(sg => sg.toBar - sg.fromBar + 1 >= 4); // 持續逾四小節方回報
}
function analyzeContour(notes) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 6) return null;
  let steps = 0, leaps = 0, up = 0, down = 0, maxLeap = 0;
  for (let i = 1; i < mel.length; i++) {
    const d = mel[i].midi - mel[i - 1].midi;
    if (d === 0) continue;
    if (Math.abs(d) <= 2) steps++; else { leaps++; if (Math.abs(d) > Math.abs(maxLeap)) maxLeap = d; }
    if (d > 0) up++; else down++;
  }
  const first = mel[0].midi, last = mel[mel.length - 1].midi;
  let peakIdx = 0; for (let i = 1; i < mel.length; i++) if (mel[i].midi > mel[peakIdx].midi) peakIdx = i;
  const peak = mel[peakIdx].midi, n = mel.length;
  let shape = "平穩進行";
  if (peakIdx > n * 0.2 && peakIdx < n * 0.85 && peak - first > 2 && peak - last > 2) shape = "拱形輪廓";
  else if (last - first > 3) shape = "整體上行";
  else if (first - last > 3) shape = "整體下行";
  return { steps, leaps, maxLeap, up, down, shape };
}

// ---------- 獨創：音程分析與樂句曲式判定（零算力規則式） ----------
const IV_NAMES = { 0: "同音", 1: "小二度", 2: "大二度", 3: "小三度", 4: "大三度", 5: "完全四度", 6: "增四度／減五度", 7: "完全五度", 8: "小六度", 9: "大六度", 10: "小七度", 11: "大七度", 12: "八度" };
function analyzeIntervals(notes) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 3) return null;
  const hist = {};
  let total = 0, consonant = 0;
  for (let i = 1; i < mel.length; i++) {
    const d = Math.abs(mel[i].midi - mel[i - 1].midi);
    hist[d] = (hist[d] || 0) + 1; total++;
    if ([0, 3, 4, 5, 7, 8, 9, 12].includes(d)) consonant++; // 和聲協和音程
  }
  const top = Object.entries(hist).map(([k, v]) => ({ iv: Number(k), count: v })).sort((a, b) => b.count - a.count).slice(0, 3);
  return { total, consonant, ratio: consonant / Math.max(1, total), top };
}
function fpSimilar(a, b) {
  // 音級間隔序列相似度（移調不變、容許單半音漂移）
  const A = a.split(",").map(Number), B = b.split(",").map(Number);
  const n = Math.min(A.length, B.length);
  if (!n) return 0;
  let hit = 0;
  for (let i = 0; i < n; i++) if (Math.abs(A[i] - B[i]) <= 1) hit++;
  return hit / n;
}
function analyzeForm(notes, beatsPerBar) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 12) return null;
  const ev = []; let acc = 0;
  for (const n of mel) { ev.push({ start: acc, n }); acc += Math.max(0.25, Math.round(n.beats * 4) / 4); }
  const bars = Math.max(1, Math.ceil(acc / beatsPerBar));
  const phBars = 4, nPh = Math.floor(bars / phBars);
  if (nPh < 2) return null;
  const phrases = [];
  for (let p = 0; p < nPh; p++) {
    const s = p * phBars * beatsPerBar, e = s + phBars * beatsPerBar;
    const seg = ev.filter(x => x.start >= s && x.start < e).map(x => x.n);
    if (seg.length < 4) continue;
    const iv = [];
    for (let i = 1; i < seg.length; i++) iv.push(seg[i].midi - seg[i - 1].midi);
    phrases.push({ fromBar: p * phBars + 1, toBar: (p + 1) * phBars, fp: iv.join(",") });
  }
  if (phrases.length < 2) return null;
  // 指紋聚類：相似度 ≥0.75 為同段
  const centers = [], labels = [];
  for (const ph of phrases) {
    let li = -1;
    for (let c = 0; c < centers.length; c++) if (fpSimilar(centers[c], ph.fp) >= 0.75) { li = c; break; }
    if (li === -1) { centers.push(ph.fp); li = centers.length - 1; }
    labels.push(String.fromCharCode(65 + li));
  }
  let form = "多段並置曲式";
  if (labels.length === 2) form = labels[0] === labels[1] ? "帶再現之二段體（A A′）" : "單二段體（A B）";
  else if (labels.length === 3) form = labels[0] === labels[2] ? "單三段體（A B A）" : "三段並置（A B C）";
  else if (labels.length === 4 && labels[0] === labels[2] && labels[1] === labels[3]) form = "循環二段體（A B A B）";
  return { phrases: phrases.map((ph, i) => ({ fromBar: ph.fromBar, toBar: ph.toBar, label: labels[i] })), seq: labels.join(" "), form };
}

// ---------- 獨創：和聲節奏與五度圈（零算力規則式） ----------
const FIFTH_ORDER = ["F", "C", "G", "D", "A", "E", "B", "F#", "C#", "G#", "D#", "A#"];
function harmonicRhythm(chords) {
  if (!chords || chords.length < 2) return null;
  let totalBars = 0;
  for (const c of chords) totalBars += c.bars[1] - c.bars[0] + 1;
  const avg = totalBars / chords.length;
  const label = avg < 1 ? "快速和聲節奏" : avg <= 2 ? "中速和聲節奏" : "慢速和聲節奏";
  return { changes: chords.length, avgBars: Math.round(avg * 10) / 10, label };
}
function circleOfFifthsNodes() {
  // 外圈大調（五度序）、內圈關係小調，回傳節點座標與標籤
  return FIFTH_ORDER.map((name, i) => {
    const ang = (i * 30 - 90) * Math.PI / 180;
    const ix = (i * 30 - 90 + 180) * Math.PI / 180; // 內圈文字上到下翻轉
    const minor = NOTE_NAMES[(NOTE_NAMES.indexOf(name) + 9) % 12];
    return {
      i, name, minor,
      x: 100 + 80 * Math.cos(ang), y: 100 + 80 * Math.sin(ang),
      mx: 100 + 46 * Math.cos(ix), my: 100 + 46 * Math.sin(ix),
    };
  });
}

// ---------- 獨創：節奏特徵與練習難度評分（零算力規則式） ----------
const DOTTED_DURS = [0.75, 1.5, 3];
function analyzeRhythm(notes) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 4) return null;
  let t = 0, sync = 0, dotted = 0, sixteenth = 0, offBeat = 0;
  for (const n of mel) {
    const onBeat = Math.abs(t - Math.round(t)) < 0.01;
    const dur = Math.max(0.25, Math.round(n.beats * 4) / 4);
    if (!onBeat && Math.floor(t + dur) > Math.floor(t)) sync++; // 切分：弱拍起音且跨拍點
    if (!onBeat) offBeat++;
    if (DOTTED_DURS.includes(dur)) dotted++;
    if (dur <= 0.25) sixteenth++;
    t += dur;
  }
  return { syncRatio: sync / mel.length, offBeatRatio: offBeat / mel.length, dottedRatio: dotted / mel.length, sixteenthRatio: sixteenth / mel.length, syncCount: sync };
}
function estimateDifficulty(notes, bpm, dual, beatsPerBar) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 4) return null;
  let leaps = 0, maxLeap = 0, ivSum = 0;
  for (let i = 1; i < mel.length; i++) {
    const d = Math.abs(mel[i].midi - mel[i - 1].midi);
    ivSum += d;
    if (d > 2) leaps++;
    if (d > maxLeap) maxLeap = d;
  }
  const avgIv = ivSum / (mel.length - 1);
  let totalBeats = 0; for (const n of mel) totalBeats += Math.max(0.25, n.beats);
  const density = mel.length / Math.max(1, totalBeats / beatsPerBar);
  const rh = analyzeRhythm(notes);
  const rhythmC = rh ? Math.min(12, rh.syncRatio * 40 + rh.dottedRatio * 20 + rh.sixteenthRatio * 40) : 0;
  const chordCount = notes.filter(n => n.chord).length;
  const dualC = dual ? Math.min(10, mel.filter(n => n.hand).length / mel.length * 20) : 0;
  const tempoC = Math.max(0, Math.min(15, (bpm - 80) / 140 * 15));
  let score = Math.min(10, avgIv * 4) + Math.min(8, leaps / mel.length * 30) + Math.min(8, maxLeap)
    + Math.min(12, density * 2) + rhythmC + Math.min(10, chordCount * 2) + dualC + tempoC;
  score = Math.round(Math.min(100, score));
  const level = score < 18 ? "入門" : score < 30 ? "初級" : score < 50 ? "中級" : score < 70 ? "中高級" : "進階";
  return { score, level, avgIv: Math.round(avgIv * 10) / 10, density: Math.round(density * 10) / 10, maxLeap, rhythm: rh };
}

// ---------- 獨創：高潮點、弱起拍與雙手對位分析（零算力規則式） ----------
function analyzeClimax(notes) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 6) return null;
  let pi = 0;
  for (let i = 1; i < mel.length; i++) if (mel[i].midi > mel[pi].midi) pi = i;
  const ratio = pi / (mel.length - 1);
  const label = Math.abs(ratio - 0.618) <= 0.12 ? "高潮點貼近黃金分割位置"
    : ratio < 0.5 ? "高潮點位於前段" : "高潮點位於後段";
  return { peakNote: midiToName(mel[pi].midi), ratio: Math.round(ratio * 100), label };
}
function detectAnacrusis(notes, beatsPerBar) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 4) return null;
  let total = 0; for (const n of mel) total += Math.max(0.25, Math.round(n.beats * 4) / 4);
  const rem = total % beatsPerBar;
  return rem > 0 && rem <= beatsPerBar / 2 ? { pickupBeats: Math.round(rem * 4) / 4 } : null;
}
function analyzeHands(notes, dual) {
  if (!dual) return null;
  const mel = notes.filter(n => !n.grace);
  const isL = (n) => (n.hand ? n.hand === "L" : n.midi < 60);
  const L = mel.filter(isL), R = mel.filter(n => !isL(n));
  if (!L.length || !R.length) return null;
  const timeline = (arr) => { const ev = []; let a = 0; for (const n of arr) { ev.push({ s: a, e: a + Math.max(0.25, n.beats), midi: n.midi }); a += Math.max(0.25, n.beats); } return ev; };
  const lev = timeline(L), rev = timeline(R);
  let seps = 0, sepSum = 0, crossings = 0, minSep = 999;
  for (const r of rev) {
    const cands = lev.filter(l => l.s < r.e && l.e > r.s);
    if (!cands.length) continue;
    const sep = r.midi - Math.max(...cands.map(c => c.midi));
    seps++; sepSum += sep;
    if (sep < minSep) minSep = sep;
    if (sep < 0) crossings++;
  }
  const span = (arr) => arr.length ? Math.max(...arr.map(n => n.midi)) - Math.min(...arr.map(n => n.midi)) : 0;
  return { avgSep: seps ? Math.round(sepSum / seps) : null, minSep: minSep === 999 ? null : minSep, crossings, lSpan: span(L), rSpan: span(R) };
}

// ---------- 獨創：調式分析與常見和聲進行模式偵測（零算力規則式） ----------
const MODE_TEMPLATES = [
  { name: "伊奧尼安（自然大調）", iv: [0, 2, 4, 5, 7, 9, 11] },
  { name: "多利安", iv: [0, 2, 3, 5, 7, 9, 10] },
  { name: "弗里吉安", iv: [0, 1, 3, 5, 7, 8, 10] },
  { name: "利地安", iv: [0, 2, 4, 6, 7, 9, 11] },
  { name: "米克索利地安", iv: [0, 2, 4, 5, 7, 9, 10] },
  { name: "伊奧利安（自然小調）", iv: [0, 2, 3, 5, 7, 8, 10] },
  { name: "洛克里安", iv: [0, 1, 3, 5, 6, 8, 10] },
];
function analyzeMode(notes, keyInfo) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 6 || !keyInfo) return null;
  const SEMI = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
  const tonic = SEMI[keyInfo.name[0]] + (keyInfo.name.includes("#") ? 1 : 0) - (/[A-G]b/.test(keyInfo.name) ? 1 : 0);
  const dur = new Array(12).fill(0); let total = 0;
  for (const n of mel) dur[((n.midi % 12) + 12) % 12] += n.beats;
  for (let i = 0; i < 12; i++) total += dur[i];
  if (total <= 0) return null;
  let best = null;
  for (const m of MODE_TEMPLATES) {
    const set = new Set(m.iv.map(i => (tonic + i) % 12));
    let inSum = 0, outSum = 0;
    for (let pc = 0; pc < 12; pc++) { if (set.has(pc)) inSum += dur[pc]; else outSum += dur[pc]; }
    const score = inSum / total - outSum / total; // 調內音級時值占比減調外
    if (!best || score > best.score) best = { name: m.name, score };
  }
  return { ...best, confidence: Math.round(best.score * 100) };
}
function detectProgressions(chords) {
  if (!chords || chords.length < 4) return [];
  const roms = chords.map(c => c.rom);
  const bars = chords.map(c => c.bars[0]);
  const out = [];
  const push = (type, i, len) => out.push({ type, fromBar: bars[i], toBar: chords[Math.min(i + len - 1, chords.length - 1)].bars[1] });
  const BLUES = ["I", "I", "I", "I", "IV", "IV", "I", "I", "V", "IV", "I", "I"];
  const CANON = ["I", "V", "vi", "iii", "IV", "I", "IV", "V"];
  let i = 0;
  while (i < roms.length) { // 命中即跳過該視窗，避免重疊重複回報
    if (i + 12 <= roms.length && BLUES.every((r, k) => roms[i + k] === r)) { push("十二小節藍調進行", i, 12); i += 12; continue; }
    if (i + 8 <= roms.length && CANON.every((r, k) => roms[i + k] === r)) { push("卡農進行（I V vi iii IV I IV V）", i, 8); i += 8; continue; }
    if (i + 4 <= roms.length) {
      const win = roms.slice(i, i + 4);
      if (["I", "V", "vi", "IV"].every(r => win.includes(r)) && new Set(win).size === 4) { push("流行四和弦循環（I V vi IV 系）", i, 4); i += 4; continue; }
    }
    i++;
  }
  return out;
}

// ---------- 獨創：和聲功能分析與節奏細胞指紋（零算力規則式） ----------
const FN_OF = { "I": "T", "vi": "T", "iii": "T", "IV": "S", "ii": "S", "ii°": "S", "V": "D", "vii°": "D", "V7": "D" };
function analyzeFunctions(chords) {
  if (!chords || chords.length < 2) return null;
  const fns = chords.map(c => FN_OF[c.rom] || null);
  const counts = { T: 0, S: 0, D: 0, X: 0 };
  for (const f of fns) counts[f || "X"]++;
  const valid = fns.filter(Boolean);
  // 典型 T-S-D-T 進行次數（滑窗比對，相鄰同功能壓縮後比對）
  let cycles = 0, i = 0;
  while (i + 4 <= valid.length) {
    const w = valid.slice(i, i + 4);
    const compact = [w[0]];
    for (let k = 1; k < 4; k++) if (w[k] !== w[k - 1]) compact.push(w[k]);
    if (compact.length === 4 && compact[0] === "T" && compact[1] === "S" && compact[2] === "D" && compact[3] === "T") { cycles++; i += 4; continue; }
    i++;
  }
  return { counts, cycles, total: fns.length };
}
function analyzeRhythmCells(notes) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 6) return null;
  const durs = mel.map(n => Math.max(0.25, Math.round(n.beats * 4) / 4));
  let best = null;
  for (const len of [2, 3, 4]) {
    const map = new Map();
    for (let s = 0; s + len <= durs.length; s++) {
      const key = durs.slice(s, s + len).join(",");
      map.set(key, (map.get(key) || 0) + 1);
    }
    for (const [key, count] of map) {
      const score = count * len;
      if (!best || score > best.score) best = { key, count, len, score };
    }
  }
  if (!best || best.count < 2) return null;
  const totalCells = durs.length - best.len + 1;
  return { pattern: best.key.split(",").map(Number), count: best.count, ratio: Math.round(best.count / totalCells * 100) };
}

// ---------- 獨創：演奏建議（移調、力度、變化音，零算力規則式） ----------
function suggestTransposition(notes) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 6) return null;
  let sum = 0, w = 0;
  for (const n of mel) { sum += n.midi * n.beats; w += n.beats; }
  const center = sum / w;
  const semis = Math.max(-12, Math.min(12, Math.round(66 - center))); // F4 為入門舒適區中央
  return { center: Math.round(center * 10) / 10, semis };
}
function dynamicSuggestions(notes, beatsPerBar) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 12) return null;
  const ev = []; let acc = 0;
  for (const n of mel) { ev.push({ s: acc, midi: n.midi }); acc += Math.max(0.25, n.beats); }
  const bars = Math.max(1, Math.ceil(acc / beatsPerBar));
  const nPh = Math.min(4, Math.floor(bars / 4));
  if (nPh < 2) return null;
  const out = [];
  for (let p = 0; p < nPh; p++) {
    const seg = ev.filter(x => x.s >= p * 4 * beatsPerBar && x.s < (p + 1) * 4 * beatsPerBar);
    if (seg.length < 3) continue;
    const h = Math.floor(seg.length / 2);
    const first = seg.slice(0, h).reduce((a, b) => a + b.midi, 0) / h;
    const last = seg.slice(h).reduce((a, b) => a + b.midi, 0) / (seg.length - h);
    out.push({ phrase: p + 1, bars: [p * 4 + 1, (p + 1) * 4], sugg: last - first > 1.5 ? "漸強" : first - last > 1.5 ? "漸弱" : "持平力度" });
  }
  return out.length >= 2 ? out : null;
}
function chromaticNotes(notes, keyInfo) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 6 || !keyInfo) return null;
  const SEMI = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
  const tonic = SEMI[keyInfo.name[0]] + (keyInfo.name.includes("#") ? 1 : 0);
  const scale = new Set((keyInfo.mode === "minor" ? [0, 2, 3, 5, 7, 8, 10] : [0, 2, 4, 5, 7, 9, 11]).map(i => (tonic + i) % 12));
  const counts = {};
  for (const n of mel) {
    const pc = ((n.midi % 12) + 12) % 12;
    if (!scale.has(pc)) counts[pc] = (counts[pc] || 0) + 1;
  }
  const entries = Object.entries(counts).map(([pc, c]) => ({ pc: Number(pc), count: c })).sort((a, b) => b.count - a.count);
  return entries.length ? entries.slice(0, 4) : [];
}

// ---------- 獨創：練習熱點與音級覆蓋率（零算力規則式） ----------
function analyzeHotspots(notes, beatsPerBar) {
  const ev = []; let acc = 0;
  notes.forEach((n, i) => {
    if (n.grace) return;
    const dur = Math.max(0.25, Math.round(n.beats * 4) / 4);
    ev.push({ s: acc, e: acc + dur, midi: n.midi, dur, i });
    acc += dur;
  });
  const bars = Math.max(1, Math.ceil(acc / beatsPerBar));
  if (bars < 2) return [];
  const out = [];
  for (let b = 0; b < bars; b++) {
    const seg = ev.filter(x => x.s >= b * beatsPerBar && x.s < (b + 1) * beatsPerBar);
    if (seg.length < 2) continue;
    let leaps = 0, maxIv = 0, sync = 0, sixteenth = 0;
    for (let k = 0; k < seg.length; k++) {
      if (k > 0) { const d = Math.abs(seg[k].midi - seg[k - 1].midi); if (d > 2) leaps++; if (d > maxIv) maxIv = d; }
      const onBeat = Math.abs(seg[k].s - Math.round(seg[k].s)) < 0.01;
      if (!onBeat && Math.floor(seg[k].s + seg[k].dur) > Math.floor(seg[k].s)) sync++;
      if (seg[k].dur <= 0.25) sixteenth++;
    }
    const score = leaps * 2 + maxIv + seg.length * 0.5 + sync * 2 + sixteenth * 1.5;
    out.push({ bar: b + 1, score: Math.round(score * 10) / 10, firstIdx: seg[0].i, lastIdx: seg[seg.length - 1].i });
  }
  return out.sort((a, b) => b.score - a.score).slice(0, 3);
}
function scaleCoverage(notes, keyInfo) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 6 || !keyInfo) return null;
  const SEMI = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
  const tonic = SEMI[keyInfo.name[0]] + (keyInfo.name.includes("#") ? 1 : 0);
  const scale = keyInfo.mode === "minor" ? [0, 2, 3, 5, 7, 8, 10] : [0, 2, 4, 5, 7, 9, 11];
  const used = new Set();
  for (const n of mel) {
    const pc = ((n.midi % 12) + 12) % 12;
    const d = scale.indexOf(((pc - tonic) % 12 + 12) % 12);
    if (d >= 0) used.add(d);
  }
  return { used: used.size, missing: scale.map((_, d) => d).filter(d => !used.has(d)) };
}

// ---------- 獨創：樂句規律性與歌唱性評估（零算力規則式） ----------
function analyzeRegularity(form) {
  if (!form || form.phrases.length < 2) return null;
  const lens = form.phrases.map(p => p.toBar - p.fromBar + 1);
  const regular = lens.every(l => l === lens[0]);
  const labelCounts = {};
  for (const p of form.phrases) labelCounts[p.label] = (labelCounts[p.label] || 0) + 1;
  const repeated = Object.values(labelCounts).reduce((a, b) => a + (b - 1), 0);
  return { regular, repetition: Math.round(repeated / form.phrases.length * 100) };
}
function singabilityIndex(notes) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 6) return null;
  let steps = 0, leaps = 0, ivSum = 0, maxIv = 0;
  for (let i = 1; i < mel.length; i++) {
    const d = Math.abs(mel[i].midi - mel[i - 1].midi);
    ivSum += d;
    if (d > maxIv) maxIv = d;
    if (d <= 2) steps++; else leaps++;
  }
  const range = Math.max(...mel.map(n => n.midi)) - Math.min(...mel.map(n => n.midi));
  const stepRatio = steps / (steps + leaps);
  const avgIv = ivSum / (mel.length - 1);
  // 評分：級進占比 50%、音域（大十度內）25%、平均音程 25%
  let score = stepRatio * 50 + Math.max(0, 25 - Math.max(0, range - 16) * 2) + Math.max(0, 25 - Math.max(0, avgIv - 2.5) * 10);
  score = Math.round(Math.min(100, score));
  const label = score >= 70 ? "適合人聲吟唱" : score >= 45 ? "半歌唱性" : "器樂性旋律";
  return { score, label, range, avgIv: Math.round(avgIv * 10) / 10, maxIv };
}

// ---------- 獨創：和聲時間軸與節奏密度圖（零算力規則式） ----------
function harmonyTimeline(chords, bars) {
  const seg = Array.from({ length: bars }, () => null);
  for (const c of chords || []) for (let b = c.bars[0] - 1; b <= c.bars[1] - 1 && b < bars; b++) seg[b] = c;
  return seg;
}
function barDensity(notes, beatsPerBar) {
  const ev = []; let acc = 0;
  for (const n of notes) {
    if (n.grace) continue;
    const d = Math.max(0.25, Math.round(n.beats * 4) / 4);
    ev.push({ s: acc, d });
    acc += d;
  }
  const bars = Math.max(1, Math.ceil(acc / beatsPerBar));
  const dens = new Array(bars).fill(0);
  for (const x of ev) dens[Math.min(bars - 1, Math.floor(x.s / beatsPerBar))]++;
  return dens;
}

// ---------- 獨創：動機發展追蹤與縱向音程品質（零算力規則式） ----------
function motifFamilies(notes) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 8) return null;
  const iv = [];
  for (let i = 1; i < mel.length; i++) iv.push(mel[i].midi - mel[i - 1].midi);
  let bestExact = { count: 0 }, bestShape = { count: 0 };
  for (const len of [3, 4]) {
    const exactMap = new Map(), shapeMap = new Map();
    for (let s = 0; s + len <= iv.length; s++) {
      const key = iv.slice(s, s + len).join(",");
      const shape = iv.slice(s, s + len).map(d => d > 0 ? "+" : d < 0 ? "-" : "=").join("");
      exactMap.set(key, (exactMap.get(key) || 0) + 1);
      shapeMap.set(shape, (shapeMap.get(shape) || 0) + 1);
    }
    for (const [k, c] of exactMap) if (c > bestExact.count) bestExact = { key: k, count: c, len };
    for (const [k, c] of shapeMap) if (c > bestShape.count) bestShape = { shape: k, count: c, len };
  }
  return {
    exactCount: bestExact.count, exactLen: bestExact.len || 0,
    shapeCount: bestShape.count, shapeLen: bestShape.len || 0,
    shape: bestShape.shape || "",
  };
}
function verticalIntervals(notes, dual) {
  if (!dual) return null;
  const mel = notes.filter(n => !n.grace);
  const isL = (n) => (n.hand ? n.hand === "L" : n.midi < 60);
  const L = mel.filter(isL), R = mel.filter(n => !isL(n));
  if (!L.length || !R.length) return null;
  const timeline = (arr) => { const ev = []; let a = 0; for (const n of arr) { ev.push({ s: a, e: a + Math.max(0.25, n.beats), midi: n.midi }); a += Math.max(0.25, n.beats); } return ev; };
  const lev = timeline(L), rev = timeline(R);
  const hist = {};
  let total = 0, consonant = 0;
  for (const r of rev) {
    const cands = lev.filter(l => l.s < r.e && l.e > r.s);
    if (!cands.length) continue;
    const d = Math.abs(r.midi - Math.max(...cands.map(c => c.midi))) % 12;
    hist[d] = (hist[d] || 0) + 1;
    total++;
    if ([0, 3, 4, 5, 7, 8, 9].includes(d)) consonant++; // 完全一四五、大小三六度為協和
  }
  if (!total) return null;
  const top = Object.entries(hist).map(([k, c]) => ({ iv: Number(k), count: c })).sort((a, b) => b.count - a.count).slice(0, 2);
  return { total, consonantRatio: Math.round(consonant / total * 100), top };
}

// ---------- 獨創：音高分布與調性穩定度（零算力規則式） ----------
function pitchHistogram(notes) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 6) return null;
  const counts = {};
  for (const n of mel) counts[n.midi] = (counts[n.midi] || 0) + 1;
  return Object.entries(counts).map(([m, c]) => ({ midi: Number(m), count: c })).sort((a, b) => b.count - a.count).slice(0, 6);
}
function keyStability(notes, beatsPerBar, keyInfo) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 8 || !keyInfo) return null;
  const tonic = NOTE_NAMES.indexOf(keyInfo.name);
  const tmpl = keyInfo.mode === "minor" ? KS_MIN : KS_MAJ;
  const ev = []; let acc = 0;
  for (const n of mel) { ev.push({ s: acc, pc: n.midi % 12, w: n.beats }); acc += Math.max(0.25, n.beats); }
  if (Math.ceil(acc / beatsPerBar) < 8) return null;
  const win = 4 * beatsPerBar;
  const corrFn = (a, b) => {
    let ma = 0, mb = 0;
    for (let i = 0; i < 12; i++) { ma += a[i]; mb += b[i]; }
    ma /= 12; mb /= 12;
    let num = 0, da = 0, db = 0;
    for (let i = 0; i < 12; i++) { num += (a[i] - ma) * (b[i] - mb); da += (a[i] - ma) ** 2; db += (b[i] - mb) ** 2; }
    return da && db ? num / Math.sqrt(da * db) : 0;
  };
  const corrs = [];
  for (let s = 0; s + win <= acc + 0.01; s += win) {
    const seg = ev.filter(x => x.s >= s && x.s < s + win);
    if (seg.length < 4) continue;
    const dur = new Array(12).fill(0);
    for (const x of seg) dur[(x.pc - tonic + 12) % 12] += x.w;
    let total = 0; for (let i = 0; i < 12; i++) total += dur[i];
    if (total <= 0) continue;
    corrs.push(corrFn(dur.map(d => d / total), tmpl));
  }
  if (corrs.length < 2) return null;
  const avg = corrs.reduce((a, b) => a + b, 0) / corrs.length;
  const half = Math.floor(corrs.length / 2);
  const first = corrs.slice(0, half).reduce((a, b) => a + b, 0) / half;
  const second = corrs.slice(half).reduce((a, b) => a + b, 0) / (corrs.length - half);
  const trend = second - first > 0.08 ? "調性越趨穩定" : first - second > 0.08 ? "調性漸趨游移" : "調性平穩一致";
  return { avg: Math.round(avg * 100), trend };
}

// ---------- 獨創：旋律軌跡圖與複節奏傾向（零算力規則式） ----------
function melodyTrajectory(notes, beatsPerBar, dual) {
  const mel = notes.map((n, i) => ({ ...n, i })).filter(n => !n.grace);
  if (mel.length < 4) return null;
  const W = 100, H = 40;
  const lo = Math.min(...mel.map(n => n.midi)), hi = Math.max(...mel.map(n => n.midi));
  const span = Math.max(4, hi - lo);
  const acc = { s: 0 };
  const pts = mel.map(n => {
    const x = acc.s;
    acc.s += Math.max(0.25, n.beats);
    return { x, y: H - 4 - ((n.midi - lo) / span) * (H - 8), hand: dual ? (n.hand || (n.midi < 60 ? "L" : "R")) : "R", i: n.i };
  });
  const totalBeats = acc.s;
  const bars = Math.max(1, Math.ceil(totalBeats / beatsPerBar));
  const gridlines = [];
  for (let b = 1; b < bars; b++) gridlines.push(b * beatsPerBar / totalBeats * W);
  const line = (hand) => pts.filter(p => p.hand === hand).map(p => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
  return { W, H, gridlines, lines: dual ? { R: line("R"), L: line("L") } : { R: line("R") }, dual };
}
function polyrhythmTendency(notes, beatsPerBar, dual) {
  if (!dual) return null;
  const isL = (n) => (n.hand ? n.hand === "L" : n.midi < 60);
  const dens = (arr) => {
    const ev = []; let acc = 0;
    for (const n of arr) { if (n.grace) continue; ev.push(acc); acc += Math.max(0.25, n.beats); }
    const bars = Math.max(1, Math.ceil(acc / beatsPerBar));
    const d = new Array(bars).fill(0);
    for (const s of ev) d[Math.min(bars - 1, Math.floor(s / beatsPerBar))]++;
    return d;
  };
  const dl = dens(notes.filter(isL)), dr = dens(notes.filter(n => !isL(n)));
  const n = Math.min(dl.length, dr.length);
  if (n < 2) return null;
  let diff = 0;
  for (let i = 0; i < n; i++) diff += Math.abs(dl[i] - dr[i]) / Math.max(1, dl[i] + dr[i]);
  const ratio = diff / n;
  return ratio > 0.5 ? { tendency: true, ratio: Math.round(ratio * 100) } : null;
}

// ---------- 獨創：半音化趨勢與建議練習速度（零算力規則式） ----------
function chromaticismTrend(notes, keyInfo) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 8 || !keyInfo) return null;
  const SEMI = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
  const tonic = SEMI[keyInfo.name[0]] + (keyInfo.name.includes("#") ? 1 : 0);
  const scale = new Set((keyInfo.mode === "minor" ? [0, 2, 3, 5, 7, 8, 10] : [0, 2, 4, 5, 7, 9, 11]).map(i => (tonic + i) % 12));
  const half = Math.floor(mel.length / 2);
  const ratio = (arr) => arr.filter(n => !scale.has(((n.midi % 12) + 12) % 12)).length / arr.length;
  const r1 = ratio(mel.slice(0, half)), r2 = ratio(mel.slice(half));
  const trend = r2 - r1 > 0.05 ? "後半半音化加深" : r1 - r2 > 0.05 ? "前半半音化較深" : "半音化程度一致";
  return { first: Math.round(r1 * 100), second: Math.round(r2 * 100), trend };
}
function suggestPracticeTempo(bpm, difficultyScore, density) {
  if (!bpm || difficultyScore == null) return null;
  const load = Math.min(100, difficultyScore) / 100 * 0.6 + Math.min(12, density * 2) / 12 * 0.4; // 0–1
  const factor = Math.max(0.45, 0.8 - load * 0.4);
  const start = Math.max(30, Math.round(bpm * factor / 5) * 5);
  return { startBpm: start, targetBpm: bpm, factor: Math.round(factor * 100) };
}

// ---------- 獨創：和聲節奏趨勢、大跳位置與結尾確認（零算力規則式） ----------
function harmonicRhythmTrend(harmony) {
  const chords = harmony?.chords;
  if (!chords || chords.length < 4) return null;
  const lastBar = chords[chords.length - 1].bars[1];
  const halfBar = lastBar / 2;
  let c1 = 0, c2 = 0;
  for (const c of chords) {
    const mid = (c.bars[0] + c.bars[1]) / 2;
    if (mid <= halfBar) c1++; else c2++;
  }
  if (!c1 || !c2) return null;
  const trend = c2 > c1 * 1.3 ? "後半和聲變化轉密集" : c1 > c2 * 1.3 ? "前半和聲變化較密集" : "和聲節奏前後一致";
  return { first: c1, second: c2, trend };
}
function leapPlacement(notes) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 6) return null;
  let t = 0, onBeat = 0, offBeat = 0;
  for (let i = 1; i < mel.length; i++) {
    const d = Math.abs(mel[i].midi - mel[i - 1].midi);
    const start = t;
    t += Math.max(0.25, Math.round(mel[i - 1].beats * 4) / 4);
    if (d > 4) { if (Math.abs(start - Math.round(start)) < 0.01) onBeat++; else offBeat++; }
  }
  if (onBeat + offBeat < 2) return null;
  return { onBeat, offBeat };
}
function endingCheck(notes, harmony, keyInfo) {
  const mel = notes.filter(n => !n.grace);
  if (!mel.length || !keyInfo) return null;
  const SEMI = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
  const tonic = SEMI[keyInfo.name[0]] + (keyInfo.name.includes("#") ? 1 : 0);
  const lastChord = harmony?.chords?.length ? harmony.chords[harmony.chords.length - 1] : null;
  return {
    lastNote: mel[mel.length - 1].midi % 12 === tonic,
    lastChordTonic: lastChord ? lastChord.root === tonic : null,
    lastChordRom: lastChord?.rom ?? null,
  };
}

// ---------- 獨創：節奏均勻度、方向偏好與能量曲線（零算力規則式） ----------
function rhythmEvenness(notes) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 6) return null;
  const durs = mel.map(n => Math.max(0.25, Math.round(n.beats * 4) / 4));
  const mean = durs.reduce((a, b) => a + b, 0) / durs.length;
  const cv = Math.sqrt(durs.reduce((a, b) => a + (b - mean) ** 2, 0) / durs.length) / mean;
  const label = cv < 0.2 ? "均勻節奏" : cv < 0.5 ? "中等變化節奏" : "自由多變節奏";
  return { cv: Math.round(cv * 100) / 100, label };
}
function directionPreference(notes) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 6) return null;
  let up = 0, down = 0;
  for (let i = 1; i < mel.length; i++) {
    const d = mel[i].midi - mel[i - 1].midi;
    if (d > 0) up += d; else if (d < 0) down += -d;
  }
  if (up + down < 4) return null;
  const ratio = up / (up + down);
  const label = ratio > 0.58 ? "偏上行開展" : ratio < 0.42 ? "偏下行收束" : "上下行均衡";
  return { upRatio: Math.round(ratio * 100), label };
}
function energyCurve(notes, beatsPerBar) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 6) return null;
  const ev = []; let acc = 0;
  for (const n of mel) { const d = Math.max(0.25, Math.round(n.beats * 4) / 4); ev.push({ s: acc, midi: n.midi }); acc += d; }
  const bars = Math.max(1, Math.ceil(acc / beatsPerBar));
  if (bars < 2) return null;
  const vals = [];
  for (let b = 0; b < bars; b++) {
    const seg = ev.filter(x => x.s >= b * beatsPerBar && x.s < (b + 1) * beatsPerBar);
    if (!seg.length) { vals.push(0); continue; }
    vals.push(seg.length * (seg.reduce((a, x) => a + x.midi, 0) / seg.length));
  }
  return vals;
}

// ---------- 獨創：速度術語對照與裝飾音辨識（零算力規則式） ----------
const TEMPO_TABLE = [[24, "Larghissimo", "極緩板"], [45, "Grave", "莊板"], [60, "Largo", "廣板"], [66, "Larghetto", "小廣板"], [76, "Adagio", "慢板"], [88, "Andante", "行板"], [108, "Moderato", "中板"], [116, "Allegretto", "小快板"], [132, "Allegro", "快板"], [140, "Vivace", "活板"], [177, "Presto", "急板"]];
function tempoTermOf(bpm) {
  let prev = 0;
  for (const [max, term, zh] of TEMPO_TABLE) {
    if (bpm <= max) return { term, zh, range: `${prev || 1}–${max}` };
    prev = max;
  }
  return { term: "Prestissimo", zh: "最急板", range: "178+" };
}
function findOrnaments(notes) {
  const mel = notes.map((n, i) => ({ ...n, idx: i })).filter(n => !n.grace);
  if (!mel.length) return null;
  let trills = 0, turns = 0, first = -1;
  // 震音：連續 ≥4 個短音於兩音高間嚴格交替
  let i = 0;
  while (i < mel.length - 1) {
    const a = mel[i].midi, b = mel[i + 1].midi;
    if (a !== b && mel[i].beats <= 0.5 && mel[i + 1].beats <= 0.5) {
      let k = i, run = 0;
      while (k < mel.length && mel[k].beats <= 0.5 && mel[k].midi === (run % 2 === 0 ? a : b)) { run++; k++; }
      if (run >= 4) { trills++; if (first < 0) first = mel[i].idx; i += run; continue; }
    }
    i++;
  }
  // 迴音：四音短群 x, x±鄰音, x∓鄰音, x（上下環繞後回原音）
  for (let t = 0; t + 3 < mel.length; t++) {
    const s = mel.slice(t, t + 4);
    if (s.every(n => n.beats <= 1) && s[0].midi === s[3].midi) {
      const d1 = s[1].midi - s[0].midi, d2 = s[2].midi - s[0].midi;
      if (d1 * d2 < 0 && Math.abs(d1) <= 2 && Math.abs(d2) <= 2) { turns++; if (first < 0) first = s[0].idx; }
    }
  }
  const graces = notes.filter(n => n.grace).length;
  return { trills, turns, graces, first, total: trills + turns + graces };
}

// ---------- 獨創：和聲外聲部與對位評分（零算力規則式） ----------
function verticalSlices(notes) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 2) return [];
  let t = 0;
  const pts = [];
  for (const n of mel) {
    pts.push({ at: Math.round(t * 4) / 4, midis: n.chord && n.chord.length ? [n.midi, ...n.chord] : [n.midi] });
    t += Math.max(0.25, Math.round(n.beats * 4) / 4);
  }
  const map = new Map();
  for (const p of pts) {
    if (!map.has(p.at)) map.set(p.at, []);
    map.get(p.at).push(...p.midis);
  }
  return [...map.entries()].sort((a, b) => a[0] - b[0]).map(([at, ms]) => ({ at, top: Math.max(...ms), bottom: Math.min(...ms) }));
}
function outerVoiceAnalysis(notes) {
  const s = verticalSlices(notes);
  if (s.length < 2 || !s.some(x => x.top > x.bottom)) return null; // 單聲部或無縱向結構不判
  let par5 = 0, par8 = 0, wide = 0, contrary = 0, similar = 0;
  const ivs = [];
  for (let i = 0; i < s.length; i++) {
    const iv = s[i].top - s[i].bottom;
    ivs.push(iv);
    if (iv > 24) wide++;
    if (i > 0 && iv > 0 && ivs[i - 1] > 0) {
      const dS = s[i].top - s[i - 1].top, dB = s[i].bottom - s[i - 1].bottom;
      if (dS * dB < 0) contrary++; else if (dS * dB > 0) similar++;
      const prevIv = ivs[i - 1];
      if (dS !== 0 && dB !== 0 && dS * dB > 0) {
        if (iv % 12 === 0 && prevIv % 12 === 0) par8++;
        else if (iv % 12 === 7 && prevIv % 12 === 7) par5++;
      }
    }
  }
  const avg = ivs.reduce((a, b) => a + b, 0) / ivs.length;
  return { slices: s.length, par5, par8, wide, contrary, similar, avgGap: Math.round(avg) };
}
function counterpointScore(ov) {
  if (!ov) return null;
  let score = 100;
  score -= Math.min(60, (ov.par5 + ov.par8) * 15); // 平行五八度為對位大忌
  score -= Math.min(15, ov.wide * 3);
  const total = ov.contrary + ov.similar || 1;
  const contraryRatio = ov.contrary / total;
  if (contraryRatio >= 0.5) score += 5; // 反行豐富加分
  score = Math.max(0, Math.min(100, Math.round(score)));
  const grade = score >= 88 ? "優良（聲部進行乾淨）" : score >= 72 ? "良好（少量可改進處）" : score >= 55 ? "尚可（建議檢視聲部進行）" : "待改進（平行五八度過多）";
  const tips = [];
  if (ov.par5 + ov.par8 > 0) tips.push(`偵得平行五度 ${ov.par5} 次、平行八度 ${ov.par8} 次，建議改以反行或斜行化解`);
  if (ov.wide > 0) tips.push(`外聲部間隔逾兩個八度 ${ov.wide} 處，音響偏薄`);
  if (contraryRatio >= 0.5) tips.push("反行運動占比過半，聲部獨立性佳");
  return { score, grade, contraryRatio: Math.round(contraryRatio * 100), tips };
}

// ---------- 獨創：主題動機變形語法與和聲張力曲線（零算力規則式） ----------
function motifTransforms(notes) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 6) return null;
  const counts = { "原形": 0, "移調": 0, "倒影": 0, "逆行": 0, "逆行倒影": 0 };
  let aug = 0, dim = 0;
  for (let L = 4; L <= 5; L++) {
    for (let i = 0; i + L <= mel.length; i++) {
      for (let j = i + L; j + L <= mel.length; j++) {
        const pA = mel.slice(i, i + L).map(n => n.midi), pB = mel.slice(j, j + L).map(n => n.midi);
        const tA = mel.slice(i, i + L).map(n => n.beats), tB = mel.slice(j, j + L).map(n => n.beats);
        const n = pA.length;
        const samePitch = pA.every((v, k) => v === pB[k]);
        if (samePitch) {
          const ratio = tB[0] / tA[0];
          if (ratio !== 1 && tB.every((v, k) => Math.abs(v / tA[k] - ratio) < 1e-6)) { if (ratio > 1) aug++; else dim++; break; }
          if (tA.every((v, k) => v === tB[k])) { counts["原形"]++; break; }
          continue;
        }
        const shift = pB[0] - pA[0];
        const axis = pA[0] + pB[0];
        const retroAxis = pA[0] + pB[n - 1];
        if (shift !== 0 && pA.every((v, k) => pB[k] - v === shift)) { counts["移調"]++; break; }
        if (pA.every((v, k) => v + pB[k] === axis)) { counts["倒影"]++; break; }
        if (pB.every((v, k) => v === pA[n - 1 - k])) { counts["逆行"]++; break; }
        if (pB.every((v, k) => pA[n - 1 - k] + v === retroAxis)) { counts["逆行倒影"]++; break; }
      }
    }
  }
  const total = Object.values(counts).reduce((a, b) => a + b, 0) + aug + dim;
  if (total === 0) return null;
  return { counts, aug, dim, total };
}
function tensionCurve(notes, beatsPerBar) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 6) return null;
  let t = 0;
  const pts = [];
  for (const n of mel) {
    const b = Math.max(0.25, Math.round(n.beats * 4) / 4);
    pts.push({ at: t, midis: n.chord && n.chord.length ? [n.midi, ...n.chord] : [n.midi], beats: b });
    t += b;
  }
  const bars = Math.max(1, Math.ceil(t / beatsPerBar));
  if (bars < 2) return null;
  const DIS = new Set([1, 2, 6, 10, 11]); // 小二・大二・三全音・小七・大七為不協和音程類
  const vals = [];
  for (let b = 0; b < bars; b++) {
    const seg = pts.filter(x => x.at >= b * beatsPerBar && x.at < (b + 1) * beatsPerBar);
    if (!seg.length) { vals.push(0); continue; }
    let acc = 0, wsum = 0;
    for (const s of seg) {
      const ms = [...new Set(s.midis)];
      let d = 0;
      for (let a = 0; a < ms.length; a++) for (let c = a + 1; c < ms.length; c++) {
        if (DIS.has(Math.abs(ms[a] - ms[c]) % 12)) d++;
      }
      acc += d * s.beats; wsum += s.beats;
    }
    vals.push(wsum ? Math.round((acc / wsum) * 100) / 100 : 0);
  }
  return vals;
}

// ---------- 獨創：和聲配置建議與踏板提示（零算力規則式） ----------
function harmonizationSuggest(notes, beatsPerBar, keyInfo) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 6) return null;
  const tonic = keyInfo ? NOTE_NAMES.indexOf(keyInfo.name) : 0;
  const minor = keyInfo ? keyInfo.mode === "minor" : false;
  const TRIADS = minor
    ? [[0, [0, 3, 7], "i"], [3, [3, 7, 10], "III"], [5, [5, 8, 0], "iv"], [7, [7, 10, 2], "v"], [8, [8, 0, 3], "VI"], [10, [10, 2, 5], "VII"]]
    : [[0, [0, 4, 7], "I"], [2, [2, 5, 9], "ii"], [4, [4, 7, 11], "iii"], [5, [5, 9, 0], "IV"], [7, [7, 11, 2], "V"], [9, [9, 0, 4], "vi"]];
  const QUAL = minor ? { 0: "m", 3: "", 5: "m", 7: "m", 8: "", 10: "" } : { 0: "", 2: "m", 4: "m", 5: "", 7: "", 9: "m" };
  let t = 0;
  const bars = [];
  for (const n of mel) { const b = Math.floor(t / beatsPerBar); (bars[b] = bars[b] || []).push(n); t += Math.max(0.25, Math.round(n.beats * 4) / 4); }
  const out = [];
  for (let b = 0; b < bars.length; b++) {
    if (!bars[b]) continue;
    const w = new Array(12).fill(0);
    for (const n of bars[b]) w[n.midi % 12] += n.beats;
    let best = null;
    for (const [deg, pcs, roman] of TRIADS) {
      const score = pcs.reduce((a, p) => a + w[(tonic + p) % 12], 0);
      if (!best || score > best.score) best = { score, chord: NOTE_NAMES[(tonic + deg) % 12] + QUAL[deg], roman };
    }
    out.push({ bar: b + 1, chord: best.chord, roman: best.roman });
  }
  if (out.length < 2) return null;
  // 終止式修飾：末音為主音時，末二小節配置 V–I 收束
  const lastBar = bars.filter(Boolean).pop() || [];
  const endsTonic = lastBar.length > 0 && lastBar[lastBar.length - 1].midi % 12 === tonic % 12;
  if (endsTonic && out.length >= 2) {
    out[out.length - 1] = { ...out[out.length - 1], chord: NOTE_NAMES[tonic] + QUAL[0], roman: minor ? "i" : "I" };
    if (out[out.length - 2].roman !== "V" && out[out.length - 2].roman !== "v") out[out.length - 2] = { ...out[out.length - 2], chord: NOTE_NAMES[(tonic + 7) % 12] + (minor ? "m" : ""), roman: minor ? "v" : "V" };
  }
  return { bars: out, endsTonic };
}
function functionalTimeline(notes, beatsPerBar, keyInfo) {
  const h = harmonizationSuggest(notes, beatsPerBar, keyInfo);
  if (!h) return null;
  const FN = { "I": "主", "i": "主", "IV": "下屬", "iv": "下屬", "V": "屬", "v": "屬" };
  const seq = h.bars.map(b => ({ ...b, fn: FN[b.roman] || "中介" }));
  const counts = {};
  for (const s of seq) counts[s.fn] = (counts[s.fn] || 0) + 1;
  const total = seq.length;
  const tips = [`共 ${total} 小節功能標記：主 ${counts["主"] || 0}、下屬 ${counts["下屬"] || 0}、屬 ${counts["屬"] || 0}、中介 ${counts["中介"] || 0}`];
  if ((counts["屬"] || 0) / total < 0.15) tips.push("屬功能占比偏低，張力不足，可在樂句中段補 V 或屬七和弦");
  if ((counts["下屬"] || 0) / total < 0.1) tips.push("下屬功能稀少，色彩較單一，可適度加入 IV 使進行更圓潤");
  const trans = seq.slice(1).filter((x, i) => x.fn !== seq[i].fn).length;
  tips.push(trans > 0 ? `功能轉換 ${trans} 次（平均每 ${(total / trans).toFixed(1)} 小節一次）` : "全曲功能單一，建議引入對比功能以塑形");
  if (h.endsTonic) tips.push("曲末以屬到主收束，功能封閉完整");
  return { seq, counts, tips };
}
