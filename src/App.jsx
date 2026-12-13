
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

let A4_REF = 440; // 參考音準 A4（Hz）：鋼琴調音偏差或特殊音準場合可調，偵測與播放同步套用
function freqToMidi(f) {
  if (!f || f < 40 || f > 4200) return null;
  const m = Math.round(69 + 12 * Math.log2(f / A4_REF));
  return m >= 21 && m <= 108 ? m : null;
}
function midiToFreq(m) { return A4_REF * Math.pow(2, (m - 69) / 12); }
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
function chromaticDepth(notes, keyInfo) {
  const mel = notes.map((n, i) => ({ ...n, idx: i })).filter(n => !n.grace);
  if (mel.length < 6 || !keyInfo) return null;
  const tonic = NOTE_NAMES.indexOf(keyInfo.name) % 12;
  const minor = keyInfo.mode === "minor";
  const pcs = new Set((minor ? [0, 2, 3, 5, 7, 8, 10] : [0, 2, 4, 5, 7, 9, 11]).map(p => (tonic + p) % 12));
  const items = [];
  for (let k = 0; k < mel.length; k++) {
    const n = mel[k];
    if (pcs.has(n.midi % 12)) continue;
    const prev = mel[k - 1], next = mel[k + 1];
    let kind = "其他半音";
    if (prev && next && Math.abs(prev.midi - n.midi) === 1 && Math.abs(next.midi - n.midi) === 1) kind = "半音經過音";
    else if (next && Math.abs(next.midi - n.midi) === 1 && pcs.has(next.midi % 12)) kind = minor && (n.midi % 12) === (tonic + 11) % 12 ? "和聲小調導音" : "離調導音";
    items.push({ idx: n.idx, name: NOTE_NAMES[n.midi % 12], kind });
  }
  if (!items.length) return { items, ratio: 0, tips: ["全曲音高皆屬調內音，調性純淨，無離調色彩"] };
  const ratio = items.length / mel.length;
  const tips = [`調外音 ${items.length} 音（占 ${(ratio * 100).toFixed(0)}%）`];
  const lead = items.filter(i => i.kind.indexOf("導音") >= 0).length;
  if (lead) tips.push(`偵得 ${lead} 個導音型調外音，指向離調或屬和弦借用，可對照轉調偵測結果`);
  if (ratio > 0.2) tips.push("半音化程度高，具晚期浪漫或爵士色彩，注意力度與踏板順帶處理");
  else if (ratio > 0.05) tips.push("適度調外音帶來色彩變化，屬常見離調裝飾");
  else tips.push("調外音零星，調性中心穩固");
  tips.push("調外音通常輕觸快過，可對照斷奏連奏建議決定觸鍵");
  return { items, ratio, tips };
}
function structurePlan(notes, beatsPerBar, fnTimeline) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 8) return null;
  let t = 0;
  const bars = [];
  for (const n of mel) { const b = Math.floor(t / beatsPerBar); (bars[b] = bars[b] || []).push(n); t += Math.max(0.25, Math.round(n.beats * 4) / 4); }
  const nb = bars.filter(Boolean).length;
  if (nb < 4) return null;
  const groups = [];
  for (let g = 0; g < 4; g++) {
    const from = Math.floor(nb * g / 4), to = Math.max(from, Math.floor(nb * (g + 1) / 4) - 1);
    const ns = bars.slice(from, to + 1).flat();
    const avg = ns.reduce((s, n) => s + n.midi, 0) / ns.length;
    const hi = Math.max(...ns.map(n => n.midi));
    const lo = Math.min(...ns.map(n => n.midi));
    groups.push({ label: ["起", "承", "轉", "合"][g], from: from + 1, to: to + 1, avg, range: hi - lo, hi });
  }
  if (groups.length < 4) return null;
  const peak = groups.reduce((a, b) => b.hi > a.hi ? b : a, groups[0]);
  const tips = [`四段結構：起（第 ${groups[0].from}–${groups[0].to} 小節）、承（第 ${groups[1].from}–${groups[1].to} 小節）、轉（第 ${groups[2].from}–${groups[2].to} 小節）、合（第 ${groups[3].from}–${groups[3].to} 小節）`];
  if (peak.label === "轉") tips.push("高潮位於第三段（轉），符合起承轉合黃金比例");
  else tips.push(`全曲最高音出現於「${peak.label}」段，屬${peak.label === "合" ? "尾段昇華" : "前置高潮"}型結構`);
  tips.push(groups[1].avg > groups[0].avg ? "第二段（承）均值音高上揚，延續並堆疊首段素材" : "第二段（承）音區回落，屬對答式句法");
  if (fnTimeline && fnTimeline.seq.length) {
    const lastFn = fnTimeline.seq[fnTimeline.seq.length - 1].fn;
    tips.push(lastFn === "主" ? "末段回歸主功能，結構收束完整（合）" : "末段非主功能收束，屬開放式結尾");
  }
  return { groups, tips };
}
function chordVoicingStats(notes) {
  const T = [
    [[0, 4, 7], "大"], [[0, 3, 7], "小"], [[0, 3, 6], "減"], [[0, 4, 8], "增"],
    [[0, 4, 7, 10], "屬七"], [[0, 3, 7, 10], "小七"], [[0, 3, 6, 10], "半減七"], [[0, 4, 7, 11], "大七"], [[0, 3, 7, 11], "小大七"],
  ];
  const evs = notes.filter(n => n.chord && n.chord.length >= 2 && !n.grace);
  if (evs.length < 3) return null;
  const inv = { "根位": 0, "第一轉位": 0, "第二轉位": 0, "第三轉位": 0, "其他": 0 };
  const qual = {};
  for (const n of evs) {
    const pitches = [n.midi, ...n.chord];
    const pcs = [...new Set(pitches.map(p => p % 12))].sort((a, b) => a - b);
    if (pcs.length < 3) continue;
    let found = null;
    outer: for (const root of pcs) {
      for (const [tpl, name] of T) {
        if (tpl.length !== pcs.length) continue;
        const rel = pcs.map(p => (p - root + 12) % 12);
        if (tpl.every(t => rel.includes(t))) {
          const bass = Math.min(...pitches) % 12;
          const off = (bass - root + 12) % 12;
          const iv = off === 0 ? "根位" : off === 4 || off === 3 ? "第一轉位" : off === 7 ? "第二轉位" : off === 10 || off === 11 ? "第三轉位" : "其他";
          found = { name, iv };
          break outer;
        }
      }
    }
    if (!found) continue;
    inv[found.iv]++;
    qual[found.name] = (qual[found.name] || 0) + 1;
  }
  const total = inv["根位"] + inv["第一轉位"] + inv["第二轉位"] + inv["第三轉位"] + inv["其他"];
  if (!total) return null;
  const tips = [`偵得 ${total} 個三音以上和絃：根位 ${inv["根位"]}、一轉 ${inv["第一轉位"]}、二轉 ${inv["第二轉位"]}${inv["第三轉位"] ? `、三轉 ${inv["第三轉位"]}` : ""}${inv["其他"] ? `、其他 ${inv["其他"]}` : ""}`];
  if (inv["根位"] / total > 0.7) tips.push("根位占比逾七成，低音穩固但略顯呆板，可適度以第一轉位柔化連接");
  if ((inv["第一轉位"] + inv["第二轉位"]) / total > 0.4) tips.push("轉位使用頻繁，低音線條流動性佳，可對照低音線條分析檢視走向");
  const qTop = Object.entries(qual).sort((a, b) => b[1] - a[1]);
  tips.push(`品質分布：${qTop.map(([k, v]) => `${k} ${v}`).join("、")}`);
  if (qual["屬七"] || qual["大七"] || qual["小七"]) tips.push("偵得七和弦，具爵士或浪漫色彩，注意七音解決傾向");
  if (qual["減"] || qual["增"]) tips.push("含減或增三和弦，張力色彩明顯，檢視其解決方向");
  return { total, inv, qual, tips };
}
function pedalHints(notes, beatsPerBar) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 6) return null;
  let t = 0;
  const barSets = [];
  for (const n of mel) { const b = Math.floor(t / beatsPerBar); (barSets[b] = barSets[b] || new Set()).add(n.midi % 12); t += Math.max(0.25, Math.round(n.beats * 4) / 4); }
  const sets = barSets.filter(Boolean);
  if (sets.length < 2) return null;
  let changes = 0;
  for (let i = 1; i < sets.length; i++) if (![...sets[i]].every(p => sets[i - 1].has(p)) || ![...sets[i - 1]].every(p => sets[i].has(p))) changes++;
  let runs = 0, i = 0;
  while (i < mel.length - 1) {
    if (Math.abs(mel[i + 1].midi - mel[i].midi) === 1 && mel[i].beats <= 0.5) {
      let r = 1;
      while (i + r < mel.length && Math.abs(mel[i + r].midi - mel[i + r - 1].midi) === 1 && mel[i + r].beats <= 0.5) r++;
      if (r >= 4) { runs++; i += r; continue; }
    }
    i++;
  }
  const tips = [];
  tips.push(`建議每小節或和弦變化處換踏板，全曲約 ${Math.max(1, changes)} 次和聲邊界`);
  if (runs > 0) tips.push(`偵得半音快速經過 ${runs} 段，該段建議淺踏板或抖動換踏板避免渾濁`);
  if (mel.filter(n => n.chord && n.chord.length).length > 0) tips.push("和弦齊奏處可用全踏板延展共鳴，注意換踏板與和弦同步");
  return { changes: Math.max(1, changes), runs, tips };
}

// ---------- 獨創：調性色彩情緒與動態力度建議整合（零算力規則式） ----------
const KEY_MOODS = {
  major: { "C": "純真明朗", "G": "田園歡欣", "D": "勝利宏亮", "A": "明亮自信", "E": "光輝燦爛", "B": "狂熱鮮明", "F": "田園牧歌", "Bb": "莊嚴宏偉", "Eb": "宏偉崇高", "Ab": "溫暖慈愛", "Db": "奢華夢幻", "F#": "激昂神秘" },
  minor: { "A": "憂鬱純真", "E": "悲嘆哀愁", "B": "陰暗神秘", "F#": "陰鬱深沉", "C#": "深切激情", "G#": "不安掙扎", "D": "莊嚴肅穆", "G": "陰鬱悲愴", "C": "莊重哀傷", "F": "壓抑沉痛", "Bb": "幽思懷舊", "Eb": "悲壯抗爭" },
};
function keyMood(keyInfo) {
  if (!keyInfo) return null;
  const tab = keyInfo.mode === "minor" ? KEY_MOODS.minor : KEY_MOODS.major;
  const word = tab[keyInfo.name] || (keyInfo.mode === "minor" ? "深沉內省" : "明亮開朗");
  return { word, mood: keyInfo.mode === "minor" ? "內斂、沉思、戲劇性" : "開朗、光明、外向" };
}
function dynSuggest(notes) {
  const mel = notes.map((n, i) => ({ ...n, idx: i })).filter(n => !n.grace);
  if (mel.length < 8) return null;
  let climax = 0;
  for (let i = 1; i < mel.length; i++) if (mel[i].midi > mel[climax].midi) climax = i;
  const sugg = [{ at: mel[0].idx, text: "mp", reason: "樂曲開端，以中弱起音鋪陳" }];
  if (climax > 0 && climax < mel.length - 1) sugg.push({ at: mel[climax].idx, text: "f", reason: "全曲最高音，高潮處以強音突顯" });
  if (mel.length >= 16) sugg.push({ at: mel[Math.floor(mel.length / 2)].idx, text: "cresc.", reason: "中段轉折，漸強推進至後半" });
  const tail = mel.slice(-4);
  const descending = tail.length >= 2 && tail[tail.length - 1].midi < tail[0].midi;
  sugg.push({ at: mel[mel.length - 1].idx, text: descending ? "p" : "mf", reason: descending ? "結尾下行收束，漸弱收尾" : "結尾平穩，中強收束" });
  return sugg;
}

// ---------- 獨創：聲部編織建議與練習分段策略（零算力規則式） ----------
function textureAdvice(notes) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 6) return null;
  const s = verticalSlices(notes);
  if (s.length < 2) return null;
  const vertical = s.filter(x => x.top > x.bottom).length;
  const ratio = vertical / s.length;
  const chordNotes = mel.filter(n => n.chord && n.chord.length).length;
  const handed = mel.filter(n => n.hand).length;
  let texture, tips;
  if (ratio < 0.15 && chordNotes === 0) {
    texture = "單音織體";
    tips = ["全曲以單旋律線進行，可搭配「和聲配置建議」之左手和弦伴奏豐富織體", "右手保持歌唱性連奏，注意樂句呼吸"];
  } else if (chordNotes >= mel.length * 0.3 || (handed > 0 && ratio < 0.4)) {
    texture = "主音織體（和弦伴奏）";
    tips = ["旋律與和弦齊奏並進，注意伴奏音量勿蓋過旋律聲部", "和弦整齊落鍵，並依「踏板提示」同步換踏板"];
  } else {
    texture = "複音織體（聲部交織）";
    tips = ["建議先分手慢練再合手，注意聲部平衡", "留意外聲部與對位評分建議，避免聲部互相干擾"];
  }
  return { texture, verticalRatio: Math.round(ratio * 100), tips };
}
function practiceSegments(notes, beatsPerBar) {
  const mel = notes.map((n, i) => ({ ...n, idx: i })).filter(n => !n.grace);
  if (mel.length < 8) return null;
  let t = 0;
  const segs = [];
  for (const n of mel) { const b = Math.floor(t / (beatsPerBar * 4)); (segs[b] = segs[b] || []).push(n); t += Math.max(0.25, Math.round(n.beats * 4) / 4); }
  let groups = segs.filter(Boolean);
  if (!groups.length) return null;
  const totalBars = Math.ceil(t / beatsPerBar);
  if (totalBars < 8 && groups.length === 1) {
    // 短曲切半成兩段
    const mid = Math.floor(groups[0].length / 2);
    groups = [groups[0].slice(0, mid), groups[0].slice(mid)].filter(g => g.length);
    if (groups.length < 2) return null;
  }
  const CN = ["一", "二", "三", "四", "五", "六", "七", "八"];
  const out = groups.map((g, i) => {
    let leaps = 0;
    for (let k = 1; k < g.length; k++) if (Math.abs(g[k].midi - g[k - 1].midi) > 5) leaps++;
    const density = g.length / Math.max(1, g.reduce((a, n) => a + n.beats, 0));
    return { label: `第${CN[i] || i + 1}段`, range: `第 ${g[0].idx + 1}–${g[g.length - 1].idx + 1} 音`, firstIdx: g[0].idx, lastIdx: g[g.length - 1].idx, leaps, difficulty: leaps * 2 + Math.round(density * 4), count: g.length };
  });
  const order = [...out].sort((a, b) => b.difficulty - a.difficulty).map(s => s.label);
  return {
    segments: out, order,
    tips: [
      `建議練習順序（難度由高至低）：${order.join(" → ")}`,
      "每段先以 50–60% 慢速分手練習，穩定後逐次提速 10%",
      "難段可點「設為循環」以 A-B 循環反覆練習",
    ],
  };
}

// ---------- 獨創：手位安排建議與調性轉換練習（零算力規則式） ----------
function handPositionAdvice(notes) {
  const mel = notes.map((n, i) => ({ ...n, idx: i })).filter(n => !n.grace);
  if (mel.length < 6) return null;
  const blocks = [];
  let cur = null;
  for (let k = 0; k < mel.length; k++) {
    const n = mel[k];
    if (!cur) { cur = { lo: n.midi, hi: n.midi, from: n.idx, to: n.idx, count: 1 }; continue; }
    const span = Math.max(cur.hi, n.midi) - Math.min(cur.lo, n.midi);
    const leap = Math.abs(n.midi - mel[k - 1].midi);
    if (span > 7 || leap > 12) { blocks.push(cur); cur = { lo: n.midi, hi: n.midi, from: n.idx, to: n.idx, count: 1 }; }
    else { cur.lo = Math.min(cur.lo, n.midi); cur.hi = Math.max(cur.hi, n.midi); cur.to = n.idx; cur.count++; }
  }
  if (cur) blocks.push(cur);
  if (!blocks.length) return null;
  const shifts = blocks.length - 1;
  const widest = blocks.reduce((a, b) => b.hi - b.lo > a.hi - a.lo ? b : a, blocks[0]);
  const tips = [];
  if (shifts > 0) tips.push(`偵得 ${shifts} 次手位轉換，轉換處提前以拇指穿指或整手平移準備`);
  else tips.push("全曲可於單一手位內完成，五指原位即可彈奏");
  if (widest.hi - widest.lo > 7) tips.push(`最寬區塊跨 ${widest.hi - widest.lo} 半音，需擴指或換位`);
  tips.push("配合指法建議引擎之指法上標，轉換段先慢練指法銜接");
  return { blocks, shifts, tips };
}
function handsBalance(notes) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 4) return null;
  const rs = mel.filter(n => !(n.hand ? n.hand === "L" : n.midi < 60));
  const ls = mel.filter(n => (n.hand ? n.hand === "L" : n.midi < 60));
  if (!rs.length || !ls.length) return { tips: ["目前僅偵得單一聲部，建議以左手加入伴奏音型（和弦分解或低音），以練習力度層次"] };
  const rAvg = rs.reduce((s, n) => s + n.midi, 0) / rs.length;
  const lAvg = ls.reduce((s, n) => s + n.midi, 0) / ls.length;
  const rDur = rs.reduce((s, n) => s + durOfNote(n), 0);
  const lDur = ls.reduce((s, n) => s + durOfNote(n), 0);
  const tips = [`右手 ${rs.length} 音（均值音高 ${rAvg.toFixed(1)}）、左手 ${ls.length} 音（均值音高 ${lAvg.toFixed(1)}）`];
  if (rAvg - lAvg < 5) tips.push("雙手音域過近（低於五度），建議左手移低或右手移高，拉開音域層次避免音響渾濁");
  if (ls.length > rs.length * 1.4) tips.push("左手音符密度明顯高於右手，建議左手控制於 mp 力度，使旋律清晰浮現");
  else if (rs.length > ls.length * 1.4) tips.push("右手密度較高，左手長音須以腕部支撐維持共鳴，避免搶拍");
  if (lDur > rDur * 1.2) tips.push("左手總時值較長，搭配踏板時注意低音不要糊化");
  tips.push("建議力度配置：旋律手 mf、伴奏手 mp，先分手以目標力度慢練，再合手整合");
  return { rs: rs.length, ls: ls.length, tips };
}
function transpositionPractice(notes, keyInfo) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 6 || !keyInfo) return null;
  const tonic = NOTE_NAMES.indexOf(keyInfo.name);
  const minor = keyInfo.mode === "minor";
  const best = (target) => {
    let steps = ((target - tonic) % 12 + 12) % 12;
    if (steps > 6) steps -= 12; // 取最短旋轉路徑（±6 內）
    return steps;
  };
  const targets = [
    { label: minor ? "關係大調" : "關係小調", pc: (tonic + (minor ? 3 : -3) + 12) % 12, mode: minor ? "major" : "minor" },
    { label: "屬調", pc: (tonic + 7) % 12, mode: keyInfo.mode },
    { label: "下屬調", pc: (tonic + 5) % 12, mode: keyInfo.mode },
    { label: "上移半音", pc: (tonic + 1) % 12, mode: keyInfo.mode },
  ];
  return targets.map(t => ({ label: t.label, name: NOTE_NAMES[t.pc] + (t.mode === "minor" ? " 小調" : " 大調"), steps: best(t.pc) }));
}

// ---------- 獨創：視奏難度評估與和聲聽寫訓練（零算力規則式） ----------
function sightReadingLevel(notes, bpm, keyInfo, handShifts) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 6) return null;
  const fifths = keyInfo ? Math.abs(keyInfo.fifths) : 0;
  const lo = Math.min(...mel.map(n => n.midi)), hi = Math.max(...mel.map(n => n.midi));
  let leapish = 0, black = 0;
  for (let i = 0; i < mel.length; i++) {
    if (i > 0 && Math.abs(mel[i].midi - mel[i - 1].midi) > 2) leapish++;
    if ([1, 3, 6, 8, 10].includes(mel[i].midi % 12)) black++;
  }
  const uniqDur = new Set(mel.map(n => Math.max(0.25, Math.round(n.beats * 4) / 4))).size;
  const sub = (v, bands) => { let s = 1; for (const b of bands) if (v > b) s++; return s; };
  const aspects = [
    { label: "調號", sub: sub(fifths, [0, 1, 2, 3, 4, 5, 6]), note: `升降號 ${fifths} 個` },
    { label: "音域", sub: sub(hi - lo, [9, 12, 16, 20, 24, 29, 34]), note: `跨 ${hi - lo} 半音` },
    { label: "跳進", sub: sub(leapish / mel.length, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]), note: `跳進占比 ${Math.round((leapish / mel.length) * 100)}%` },
    { label: "節奏", sub: sub(uniqDur, [1, 2, 3, 4, 5, 6, 7]), note: `${uniqDur} 種時值` },
    { label: "黑鍵", sub: sub(black / mel.length, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]), note: `黑鍵占比 ${Math.round((black / mel.length) * 100)}%` },
    { label: "手位", sub: sub(handShifts, [0, 1, 2, 3, 4, 6, 8]), note: `轉換 ${handShifts} 次` },
    { label: "速度", sub: sub(bpm, [60, 76, 88, 100, 112, 126, 140]), note: `${bpm} BPM` },
  ];
  const avg = aspects.reduce((a, b) => a + b.sub, 0) / aspects.length;
  const level = Math.max(1, Math.min(8, Math.round(avg)));
  const band = level <= 2 ? "入門" : level <= 4 ? "初級" : level <= 6 ? "中級" : "高級";
  return { level, band, aspects };
}
function dictRound(keyInfo, level = 2) {
  const tonic = keyInfo ? NOTE_NAMES.indexOf(keyInfo.name) : 0;
  const minor = keyInfo ? keyInfo.mode === "minor" : false;
  let TRIADS = minor
    ? [["i", 0, [3, 7]], ["III", 3, [4, 7]], ["iv", 5, [3, 7]], ["v", 7, [3, 7]], ["VI", 8, [4, 7]], ["VII", 10, [4, 7]], ["vii°", 11, [3, 6]]]
    : [["I", 0, [4, 7]], ["ii", 2, [3, 7]], ["iii", 4, [3, 7]], ["IV", 5, [4, 7]], ["V", 7, [4, 7]], ["vi", 9, [3, 7]], ["vii°", 11, [3, 6]]];
  if (level === 1) TRIADS = TRIADS.filter(t => ["I", "IV", "V", "i", "iv", "v"].includes(t[0]));
  if (level === 2) TRIADS = TRIADS.filter(t => t[0] !== "vii°");
  const pick = TRIADS[Math.floor(Math.random() * TRIADS.length)];
  let root = 60 + (tonic + pick[1]) % 12;
  if (root > 71) root -= 12;
  return { roman: pick[0], midis: [root, root + pick[2][0], root + pick[2][1]], options: TRIADS.map(t => t[0]), minor };
}

// ---------- 獨創：旋律聽寫與終止式聽辨訓練（零算力規則式） ----------
function melodicRound(keyInfo, level = 2) {
  const tonic = keyInfo ? NOTE_NAMES.indexOf(keyInfo.name) : 0;
  const scale = (keyInfo && keyInfo.mode === "minor") ? [0, 2, 3, 5, 7, 8, 10] : [0, 2, 4, 5, 7, 9, 11];
  const MOVES = level === 1 ? [-1, 1] : level === 3 ? [-3, -2, -1, 1, 2, 3] : [-2, -1, 1, 2];
  let deg = 2 + Math.floor(Math.random() * 3);
  const degs = [deg];
  for (let k = 0; k < 3; k++) {
    let d, nd;
    do { d = MOVES[Math.floor(Math.random() * MOVES.length)]; nd = deg + d; } while (nd < 0 || nd > 6);
    deg = nd; degs.push(deg);
  }
  const midis = degs.map(dg => { let m = 60 + (tonic + scale[dg]) % 12 + 12 * Math.floor(dg / 7); if (m > 76) m -= 12; return m; });
  const label = degs.slice(1).map((dg, k) => dg - degs[k] > 0 ? `上${dg - degs[k]}級` : `下${degs[k] - dg}級`).join("・");
  const opts = new Set([label]);
  while (opts.size < 4) {
    const dd = degs.slice(1).map((dg, k) => (Math.random() < 0.5 ? degs[k] - dg : [-2, -1, 1, 2][Math.floor(Math.random() * 4)]));
    opts.add(dd.map((v, k) => v > 0 ? `上${v}級` : v < 0 ? `下${-v}級` : "同級").join("・"));
  }
  return { label, options: [...opts], midis };
}
function cadenceRound(keyInfo, level = 2) {
  const tonic = keyInfo ? NOTE_NAMES.indexOf(keyInfo.name) : 0;
  const minor = keyInfo ? keyInfo.mode === "minor" : false;
  const third = minor ? 3 : 4;
  const pcs = minor ? [0, 2, 3, 5, 7, 8, 10] : [0, 2, 4, 5, 7, 9, 11];
  const tri = (deg, quality) => {
    let root = 60 + (tonic + pcs[deg]) % 12; if (root > 71) root -= 12;
    return [root, root + quality, root + 7];
  };
  const I = tri(0, third), V = tri(4, third), IV = tri(3, third), vi = tri(5, minor ? 4 : 3);
  const CADENCES = [
    { name: "正格終止（V–I）", seq: [V, I] },
    { name: "教會終止（IV–I）", seq: [IV, I] },
    { name: "半終止（I–V）", seq: [I, V] },
    { name: "假終止（V–vi）", seq: [V, vi] },
  ];
  const POOL = level === 1 ? CADENCES.filter(c => c.name.includes("正格") || c.name.includes("半終止")) : CADENCES;
  const pick = POOL[Math.floor(Math.random() * POOL.length)];
  return { answer: pick.name, seq: pick.seq, options: POOL.map(c => c.name) };
}

// ---------- 獨創：節奏聽寫與音程聽辨訓練（零算力規則式） ----------
const RHY_PATTERNS = [
  { label: "1・1・1・1", beats: [1, 1, 1, 1] },
  { label: "2・1・1", beats: [2, 1, 1] },
  { label: "1・1・2", beats: [1, 1, 2] },
  { label: "2・2", beats: [2, 2] },
  { label: "1・1½・1・½", beats: [1, 1.5, 1, 0.5] },
  { label: "1½・1½・1", beats: [1.5, 1.5, 1] },
  { label: "½・½・1・1・1", beats: [0.5, 0.5, 1, 1, 1] },
  { label: "4", beats: [4] },
];
function rhythmRound(level = 2) {
  const pool = level === 1 ? RHY_PATTERNS.slice(0, 4) : RHY_PATTERNS;
  const pick = pool[Math.floor(Math.random() * pool.length)];
  const opts = new Set([pick.label]);
  let gi = 0;
  while (opts.size < 4 && gi++ < 24) opts.add(pool[(pool.indexOf(pick.label) + gi * 3) % pool.length].label);
  return { answer: pick.label, beats: pick.beats, options: [...opts] };
}
function intervalRound(level = 2) {
  const SET = level === 1
    ? [[2, "大二度"], [4, "大三度"], [7, "完全五度"], [12, "完全八度"]]
    : level === 3
    ? [[1, "小二度"], [2, "大二度"], [3, "小三度"], [4, "大三度"], [7, "完全五度"], [9, "大六度"], [11, "大七度"], [12, "完全八度"]]
    : [[2, "大二度"], [4, "大三度"], [5, "完全四度"], [7, "完全五度"], [9, "大六度"], [12, "完全八度"]];
  const pick = SET[Math.floor(Math.random() * SET.length)];
  let base = 60 + Math.floor(Math.random() * 13);
  if (base + pick[0] > 84) base -= 12;
  return { answer: pick[1], midis: [base, base + pick[0]], options: SET.map(s => s[1]) };
}

// ---------- 獨創：音階視奏訓練與調式聽寫（零算力規則式） ----------
const SCALES = [
  { label: "大音階", pcs: [0, 2, 4, 5, 7, 9, 11] },
  { label: "自然小音階", pcs: [0, 2, 3, 5, 7, 8, 10] },
  { label: "和聲小音階", pcs: [0, 2, 3, 5, 7, 8, 11] },
  { label: "大調五聲音階", pcs: [0, 2, 4, 7, 9] },
  { label: "藍調音階", pcs: [0, 3, 5, 6, 7, 10] },
];
function scaleRound(level = 2) {
  const pool = level === 1 ? SCALES.filter(s => ["大音階", "自然小音階", "大調五聲音階"].includes(s.label)) : SCALES;
  const pick = pool[Math.floor(Math.random() * pool.length)];
  const tonic = Math.floor(Math.random() * 12);
  let root = 60 + tonic; if (root > 65) root -= 12;
  const midis = [root, ...pick.pcs.slice(1).map(p => root + p), root + 12];
  return { answer: pick.label, midis, options: pool.map(s => s.label) };
}
const MODES = [
  { label: "多利安", pcs: [0, 2, 3, 5, 7, 9, 10] },
  { label: "弗里吉安", pcs: [0, 1, 3, 5, 7, 8, 10] },
  { label: "利迪安", pcs: [0, 2, 4, 6, 7, 9, 11] },
  { label: "米索利迪安", pcs: [0, 2, 4, 5, 7, 9, 10] },
  { label: "伊奧利安", pcs: [0, 2, 3, 5, 7, 8, 10] },
  { label: "洛克里安", pcs: [0, 1, 3, 5, 6, 8, 10] },
];
function modeRound(level = 2) {
  const pool = level === 1 ? MODES.filter(m => ["伊奧利安", "多利安", "利迪安", "米索利迪安"].includes(m.label)) : MODES;
  const pick = pool[Math.floor(Math.random() * pool.length)];
  // 同主音 C 上行五音級＋主音高八度收尾，凸顯調式色彩
  const midis = [60 + pick.pcs[0], 60 + pick.pcs[1], 60 + pick.pcs[2], 60 + pick.pcs[3], 60 + pick.pcs[4], 60 + pick.pcs[0] + 12];
  const opts = new Set([pick.label]);
  let gi = 0;
  while (opts.size < 4 && gi++ < 24) opts.add(pool[(pool.indexOf(pick.label) + gi) % pool.length].label);
  return { answer: pick.label, midis, options: [...opts] };
}

// ---------- 獨創：和弦轉位聽辨與拍子聽寫（零算力規則式） ----------
function inversionRound(level = 2) {
  const rootPc = Math.floor(Math.random() * 12);
  let root = 60 + rootPc; if (root > 67) root -= 12;
  const third = root + 4, fifth = root + 7;
  const all = [
    { label: "根音位置", midis: [root, third, fifth] },
    { label: "第一轉位（六和弦）", midis: [third, fifth, root + 12] },
    { label: "第二轉位（四六和弦）", midis: [fifth, root + 12, third + 12] },
  ];
  const forms = level === 1 ? all.slice(0, 2) : all;
  const pick = forms[Math.floor(Math.random() * forms.length)];
  return { answer: pick.label, midis: pick.midis, options: forms.map(f => f.label) };
}
function meterRound(level = 2) {
  const AC = 74, UN = 60;
  const all = [
    { label: "4/4 拍", seq: [{ midi: AC, beats: 1 }, { midi: UN, beats: 1 }, { midi: UN, beats: 1 }, { midi: UN, beats: 1 }] },
    { label: "3/4 拍", seq: [{ midi: AC, beats: 1 }, { midi: UN, beats: 1 }, { midi: UN, beats: 1 }] },
    { label: "6/8 拍", seq: [{ midi: AC, beats: 0.5 }, { midi: UN, beats: 0.5 }, { midi: UN, beats: 0.5 }, { midi: AC, beats: 0.5 }, { midi: UN, beats: 0.5 }, { midi: UN, beats: 0.5 }] },
  ];
  const forms = level === 1 ? all.slice(0, 2) : all;
  const pick = forms[Math.floor(Math.random() * forms.length)];
  return { answer: pick.label, seq: pick.seq, options: forms.map(f => f.label) };
}

// ---------- 獨創：和弦品質聽辨（大小增減三和絃，零算力規則式） ----------
function chordQualityRound(level = 2) {
  const SET = [
    { label: "大三和弦", pcs: [0, 4, 7] },
    { label: "小三和弦", pcs: [0, 3, 7] },
    { label: "減三和弦", pcs: [0, 3, 6] },
    { label: "增三和弦", pcs: [0, 4, 8] },
  ];
  const pool = level === 1 ? SET.slice(0, 2) : level === 2 ? SET.slice(0, 3) : SET;
  const pick = pool[Math.floor(Math.random() * pool.length)];
  let base = 60 + Math.floor(Math.random() * 12);
  if (base > 67) base -= 12;
  return { answer: pick.label, midis: pick.pcs.map(p => base + p), options: pool.map(s => s.label) };
}

// ---------- 獨創：和弦進行聽辨（三至四和弦進行，零算力規則式） ----------
function progressionRound(keyInfo, level = 2) {
  const tonic = keyInfo ? NOTE_NAMES.indexOf(keyInfo.name) : 0;
  const minor = keyInfo ? keyInfo.mode === "minor" : false;
  const pcs = minor ? [0, 2, 3, 5, 7, 8, 10] : [0, 2, 4, 5, 7, 9, 11];
  const third = minor ? 3 : 4;
  const tri = (deg, q) => {
    let root = 60 + (tonic + pcs[deg]) % 12;
    if (root > 71) root -= 12;
    return [root, root + q, root + 7];
  };
  const PROGS = [
    { label: "I–IV–V–I", seq: [tri(0, third), tri(3, third), tri(4, third), tri(0, third)] },
    { label: "I–V–vi–IV", seq: [tri(0, third), tri(4, third), tri(5, minor ? 4 : 3), tri(3, third)] },
    { label: "ii–V–I", seq: [tri(1, 3), tri(4, third), tri(0, third)] },
    { label: "I–vi–IV–V", seq: [tri(0, third), tri(5, minor ? 4 : 3), tri(3, third), tri(4, third)] },
  ];
  const pool = level === 1 ? PROGS.slice(0, 2) : level === 2 ? PROGS.slice(0, 3) : PROGS;
  const pick = pool[Math.floor(Math.random() * pool.length)];
  return { answer: pick.label, seq: pick.seq, options: pool.map(p => p.label) };
}

// ---------- 獨創：綜合模擬測驗（十一式聽力訓練隨機出題，零算力規則式） ----------
function makeExamRound(keyInfo, level = 2) {
  const makers = [
    { type: "和聲聽寫", make: () => { const r = dictRound(keyInfo, level); return { answer: r.roman, options: r.options, play: [{ midi: r.midis[0], beats: 2, chord: r.midis.slice(1) }], bpm: 60 }; } },
    { type: "旋律聽寫", make: () => { const r = melodicRound(keyInfo, level); return { answer: r.label, options: r.options, play: r.midis.map(m => ({ midi: m, beats: 0.5 })), bpm: 120 }; } },
    { type: "終止式聽辨", make: () => { const r = cadenceRound(keyInfo, level); return { answer: r.answer, options: r.options, play: r.seq.map(c => ({ midi: c[0], beats: 2, chord: c.slice(1) })), bpm: 90 }; } },
    { type: "節奏聽寫", make: () => { const r = rhythmRound(level); return { answer: r.answer, options: r.options, play: r.beats.map(b => ({ midi: 67, beats: b })), bpm: 100 }; } },
    { type: "音程聽辨", make: () => { const r = intervalRound(level); return { answer: r.answer, options: r.options, play: r.midis.map(m => ({ midi: m, beats: 1 })), bpm: 100 }; } },
    { type: "音階聽辨", make: () => { const r = scaleRound(level); return { answer: r.answer, options: r.options, play: r.midis.map(m => ({ midi: m, beats: 0.5 })), bpm: 110 }; } },
    { type: "調式聽寫", make: () => { const r = modeRound(level); return { answer: r.answer, options: r.options, play: r.midis.map(m => ({ midi: m, beats: 0.5 })), bpm: 110 }; } },
    { type: "和弦轉位聽辨", make: () => { const r = inversionRound(level); return { answer: r.answer, options: r.options, play: [{ midi: r.midis[0], beats: 2, chord: r.midis.slice(1) }], bpm: 60 }; } },
    { type: "和弦品質聽辨", make: () => { const r = chordQualityRound(level); return { answer: r.answer, options: r.options, play: [{ midi: r.midis[0], beats: 2, chord: r.midis.slice(1) }], bpm: 60 }; } },
    { type: "和弦進行聽辨", make: () => { const r = progressionRound(keyInfo, level); return { answer: r.answer, options: r.options, play: r.seq.map(c => ({ midi: c[0], beats: 2, chord: c.slice(1) })), bpm: 80 }; } },
    { type: "拍子聽寫", make: () => { const r = meterRound(level); return { answer: r.answer, options: r.options, play: r.seq, bpm: 96 }; } },
  ];
  const pick = makers[Math.floor(Math.random() * makers.length)];
  const r = pick.make();
  return { type: pick.type, ...r };
}

// ---------- 獨創：琶音音型偵測與表情術語建議（零算力規則式） ----------
function figureDetection(notes) {
  const mel = notes.filter(n => !n.grace);
  if (mel.length < 6) return null;
  let arps = 0, runs = 0, i = 0;
  while (i < mel.length - 1) {
    let a = 0;
    while (i + a < mel.length - 1 && [3, 4, 5].includes(Math.abs(mel[i + a + 1].midi - mel[i + a].midi))) a++;
    if (a >= 3) { arps++; i += a + 1; continue; }
    let s = 0;
    while (i + s < mel.length - 1 && [1, 2].includes(Math.abs(mel[i + s + 1].midi - mel[i + s].midi)) && mel[i + s + 1].beats <= 0.5) s++;
    if (s >= 3) { runs++; i += s + 1; continue; }
    i++;
  }
  if (arps + runs === 0) return null;
  const tips = [];
  if (arps > 0) tips.push(`偵得琶音音型 ${arps} 段：和弦分解進行，注意手腕平移與力度平均`);
  if (runs > 0) tips.push(`偵得音階跑動 ${runs} 段：級進快音群，留意穿指流暢與漸強方向`);
  return { arps, runs, tips };
}
function expressionTerms(keyInfo, tempoTerm, evenness) {
  if (!keyInfo) return null;
  const terms = [];
  const minor = keyInfo.mode === "minor";
  terms.push(minor ? "espressivo（富表情地）：小調色彩宜以細膩音色與彈性速度詮釋" : "dolce（甜美地）：大調旋律宜以溫暖音色歌唱");
  if (tempoTerm && ["Largo", "Larghetto", "Adagio", "Andante"].includes(tempoTerm.term)) terms.push("cantabile（如歌地）：慢速段落以連奏與踏板營造歌唱線條");
  if (tempoTerm && ["Allegro", "Vivace", "Presto", "Allegretto"].includes(tempoTerm.term)) terms.push("brillante（輝煌地）：快速段落注意清晰度與音粒均勻");
  if (evenness && evenness.cv > 0.5) terms.push("rubato（彈性速度）：節奏自由多變，可適度運用彈性速度增加張力");
  if (evenness && evenness.cv < 0.2) terms.push("legato（圓滑奏）：均勻節奏配合圓滑奏保持線條");
  return terms.slice(0, 3);
}

// ---------- 獨創：音符時序位置輔助（beats 累計，零算力） ----------
function durOfNote(n) { return Math.max(0.25, Math.round(n.beats * 4) / 4); }
function notePositions(notes) {
  const mel = (notes || []).filter(n => !n.grace);
  const pos = []; let t = 0;
  for (const n of mel) { pos.push(t); t += durOfNote(n); }
  return { mel, pos, end: t };
}

// ---------- 獨創：樂句弧線建議（樂句切分與弧線視覺化，零算力規則式） ----------
function phraseArcs(notes) {
  if (!notes || notes.length < 2) return null;
  const { mel, pos, end } = notePositions(notes);
  if (mel.length < 2) return null;
  const BEAT = 0.5;
  const phrases = [];
  let start = 0;
  const split = (s) => { if (s > start) phrases.push({ from: start, to: s - 1 }); };
  for (let i = 1; i < mel.length; i++) {
    const spanBeats = (pos[i - 1] + durOfNote(mel[i - 1]) - pos[start]) / BEAT;
    if (mel[i - 1].beats >= 2 || spanBeats >= 8) { split(i); start = i; }
  }
  split(mel.length);
  if (!phrases.length) return null;
  const total = end || 1;
  const lens = phrases.map(p => (pos[p.to] + durOfNote(mel[p.to]) - pos[p.from]) / BEAT);
  const avg = lens.reduce((a, b) => a + b, 0) / lens.length;
  const maxLen = Math.max(...lens), minLen = Math.min(...lens);
  const tips = [`全曲切分為 ${phrases.length} 個樂句，平均長度 ${avg.toFixed(1)} 拍。`];
  if (phrases.length === 1) tips.push("僅單一樂句：建議於長音或樂句高峰後檢視樂句界線。");
  else {
    if (maxLen > minLen * 2 + 2) tips.push(`樂句長度不均（最短 ${minLen.toFixed(1)} 拍、最長 ${maxLen.toFixed(1)} 拍）：過長樂句可考慮細分為前後樂節。`);
    else tips.push("樂句長度大致均衡，符合古典樂句比例。");
    if (phrases.length % 2 === 0) tips.push("樂句成對出現，前後呼應：建議後句收尾以漸弱或減速收束。");
  }
  const segs = phrases.map(p => ({ x1: pos[p.from] / total, x2: (pos[p.to] + durOfNote(mel[p.to])) / total }));
  return { segs, total, tips };
}

// ---------- 獨創：斷奏連奏建議（零算力規則式） ----------
function articulationAdvice(notes) {
  if (!notes || notes.length < 3) return null;
  const { mel } = notePositions(notes);
  if (mel.length < 3) return null;
  const kinds = mel.map(n => (durOfNote(n) <= 0.5 ? "st" : "lg")); // st = 短音分離傾向, lg = 長音連貫傾向
  const det = kinds.filter(k => k === "st").length;
  const ratio = det / kinds.length;
  const runs = [];
  for (const p of kinds) {
    if (runs.length && runs[runs.length - 1].k === p) runs[runs.length - 1].n++;
    else runs.push({ k: p, n: 1 });
  }
  const stRuns = runs.filter(r => r.k === "st" && r.n >= 3).length;
  const lgRuns = runs.filter(r => r.k === "lg" && r.n >= 3).length;
  const tips = [];
  if (ratio >= 0.6) tips.push(`短音（半拍以下）占比 ${Math.round(ratio * 100)}%：整體偏斷奏色彩，建議以輕巧跳音（staccato）彈奏，手腕保持柔軟。`);
  else if (ratio <= 0.15) tips.push(`短音占比 ${Math.round(ratio * 100)}%：音符時值偏長，建議以圓滑連奏（legato）彈奏，注意手指重量轉移。`);
  else {
    tips.push(`短音占比 ${Math.round(ratio * 100)}%：長短音交錯，建議分段處理斷奏與連奏對比。`);
    if (stRuns) tips.push(`偵得短音群 ${stRuns} 處（連續三音以上）：可標記斷奏記號，塑造輕盈顆粒感。`);
    if (lgRuns) tips.push(`偵得長音段 ${lgRuns} 處（連續三音以上）：可標記連奏弧線，突出歌唱性線條。`);
  }
  if (ratio > 0.15 && ratio < 0.6 && !stRuns && !lgRuns) tips.push("長短音頻繁交替且無明顯段落：建議依樂句語氣決定斷連。");
  return { ratio, stRuns, lgRuns, tips };
}

// ---------- 獨創：全曲相似度自比對（自相似矩陣，零算力規則式） ----------
function selfSimilarity(notes, beatsPerBar) {
  if (!notes || notes.length < 4) return null;
  const { mel, pos, end } = notePositions(notes);
  if (mel.length < 4) return null;
  const bpb = beatsPerBar || 4;
  const total = end || 1;
  const totalBars = Math.max(2, Math.ceil(total / bpb));
  const N = Math.min(16, totalBars);
  const idx = Array.from({ length: N + 1 }, (_, b) => {
    const t = b * bpb;
    let k = 0;
    while (k < mel.length && pos[k] < t) k++;
    return k;
  });
  const prof = [];
  for (let b = 0; b < N; b++) {
    const seq = [];
    for (let i = idx[b] + 1; i < idx[b + 1]; i++) seq.push(mel[i].midi - mel[i - 1].midi);
    prof.push(seq);
  }
  const sim = (a, b) => {
    if (!a.length || !b.length) return a.length === b.length ? 1 : 0;
    const m = a.length, n = b.length;
    const dp = Array.from({ length: m + 1 }, () => new Array(n + 1).fill(0));
    for (let i = 1; i <= m; i++) for (let j = 1; j <= n; j++)
      dp[i][j] = a[i - 1] === b[j - 1] ? dp[i - 1][j - 1] + 1 : Math.max(dp[i - 1][j], dp[i][j - 1]);
    return (2 * dp[m][n]) / (m + n);
  };
  const M = Array.from({ length: N }, () => new Array(N).fill(0));
  for (let i = 0; i < N; i++) for (let j = i; j < N; j++) {
    const s = i === j ? 1 : sim(prof[i], prof[j]);
    M[i][j] = M[j][i] = s;
  }
  let best = { s: 0, i: 0, j: 1 };
  const rowAvg = [];
  for (let i = 0; i < N; i++) {
    let sum = 0;
    for (let j = 0; j < N; j++) { if (i !== j) { sum += M[i][j]; if (j > i && M[i][j] > best.s) best = { s: M[i][j], i, j }; } }
    rowAvg.push(sum / Math.max(1, N - 1));
  }
  const offAvg = rowAvg.reduce((a, b) => a + b, 0) / N;
  const core = rowAvg.indexOf(Math.max(...rowAvg));
  const tips = [];
  if (best.s >= 0.6) tips.push(`第 ${best.i + 1} 與第 ${best.j + 1} 小節相似度達 ${Math.round(best.s * 100)}%：重複樂節，練習時可共用同一指法與句法。`);
  else tips.push("各小節間相似度皆低：全曲變化多端，建議逐段分開練習。");
  if (offAvg >= 0.35) tips.push(`全曲平均重複度 ${Math.round(offAvg * 100)}%：素材利用率高，主題凝聚。`);
  else if (offAvg >= 0.15) tips.push(`全曲平均重複度 ${Math.round(offAvg * 100)}%：變化與重複均衡。`);
  else tips.push(`全曲平均重複度 ${Math.round(offAvg * 100)}%：素材發散，可考慮再現既有素材。`);
  tips.push(`第 ${core + 1} 小節與其餘小節最為相關，可視為全曲核心樂節。`);
  if (totalBars > 16) tips.push("全曲逾十六小節，矩陣僅比對前十六小節。");
  return { N, M, offAvg, tips };
}

// ---------- 獨創：和聲外音辨識（經過音・倚音・先現音，零算力規則式） ----------
function nonchordTones(notes, beatsPerBar, keyInfo) {
  const { mel, pos } = notePositions(notes);
  if (mel.length < 6) return null;
  const tonic = keyInfo ? NOTE_NAMES.indexOf(keyInfo.name) : 0;
  const minor = keyInfo ? keyInfo.mode === "minor" : false;
  const TRIADS = minor
    ? [[0, [0, 3, 7]], [3, [3, 7, 10]], [5, [5, 8, 0]], [7, [7, 10, 2]], [8, [8, 0, 3]], [10, [10, 2, 5]]]
    : [[0, [0, 4, 7]], [2, [2, 5, 9]], [4, [4, 7, 11]], [5, [5, 9, 0]], [7, [7, 11, 2]], [9, [9, 0, 4]]];
  const bpb = beatsPerBar || 4;
  const total = pos.length ? pos[pos.length - 1] + durOfNote(mel[mel.length - 1]) : 0;
  const nBars = Math.max(1, Math.ceil(total / bpb));
  const barOf = pos.map(p => Math.min(nBars - 1, Math.floor(p / bpb)));
  const barPcs = [];
  for (let b = 0; b < nBars; b++) {
    const inBar = mel.map((n, i) => ({ n, i })).filter((_, i) => barOf[i] === b);
    const w = new Array(12).fill(0);
    for (const { n } of inBar) w[n.midi % 12] += durOfNote(n);
    let best = null;
    for (const [deg, pcs] of TRIADS) {
      const score = pcs.reduce((a, p) => a + w[(tonic + p) % 12], 0);
      if (!best || score > best.score) best = { score, pcs: pcs.map(p => (tonic + p) % 12) };
    }
    barPcs.push(inBar.length ? best.pcs : null);
  }
  const inChord = mel.map((n, i) => (barPcs[barOf[i]] ? barPcs[barOf[i]].includes(n.midi % 12) : true));
  const res = { pass: [], appog: [], anticip: [], other: [] };
  for (let i = 0; i < mel.length; i++) {
    if (inChord[i]) continue;
    const pc = mel[i].midi % 12;
    const strong = (pos[i] % bpb) < 0.01;
    if (inChord[i - 1] && inChord[i + 1] &&
        Math.abs(mel[i].midi - mel[i - 1].midi) <= 2 && Math.abs(mel[i + 1].midi - mel[i].midi) <= 2 &&
        (mel[i].midi - mel[i - 1].midi) * (mel[i + 1].midi - mel[i].midi) > 0) res.pass.push({ bar: barOf[i] + 1, pc });
    else if (strong && inChord[i + 1] && Math.abs(mel[i + 1].midi - mel[i].midi) <= 2) res.appog.push({ bar: barOf[i] + 1, pc });
    else if (i + 1 < mel.length && barOf[i + 1] === barOf[i] + 1 && mel[i + 1].midi % 12 === pc && barPcs[barOf[i + 1]] && barPcs[barOf[i + 1]].includes(pc)) res.anticip.push({ bar: barOf[i] + 1, pc });
    else res.other.push({ bar: barOf[i] + 1, pc });
  }
  const totalNC = res.pass.length + res.appog.length + res.anticip.length + res.other.length;
  if (!totalNC) return null;
  const tips = [`偵得和聲外音 ${totalNC} 處：經過音 ${res.pass.length}、倚音 ${res.appog.length}、先現音 ${res.anticip.length}、其他 ${res.other.length}。`];
  if (res.pass.length) tips.push("經過音使和弦間線條流動：彈奏時可稍輕帶過，突出兩端和弦音。");
  if (res.appog.length) tips.push("倚音位於強拍且級進解決：彈奏時可稍加重以表現張力後之解決。");
  if (res.anticip.length) tips.push("先現音提前預告後和弦：彈奏時保持均勻，讓和聲銜接自然。");
  if (res.other.length > totalNC * 0.5) tips.push("過半外音無法歸類：可能和聲判定受干擾，建議搭配和聲配置建議交叉檢視。");
  return { res, total: totalNC, tips };
}

// ---------- 獨創：樂曲情緒地圖（逐小節情緒分類，零算力規則式） ----------
function moodMap(notes, beatsPerBar, keyInfo) {
  const { mel, pos, end } = notePositions(notes);
  if (mel.length < 6) return null;
  const minor = keyInfo ? keyInfo.mode === "minor" : false;
  const bpb = beatsPerBar || 4;
  const bars = [];
  for (let i = 0; i < mel.length; i++) { const b = Math.min(Math.floor(pos[i] / bpb), Math.ceil((end || 1) / bpb) - 1); (bars[b] = bars[b] || []).push(mel[i]); }
  const rows = [];
  for (let b = 0; b < bars.length; b++) {
    if (!bars[b]) continue;
    const avg = bars[b].reduce((a, n) => a + n.midi, 0) / bars[b].length;
    const dense = bars[b].length >= bpb; // 每拍一音以上
    const hi = avg >= 67, lo = avg <= 59;
    let label, color;
    if (minor) {
      if (lo && !dense) { label = "沉靜"; color = "#64748b"; }
      else if (lo && dense) { label = "激動深沉"; color = "#be123c"; }
      else if (hi && dense) { label = "激昂"; color = "#db2777"; }
      else { label = "抒情內省"; color = "#4f46e5"; }
    } else {
      if (hi && dense) { label = "明亮歡快"; color = "#d97706"; }
      else if (hi && !dense) { label = "輕盈飛揚"; color = "#0284c7"; }
      else if (lo && dense) { label = "堅定有力"; color = "#059669"; }
      else { label = "明朗歌唱"; color = "#10b981"; }
    }
    rows.push({ bar: b + 1, label, color });
  }
  if (!rows.length) return null;
  const counts = {};
  for (const r of rows) counts[r.label] = (counts[r.label] || 0) + 1;
  const dominant = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
  const uniq = Object.keys(counts).length;
  const tips = [`全曲以「${dominant[0]}」為主要情緒（${dominant[1]} 小節，占 ${Math.round(dominant[1] / rows.length * 100)}%）。`];
  if (uniq >= 3) tips.push(`情緒共 ${uniq} 種，對比豐富：彈奏時可誇大段落間音色與力度差異。`);
  else if (uniq === 2) tips.push("情緒對比適中：兩種情緒交替，注意轉換處的語氣銜接。");
  else tips.push("情緒全曲一致：可透過音色變化避免單調。");
  return { rows, uniq, tips };
}

// ---------- 獨創：旋律鏡像對稱分析（迴文偵測，零算力規則式） ----------
function mirrorAnalysis(notes) {
  const mel = (notes || []).filter(n => !n.grace);
  if (mel.length < 5) return null;
  const iv = [];
  for (let i = 1; i < mel.length; i++) iv.push(mel[i].midi - mel[i - 1].midi);
  if (iv.length < 2) return null;
  const n = iv.length;
  let match = 0;
  for (let i = 0; i < n; i++) if (iv[i] === -iv[n - 1 - i]) match++;
  const sym = match / n;
  let best = { len: 0, s: 0, e: -1 };
  for (let s = 0; s < n; s++) {
    for (let e = Math.min(n - 1, s + 31); e >= s + 1; e--) {
      let ok = true;
      for (let k = 0; s + k < e - k; k++) if (iv[s + k] !== -iv[e - k]) { ok = false; break; }
      if (ok && e - s + 1 > best.len) { best = { len: e - s + 1, s, e }; }
    }
  }
  const tips = [];
  tips.push(`整體鏡像對稱度 ${Math.round(sym * 100)}%（音程序列與負向逆序逐位相符比例）。`);
  if (best.len >= 3) {
    tips.push(`偵得最長鏡像段：第 ${best.s + 1} 至第 ${best.e + 2} 音（音程序列長度 ${best.len}），可於此展現拱形對稱語氣。`);
    if (best.len >= 6) tips.push("鏡像段較長：彈奏時前後兩半可用相同句法呼應，中間音為對稱軸。");
  } else tips.push("未偵得明顯鏡像段：旋律以開展型寫作為主。");
  if (sym >= 0.5) tips.push("對稱度過半：全曲具迴文傾向，結構感強。");
  else if (sym < 0.2) tips.push("對稱度低：旋律方向性強，屬前進型線條。");
  return { sym, best: best.len >= 3 ? best : null, tips };
}

// ---------- 獨創：樂句收束音級統計（零算力規則式） ----------
function phraseEndings(notes, keyInfo) {
  const { mel, pos } = notePositions(notes);
  if (mel.length < 4) return null;
  const tonic = keyInfo ? NOTE_NAMES.indexOf(keyInfo.name) : 0;
  const minor = keyInfo ? keyInfo.mode === "minor" : false;
  const scale = minor ? [0, 2, 3, 5, 7, 8, 10] : [0, 2, 4, 5, 7, 9, 11];
  const NAMES = ["主音（I）", "上主音（II）", "中音（III）", "下屬音（IV）", "屬音（V）", "下中音（VI）", "導音（VII）"];
  const phrases = [];
  let start = 0;
  const split = (s) => { if (s > start) phrases.push(mel.slice(start, s)); };
  for (let i = 1; i < mel.length; i++) {
    const span = pos[i - 1] + durOfNote(mel[i - 1]) - pos[start];
    if (mel[i - 1].beats >= 2 || span >= 8) { split(i); start = i; }
  }
  split(mel.length);
  if (phrases.length < 2) return null;
  const counts = {};
  for (const p of phrases) {
    const last = p[p.length - 1];
    const pc = (((last.midi - tonic) % 12) + 12) % 12;
    const deg = scale.indexOf(pc);
    const label = deg >= 0 ? NAMES[deg] : "調外音";
    counts[label] = (counts[label] || 0) + 1;
  }
  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  const tips = [`共 ${phrases.length} 個樂句，收束音級分布：${entries.map(([k, v]) => `${k}×${v}`).join("・")}。`];
  const top = entries[0];
  const ratio = top[1] / phrases.length;
  if (top[0].startsWith("主音") && ratio >= 0.5) tips.push("過半樂句收於主音：收束安穩，句讀分明。");
  else if (top[0].startsWith("屬音") && ratio >= 0.4) tips.push("多數樂句收於屬音：開放式樂句，製造期待感，末句宜回歸主音解決。");
  else if (top[0] === "調外音") tips.push("樂句多收於調外音：和聲色彩游移，建議檢視轉調或離調意圖。");
  else tips.push("收束音級多元：樂句語氣多變，可留意各句停頓的呼吸層次。");
  return { count: phrases.length, entries, tips };
}

// ---------- 獨創：強弱拍重音與拍點對位建議（零算力規則式） ----------
function accentAdvice(notes, meter) {
  const { mel, pos } = notePositions(notes);
  if (mel.length < 6) return null;
  const bpb = meter === "3/4" || meter === "6/8" ? 3 : 4;
  const grid = meter === "6/8" ? 1.5 : 1;
  const strongBeats = meter === "6/8" ? [0, 1.5] : meter === "3/4" ? [0] : [0, 2];
  let onStrong = 0, onBeat = 0, offBeat = 0;
  for (let i = 0; i < mel.length; i++) {
    const inBar = pos[i] % bpb;
    const q = inBar % grid;
    if (Math.abs(q) < 0.01 || Math.abs(q - grid) < 0.01) {
      onBeat++;
      const snapped = (Math.round(inBar / grid) * grid) % bpb;
      if (strongBeats.some(s => Math.abs(snapped - s) < 0.01)) onStrong++;
    } else offBeat++;
  }
  const onRatio = onBeat / mel.length;
  const offRatio = offBeat / mel.length;
  const tips = [];
  tips.push(`拍點音占比 ${Math.round(onRatio * 100)}%（強拍音 ${onStrong} 個），拍外音占比 ${Math.round(offRatio * 100)}%。`);
  if (offRatio >= 0.3) tips.push("拍外音偏多（切分傾向）：建議分手慢練，先數穩拍點再加入拍外音。");
  else if (offRatio <= 0.1) tips.push("音符幾乎落於拍點：節奏平穩，可用節拍器強化強弱拍層次。");
  else tips.push("拍點與拍外音交錯：留意強拍音的支撐與拍外音的輕巧帶過。");
  tips.push(meter === "6/8" ? "6/8 拍：重音落於每小節第 1 與第 4 個八分音符（附點四分拍點）。" : meter === "3/4" ? "3/4 拍：重音落於每小節第 1 拍，其餘輕巧。" : "4/4 拍：重音落於第 1、3 拍，第 2、4 拍稍輕。");
  return { onRatio, offRatio, onStrong, tips };
}

// ---------- 獨創：彈性速度詮釋建議（Rubato，零算力規則式） ----------
function rubatoAdvice(notes) {
  const { mel, pos, end } = notePositions(notes);
  if (mel.length < 8) return null;
  let cli = 0;
  for (let i = 1; i < mel.length; i++) if (mel[i].midi > mel[cli].midi) cli = i;
  const cliPos = end ? pos[cli] / end : 0;
  const tips = [];
  const points = [];
  const lastLong = [...mel].reverse().findIndex(n => n.beats >= 2);
  if (lastLong >= 0) points.push({ where: `倒數第 ${lastLong + 1} 音`, advice: "漸慢（rit.）收束" });
  if (cliPos >= 0.5 && cliPos <= 0.8) tips.push(`高潮音位於全曲 ${Math.round(cliPos * 100)}% 處，貼近黃金分割：高潮後可自然漸慢，鋪陳結尾。`);
  else tips.push(`高潮音位於全曲 ${Math.round(cliPos * 100)}% 處：彈奏時可於高潮前稍作伸延（tenuto），增強戲劇性。`);
  points.push({ where: "高潮音", advice: "稍寬處理（tenuto）後回復流動" });
  const joints = [];
  for (let i = 1; i < mel.length; i++) {
    if (mel[i - 1].beats >= 2) joints.push(i);
  }
  if (joints.length >= 2) points.push({ where: `樂句銜接處（共 ${joints.length} 處長音後）`, advice: "細微呼吸（微歇），句末稍減速" });
  tips.push("彈性速度原則：樂句中保持穩定，句末與段落邊界適度鬆緊，避免每音任意伸縮。");
  return { cliPos, points, tips };
}

// ---------- 獨創：旋律骨幹音提取（節奏骨架練習，零算力規則式） ----------
function melodySkeleton(notes, beatsPerBar) {
  const { mel, pos } = notePositions(notes);
  if (mel.length < 6) return null;
  const bpb = beatsPerBar || 4;
  const skeleton = [];
  for (let i = 0; i < mel.length; i++) {
    const inBar = pos[i] % bpb;
    if (i === 0 || inBar < 0.01 || (bpb === 4 && Math.abs(inBar - 2) < 0.01)) {
      skeleton.push({ name: NOTE_NAMES[mel[i].midi % 12], idx: i });
    }
  }
  if (skeleton.length < 2) return null;
  const ratio = skeleton.length / mel.length;
  const names = skeleton.map(s => s.name);
  const uniq = new Set(names).size;
  const tips = [];
  tips.push(`骨幹音 ${skeleton.length} 個（占全曲 ${Math.round(ratio * 100)}%）：先只彈骨幹音建立旋律框架，再逐層填入其餘音符。`);
  if (uniq <= 3) tips.push(`骨幹僅 ${uniq} 種音高：和聲骨架單純，旋律變化倚賴裝飾音型。`);
  else tips.push(`骨幹含 ${uniq} 種音高：骨架本身已具線條感，可作為簡化版背譜。`);
  return { skeleton, names, ratio, tips };
}

// ---------- 獨創：樂譜健檢（記譜完整性檢查，零算力規則式） ----------
function scoreLint(notes) {
  if (!notes || !notes.length) return null;
  const warn = [];
  const badDur = notes.filter(n => n.beats > 4 || (n.beats * 8) % 1 !== 0 || n.beats < 0.125);
  if (badDur.length) warn.push(`時值異常 ${badDur.length} 個（非標準時值或逾全音符）：匯出 ABC/MusicXML 前建議增縮時值至最近標準時值。`);
  const outOfRange = notes.filter(n => n.midi < 21 || n.midi > 108);
  if (outOfRange.length) warn.push(`音域超限 ${outOfRange.length} 個（超出鋼琴 A0–C8）：可能為偵測誤判，建議逐音檢查升降。`);
  const dupChord = notes.filter(n => Array.isArray(n.chord) && (n.chord.includes(n.midi) || new Set(n.chord).size !== n.chord.length));
  if (dupChord.length) warn.push(`和絃含重複音 ${dupChord.length} 處：同音重複將於匯出時產生同音異符，建議移除重複音。`);
  let lonelyGrace = 0;
  for (let i = 0; i < notes.length; i++) {
    if (notes[i].grace && (i === 0 || i === notes.length - 1)) lonelyGrace++;
  }
  if (lonelyGrace) warn.push(`孤立倚音 ${lonelyGrace} 個（位於曲首或曲尾）：倚音應依附於主要音，建議檢查前後文。`);
  const hands = notes.filter(n => n.hand === "L").length;
  if (hands === 1) warn.push("雙手譜面僅左手一音：單音聲部建議改為單手譜或補足左手聲部。");
  if (!warn.length) return { warn, tips: ["樂譜健檢通過：時值、音域、和絃與聲部結構皆無明顯異常。"] };
  return { warn, tips: [`偵得 ${warn.length} 類潛在問題，建議於匯出前逐項處理。`] };
}

// ---------- 獨創：樂句輪廓逐句統計（零算力規則式） ----------
function phraseContours(notes) {
  const { mel, pos } = notePositions(notes);
  if (mel.length < 5) return null;
  const phrases = [];
  let start = 0;
  const split = (s) => { if (s > start) phrases.push(mel.slice(start, s)); };
  for (let i = 1; i < mel.length; i++) {
    const span = pos[i - 1] + durOfNote(mel[i - 1]) - pos[start];
    if (mel[i - 1].beats >= 2 || span >= 8) { split(i); start = i; }
  }
  split(mel.length);
  if (phrases.length < 2) return null;
  const labels = phrases.map((p, i) => {
    const first = p[0].midi, last = p[p.length - 1].midi;
    let peak = -Infinity, trough = Infinity, peakI = -1, troughI = -1;
    p.forEach((n, k) => { if (n.midi > peak) { peak = n.midi; peakI = k; } if (n.midi < trough) { trough = n.midi; troughI = k; } });
    const net = last - first;
    let label;
    if (Math.abs(net) <= 2 && peakI > 0 && peakI < p.length - 1) label = "拱形";
    else if (Math.abs(net) <= 2 && troughI > 0 && troughI < p.length - 1) label = "谷形";
    else if (Math.abs(net) <= 2) label = "平穩";
    else if (net > 0) label = "上行";
    else label = "下行";
    return { i: i + 1, label };
  });
  const counts = {};
  for (const l of labels) counts[l.label] = (counts[l.label] || 0) + 1;
  const tips = [`各樂句走向：${labels.map(l => `第 ${l.i} 句 ${l.label}`).join("・")}。`];
  const uniq = Object.keys(counts).length;
  if (uniq === 1) tips.push("全曲樂句走向單一：可嘗試以力度變化製造層次。");
  else if (labels[0].label === "上行" && labels[labels.length - 1].label === "下行") tips.push("先揚後抑之拱形結構：符合起承轉合之典型曲式邏輯。");
  else tips.push(`走向計 ${uniq} 種：句間對比鮮明，可朗讀式詮釋句讀。`);
  return { labels, tips };
}

// ---------- 獨創：低音線條分析（零算力規則式） ----------
function bassLine(notes, beatsPerBar) {
  const { mel, pos, end } = notePositions(notes);
  if (mel.length < 6) return null;
  const bpb = beatsPerBar || 4;
  const nBars = Math.max(1, Math.ceil((end || 1) / bpb));
  const barLow = new Array(nBars).fill(null);
  for (let i = 0; i < mel.length; i++) {
    const b = Math.min(nBars - 1, Math.floor(pos[i] / bpb));
    const cands = [mel[i].midi, ...(Array.isArray(mel[i].chord) ? mel[i].chord : [])];
    const low = Math.min(...cands);
    if (barLow[b] === null || low < barLow[b]) barLow[b] = low;
  }
  const active = barLow.filter(v => v !== null);
  if (active.length < 2) return null;
  const moves = [];
  for (let i = 1; i < active.length; i++) moves.push(active[i] - active[i - 1]);
  const steps = moves.filter(m => Math.abs(m) <= 2).length;
  const stepRatio = moves.length ? steps / moves.length : 0;
  const names = active.map(v => NOTE_NAMES[v % 12]);
  const tips = [`低音線：${names.join("・")}（逐小節最低音）。`];
  if (stepRatio >= 0.7) tips.push(`級進占比 ${Math.round(stepRatio * 100)}%：低音平穩流暢，和聲基礎紮實。`);
  else if (stepRatio <= 0.35) tips.push(`級進占比僅 ${Math.round(stepRatio * 100)}%：低音多跳進，建議檢視和弦安排是否可就近連接。`);
  else tips.push(`級進占比 ${Math.round(stepRatio * 100)}%：平穩與跳進交錯，跳進後建議反向級進回補。`);
  tips.push(`末小節低音為 ${names[names.length - 1]}：收束低音宜落於主音（或屬音開放收束）。`);
  return { names, stepRatio, tips };
}

// ---------- 獨創：樂句長度句法分析（句法節奏型態，零算力規則式） ----------
function phraseRhythm(notes) {
  const { mel, pos } = notePositions(notes);
  if (mel.length < 5) return null;
  const phrases = [];
  let start = 0;
  const split = (s) => { if (s > start) phrases.push({ from: start, to: s - 1 }); };
  for (let i = 1; i < mel.length; i++) {
    const span = pos[i - 1] + durOfNote(mel[i - 1]) - pos[start];
    if (mel[i - 1].beats >= 2 || span >= 8) { split(i); start = i; }
  }
  split(mel.length);
  if (phrases.length < 2) return null;
  const beats = phrases.map(p => pos[p.to] + durOfNote(mel[p.to]) - pos[p.from]);
  const uniq = new Set(beats.map(b => Math.round(b * 2) / 2)).size;
  const tips = [`句法節奏：${beats.map(b => `${b} 拍`).join("＋")}。`];
  if (uniq === 1) tips.push(`各句等長（${beats[0]} 拍）：規律句法，古典比例工整。`);
  else if (beats.length === 2 && beats[0] < beats[1]) tips.push("前短後長：問答式句法，後句延伸開展。");
  else if (beats.length === 2 && beats[0] > beats[1]) tips.push("前長後短：先開展後收束，結尾緊湊。");
  else tips.push("句長不一：彈性句法，句讀自然，留意段落平衡。");
  return { beats, uniq, tips };
}

// ---------- 獨創：旋律可記憶性指標（背譜難度綜合評估，零算力規則式） ----------
function memorabilityIndex(notes) {
  const { mel, pos } = notePositions(notes);
  if (mel.length < 8) return null;
  const motifs = findMotifs(mel);
  let cov = 0;
  if (motifs.length) {
    const covSet = new Set();
    for (const m of motifs) for (const s of m.starts) for (let k = 0; k <= m.len && s + k < mel.length; k++) covSet.add(s + k);
    cov = covSet.size / mel.length;
  }
  const rep = motifs.length ? Math.max(...motifs.map(m => m.count)) : 0;
  const phrases = [];
  let start = 0;
  const split = (s) => { if (s > start) phrases.push({ from: start, to: s - 1 }); };
  for (let i = 1; i < mel.length; i++) {
    const span = pos[i - 1] + durOfNote(mel[i - 1]) - pos[start];
    if (mel[i - 1].beats >= 2 || span >= 8) { split(i); start = i; }
  }
  split(mel.length);
  let reg = 0;
  if (phrases.length >= 2) {
    const lens = phrases.map(p => pos[p.to] + durOfNote(mel[p.to]) - pos[p.from]);
    const avg = lens.reduce((a, b) => a + b, 0) / lens.length;
    const dev = lens.reduce((a, b) => a + Math.abs(b - avg), 0) / lens.length;
    reg = Math.max(0, 1 - dev / Math.max(1, avg));
  }
  const iv = [];
  for (let i = 1; i < mel.length; i++) iv.push(mel[i].midi - mel[i - 1].midi);
  let mMatch = 0;
  for (let i = 0; i < iv.length; i++) if (iv[i] === -iv[iv.length - 1 - i]) mMatch++;
  const sym = iv.length ? mMatch / iv.length : 0;
  const score = Math.round(Math.min(100, cov * 30 + Math.min(rep, 5) * 5 + reg * 30 + sym * 10 + (motifs.length ? 15 : 0)));
  const tips = [`可記憶性指標 ${score}/100（動機覆蓋 ${Math.round(cov * 100)}%・句法規律 ${Math.round(reg * 100)}%・對稱度 ${Math.round(sym * 100)}%）。`];
  if (score >= 65) tips.push("易記等級：素材重複度高且句法工整，適合快速背譜。");
  else if (score >= 40) tips.push("中等等級：建議以樂句為單位分段背誦，先骨架後細節。");
  else tips.push("難記等級：素材變化多，建議建立和聲功能地圖輔助記憶，並多次間隔重複。");
  tips.push("背譜策略：先記骨幹音與樂句走向，再疊加節奏細節，最後加入力度與表情。");
  return { score, cov, reg, sym, tips };
}

// ---------- 獨創：節奏複雜度逐小節熱點（零算力規則式） ----------
function rhythmHotspots(notes, beatsPerBar) {
  const { mel, pos, end } = notePositions(notes);
  if (mel.length < 6) return null;
  const bpb = beatsPerBar || 4;
  const nBars = Math.max(1, Math.ceil((end || 1) / bpb));
  const bars = Array.from({ length: nBars }, () => ({ score: 0, notes: 0, dot: 0, six: 0, syn: 0 }));
  for (let i = 0; i < mel.length; i++) {
    const b = Math.min(nBars - 1, Math.floor(pos[i] / bpb));
    const d = durOfNote(mel[i]);
    bars[b].notes++;
    if (Math.abs(d - 1.5) < 0.01 || Math.abs(d - 0.75) < 0.01 || Math.abs(d - 3) < 0.01) bars[b].dot++;
    if (d <= 0.25) bars[b].six++;
    const inBar = pos[i] % bpb;
    const q = inBar % 0.5;
    if (Math.abs(q - 0.25) < 0.01) bars[b].syn++;
  }
  for (const b of bars) b.score = b.dot * 2 + b.six * 1.5 + b.syn * 2 + Math.max(0, b.notes - bpb) * 0.5;
  const ranked = bars.map((b, i) => ({ ...b, bar: i + 1 })).filter(b => b.notes > 0).sort((a, b) => b.score - a.score);
  const top = ranked.slice(0, 3).filter(b => b.score > 0);
  if (!top.length) return null;
  const tips = [`節奏最複雜小節：${top.map(t => `第 ${t.bar} 小節（${t.score.toFixed(1)} 分）`).join("・")}。`];
  for (const t of top) {
    const parts = [];
    if (t.syn) parts.push(`拍外音 ${t.syn}`);
    if (t.dot) parts.push(`附點 ${t.dot}`);
    if (t.six) parts.push(`十六分 ${t.six}`);
    tips.push(`第 ${t.bar} 小節${parts.join("、")}：建議以 60% 速度分段慢練後逐步提速。`);
  }
  return { top, tips };
}

// ---------- 獨創：主題動機偵測（重複樂句辨識） ----------
function findMotifs(notes, minLen = 3, maxLen = 6) {
  if (notes.length < minLen * 2) return [];
  // 以「音級間隔序列」為指紋（移調不變）
  const iv = [];
  for (let i = 1; i < notes.length; i++) iv.push(notes[i].midi - notes[i-1].midi);
  const map = new Map();
  const best = [];
  for (let len = minLen; len <= Math.min(maxLen, iv.length); len++) {
    map.clear();
    for (let s = 0; s + len <= iv.length; s++) {
      const key = iv.slice(s, s + len).join(",");
      if (!map.has(key)) map.set(key, []);
      map.get(key).push(s);
    }
    for (const [key, starts] of map) {
      if (starts.length >= 2) {
        best.push({
          len,
          count: starts.length,
          starts: [...starts],
          intervalKey: key.split(",").map(Number),
        });
      }
    }
  }
  // 優先：較長且重複次數多之動機
  best.sort((a, b) => (b.len * 2 + b.count) - (a.len * 2 + a.count));
  // 去除互相重疊之相似動機
  const out = [];
  for (const m of best) {
    if (out.length >= 3) break;
    if (out.some(o => o.intervalKey.slice(0, Math.min(o.len, m.len)).join(",") === m.intervalKey.slice(0, Math.min(o.len, m.len)).join(","))) continue;
    out.push(m);
  }
  return out;
}
function motifLabel(m) {
  return `動機（${m.len + 1} 音）× ${m.count} 次`;
}

// ---------- 獨創：主題發展密度統計（零算力規則式） ----------
function motifStats(notes, beatsPerBar) {
  if (!notes || notes.length < 6) return null;
  const { mel, pos, end } = notePositions(notes);
  if (mel.length < 6) return null;
  const motifs = findMotifs(mel);
  if (!motifs.length) return null;
  const bpb = beatsPerBar || 4;
  const total = end || 1;
  const bars = Math.max(1, Math.ceil(total / bpb));
  const covered = new Set();
  const barHit = new Array(bars).fill(0);
  for (const m of motifs) {
    for (const s of m.starts) {
      for (let k = 0; k <= m.len && s + k < mel.length; k++) {
        const idx = s + k;
        if (!covered.has(idx)) { covered.add(idx); const b = Math.min(bars - 1, Math.floor(pos[idx] / bpb)); barHit[b]++; }
      }
    }
  }
  const coverage = covered.size / sorted.length;
  const rows = [];
  const seen = new Set();
  for (const m of motifs) {
    const label = motifLabel(m);
    if (seen.has(label)) continue;
    seen.add(label);
    rows.push({ label, count: m.count });
  }
  const tips = [];
  if (coverage >= 0.5) tips.push(`動機覆蓋率 ${Math.round(coverage * 100)}%：主題發展密集，全曲統一性強。`);
  else if (coverage >= 0.25) tips.push(`動機覆蓋率 ${Math.round(coverage * 100)}%：主題發展適中，兼具統一與變化。`);
  else tips.push(`動機覆蓋率 ${Math.round(coverage * 100)}%：主題發展稀疏，可考慮再現主要動機以鞏固全曲記憶點。`);
  const peak = Math.max(...barHit);
  if (peak > 0 && bars >= 4) {
    const peakBar = barHit.indexOf(peak) + 1;
    const backHalf = barHit.slice(Math.floor(bars / 2)).reduce((a, b) => a + b, 0);
    const all = barHit.reduce((a, b) => a + b, 0) || 1;
    tips.push(backHalf / all >= 0.6 ? "動機集中於後半：尾段主題再現，收束感強。" : `動機密度最高處在第 ${peakBar} 小節附近，可作為分段練習焦點。`);
  }
  return { coverage, rows, barHit, bars, tips };
}

// ---------- 獨創：哼唱歸調（音高吸附至調式音級） ----------
const MAJOR_IV = [0, 2, 4, 5, 7, 9, 11];
const MINOR_IV = [0, 2, 3, 5, 7, 8, 10];
function scalePcsOf(keyInfo) {
  if (!keyInfo) return MAJOR_IV;
  const root = ((keyInfo.midi ?? 0) + 12) % 12;
  const iv = keyInfo.mode === "minor" ? MINOR_IV : MAJOR_IV;
  return iv.map(i => (root + i) % 12);
}
function snapToScale(midi, pcs) {
  if (!pcs || pcs.length === 0) return midi;
  let best = midi, bestD = 99;
  for (const pc of pcs) {
    for (const oct of [-12, 0, 12]) {
      const cand = Math.floor(midi / 12) * 12 + pc + oct;
      const d = Math.abs(cand - midi);
      if (d < bestD) { bestD = d; best = cand; }
    }
  }
  return best;
}

// ---------- 獨創：旋律變形（逆行 / 倒影 / 時值縮放） ----------
function retrograde(notes) { return notes.map(n => ({ ...n })).reverse(); }
function inversion(notes) {
  if (!notes.length) return notes;
  const pivot = notes[0].midi;
  const flip = (m) => Math.min(108, Math.max(21, 2 * pivot - m));
  return notes.map(n => n.chord
    ? { ...n, midi: flip(n.midi), chord: n.chord.map(flip) }
    : { ...n, midi: flip(n.midi) });
}

// ---------- 獨創：樂曲 DNA 環形指紋 ----------
const MelodyDNA = React.memo(function MelodyDNA({ notes }) {
  const path = useMemo(() => {
    if (notes.length < 2) return null;
    const R0 = 46, R1 = 92, C = 100;
    const lo = Math.min(...notes.map(n => n.midi));
    const hi = Math.max(...notes.map(n => n.midi));
    const span = Math.max(1, hi - lo);
    const pts = notes.map((n, i) => {
      const ang = (i / notes.length) * Math.PI * 2 - Math.PI / 2;
      const r = R0 + (R1 - R0) * (n.midi - lo) / span;
      return [C + r * Math.cos(ang), C + r * Math.sin(ang)];
    });
    const d = pts.map((p, i) => (i === 0 ? `M ${p[0].toFixed(1)} ${p[1].toFixed(1)}` : `L ${p[0].toFixed(1)} ${p[1].toFixed(1)}`)).join(" ");
    return { d: d + " Z", pts, lo, hi };
  }, [notes]);
  if (!path) return null;
  return (
    <div className="rounded-2xl border border-fuchsia-200 bg-fuchsia-50/50 p-4 text-center">
      <h3 className="text-sm font-semibold text-fuchsia-800">樂曲 DNA 指紋（角度為時間軸 · 半徑為音高）</h3>
      <svg width={200} height={200} className="mx-auto mt-2" aria-label="樂曲 DNA 指紋">
        <defs>
          <radialGradient id="dnaG" cx="50%" cy="50%" r="50%">
            <stop offset="0" stopColor="#f0abfc" stopOpacity="0.15" />
            <stop offset="1" stopColor="#7e22ce" stopOpacity="0.06" />
          </radialGradient>
        </defs>
        <circle cx={100} cy={100} r={98} fill="url(#dnaG)" stroke="#e9d5ff" />
        <circle cx={100} cy={100} r={70} fill="none" stroke="#e9d5ff" strokeDasharray="3 3" />
        <circle cx={100} cy={100} r={46} fill="none" stroke="#e9d5ff" strokeDasharray="3 3" />
        <path d={path.d} fill="none" stroke="#a21caf" strokeWidth={2.2} strokeLinejoin="round" />
        {path.pts.map((p, i) => <circle key={i} cx={p[0]} cy={p[1]} r={3} fill={isBlack(notes[i].midi) ? "#e11d48" : "#7e22ce"} />)}
      </svg>
      <p className="mt-1 text-xs text-fuchsia-500">紅點為黑鍵 · 環形軌跡即整首旋律之獨一無二指紋</p>
    </div>
  );
});
// ---------- 匯出器 ----------
function beatsToABC(beats) {
  const q = quantize(beats);
  // 以 L:1/4 為單位：八分 = /2、十六分 = /4、附點 = 3/2、3/4、3
  if (q === 0.5) return "/2";
  if (q === 0.25) return "/4";
  if (q === 0.75) return "3/4";
  if (q === 1.5) return "3/2";
  if (q === 3) return "3";
  if (q === 1) return "";
  return String(q);
}
function exportABC(list, useBpm, title, meter, key, dual = false, marks = null, composer = "", dyn = null) {
  const perBar = beatsPerBarOf(meter);
  // 力度記號 → ABC 裝飾記號（!p! 等；漸強漸弱以未閉合括號表示，匯入端可辨識）
  const DYN_ABC = { "p": "!p!", "mp": "!mp!", "mf": "!mf!", "f": "!f!", "ff": "!ff!", "cresc.": "!crescendo(", "dim.": "!diminuendo(" };
  const dynMap = {};
  for (const d of (dyn || [])) {
    if (d.at >= 0 && d.at < list.length && DYN_ABC[d.text]) (dynMap[d.at] = dynMap[d.at] || []).push(DYN_ABC[d.text]);
  }
  const tokOf = (n, di) => ((dynMap[di] || []).join("") + (n.grace
    ? "{" + midiToAbc(n.midi) + "}"
    : (n.chord && n.chord.length
      ? "[" + [n.midi, ...n.chord].map(midiToAbc).join("") + "]"
      : midiToAbc(n.midi)) + beatsToABC(n.beats)));
  const wrap = (arr, sep) => {
    const lines = [];
    let line = "";
    for (const t of arr) {
      if (line && (line + sep + t).length > 68) { lines.push(line); line = t; }
      else line = line ? line + sep + t : t;
    }
    if (line) lines.push(line);
    return lines;
  };
  if (dual) {
    // 雙聲部：以小節為單位分流雙手（C4 界），無音之手以全小節休止符補位
    // 段落標記換算至小節位置：兩聲部同步發出 |:/:|/|1/|2（小節內之標記對齊至該小節邊界）
    const barOf = {};
    let bb = 0, bacc = 0;
    for (let i = 0; i < list.length; i++) {
      barOf[i] = bb;
      if (!list[i].grace) bacc += quantize(list[i].beats);
      if (bacc >= perBar) { bacc = 0; bb++; }
    }
    const barMarks = {};
    for (const m of (marks || [])) {
      if (m.at >= 0 && m.at < list.length && barOf[m.at] !== undefined) (barMarks[barOf[m.at]] = barMarks[barOf[m.at]] || []).push(m.kind);
    }
    const v1 = [], v2 = []; // 每小節之字串
    let cur1 = [], cur2 = [], bAcc = 0;
    const isLeft = (n) => (n.hand ? n.hand === "L" : n.midi < 60);
    const pushBar = (final) => {
      const barLen = final && bAcc > 0 ? quantize(bAcc) : perBar;
      const mkT = (barMarks[v1.length] || []).map(k => k === "DC" ? "!D.C.!" : k === "FINE" ? "!fine!" : k).join(" ");
      const b1 = cur1.length ? cur1.join(" ") : `z${barLen}`;
      const b2 = cur2.length ? cur2.join(" ") : `z${barLen}`;
      v1.push(mkT ? `${mkT} ${b1}` : b1);
      v2.push(mkT ? `${mkT} ${b2}` : b2);
      cur1 = []; cur2 = []; bAcc = 0;
    };
    for (let di = 0; di < list.length; di++) {
      const n = list[di];
      (isLeft(n) ? cur2 : cur1).push(tokOf(n, di));
      if (!n.grace) bAcc += quantize(n.beats);
      if (bAcc >= perBar) pushBar(false);
    }
    if (cur1.length || cur2.length || !v1.length) pushBar(true);
    return [
      "X:1", `T:${title || "琴聲音譜"}`, ...(composer ? [`C:${composer}`] : []), `M:${meter || "4/4"}`, "L:1/4", `Q:${useBpm}`, key || "K:C",
      "V:1 clef=treble name=\"右手\"", ...wrap(v1, " | "), " |]",
      "V:2 clef=bass name=\"左手\"", ...wrap(v2, " | "), " |]",
    ].join("\n");
  }
  const lines = ["X:1", `T:${title || "琴聲音譜"}`, ...(composer ? [`C:${composer}`] : []), `M:${meter || "4/4"}`, "L:1/4", `Q:${useBpm}`, key || "K:C"];
  // 段落標記（反覆／房屋）：單聲部逐音錨定；雙聲部於上方路徑換算至小節同步輸出
  const mkMap = {};
  for (const m of (marks || [])) {
    if (m.at >= 0 && m.at < list.length) (mkMap[m.at] = mkMap[m.at] || []).push(m.kind);
  }
  const mkTok = (i) => (mkMap[i] || []).map(k => k === "|:" ? "|:" : k === ":|" ? ":|" : k === "|1" ? "|1" : k === "|2" ? "|2" : k === "DC" ? "!D.C.!" : k === "FINE" ? "!fine!" : "").join("");
  let line = " ";
  let bAcc = 0, barNo = 0;
  for (let i = 0; i < list.length; i++) {
    const n = list[i];
    const mkT = mkTok(i);
    if (mkT) {
      if (line.length + mkT.length > 68) { lines.push(line); line = " " + mkT; }
      else line += " " + mkT;
      if (line.trim()) { lines.push(line); line = " "; }
    }
    const tok = tokOf(n, i);
    if (!n.grace) bAcc += quantize(n.beats);
    if (bAcc >= perBar) { bAcc = 0; barNo++; }
    if (line.length + tok.length > 68) { lines.push(line); line = " " + tok; }
    else line += " " + tok;
    if (barNo > 0 && bAcc === 0 && line.trim()) { lines.push(line + " |"); line = " "; barNo = 0; }
  }
  if (line.trim()) lines.push(line + " |]");
  return lines.join("\n");
}
// ---------- MusicXML 匯出（score-partwise 4.1，MuseScore 標準格式） ----------
const MXL_TYPE_OF = { 4: "whole", 3: "half", 2: "half", 1.5: "quarter", 1: "quarter", 0.75: "eighth", 0.5: "eighth", 0.25: "16th" };
const MXL_DOTS_OF = { 3: 1, 1.5: 1, 0.75: 1 };
function mxlPitch(midi) {
  const pc = midi % 12;
  const map = [[0, "C", 0], [1, "C", 1], [2, "D", 0], [3, "D", 1], [4, "E", 0], [5, "F", 0], [6, "F", 1], [7, "G", 0], [8, "G", 1], [9, "A", 0], [10, "A", 1], [11, "B", 0]];
  const [, step, alter] = map[pc];
  return `<step>${step}</step>${alter ? `<alter>${alter}</alter>` : ""}<octave>${Math.floor(midi / 12) - 1}</octave>`;
}
function exportMusicXML(list, title, meter, fifths, dual = false) {
  const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const [nb, nt] = meter === "6/8" ? [6, 8] : meter === "3/4" ? [3, 4] : [4, 4];
  const perBar = { "4/4": 4, "3/4": 3, "6/8": 3 }[meter] || 4;
  const parts = dual
    ? [["P1", "右手", (n) => !(n.hand ? n.hand === "L" : n.midi < 60), "G", 2], ["P2", "左手", (n) => (n.hand ? n.hand === "L" : n.midi < 60), "F", 4]]
    : [["P1", "鋼琴", () => true, "G", 2]];
  const qOf = (b) => Number(Object.keys(MXL_TYPE_OF).find(k => Math.abs(k - b) < 1e-6)) || 1;
  const noteXml = (n, voice) => {
    const q = n.grace ? 0.5 : qOf(n.beats);
    const dur = Math.round(q * 4);
    const main = `      <note>${n.grace ? '<grace slash="yes"/>' : ""}<pitch>${mxlPitch(n.midi)}</pitch>${n.grace ? "" : `<duration>${dur}</duration>`}<voice>${voice}</voice><type>${MXL_TYPE_OF[q]}</type>${MXL_DOTS_OF[q] ? "<dot/>" : ""}${[1, 3, 6, 8, 10].includes(n.midi % 12) ? "<accidental>sharp</accidental>" : ""}</note>\n`;
    const chords = (n.chord || []).map(cm =>
      `      <note><chord/><pitch>${mxlPitch(cm)}</pitch>${n.grace ? "" : `<duration>${dur}</duration>`}<voice>${voice}</voice><type>${MXL_TYPE_OF[q]}</type>${MXL_DOTS_OF[q] ? "<dot/>" : ""}${cm % 2 === 1 ? "<accidental>sharp</accidental>" : ""}</note>\n`).join("");
    return main + chords; // 主音在前，和弦音以 <chord/> 附屬（MusicXML 慣例）
  };
  let xml = `<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.1 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">\n<score-partwise version="4.1">\n  <work><work-title>${esc(title || "琴聲音譜")}</work-title></work>\n  <identification><encoding><software>琴聲音譜撰寫器</software></encoding></identification>\n  <part-list>\n`;
  for (const [id, name] of parts) xml += `    <score-part id="${id}"><part-name>${esc(name)}</part-name></score-part>\n`;
  xml += "  </part-list>\n";
  let pi = 0;
  for (const [id, , keep, clefSign, clefLine] of parts) {
    pi++;
    xml += `  <part id="${id}">\n`;
    const notes = list.filter(keep);
    let barNo = 1, acc = 0, bar = "";
    const openBar = () => {
      bar = `    <measure number="${barNo}">` + (barNo === 1
        ? `\n      <attributes><divisions>4</divisions><key><fifths>${fifths || 0}</fifths></key><time><beats>${nb}</beats><beat-type>${nt}</beat-type></time><clef><sign>${clefSign}</sign><line>${clefLine}</line></clef></attributes>\n`
        : "\n");
    };
    const closeBar = () => { xml += bar + "    </measure>\n"; barNo++; };
    openBar();
    for (const n of notes) {
      bar += noteXml(n, pi);
      if (!n.grace) acc += n.grace ? 0 : qOf(n.beats);
      if (acc >= perBar) { acc = 0; closeBar(); openBar(); }
    }
    if (bar.includes("<note>")) closeBar();
    else if (barNo === 1) { bar += `      <note><rest/><duration>${perBar * 4}</duration><voice>${pi}</voice></note>\n`; closeBar(); } // 空聲部以全小節休止補位
    xml += "  </part>\n";
  }
  xml += "</score-partwise>";
  return xml;
}
function vlq(n) {
  const b = [n & 0x7f];
  while ((n >>= 7)) b.unshift((n & 0x7f) | 0x80);
  return b;
}
function notesToSMF(notes, bpm, meter, fifths, minor) {
  const TPQ = 480;
  // 拍號 Meta：6/8 以附點四分為節拍單位（每 click 三個八分音符）
  const [nn, dd, cc] = meter === "6/8" ? [6, 3, 36] : meter === "3/4" ? [3, 2, 24] : [4, 2, 24];
  const trk = [0, 0xC0, 0x00];
  const us = Math.round(60000000 / bpm);
  trk.push(0, 0xFF, 0x51, 3, (us >> 16) & 255, (us >> 8) & 255, us & 255);
  trk.push(0, 0xFF, 0x58, 4, nn, dd, cc, 8);
  trk.push(0, 0xFF, 0x59, 2, fifths & 255, minor ? 1 : 0);
  const events = [];
  let cursor = 0;
  for (let i = 0; i < notes.length; i++) {
    const isGrace = !!notes[i].grace;
    const dur = isGrace ? 30 : Math.max(1, Math.round(quantize(notes[i].beats) * TPQ));
    const midis = notes[i].chord && notes[i].chord.length ? [notes[i].midi, ...notes[i].chord] : [notes[i].midi];
    for (const m of midis) {
      events.push({ tick: cursor, bytes: [0x90, m & 127, 90] });
      events.push({ tick: cursor + dur, bytes: [0x80, m & 127, 0] });
    }
    cursor += dur;
  }
  events.sort((a, b) => a.tick - b.tick);
  let prev = 0;
  for (let i = 0; i < events.length; i++) {
    trk.push(...vlq(events[i].tick - prev), ...events[i].bytes);
    prev = events[i].tick;
  }
  trk.push(0, 0xFF, 0x2F, 0);
  const header = [
    0x4D,0x54,0x68,0x64, 0,0,0,6, 0,0, 0,1, (TPQ >> 8) & 255, TPQ & 255,
    0x4D,0x54,0x72,0x6B, (trk.length >> 24) & 255, (trk.length >> 16) & 255, (trk.length >> 8) & 255, trk.length & 255,
  ];
  return new Uint8Array([...header, ...trk]);
}

// ---------- 離線轉譯（共用偵測引擎） ----------
function transcribeBuffer(audioBuffer, bpm, poly, onProgress) {
  const sr = audioBuffer.sampleRate;
  const data = audioBuffer.getChannelData(0);
  const WIN = 4096, HOP = 2048;
  const out = [];
  const active = {};
  let cur = null, stable = 0;
  const commit = (midi, startSec, endSec) => {
    out.push({ midi, start: startSec, end: endSec, grace: (endSec - startSec) < 0.11 });
  };
  for (let pos = 0; pos + WIN <= data.length; pos += HOP) {
    const frame = data.subarray(pos, pos + WIN);
    const now = pos / sr;
    if (poly) {
      const { pitches, rms } = PitchEngine.detectChords(frame, sr);
      if (rms > 0.015) {
        const set = new Set(pitches);
        for (const k of Object.keys(active)) {
          if (!set.has(+k)) { commit(+k, active[+k], now); delete active[+k]; }
        }
        for (let i = 0; i < pitches.length; i++) {
          if (!(pitches[i] in active)) active[pitches[i]] = now;
        }
      } else {
        for (const k of Object.keys(active)) { commit(+k, active[+k], now); delete active[+k]; }
      }
    } else {
      const { freq, rms } = PitchEngine.detect(frame, sr);
      const midi = freq > 0 ? freqToMidi(freq) : null;
      if (midi !== null && rms > 0.015) {
        const smooth = PitchEngine.pushHist(midi);
        if (cur && cur.midi === smooth) stable++;
        else {
          if (cur && stable >= 3) commit(cur.midi, cur.start, now);
          cur = { midi: smooth, start: now };
          stable = 1;
        }
      } else if (cur && rms <= 0.012) {
        if (stable >= 3) commit(cur.midi, cur.start, now);
        cur = null; stable = 0; PitchEngine.resetHist();
      }
    }
    if (onProgress && ((pos / HOP) & 31) === 0) onProgress(pos / data.length);
  }
  const endSec = data.length / sr;
  if (cur && stable >= 3) commit(cur.midi, cur.start, endSec);
  for (const k of Object.keys(active)) commit(+k, active[+k], endSec);
  // 同時起音之音群合併為和絃音符（容差 90ms）
  out.sort((a, b) => a.start - b.start || a.midi - b.midi);
  const groups = [];
  let g = null;
  for (const it of out) {
    if (!g || it.start - g.start > 0.09) { g = { start: it.start, end: it.end, midis: [it.midi], grace: it.grace }; groups.push(g); }
    else { g.end = Math.max(g.end, it.end); g.midis.push(it.midi); if (it.grace) g.grace = true; }
  }
  const outNotes = groups.map(gr => {
    const midis = [...new Set(gr.midis)].sort((a, b) => a - b);
    const dSec = gr.end - gr.start;
    const beats = Math.max(0.25, (dSec * bpm) / 60);
    const base = midis.length > 1 ? { midi: midis[0], beats, chord: midis.slice(1) } : { midi: midis[0], beats };
    return gr.grace ? { ...base, grace: true } : base;
  });
  const merged = [];
  for (let i = 0; i < outNotes.length; i++) {
    const last = merged[merged.length - 1];
    if (last && last.midi === outNotes[i].midi && !outNotes[i].chord && !last.chord && Math.abs(outNotes[i].beats - last.beats) < 0.01) last.beats += outNotes[i].beats;
    else merged.push(outNotes[i].chord ? { midi: outNotes[i].midi, beats: outNotes[i].beats, chord: outNotes[i].chord } : { midi: outNotes[i].midi, beats: outNotes[i].beats });
  }
  return merged;
}

// ---------- ABC 匯入解析（往返編輯） ----------
const ABC_BASE = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
function keyFifthsFromAbc(val) {
  const m = (val || "").trim().match(/^([A-Ga-g])(#|b)?\s*(m|min|minor)?/);
  if (!m) return { fifths: 0, minor: false };
  let pc = ABC_BASE[m[1].toUpperCase()] + (m[2] === "#" ? 1 : m[2] === "b" ? -1 : 0);
  pc = ((pc % 12) + 12) % 12;
  const isMinor = !!m[3];
  if (isMinor) pc = (pc + 3) % 12; // 相對大調之升降數
  const circle = { 0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 6: 6, 1: 7, 5: -1, 10: -2, 3: -3, 8: -4 };
  return { fifths: circle[pc] ?? 0, minor: isMinor };
}
function parseAbcDuration(s, i, unit) {
  // 回傳 [beats, nextIndex]；無時值標記則為單位時值
  let num = 1, den = 1, j = i;
  if (/\d/.test(s[j])) {
    let n = "";
    while (j < s.length && /\d/.test(s[j])) { n += s[j]; j++; }
    num = parseInt(n, 10) || 1;
  }
  if (s[j] === "/") {
    j++;
    if (/\d/.test(s[j])) {
      let d = "";
      while (j < s.length && /\d/.test(s[j])) { d += s[j]; j++; }
      den = parseInt(d, 10) || 2;
    } else den = 2;
  }
  return [unit * num / den, j];
}
function parseAbcPitch(s, i, sharpSet, flatSet) {
  // 解析（升降記號）音名（八度記號），回傳 [midi, nextIndex] 或 null
  let j = i;
  let acc = null;
  while (j < s.length && (s[j] === "^" || s[j] === "_" || s[j] === "=")) {
    if (acc === null) acc = 0;
    acc += s[j] === "^" ? 1 : s[j] === "_" ? -1 : 0;
    if (s[j + 1] === s[j]) j++; // ^^ / __
    j++;
  }
  const L = s[j];
  if (!ABC_BASE.hasOwnProperty(L ? L.toUpperCase() : "")) return null;
  const lower = L === L.toLowerCase() && L !== L.toUpperCase();
  let midi = 60 + ABC_BASE[L.toUpperCase()] + (lower ? 12 : 0);
  j++;
  while (s[j] === "'") { midi += 12; j++; }
  while (s[j] === ",") { midi -= 12; j++; }
  if (acc === null) {
    if (sharpSet.has(L.toUpperCase())) midi += 1;
    else if (flatSet.has(L.toUpperCase())) midi -= 1;
  } else midi += acc;
  midi = Math.min(108, Math.max(21, midi));
  return [midi, j];
}
// ---------- ABC 反覆記號展開（|: :| 與 |1 |2 房屋記號） ----------
function expandAbcRepeats(raw) {
  const re = /(\|:|:\||\|\s*[12]|\|]|\|)/g;
  const bars = [];
  let nextStartRep = false, nextEnding = null, m, last = 0, sawRepeat = false;
  const close = (text, endRep) => {
    if (!text.trim() && !nextStartRep && nextEnding === null && !endRep && bars.length) return; // 空小節不推入
    bars.push({ text, startRep: nextStartRep, endRep: !!endRep, ending: nextEnding });
    nextStartRep = false; nextEnding = null;
  };
  while ((m = re.exec(raw))) {
    const tok = m[1];
    const text = raw.slice(last, m.index);
    last = m.index + tok.length;
    if (tok === "|") close(text, false);
    else if (tok === "|:") { close(text, false); nextStartRep = true; sawRepeat = true; }
    else if (tok === ":|") { close(text, true); sawRepeat = true; if (/[12]/.test(raw.charAt(last))) { nextEnding = parseInt(raw.charAt(last), 10); last++; sawRepeat = true; } }
    else if (tok === "|]") close(text, false);
    else if (/^\|\s*[12]$/.test(tok)) { close(text, false); nextEnding = parseInt(tok.replace(/\D/g, ""), 10); sawRepeat = true; }
  }
  close(raw.slice(last), false);
  if (!sawRepeat) return raw;
  // 演奏順序模擬：反覆段自 |: 起第二次；第一遍走房屋 1（或無記號段），第二遍跳過房屋 1、走房屋 2
  const order = [];
  const repeatedBars = new Set(); // 每一小節之反覆至多觸發一次，防止巢狀記號迴圈
  let i = 0, repStart = 0, secondPass = false, guard = 0;
  while (i < bars.length && guard++ < 400) {
    const b = bars[i];
    if (b.startRep && !secondPass) { repStart = i; secondPass = false; }
    if (secondPass && b.ending === 1) { i++; continue; }
    if (!secondPass && b.ending === 2) { i++; continue; }
    order.push(b.text);
    if (b.endRep && !secondPass && !repeatedBars.has(i)) { repeatedBars.add(i); secondPass = true; i = repStart; continue; }
    if (b.endRep && secondPass) secondPass = false;
    i++;
  }
  return order.join(" | ");
}

function parseABC(text) {
  const lines = text.split(/\r?\n/);
  let title = "", meter = "4/4", unit = 1, bpm = 100, fifths = 0, minor = false;
  const music = [];
  const voices = []; // 雙聲部（V: 標頭）分組
  let inBody = false;
  for (const ln of lines) {
    if (!inBody) {
      const h = ln.match(/^([A-Za-z]):\s*(.*)$/);
      if (h && !/[|]/.test(h[1])) {
        const tag = h[1], val = h[2].trim();
        if (tag === "T" && !title) title = val;
        else if (tag === "M") meter = val;
        else if (tag === "L") {
          const p = val.split("/");
          unit = (4 * (parseInt(p[0], 10) || 1)) / (parseInt(p[1], 10) || 4);
        }
        else if (tag === "Q") { const n = val.match(/=\s*(\d+)/) || val.match(/(\d+)\s*$/); if (n) bpm = parseInt(n[1], 10); }
        else if (tag === "K") { const kf = keyFifthsFromAbc(val); fifths = kf.fifths; minor = kf.minor; }
        if (tag === "K") inBody = true; // K 之後為樂譜本體
        continue;
      }
      inBody = true;
    }
    if (!ln.trim()) continue;
    const vm = ln.match(/^V:\s*(\d+)\s*(.*)$/);
    if (vm) { voices.push({ num: parseInt(vm[1], 10) || (voices.length + 1), clef: vm[2] || "", lines: [] }); continue; }
    if (voices.length) voices[voices.length - 1].lines.push(ln);
    else music.push(ln);
  }
  if (voices.length === 1) voices[0].lines.forEach(l => music.push(l)); // 單一 V: 視同單聲部
  const sharpSet = new Set(), flatSet = new Set();
  if (fifths > 0) for (let k = 0; k < fifths; k++) sharpSet.add("FCGDAEB"[k]);
  if (fifths < 0) for (let k = 0; k < -fifths; k++) flatSet.add("BEADGCF"[k]);
  // 雙聲部：各聲部依時間軸解析（休止符推進游標），再依起始拍合併，標記 hand
  if (voices.length >= 2) {
    const merged = [];
    for (const v of voices) {
      const hand = /bass/i.test(v.clef) || v.num === 2 ? "L" : "R";
      const s = expandAbcRepeats(v.lines.join("\n"));
      const toks = s.match(/\[[^\]]*\][\d/]*|z[\d/]*|\{[^}]*\}|[\^_=]*[A-Ga-g][',]*[\d/]*|[|>:<-]|\n/g) || [];
      let cursor = 0, brFactor = 1, tieMidi = null;
      const pushEvent = (midi, beats, extra) => {
        beats = Math.max(0.25, beats);
        if (tieMidi === midi && merged.length && merged[merged.length - 1]._v === v.num) {
          merged[merged.length - 1].beats += beats;
          tieMidi = null;
        } else merged.push({ midi, beats, start: cursor, hand, _v: v.num, ...(extra || {}) });
        cursor += beats;
      };
      for (const t of toks) {
        if (t === "\n" || /^\|+$/.test(t) || t === ":") continue;
        if (t === ">") { if (merged.length) merged[merged.length - 1].beats *= 1.5; brFactor = 0.5; continue; }
        if (t === "<") { if (merged.length) merged[merged.length - 1].beats *= 0.5; brFactor = 1.5; continue; }
        if (t === "-") { tieMidi = merged.length ? merged[merged.length - 1].midi : null; continue; }
        if (/^z/.test(t)) { const r = parseAbcDuration(t, 1, unit); cursor += r[0]; continue; }
        if (/^\{/.test(t)) { // 倚音群
          const inner = t.slice(1, -1).match(/[\^_=]*[A-Ga-g][',]*/g) || [];
          for (const g of inner) {
            const r = parseAbcPitch(g, 0, sharpSet, flatSet);
            if (r) merged.push({ midi: r[0], beats: 0.25, start: cursor, hand, _v: v.num, grace: true });
          }
          continue;
        }
        if (/^\[/.test(t)) { // 和絃
          const m = t.match(/^\[([^\]]*)\]([\d/]*)$/);
          if (!m) continue;
          const midis = [];
          const inner = m[1].match(/[\^_=]*[A-Ga-g][',]*/g) || [];
          for (const p of inner) { const r = parseAbcPitch(p, 0, sharpSet, flatSet); if (r) midis.push(r[0]); }
          let beats = unit;
          if (m[2]) beats = parseAbcDuration(m[2], 0, unit)[0];
          if (brFactor !== 1) { beats *= brFactor; brFactor = 1; }
          const sorted = [...new Set(midis)].sort((a, b) => a - b);
          if (sorted.length) {
            if (tieMidi === sorted[0] && merged.length && merged[merged.length - 1]._v === v.num) {
              merged[merged.length - 1].beats += Math.max(0.25, beats);
              tieMidi = null;
            } else merged.push(sorted.length > 1
              ? { midi: sorted[0], beats: Math.max(0.25, beats), start: cursor, hand, _v: v.num, chord: sorted.slice(1) }
              : { midi: sorted[0], beats: Math.max(0.25, beats), start: cursor, hand, _v: v.num });
            cursor += Math.max(0.25, beats);
          }
          continue;
        }
        // 單音
        const m = t.match(/^([\^_=]*[A-Ga-g][',]*)([\d/]*)$/);
        if (!m) continue;
        const r = parseAbcPitch(m[1], 0, sharpSet, flatSet);
        if (!r) continue;
        let beats = unit;
        if (m[2]) beats = parseAbcDuration(m[2], 0, unit)[0];
        if (brFactor !== 1) { beats *= brFactor; brFactor = 1; }
        pushEvent(r[0], beats, undefined);
      }
    }
    merged.sort((a, b) => (a.start - b.start) || (a._v - b._v) || (a.midi - b.midi));
    merged.forEach(n => { delete n._v; });
    return { title, meter, bpm, notes: merged, restWarn: 0, fifths, minor, hands: true };
  }
  const s = expandAbcRepeats(music.join("\n"));
  const notesOut = [];
  let restWarn = 0;
  let i = 0, tieMidi = null, brFactor = 1;
  const pushNote = (midi, beats, extra) => {
    beats = Math.max(0.25, beats);
    if (tieMidi === midi && notesOut.length) {
      notesOut[notesOut.length - 1].beats += beats;
      Object.assign(notesOut[notesOut.length - 1], extra || {});
      tieMidi = null;
    } else notesOut.push({ midi, beats, ...(extra || {}) });
  };
  const readOne = (idx, graceMode) => {
    const r = parseAbcPitch(s, idx, sharpSet, flatSet);
    if (!r) return null;
    let [midi, j] = r;
    let beats = 0.25;
    if (!graceMode) [beats, j] = parseAbcDuration(s, j, unit);
    if (!graceMode && brFactor !== 1) { beats *= brFactor; brFactor = 1; }
    if (s[j] === "-") { j++; tieMidi = midi; }
    pushNote(midi, beats, graceMode ? { grace: true } : undefined);
    // 斷奏記號 > <：本音延長／縮短，下一音反向補償
    if (!graceMode && (s[j] === ">" || s[j] === "<")) {
      const gt = s[j] === ">";
      if (notesOut.length) notesOut[notesOut.length - 1].beats = Math.max(0.25, notesOut[notesOut.length - 1].beats * (gt ? 1.5 : 0.5));
      brFactor = gt ? 0.5 : 1.5;
      j++;
    }
    return j;
  };
  while (i < s.length) {
    const c = s[i];
    if (c === "\n" || c === " " || c === "\t") { i++; continue; }
    if (c === "%") { while (i < s.length && s[i] !== "\n") i++; continue; }
    if (c === "|" || c === ":" || c === "]" ) { i++; continue; }
    if (c === "[" && !/[A-Ga-g^_=]/.test(s[i + 1] || "")) { i++; continue; } // 行內標頭
    if (c === "{") { // 倚音群
      let j = i + 1;
      while (j < s.length && s[j] !== "}") {
        if (/[A-Ga-g^_=]/.test(s[j])) { const r = readOne(j, true); if (r) j = r; else j++; }
        else j++;
      }
      i = j + 1;
      continue;
    }
    if (c === "[") { // 和絃 [CEG]
      let j = i + 1;
      const midis = [];
      while (j < s.length && s[j] !== "]") {
        const r = parseAbcPitch(s, j, sharpSet, flatSet);
        if (r) { midis.push(r[0]); j = r[1]; } else j++;
      }
      j++;
      let beats, jb;
      [beats, jb] = parseAbcDuration(s, j, unit);
      j = jb;
      const sorted = [...new Set(midis)].sort((a, b) => a - b);
      if (sorted.length) {
        const beatsAdj = Math.max(0.25, beats * brFactor);
        brFactor = 1;
        if (tieMidi === sorted[0] && notesOut.length) {
          notesOut[notesOut.length - 1].beats += beatsAdj;
          tieMidi = null;
        } else notesOut.push(sorted.length > 1
          ? { midi: sorted[0], beats: beatsAdj, chord: sorted.slice(1) }
          : { midi: sorted[0], beats: beatsAdj });
        if (s[j] === "-") { j++; tieMidi = sorted[0]; }
      }
      i = j;
      continue;
    }
    if (c === "z" || c === "Z") { // 休止符：以延長前一音近似
      const r = parseAbcDuration(s, i + 1, unit);
      if (notesOut.length) notesOut[notesOut.length - 1].beats = Math.max(0.25, notesOut[notesOut.length - 1].beats + r[0]);
      else restWarn++;
      i = r[1];
      continue;
    }
    if (/[A-Ga-g^_=]/.test(c)) {
      const r = readOne(i, false);
      if (r) { i = r; continue; }
    }
    i++;
  }
  return { title, meter, bpm, notes: notesOut, restWarn, fifths, minor };
}

// ---------- 曲庫旋律比對（移調不變之音級間隔最長共同子序列） ----------
function matchLibrary(notes, pieces, tol = 1) {
  const iv = [];
  for (let i = 1; i < notes.length; i++) iv.push(notes[i].midi - notes[i - 1].midi);
  const results = [];
  for (const p of pieces) {
    const jv = [];
    for (let i = 1; i < p.notes.length; i++) jv.push(p.notes[i].midi - p.notes[i - 1].midi);
    if (!iv.length || !jv.length) continue;
    // 最長共同子串（允許 tol 半音內之間隔漂移），O(n·m) 動態規劃
    let best = 0, bestI = -1, bestJ = -1;
    let prev = new Uint16Array(jv.length + 1);
    for (let i = 1; i <= iv.length; i++) {
      const cur = new Uint16Array(jv.length + 1);
      for (let j = 1; j <= jv.length; j++) {
        if (Math.abs(iv[i - 1] - jv[j - 1]) <= tol) {
          const v = prev[j - 1] + 1;
          cur[j] = v;
          if (v > best) { best = v; bestI = i - v; bestJ = j - v; }
        }
      }
      prev = cur;
    }
    if (best > 0) {
      const coverage = Math.round(((best + 1) / notes.length) * 100);
      results.push({
        id: p.id, title: p.title, pieceLen: p.notes.length,
        matchedNotes: best + 1, coverage,
        start: bestI, pieceStart: bestJ,
      });
    }
  }
  results.sort((a, b) => b.matchedNotes - a.matchedNotes);
  return results.slice(0, 3);
}

// ---------- 曲庫跨曲重複清理（成對掃描） ----------
function findDuplicatePairs(pieces, minMatch = 5, minCover = 0.6) {
  const ivs = pieces.map(p => {
    const a = [];
    for (let i = 1; i < p.notes.length; i++) a.push(p.notes[i].midi - p.notes[i - 1].midi);
    return a;
  });
  const pairs = [];
  for (let i = 0; i < pieces.length; i++) {
    for (let j = i + 1; j < pieces.length; j++) {
      const iv = ivs[i], jv = ivs[j];
      if (!iv.length || !jv.length) continue;
      let best = 0;
      let prev = new Uint16Array(jv.length + 1);
      for (let a = 1; a <= iv.length; a++) {
        const cur = new Uint16Array(jv.length + 1);
        for (let b = 1; b <= jv.length; b++) {
          if (Math.abs(iv[a - 1] - jv[b - 1]) <= 1) { const v = prev[b - 1] + 1; cur[b] = v; if (v > best) best = v; }
        }
        prev = cur;
      }
      const matched = best + 1;
      const shorter = Math.min(pieces[i].notes.length, pieces[j].notes.length);
      const coverage = matched / shorter;
      if (best > 0 && matched >= minMatch && coverage >= minCover) {
        pairs.push({
          a: { id: pieces[i].id, title: pieces[i].title },
          b: { id: pieces[j].id, title: pieces[j].title },
          matched, coverage: Math.round(coverage * 100),
        });
      }
    }
  }
  return pairs;
}

// ---------- 曲式段落標記：演奏順序展開（|: :| 與 |1 |2） ----------
function expandMarksOrder(len, marks) {
  const mk = {};
  for (const m of (marks || [])) {
    if (m.at < 0 || m.at >= len) continue;
    (mk[m.at] = mk[m.at] || []).push(m.kind);
  }
  const hasMarker = Object.keys(mk).length > 0;
  const order = [];
  let i = 0, repStart = 0, secondPass = false, guard = 0, dcDone = false;
  const repeatedEnds = new Set();
  while (i < len && guard++ < 4000) {
    const kinds = mk[i] || [];
    // 房屋記號：非當前遍之結尾整段跳過至下一邊界標記
    const hasE1 = kinds.includes("|1");
    if (secondPass && hasE1) {
      // 第二遍跳過房屋 1，直接落於下一個房屋 2 標記；無房屋 2 則結束
      let j = i + 1;
      while (j < len && !(mk[j] || []).some(k => k === "|2")) j++;
      i = j; secondPass = false; continue;
    }
    order.push(i);
    if (kinds.includes("|:")) { if (!secondPass) repStart = i; }
    if (kinds.includes(":|")) {
      if (!secondPass && !repeatedEnds.has(i)) { repeatedEnds.add(i); secondPass = true; i = repStart; continue; }
      else if (secondPass) secondPass = false;
    }
    // D.C. 從頭反覆：僅跳回一次；Fine 終止：D.C. 反覆後遇 Fine 停止（播放該音後）
    if (kinds.includes("DC") && !dcDone) { dcDone = true; i = 0; continue; }
    if (dcDone && kinds.includes("FINE")) break;
    i++;
  }
  return hasMarker ? order : null; // 無標記時回 null，呼叫端沿用原始順序
}

// ---------- 指法建議（規則式）：白鍵音階位置開窗 1–5 指，依行進方向穿指換位，拇指避黑鍵 ----------
const FINGER_WHITE_PC = [0, 2, 4, 5, 7, 9, 11];
function fingerWhiteIdx(m) {
  const o = Math.floor(m / 12) * 7;
  const pc = m % 12;
  let acc = 0;
  for (let i = 0; i < FINGER_WHITE_PC.length; i++) { if (FINGER_WHITE_PC[i] === pc) return o + i + 1; if (FINGER_WHITE_PC[i] < pc) acc = i + 1; }
  return o + acc; // 黑鍵歸入其下方白鍵之音階位置
}
function suggestFingering(notes, dual) {
  const out = notes.map(() => null);
  const isLeft = (n) => dual && (n.hand ? n.hand === "L" : n.midi < 60);
  for (const hand of ["R", "L"]) {
    const idxs = notes.map((n, i) => [isLeft(n) ? "L" : "R", i]).filter(([h]) => h === hand).map(([, i]) => i);
    if (!idxs.length) continue;
    let prevW = null;
    let base = fingerWhiteIdx(notes[idxs[0]].midi) - 2; // 首音落第 3 指（居中預備）
    let groupFingers = []; // 同和弦已用手指（避撞指）
    for (const i of idxs) {
      const n = notes[i];
      const w = fingerWhiteIdx(n.midi);
      if (n.chord) {
        // 和弦附屬音：沿用現行視窗，不換位、不推進基準；取最近未用手指避撞指
        let f = Math.max(1, Math.min(5, w - base + 1));
        if (isBlack(n.midi) && (f === 1 || f === 5)) f = f === 1 ? 2 : 4; // 黑鍵避拇指與小指
        if (groupFingers.includes(f)) {
          for (const d of [1, -1, 2, -2, 3, -3, 4, -4]) { const c = f + d; if (c >= 1 && c <= 5 && !groupFingers.includes(c)) { f = c; break; } }
        }
        groupFingers.push(f);
        out[i] = { f, h: hand };
        continue;
      }
      groupFingers = []; // 主音重置和弦分組
      const jump = prevW === null ? 0 : w - prevW;
      let f;
      if (prevW !== null && Math.abs(jump) >= 5) {
        // 大跳（逾五個白鍵）：上行拇指落點、下行小指落點（雙手同則）
        base = jump > 0 ? w : w - 4; f = jump > 0 ? 1 : 5;
      } else {
        f = w - base + 1;
        if (f > 5) { base = w; f = 1; }        // 上行穿指回 1（123-1-2345 標準模式）
        if (f < 1) { base = w - 2; f = 3; }    // 下行跨指回 3（321-3-21 標準模式）
        if (isBlack(n.midi) && f === 1) { base = w - 1; f = 2; }       // 拇指避黑鍵
        else if (isBlack(n.midi) && f === 5) f = 4;                    // 小指避黑鍵
      }
      out[i] = { f: Math.max(1, Math.min(5, f)), h: hand };
      prevW = w;
    }
  }
  return out;
}

// ---------- 示範曲庫（內建經典練習曲，公共領域旋律） ----------
const DEMO_LIBRARY = [
  { name: "小星星（主題）", abc: "X:1\nT:小星星\nM:4/4\nL:1/4\nQ:1=90\nK:C\nC C G G | A A G2 | F F E E | D D C2 | G G F F | E E D2 |" },
  { name: "歡樂頌（主題）", abc: "X:1\nT:歡樂頌\nM:4/4\nL:1/4\nQ:1=100\nK:C\nE E F G | G F E D | C C D E | E D D2 | E E F G | G F E D | C C D E | D C C2 |" },
  { name: "小蜜蜂", abc: "X:1\nT:小蜜蜂\nM:4/4\nL:1/4\nQ:1=110\nK:C\nG E E2 | F D D2 | C D E F | G G G2 | G E E2 | F D D2 | C D E F | G4 |" },
  { name: "兩隻老虎（卡農）", abc: "X:1\nT:兩隻老虎\nM:4/4\nL:1/8\nQ:1=120\nK:C\nC2 D2 | E2 C2 | C2 D2 | E2 C2 | E2 F2 | G4 | E2 F2 | G4 |\nG2A2 G2F2 E2C2 | G2A2 G2F2 E2C2 | C2G,2 C4 | C2G,2 C4 |" },
  { name: "耶誕鈴聲（副歌）", abc: "X:1\nT:耶誕鈴聲\nM:4/4\nL:1/4\nQ:1=120\nK:C\nE E E z | E E E z | E G C D | E z z z |\nF F F F | F E E E | E D D E | D z G z |\nE E E z | E E E z | E G C D | E z z z |\nF F F F | F E E E | G G F D | C z z z |" },
  { name: "生日快樂歌（簡化版）", abc: "X:1\nT:生日快樂\nM:3/4\nL:1/4\nQ:1=100\nK:C\nG G A | G c B | G G A | G d c |\nG G g | g e c | A f f | f e c | d c2 |" },
  { name: "C 大調音階與琶音練習", abc: "X:1\nT:C 大調音階練習\nM:4/4\nL:1/4\nQ:1=80\nK:C\nC D E F | G A B c | d c B A | G F E D | C2 z2 |\nC E G c | e g c' e' | c' g e c | G E C z |" },
  { name: "a 小調音階練習", abc: "X:1\nT:a 小調音階練習\nM:4/4\nL:1/4\nQ:1=80\nK:Am\nA B c d | e f g a | g f e d | c B A z |" },
  { name: "給愛麗絲（開頭主題簡化）", abc: "X:1\nT:給愛麗絲\nM:3/8\nL:1/16\nQ:1=70\nK:Am\ne2 ^d2 e2 | ^d2 e2 =B2 | d2 c2 A2 | z2 C2 E2 | A2 c2 e2 | ^d2 e2 =B2 | d2 c2 A2 | z2 C2 E2 | A4 z2 |" },
  { name: "綠袖子（主題簡化）", abc: "X:1\nT:綠袖子\nM:3/4\nL:1/4\nQ:1=90\nK:Em\nE G A | B2 B | A G E | E2 z | D E F | G2 G | F E D | E2 z | E G A | B2 B | A G E | E2 z |" },
  { name: "奇異恩典（簡化）", abc: "X:1\nT:奇異恩典\nM:3/4\nL:1/4\nQ:1=80\nK:C\nD G B | G B G | B A G | E G E | D G B | G B G | B A B | c2 z |" },
  { name: "櫻花（簡化）", abc: "X:1\nT:櫻花\nM:4/4\nL:1/4\nQ:1=90\nK:Am\nA A B A | A A B A | A B c B | A B A2 | A B c B | A B A2 | B A G A | B A A2 |" },
  { name: "平安夜（簡化）", abc: "X:1\nT:平安夜\nM:3/4\nL:1/4\nQ:1=80\nK:C\nG G A | G G A | G G c | B2 G | A A c | B A G | G F E | D2 D | E E G | F D C | C2 z |" },
  { name: "卡農（帕海貝爾主題簡化）", abc: "X:1\nT:卡農\nM:4/4\nL:1/4\nQ:1=70\nK:D\nD2 F2 | A2 c2 | B2 A2 | G2 A2 | F2 A2 | D2 F2 | A2 B2 | c2 A2 | B2 G2 | A2 F2 | G2 E2 | F2 D2 |" },
  { name: "小步舞曲（巴哈 G 大調簡化）", abc: "X:1\nT:小步舞曲\nM:3/4\nL:1/8\nQ:1=110\nK:G\nD2 G2 A2 | B2 c2 A2 | G2 A2 B2 | c2 A2 G2 | D2 G2 A2 | B2 c2 d2 | B2 A2 G2 | A4 z2 |" },
  { name: "快樂的農夫（舒曼簡化）", abc: "X:1\nT:快樂的農夫\nM:4/4\nL:1/8\nQ:1=110\nK:C\nC2 E2 G2 E2 | C2 E2 G2 E2 | D2 F2 A2 F2 | D2 F2 A2 F2 | E2 G2 c2 G2 | E2 G2 c2 G2 | F2 A2 g2 F2 | E2 D2 C2 z2 |" },
  { name: "幽默曲（德佛札克簡化）", abc: "X:1\nT:幽默曲\nM:2/4\nL:1/8\nQ:1=80\nK:C\nG3 E | c3 G | A3 F | G3 E | D3 C | E3 D | C4 |" },
  { name: "老黑爵（佛斯特簡化）", abc: "X:1\nT:老黑爵\nM:4/4\nL:1/4\nQ:1=90\nK:C\nE G c B | A G E2 | D E D C | A2 z2 | E G c B | A G E2 | D E D C | C2 z2 |" },
  { name: "快樂的鐵匠（韓德爾簡化）", abc: "X:1\nT:快樂的鐵匠\nM:4/4\nL:1/4\nQ:1=100\nK:C\nC D E F | G2 A2 | B2 c2 | d2 c2 | B2 A2 | G2 F2 | E2 D2 | C4 |" },
  { name: "康康舞曲（奧芬巴赫簡化）", abc: "X:1\nT:康康舞曲\nM:2/4\nL:1/16\nQ:1=140\nK:C\nG2 G2 E2 E2 | F2 F2 D2 D2 | C4 E4 | G4 z4 | G2 G2 E2 E2 | F2 F2 D2 D2 | C4 B,4 | C8 |" },
  { name: "命運交響曲（開頭動機簡化）", abc: "X:1\nT:命運交響曲\nM:2/4\nL:1/8\nQ:1=100\nK:Cm\nz G G G | _E2 z2 | z G G G | _E2 z2 | F2 z2 |" },
  { name: "天鵝湖（場景主題簡化）", abc: "X:1\nT:天鵝湖\nM:4/4\nL:1/4\nQ:1=70\nK:Bm\nB2 z2 | F2 z2 | B2 z2 | f2 z2 | e2 d2 | c2 B2 | A2 G2 | F2 z2 |" },
  { name: "藍色多瑙河（開頭主題簡化）", abc: "X:1\nT:藍色多瑙河\nM:3/4\nL:1/4\nQ:1=90\nK:D\nD2 F2 | A2 d2 | c2 A2 | F2 D2 | G2 B2 | d2 c2 | A2 F2 | D4 |" },
  { name: "婚禮進行曲（華格納簡化）", abc: "X:1\nT:婚禮進行曲\nM:4/4\nL:1/4\nQ:1=90\nK:C\nG2 c2 | e2 g2 | e2 c2 | G4 | A2 d2 | f2 a2 | f2 d2 | A4 |" },
  { name: "鱒魚（舒伯特開頭簡化）", abc: "X:1\nT:鱒魚\nM:2/4\nL:1/8\nQ:1=110\nK:D\nD2 f2 | a2 d'2 | a2 f2 | d4 | D2 f2 | a2 d'2 | c'2 a2 | f4 |" },
  { name: "搖籃曲（布拉姆斯簡化）", abc: "X:1\nT:搖籃曲\nM:3/4\nL:1/4\nQ:1=80\nK:C\nE E G | E E G | G G B | A G E | D D F | E D C | C3 |" },
  { name: "茉莉花（中國民謠簡化）", abc: "X:1\nT:茉莉花\nM:4/4\nL:1/8\nQ:1=90\nK:C\nE2 E2 G2 A2 | c'2 A2 G2 E2 | D2 E2 G4 | E2 D2 E2 G2 | E2 D2 C4 |" },
  { name: "天鵝（聖桑簡化）", abc: "X:1\nT:天鵝\nM:4/4\nL:1/4\nQ:1=70\nK:G\nG2 A2 | B2 A2 | G2 F2 | E4 | D2 E2 | F2 G2 | A4 | G4 |" },
  { name: "晨歌（葛利格簡化）", abc: "X:1\nT:晨歌\nM:4/4\nL:1/8\nQ:1=80\nK:G\nG2 B2 d2 g2 | e2 d2 B2 G2 | A2 c2 e2 a2 | g2 e2 c2 A2 |" },
  { name: "G 弦上的空氣（巴哈簡化）", abc: "X:1\nT:G 弦上的空氣\nM:4/4\nL:1/4\nQ:1=60\nK:D\nF2 A2 | d2 c2 | B2 A2 | G4 | F2 E2 | D4 | F2 A2 | d2 e2 | f2 e2 | d4 |" },
  { name: "土耳其進行曲（莫札特開頭簡化）", abc: "X:1\nT:土耳其進行曲\nM:2/4\nL:1/16\nQ:1=110\nK:Am\nA4 ^G4 | A4 B4 | z2 c2 B4 | A4 z4 |" },
  { name: "卡門哈巴奈拉（比才簡化）", abc: "X:1\nT:卡門\nM:2/4\nL:1/8\nQ:1=100\nK:Dm\nA,2 ^C2 | D2 E2 | F2 E2 | D2 ^C2 | A,2 z2 |" },
  { name: "月光奏鳴曲第一樂章（貝多芬簡化）", abc: "X:1\nT:月光\nM:4/4\nL:1/8\nQ:1=60\nK:Am\nE2 A2 c2 e2 | c2 A2 E2 A2 | E2 A2 c2 e2 | c2 A2 E2 z2 |" },
  { name: "雨滴前奏曲（蕭邦簡化）", abc: "X:1\nT:雨滴\nM:4/4\nL:1/8\nQ:1=70\nK:C\nG2 G2 G2 G2 | E2 G2 c2 B2 | A2 G2 F2 G2 | E4 z4 |" },
  { name: "少女的祈禱（巴達捷芙斯卡簡化）", abc: "X:1\nT:少女的祈禱\nM:4/4\nL:1/8\nQ:1=80\nK:G\nd2 g2 b2 g2 | c'2 b2 a2 g2 | b2 g2 d2 g2 | b2 a2 g4 |" },
  { name: "春之歌（孟德爾頌簡化）", abc: "X:1\nT:春之歌\nM:4/4\nL:1/8\nQ:1=100\nK:C\nc2 e2 g2 c'2 | b2 g2 e2 c2 | d2 f2 a2 d'2 | c'4 z4 |" },
  { name: "女人善變（威爾第簡化）", abc: "X:1\nT:女人善變\nM:3/8\nL:1/8\nQ:1=110\nK:C\nE G c | G E C | D F A | G E C |" },
  { name: "泰伊索冥曲（馬斯奈簡化）", abc: "X:1\nT:冥想曲\nM:4/4\nL:1/4\nQ:1=66\nK:G\nG2 B2 | A2 G2 | E4 | D2 E2 | G2 A2 | B4 | G4 |" },
  { name: "聖母頌（舒伯特簡化）", abc: "X:1\nT:聖母頌\nM:4/4\nL:1/4\nQ:1=70\nK:C\nE2 G2 | B2 A2 | G2 E2 | D4 | E2 G2 | B2 c'2 | B2 A2 | G4 |" },
  { name: "夢幻曲（舒曼簡化）", abc: "X:1\nT:夢幻曲\nM:4/4\nL:1/4\nQ:1=76\nK:C\nG2 A2 | c2 B2 | A2 G2 | E4 | G2 A2 | c2 d2 | c4 |" },
  { name: "愛之夢（李斯特簡化）", abc: "X:1\nT:愛之夢\nM:4/4\nL:1/4\nQ:1=66\nK:C\nE2 G2 | c'2 B2 | A2 G2 | E4 | G2 A2 | B2 c'2 | G4 |" },
  { name: "匈牙利舞曲第五號（布拉姆斯簡化）", abc: "X:1\nT:匈牙利舞曲\nM:2/4\nL:1/8\nQ:1=100\nK:Gm\nD2 G2 | B2 A2 | G2 F2 | G4 | D2 G2 | B2 c'2 | B2 A2 | G4 |" },
  { name: "小狗圓舞曲（蕭邦簡化）", abc: "X:1\nT:小狗圓舞曲\nM:3/4\nL:1/8\nQ:1=140\nK:C\nG2 A2 B2 | c'2 B2 A2 | G2 A2 B2 | c'2 B2 A2 |" },
  { name: "月光（德布西簡化）", abc: "X:1\nT:月光\nM:4/4\nL:1/8\nQ:1=50\nK:C\nE2 G2 B2 e2 | d'2 c'2 B2 G2 | E2 G2 B2 e2 | d'2 B2 G4 |" },
  { name: "耶穌眾人期待之喜（巴哈簡化）", abc: "X:1\nT:耶穌眾人期待之喜\nM:3/4\nL:1/8\nQ:1=90\nK:G\nG2 B2 d2 | g2 f2 d2 | e2 g2 b2 | a2 g2 e2 |" },
  { name: "春（韋瓦第四季簡化）", abc: "X:1\nT:春\nM:4/4\nL:1/8\nQ:1=110\nK:C\nc'2 b2 g2 e2 | g2 a2 g2 e2 | f2 g2 a2 g2 | e4 z4 |" },
  { name: "軍隊進行曲（舒伯特簡化）", abc: "X:1\nT:軍隊進行曲\nM:2/4\nL:1/8\nQ:1=112\nK:C\nc2 e2 | g2 e2 | c'2 b2 | c'2 g2 | d2 f2 | a2 f2 | d'2 c'2 | d'2 a2 |" },
  { name: "六月船歌（柴可夫斯基簡化）", abc: "X:1\nT:船歌\nM:4/4\nL:1/8\nQ:1=70\nK:Gm\nB,2 G2 A2 G2 | B,2 G2 A4 | B,2 G2 A2 B2 | c'2 B2 A4 |" },
  { name: "哦蘇珊娜（佛斯特簡化）", abc: "X:1\nT:哦蘇珊娜\nM:2/4\nL:1/8\nQ:1=100\nK:C\nC2 D2 | E2 G2 | G2 A2 | G2 E2 | E2 D2 | C2 D2 | E2 E2 | D2 C2 | D4 |" },
  { name: "山魔王的宮殿（葛利格簡化）", abc: "X:1\nT:山魔王的宮殿\nM:4/4\nL:1/8\nQ:1=80\nK:Am\nE2 F2 G2 A2 | B2 A2 G2 F2 | E2 F2 G2 A2 | B4 z4 |" },
];

// ---------- 樂譜分享碼（QR）：精簡 QR 位元組模式編碼器（版本 1-14，等級 L） ----------
// 核心遮罩／格式位元／GF(256) 邏輯依 Arase qrcode-generator（MIT）；分區表由 ISO 標準表推導並對照公開 QR 表驗證
const QR_ECC_L = [0, 7, 10, 15, 20, 26, 18, 20, 24, 30, 18, 20, 24, 26, 30];
const QR_NB_L = [0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 4];
const QR_ALIGN = [[], [6, 18], [6, 22], [6, 26], [6, 30], [6, 34], [6, 22, 38], [6, 24, 42], [6, 26, 46], [6, 28, 50], [6, 30, 54], [6, 32, 58], [6, 34, 62], [6, 26, 46, 66], [6, 26, 48, 70]];
function qrRawModules(v) {
  let r = (16 * v + 128) * v + 64;
  if (v >= 2) { const na = Math.floor(v / 7) + 2; r -= (25 * na - 10) * na - 55; if (v >= 7) r -= 36; }
  return r;
}
function qrRsBlocks(v) {
  const ecc = QR_ECC_L[v], n = QR_NB_L[v];
  const D = Math.floor(qrRawModules(v) / 8) - ecc * n;
  const base = Math.floor(D / n), extra = D % n, blocks = [];
  for (let i = 0; i < n - extra; i++) blocks.push([base + ecc, base]);
  for (let i = 0; i < extra; i++) blocks.push([base + 1 + ecc, base + 1]);
  return blocks;
}
const QR_EXP = new Array(256), QR_LOG = new Array(256);
for (let i = 0; i < 8; i++) QR_EXP[i] = 1 << i;
for (let i = 8; i < 256; i++) QR_EXP[i] = QR_EXP[i - 4] ^ QR_EXP[i - 5] ^ QR_EXP[i - 6] ^ QR_EXP[i - 8];
for (let i = 0; i < 255; i++) QR_LOG[QR_EXP[i]] = i;
function qrEcc(data, len) { // Reed-Solomon 餘式（GF(256) 綜合除法）
  let gen = [1];
  for (let i = 0; i < len; i++) {
    const ng = new Array(gen.length + 1).fill(0);
    for (let j = 0; j < gen.length; j++) {
      ng[j] ^= gen[j];
      ng[j + 1] ^= QR_EXP[(QR_LOG[gen[j]] + i) % 255];
    }
    gen = ng;
  }
  const res = data.concat(new Array(len).fill(0));
  for (let i = 0; i < data.length; i++) {
    const c = res[i];
    if (c === 0) continue;
    for (let j = 0; j < gen.length; j++) {
      if (gen[j] === 0) continue;
      let e = QR_LOG[gen[j]] + QR_LOG[c];
      while (e >= 256) e -= 255;
      res[i + j] ^= QR_EXP[e];
    }
  }
  return res.slice(data.length);
}
function qrBchDigit(d) { let n = 0; while (d !== 0) { n++; d >>>= 1; } return n; }
const QR_G15 = (1 << 10) | (1 << 8) | (1 << 5) | (1 << 4) | (1 << 2) | (1 << 1) | 1;
const QR_G18 = (1 << 12) | (1 << 11) | (1 << 10) | (1 << 9) | (1 << 8) | (1 << 5) | (1 << 2) | 1;
const QR_G15_MASK = (1 << 14) | (1 << 12) | (1 << 10) | (1 << 4) | (1 << 1);
function qrBchTypeInfo(data) {
  let d = data << 10;
  while (qrBchDigit(d) - qrBchDigit(QR_G15) >= 0) d ^= (QR_G15 << (qrBchDigit(d) - qrBchDigit(QR_G15)));
  return ((data << 10) | d) ^ QR_G15_MASK;
}
function qrBchTypeNumber(data) {
  let d = data << 12;
  while (qrBchDigit(d) - qrBchDigit(QR_G18) >= 0) d ^= (QR_G18 << (qrBchDigit(d) - qrBchDigit(QR_G18)));
  return (data << 12) | d;
}
const QR_MASKS = [
  (i, j) => (i + j) % 2 === 0, (i, j) => i % 2 === 0, (i, j) => j % 3 === 0, (i, j) => (i + j) % 3 === 0,
  (i, j) => (Math.floor(i / 2) + Math.floor(j / 3)) % 2 === 0, (i, j) => (i * j) % 2 + (i * j) % 3 === 0,
  (i, j) => ((i * j) % 2 + (i * j) % 3) % 2 === 0, (i, j) => ((i * j) % 3 + (i + j) % 2) % 2 === 0,
];
function makeQrMatrix(bytes) { // 位元組模式、等級 L、自動選版 1-14；回 {size, ver, mask, modules}
  let ver = 0, blocks = null;
  for (let v = 1; v <= 14; v++) {
    const D = qrRsBlocks(v).reduce((s, b) => s + b[1], 0);
    if (4 + (v < 10 ? 8 : 16) + bytes.length * 8 <= D * 8) { ver = v; blocks = qrRsBlocks(v); break; }
  }
  if (!ver) return null; // 超出容量
  const D = blocks.reduce((s, b) => s + b[1], 0);
  const bits = [];
  const put = (num, len) => { for (let i = 0; i < len; i++) bits.push((num >>> (len - i - 1)) & 1); };
  put(4, 4); put(bytes.length, ver < 10 ? 8 : 16);
  for (const b of bytes) put(b, 8);
  if (bits.length + 4 <= D * 8) put(0, 4);
  while (bits.length % 8 !== 0) bits.push(0);
  const cw = [];
  for (let i = 0; i < bits.length; i += 8) { let b = 0; for (let j = 0; j < 8; j++) b = (b << 1) | bits[i + j]; cw.push(b); }
  let alt = false;
  while (cw.length < D) { cw.push(alt ? 0x11 : 0xEC); alt = !alt; }
  const dcs = [], ecs = [];
  let off = 0;
  for (const [total, dc] of blocks) {
    dcs.push(cw.slice(off, off + dc));
    ecs.push(qrEcc(cw.slice(off, off + dc), total - dc));
    off += dc;
  }
  const maxDc = Math.max(...dcs.map(d => d.length)), maxEc = Math.max(...ecs.map(e => e.length));
  const data = [];
  for (let i = 0; i < maxDc; i++) for (const d of dcs) if (i < d.length) data.push(d[i]);
  for (let i = 0; i < maxEc; i++) for (const e of ecs) if (i < e.length) data.push(e[i]);
  const size = ver * 4 + 17;
  const base = Array.from({ length: size }, () => new Array(size).fill(null));
  const finder = (r, c) => {
    for (let i = -1; i <= 7; i++) for (let j = -1; j <= 7; j++) {
      const rr = r + i, cc = c + j;
      if (rr < 0 || rr >= size || cc < 0 || cc >= size) continue;
      base[rr][cc] = (0 <= i && i <= 6 && (j === 0 || j === 6)) || (0 <= j && j <= 6 && (i === 0 || i === 6)) || (2 <= i && i <= 4 && 2 <= j && j <= 4);
    }
  };
  finder(0, 0); finder(size - 7, 0); finder(0, size - 7);
  for (const p of QR_ALIGN[ver]) for (const q of QR_ALIGN[ver]) {
    if (base[p][q] !== null) continue;
    for (let i = -2; i <= 2; i++) for (let j = -2; j <= 2; j++) base[p + i][q + j] = (i === -2 || i === 2 || j === -2 || j === 2 || (i === 0 && j === 0));
  }
  for (let i = 8; i < size - 8; i++) { if (base[i][6] === null) base[i][6] = i % 2 === 0; if (base[6][i] === null) base[6][i] = i % 2 === 0; }
  const build = (mask) => {
    const m = Array.from({ length: size }, (_, r) => base[r].slice());
    const fbits = qrBchTypeInfo((1 << 3) | mask); // 等級 L
    for (let i = 0; i < 15; i++) {
      const b = ((fbits >> i) & 1) === 1;
      if (i < 6) m[i][8] = b; else if (i < 8) m[i + 1][8] = b; else m[size - 15 + i][8] = b;
      if (i < 8) m[8][size - i - 1] = b; else if (i < 9) m[8][15 - i - 1 + 1] = b; else m[8][15 - i - 1] = b;
    }
    m[size - 8][8] = true;
    if (ver >= 7) {
      const vbits = qrBchTypeNumber(ver);
      for (let i = 0; i < 18; i++) {
        const b = ((vbits >> i) & 1) === 1;
        m[Math.floor(i / 3)][i % 3 + size - 8 - 3] = b;
        m[i % 3 + size - 8 - 3][Math.floor(i / 3)] = b;
      }
    }
    let inc = -1, row = size - 1, bitIdx = 7, byteIdx = 0;
    const mf = QR_MASKS[mask];
    for (let col = size - 1; col > 0; col -= 2) {
      if (col === 6) col--;
      while (true) {
        for (let c = 0; c < 2; c++) {
          if (m[row][col - c] === null) {
            let dark = byteIdx < data.length ? ((data[byteIdx] >>> bitIdx) & 1) === 1 : false;
            if (mf(row, col - c)) dark = !dark;
            m[row][col - c] = dark;
            if (--bitIdx === -1) { byteIdx++; bitIdx = 7; }
          }
        }
        row += inc;
        if (row < 0 || row >= size) { row -= inc; inc = -inc; break; }
      }
    }
    return m;
  };
  const penalty = (m) => {
    let lost = 0;
    for (let r = 0; r < size; r++) for (let c = 0; c < size; c++) {
      let same = 0; const dark = m[r][c];
      for (let i = -1; i <= 1; i++) { if (r + i < 0 || r + i >= size) continue; for (let j = -1; j <= 1; j++) { if (c + j < 0 || c + j >= size || (i === 0 && j === 0)) continue; if (dark === m[r + i][c + j]) same++; } }
      if (same > 5) lost += 3 + same - 5;
    }
    for (let r = 0; r < size - 1; r++) for (let c = 0; c < size - 1; c++) {
      const k = (m[r][c] ? 1 : 0) + (m[r + 1][c] ? 1 : 0) + (m[r][c + 1] ? 1 : 0) + (m[r + 1][c + 1] ? 1 : 0);
      if (k === 0 || k === 4) lost += 3;
    }
    for (let r = 0; r < size; r++) for (let c = 0; c <= size - 7; c++) if (m[r][c] && !m[r][c + 1] && m[r][c + 2] && m[r][c + 3] && m[r][c + 4] && !m[r][c + 5] && m[r][c + 6]) lost += 40;
    for (let c = 0; c < size; c++) for (let r = 0; r <= size - 7; r++) if (m[r][c] && !m[r + 1][c] && m[r + 2][c] && m[r + 3][c] && m[r + 4][c] && !m[r + 5][c] && m[r + 6][c]) lost += 40;
    let darkCount = 0; for (let r = 0; r < size; r++) for (let c = 0; c < size; c++) if (m[r][c]) darkCount++;
    lost += Math.abs(100 * darkCount / size / size - 50) / 5 * 10;
    return lost;
  };
  let bestMask = 0, bestM = null, bestP = Infinity;
  for (let mk = 0; mk < 8; mk++) {
    const m = build(mk);
    const p = penalty(m);
    if (p < bestP) { bestP = p; bestMask = mk; bestM = m; }
  }
  return { size, ver, mask: bestMask, modules: bestM };
}
// ---------- 分享編解碼器：樂譜 ↔ 緊湊二進位 ↔ base64url 文字（QR 內容） ----------
const SHARE_DUR = [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4];
function shareDurIdx(b) {
  let bi = 0, bd = Infinity;
  for (let i = 0; i < 8; i++) { const d = Math.abs(b - SHARE_DUR[i]); if (d < bd) { bd = d; bi = i; } }
  return bi;
}
const B64U = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
function b64uEnc(bytes) {
  let s = "";
  for (let i = 0; i < bytes.length; i += 3) {
    const b0 = bytes[i], b1 = bytes[i + 1], b2 = bytes[i + 2];
    s += B64U[b0 >> 2] + B64U[((b0 & 3) << 4) | ((b1 ?? 0) >> 4)];
    if (b1 === undefined) break;
    s += B64U[((b1 & 15) << 2) | ((b2 ?? 0) >> 6)];
    if (b2 === undefined) break;
    s += B64U[b2 & 63];
  }
  return s;
}
function b64uDec(str) {
  const out = [];
  for (let i = 0; i < str.length; i += 4) {
    const c = (ch) => { const v = B64U.indexOf(ch); return v < 0 ? 0 : v; };
    const a = c(str[i]), b = c(str[i + 1] ?? "A"), d = c(str[i + 2] ?? "A"), e = c(str[i + 3] ?? "A");
    out.push((a << 2) | (b >> 4));
    if (str[i + 2] !== undefined) out.push(((b & 15) << 4) | (d >> 2));
    if (str[i + 3] !== undefined) out.push(((d & 3) << 6) | e);
  }
  return out;
}
function encodeShare(notes, bpm) { // 回 "PSW1." + base64url；超出 QR 容量（一百六十項）回 null
  const flat = []; // [midi, durIdx, flags]；和弦音以 chordMember 旗標附屬前音
  for (const n of notes) {
    const dur = shareDurIdx(quantize(n.beats));
    flat.push([n.midi, dur, (n.grace ? 1 : 0) | (n.hand === "L" ? 2 : 0)]);
    for (const cm of (n.chord || [])) flat.push([cm, 0, 4]);
  }
  if (flat.length > 160) return null;
  const bytes = [1, Math.max(0, Math.min(255, Math.round(bpm) - 40)), (flat.length >> 8) & 0x3, flat.length & 0xff];
  for (const [midi, dur, fl] of flat) bytes.push(midi & 0x7f, (dur << 3) | fl);
  return "PSW1." + b64uEnc(bytes);
}
function decodeShare(text) { // 回 {notes, bpm} 或 null
  const t = text.trim().replace(/\s+/g, "");
  const body = t.startsWith("PSW1.") ? t.slice(5) : t;
  if (!body) return null;
  const bytes = b64uDec(body);
  if (bytes.length < 4 || bytes[0] !== 1) return null;
  const count = ((bytes[2] & 0x3) << 8) | bytes[3];
  if (bytes.length < 4 + count * 2) return null;
  const notes = [];
  for (let i = 0; i < count; i++) {
    const midi = bytes[4 + i * 2] & 0x7f;
    const dur = (bytes[5 + i * 2] >> 3) & 7;
    const fl = bytes[5 + i * 2] & 7;
    if (fl === 4) {
      const last = notes[notes.length - 1];
      if (last) (last.chord = last.chord || []).push(midi);
    } else {
      notes.push({ midi, beats: SHARE_DUR[dur], ...(fl & 1 ? { grace: true } : {}), ...(fl & 2 ? { hand: "L" } : {}) });
    }
  }
  if (!notes.length) return null;
  return { notes, bpm: Math.min(220, Math.max(40, bytes[1] + 40)) };
}

// ---------- 持久化（防抖 + 音檔剝離降級） ----------
function loadStore() {
  try {
    const raw = localStorage.getItem(STORE_KEY);
    if (raw) {
      const o = JSON.parse(raw);
      return {
        pieces: Array.isArray(o.pieces) ? o.pieces : [],
        notes: Array.isArray(o.notes) ? o.notes : [],
        marks: Array.isArray(o.marks) ? o.marks : [],
        dyn: Array.isArray(o.dyn) ? o.dyn : [],
        suites: Array.isArray(o.suites) ? o.suites : [],
        practiceLog: Array.isArray(o.practiceLog) ? o.practiceLog : [],
        earLog: Array.isArray(o.earLog) ? o.earLog : [],
        settings: (o.settings && typeof o.settings === "object") ? o.settings : {},
      };
    }
  } catch (e) {}
  return { pieces: [], notes: [], marks: [], dyn: [], suites: [], practiceLog: [], earLog: [], settings: {} };
}
function saveStore(pieces, notes, marks, dyn, suites, practiceLog, earLog, settings) {
  try {
    localStorage.setItem(STORE_KEY, JSON.stringify({ pieces, notes, marks, dyn, suites, practiceLog, earLog, settings }));
    return true;
  } catch (e) {
    try {
      const lean = pieces.map(({ audio, ...rest }) => rest);
      localStorage.setItem(STORE_KEY, JSON.stringify({ pieces: lean, notes, marks, dyn, suites, practiceLog, earLog, settings }));
      return false;
    } catch (e2) {
      return false;
    }
  }
}
// ---------- 標準 MIDI 檔解析（SMF Type 0/1 轉譜） ----------
function parseMidi(u8) { // 回 {notes, bpm} 或 null；支援 running status、vel=0 關音、速度 Meta、同拍和絃合併
  if (!u8 || u8.length < 14) return null;
  const rd32 = (o) => ((u8[o] << 24) | (u8[o+1] << 16) | (u8[o+2] << 8) | u8[o+3]) >>> 0;
  const rd16 = (o) => (u8[o] << 8) | u8[o+1];
  if (String.fromCharCode(u8[0], u8[1], u8[2], u8[3]) !== "MThd") return null;
  const hlen = rd32(4), ntrk = rd16(10);
  let div = rd16(12);
  if (div & 0x8000) div = 480; // SMPTE 時間格式不支援，退回 480 PPQ
  const tpb = div || 480;
  let off = 8 + hlen;
  const notes = [], tempos = [];
  for (let t = 0; t < ntrk && off + 8 <= u8.length; t++) {
    if (String.fromCharCode(u8[off], u8[off+1], u8[off+2], u8[off+3]) !== "MTrk") break;
    const len = rd32(off + 4);
    const end = off + 8 + len;
    let p = off + 8, tick = 0, status = 0;
    const open = {}; // midi -> 起音 tick
    while (p < end && p < u8.length) {
      let d = 0;
      while (true) { const b = u8[p++]; d = (d << 7) | (b & 0x7f); if (!(b & 0x80)) break; }
      tick += d;
      let s = u8[p];
      if (s & 0x80) { status = s; p++; } else s = status;
      if (s === 0xFF) {
        const mt = u8[p++]; let ml = 0;
        while (true) { const b = u8[p++]; ml = (ml << 7) | (b & 0x7f); if (!(b & 0x80)) break; }
        if (mt === 0x51 && ml === 3) tempos.push(((u8[p] << 16) | (u8[p+1] << 8) | u8[p+2]) >>> 0);
        p += ml;
      } else if (s === 0xF0 || s === 0xF7) {
        let ml = 0;
        while (true) { const b = u8[p++]; ml = (ml << 7) | (b & 0x7f); if (!(b & 0x80)) break; }
        p += ml;
      } else {
        const type = s & 0xf0;
        if (type === 0x90) {
          const note = u8[p++], vel = u8[p++];
          if (vel > 0) open[note] = tick;
          else { const st = open[note]; if (st !== undefined) { notes.push({ tick: st, dur: tick - st, midi: note }); delete open[note]; } }
        } else if (type === 0x80) {
          const note = u8[p++]; p++;
          const st = open[note]; if (st !== undefined) { notes.push({ tick: st, dur: tick - st, midi: note }); delete open[note]; }
        } else if (type === 0xA0 || type === 0xB0 || type === 0xE0) p += 2;
        else if (type === 0xC0 || type === 0xD0) p += 1;
        else return null;
      }
    }
    off = end;
  }
  if (!notes.length) return null;
  notes.sort((a, b) => a.tick - b.tick || a.midi - b.midi);
  const out = [];
  for (const n of notes) {
    const prev = out[out.length - 1];
    if (prev && Math.abs(n.tick - prev._t) <= Math.max(1, Math.round(tpb / 48))) {
      (prev.chord = prev.chord || []).push(n.midi); // 同起音（±約 1/48 拍）合併為和絃
    } else {
      out.push({ midi: n.midi, beats: Math.max(0.25, Math.min(4, n.dur / tpb)), _t: n.tick });
    }
  }
  for (const o of out) delete o._t;
  const bpm = tempos.length ? Math.min(240, Math.max(40, Math.round(60000000 / tempos[tempos.length - 1]))) : 90;
  return { notes: out, bpm };
}
// ---------- WAV 匯出（原始錄音轉 16-bit PCM WAV） ----------
function encodeWav(channels, sampleRate) {
  const nCh = channels.length, len = channels[0].length;
  const blockAlign = nCh * 2, dataSize = len * blockAlign;
  const buf = new Uint8Array(44 + dataSize);
  const dv = new DataView(buf.buffer);
  const wstr = (o, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(o + i, s.charCodeAt(i)); };
  wstr(0, "RIFF"); dv.setUint32(4, 36 + dataSize, true); wstr(8, "WAVE");
  wstr(12, "fmt "); dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, nCh, true);
  dv.setUint32(24, sampleRate, true); dv.setUint32(28, sampleRate * blockAlign, true);
  dv.setUint16(32, blockAlign, true); dv.setUint16(34, 16, true);
  wstr(36, "data"); dv.setUint32(40, dataSize, true);
  let o = 44;
  for (let i = 0; i < len; i++) for (let c = 0; c < nCh; c++) {
    let v = channels[c][i];
    v = v < -1 ? -1 : v > 1 ? 1 : v;
    dv.setInt16(o, v < 0 ? v * 0x8000 : v * 0x7fff, true);
    o += 2;
  }
  return buf;
}
const blobToDataURL = async (blob) => {
  return new Promise((res) => {
    const fr = new FileReader();
    fr.onload = () => res(fr.result);
    fr.readAsDataURL(blob);
  });
}

/* ============================================================
 * UI 元件層（React.memo 隔離重繪）
 * ============================================================ */

function ToolBtn({ icon: Icon, label, onClick, disabled, tone = "ghost" }) {
  const tones = {
    ghost: "border border-slate-200 bg-white text-slate-500 hover:border-slate-300 hover:bg-slate-50 hover:text-slate-800",
    primary: "bg-slate-800 text-white hover:bg-slate-900 shadow",
    indigo: "bg-indigo-600 text-white hover:bg-indigo-700 shadow",
    emerald: "bg-emerald-600 text-white hover:bg-emerald-700 shadow",
    violet: "border border-violet-300 bg-violet-50 text-violet-600 hover:bg-violet-100",
  };
  return (
    <button onClick={onClick} disabled={disabled} aria-label={label} title={label}
      className={`group relative flex h-11 w-11 items-center justify-center rounded-full transition active:scale-90 disabled:opacity-40 ${tones[tone]}`}>
      <Icon className="h-5 w-5" aria-hidden="true" />
      <span className="pointer-events-none absolute -top-9 left-1/2 z-10 -translate-x-1/2 whitespace-nowrap rounded-md bg-slate-900 px-2 py-1 text-xs text-white opacity-0 transition group-hover:opacity-100">{label}</span>
    </button>
  );
}

const STAFF_LINES = [0, -14, -28, -42, -56];
const SYS_W = 840;

const Staff = React.memo(function Staff({ notes, highlight = -1, selected = -1, onSelect, beatsPerBar = 4, dual = false, marks = [], dyn = [] }) {
  // 多系統分頁渲染：每行四小節，避免單一超寬 SVG（長曲效能關鍵）
  // 雙手譜面：低音（可 n.hand="L" 指定，否則以 C4 為界自動分流）繪於低音譜號聲部
  const YB = 300; // 低音聲部基準線
  const systems = useMemo(() => {
    const out = [];
    let acc = [], bars = [], hits = [];
    let x = 60, beatAcc = 0, barCount = 0;
    let sysStart = 0;
    const flush = () => {
      out.push({ acc, bars, hits, startIdx: sysStart, totalW: Math.max(720, x + 60) });
      acc = []; bars = []; hits = [];
      x = 60; beatAcc = 0; barCount = 0;
      sysStart = 0;
    };
    for (let i = 0; i < notes.length; i++) {
      if (!acc.length) sysStart = i;
      const n = notes[i];
      const rawDur = quantize(n.beats);
      const dur = DOTTED_BASE[rawDur] ?? rawDur; // 附點節奏之基底形狀
      const dotted = DOTTED_BASE[rawDur] !== undefined;
      const grace = !!n.grace;
      const prevAcc = beatAcc;
      if (!grace) beatAcc += rawDur;
      const bass = dual && (n.hand ? n.hand === "L" : n.midi < 60);
      const yb = bass ? YB : 130;
      const rel = staffY(bass ? n.midi + 21 : n.midi); // 低音譜號：底線為 G2，音高映射偏移 21
      const cx = x, cy = yb + rel;
      const black = isBlack(n.midi);
      const sel = i === selected;
      const hl = i === highlight;
      const color = sel ? "#7c3aed" : hl ? "#e11d48" : grace ? "#475569" : (n.conf !== undefined && n.conf < 0.45 ? "#b45309" : "#1e293b");
      if (grace) {
        // 倚音：小型符頭＋斜線劃記，不佔節拍
        acc.push(<ellipse key={"h"+i} cx={cx} cy={cy} rx={6} ry={4.4} fill={color} transform={`rotate(-18 ${cx} ${cy})`} />);
        acc.push(<line key={"gs"+i} x1={cx-4} y1={cy-12} x2={cx+4} y2={cy+4} stroke={color} strokeWidth={1.6} />);
      } else if (dur >= 4) {
        acc.push(<circle key={"h"+i} cx={cx} cy={cy} r={9} fill="none" stroke={color} strokeWidth={2.2} />);
      } else {
        acc.push(<ellipse key={"h"+i} cx={cx} cy={cy} rx={8.5} ry={6.2} fill={color} transform={`rotate(-18 ${cx} ${cy})`} />);
        if (dur <= 2) {
          const up = rel > -6;
          if (up) acc.push(<line key={"s"+i} x1={cx+8} y1={cy-2} x2={cx+8} y2={cy-56} stroke={color} strokeWidth={2} />);
          else acc.push(<line key={"s"+i} x1={cx-8} y1={cy+2} x2={cx-8} y2={cy+56} stroke={color} strokeWidth={2} />);
        }
        if (dur === 0.5) {
          const up = rel > -6;
          acc.push(up
            ? <path key={"f"+i} d={`M ${cx+8} ${cy-56} q 14 6 8 22`} fill="none" stroke={color} strokeWidth={2} />
            : <path key={"f"+i} d={`M ${cx-8} ${cy+56} q 14 -6 8 -22`} fill="none" stroke={color} strokeWidth={2} />);
        }
        if (dur === 0.25) {
          const up = rel > -6;
          const sx = up ? cx + 8 : cx - 8, sy = up ? cy - 56 : cy + 56, dir = up ? 1 : -1;
          acc.push(<path key={"fa"+i} d={`M ${sx} ${sy} q 14 ${6*dir} 8 ${22*dir}`} fill="none" stroke={color} strokeWidth={2} />);
          acc.push(<path key={"fb"+i} d={`M ${sx} ${sy-14*dir} q 14 ${6*dir} 8 ${22*dir}`} fill="none" stroke={color} strokeWidth={2} />);
        }
        if (dotted) {
          acc.push(<circle key={"dot"+i} cx={cx+16} cy={cy-8} r={3} fill={color} />);
        }
      }
      if (black) acc.push(<text key={"k"+i} x={cx-24} y={cy+5} fontSize={17} fill="#b91c1c" fontFamily="serif">♯</text>);
      for (let yy = 4; yy <= rel; yy += 8) acc.push(<line key={"ll"+i+"_"+yy} x1={cx-16} y1={yb+yy} x2={cx+16} y2={yb+yy} stroke="#94a3b8" strokeWidth={1.4} />);
      for (let yy = -76; yy >= rel; yy -= 8) acc.push(<line key={"lu"+i+"_"+yy} x1={cx-16} y1={yb+yy} x2={cx+16} y2={yb+yy} stroke="#94a3b8" strokeWidth={1.4} />);
      acc.push(<text key={"n"+i} x={cx} y={yb+92} fontSize={grace ? 9 : 11} textAnchor="middle" fill="#64748b">{midiToName(n.midi)}</text>);
      // 和絃堆疊：附加和弦音之符頭（升降記號與加線；和弦音各自分流至所屬譜表）
      for (let ci = 0; ci < (n.chord ? n.chord.length : 0); ci++) {
        const cm = n.chord[ci];
        const cbass = dual && (n.hand ? n.hand === "L" : cm < 60);
        const cyb = cbass ? YB : 130;
        const ccy = cyb + staffY(cbass ? cm + 21 : cm);
        acc.push(<ellipse key={"ch"+i+"_"+ci} cx={cx} cy={ccy} rx={8.5} ry={6.2} fill={color} transform={`rotate(-18 ${cx} ${ccy})`} />);
        if (isBlack(cm)) acc.push(<text key={"ck"+i+"_"+ci} x={cx-24} y={ccy+5} fontSize={17} fill="#b91c1c" fontFamily="serif">♯</text>);
        const crel = staffY(cbass ? cm + 21 : cm);
        for (let yy = 4; yy <= crel; yy += 8) acc.push(<line key={"cll"+i+"_"+ci+"_"+yy} x1={cx-16} y1={cyb+yy} x2={cx+16} y2={cyb+yy} stroke="#94a3b8" strokeWidth={1.4} />);
        for (let yy = -76; yy >= crel; yy -= 8) acc.push(<line key={"clu"+i+"_"+ci+"_"+yy} x1={cx-16} y1={cyb+yy} x2={cx+16} y2={cyb+yy} stroke="#94a3b8" strokeWidth={1.4} />);
      }
      // 段落標記繪製：|: 反覆開始（粗線＋雙點）、:| 反覆結束（鏡像）、|1/|2 房屋號
      const mks = (marks || []).filter(m => m.at === i);
      for (const m of mks) {
        const mx = cx - 26;
        if (m.kind === "|:") {
          acc.push(<line key={"mk1"+i} x1={mx} y1={yb-56} x2={mx} y2={yb+40} stroke="#059669" strokeWidth={3.4} />);
          acc.push(<line key={"mk2"+i} x1={mx-6} y1={yb-56} x2={mx-6} y2={yb+40} stroke="#059669" strokeWidth={1.6} />);
          acc.push(<circle key={"mk3"+i} cx={mx+7} cy={yb-22} r={2.6} fill="#059669" />);
          acc.push(<circle key={"mk4"+i} cx={mx+7} cy={yb+8} r={2.6} fill="#059669" />);
        } else if (m.kind === ":|") {
          acc.push(<line key={"mk1"+i} x1={mx} y1={yb-56} x2={mx} y2={yb+40} stroke="#059669" strokeWidth={3.4} />);
          acc.push(<line key={"mk2"+i} x1={mx+6} y1={yb-56} x2={mx+6} y2={yb+40} stroke="#059669" strokeWidth={1.6} />);
          acc.push(<circle key={"mk3"+i} cx={mx-7} cy={yb-22} r={2.6} fill="#059669" />);
          acc.push(<circle key={"mk4"+i} cx={mx-7} cy={yb+8} r={2.6} fill="#059669" />);
        } else if (m.kind === "DC" || m.kind === "FINE") {
          acc.push(<text key={"mkd"+i} x={cx} y={yb-64} fontSize={13} fontWeight={700} fontStyle="italic" textAnchor="middle" fill="#b45309">{m.kind === "DC" ? "D.C." : "Fine"}</text>);
        } else {
          acc.push(<text key={"mk"+i} x={cx} y={yb-64} fontSize={15} fontWeight={700} textAnchor="middle" fill="#059669">{m.kind === "|1" ? "1." : "2."}</text>);
        }
      }
      // 力度記號繪製：義大利體襯線字，置於五線譜上方（段落標記之上）
      const dms = (dyn || []).filter(d => d.at === i);
      for (const d of dms) {
        acc.push(<text key={"dy"+i} x={cx} y={yb-76} fontSize={14} fontStyle="italic" fontFamily="Georgia, serif" textAnchor="middle" fill="#7c3aed">{d.text}</text>);
      }
      hits.push(<rect key={"hit"+i} x={cx-20} y={0} width={Math.max(40, (grace ? 0.5 : n.beats) * 52)} height={dual ? 410 : 220} fill="transparent" style={{ cursor: "pointer" }} onClick={() => onSelect(i)} />);
      x += grace ? 24 : Math.max(38, n.beats * 52);
      // 小節線（音符拍點跨越小節邊界時）
      if (prevAcc < beatsPerBar && beatAcc >= beatsPerBar) {
        beatAcc = 0;
        barCount++;
        if (barCount < 4) bars.push(<line key={"b"+i} x1={x-14} y1={dual ? YB : 130} x2={x-14} y2={74} stroke="#1e293b" strokeWidth={1.6} />);
        if (barCount === 4) flush();
      }
    }
    if (acc.length || !out.length) flush();
    return out;
  }, [notes, selected, highlight, beatsPerBar, dual, onSelect, marks, dyn]);

  return (
    <div className="space-y-3 rounded-xl border border-slate-200 bg-white p-2 shadow-inner">
      {systems.map((s, k) => (
        <div key={k} className="overflow-x-auto">
          <svg width={s.totalW} height={dual ? 420 : 230} viewBox={`0 0 ${s.totalW} ${dual ? 420 : 230}`}>
            <text x={14} y={124} fontSize={46} fontFamily="serif" fill="#1e293b">𝄞</text>
            {STAFF_LINES.map((l, i) => (
              <line key={i} x1={56} y1={130+l} x2={s.totalW-20} y2={130+l} stroke="#1e293b" strokeWidth={1.6} />
            ))}
            {dual && (
              <>
                <text x={14} y={294} fontSize={46} fontFamily="serif" fill="#1e293b">𝄢</text>
                {STAFF_LINES.map((l, i) => (
                  <line key={"b"+i} x1={56} y1={YB+l} x2={s.totalW-20} y2={YB+l} stroke="#1e293b" strokeWidth={1.6} />
                ))}
                <line x1={48} y1={74} x2={48} y2={YB} stroke="#1e293b" strokeWidth={3} /> {/* 聲部連接縱線 */}
              </>
            )}
            {s.bars}
            <line x1={s.totalW-20} y1={dual ? YB : 130} x2={s.totalW-20} y2={74} stroke="#1e293b" strokeWidth={3} />
            <line x1={s.totalW-14} y1={dual ? YB : 130} x2={s.totalW-14} y2={74} stroke="#1e293b" strokeWidth={3} />
            {s.acc}
            {s.hits}
          </svg>
        </div>
      ))}
    </div>
  );
});

const Piano = React.memo(function Piano({ onNote, highlight = -1 }) {
  const keys = useMemo(() => {
    const whites = [], blacks = [], hitW = [], hitB = [];
    let wx = 0;
    for (let m = 48; m <= 83; m++) {
      if (!isBlack(m)) {
        whites.push(
          <g key={m}>
            <rect x={wx} y={0} width={34} height={150} rx={4} fill="url(#pw)" stroke="#cbd5e1" strokeWidth={1.5} />
            <text x={wx+17} y={142} fontSize={9} textAnchor="middle" fill="#94a3b8">{midiToName(m)}</text>
          </g>
        );
        hitW.push(
          <rect key={"hw"+m} x={wx} y={0} width={34} height={150} fill="transparent" style={{ cursor: "pointer" }} onMouseDown={() => onNote(m)} />
        );
        if (m + 1 <= 83 && isBlack(m + 1)) {
          blacks.push(
            <rect key={m+1} x={wx+24} y={0} width={20} height={92} rx={3} fill="#1e293b" />
          );
          hitB.push(
            <rect key={"hb"+(m+1)} x={wx+24} y={0} width={20} height={92} fill="transparent" style={{ cursor: "pointer" }} onMouseDown={() => onNote(m+1)} />
          );
        }
        wx += 34;
      }
    }
    return { whites, blacks, hitW, hitB, positions: {} };
  }, [onNote]);

  // 高亮鍵位置（僅在 highlight 變動時計算）
  const hlPos = useMemo(() => {
    if (highlight < 48 || highlight > 83) return null;
    if (isBlack(highlight)) {
      let wx = 0;
      for (let m = 48; m < highlight; m++) if (!isBlack(m)) wx += 34;
      return { x: wx + 24, w: 20, black: true };
    }
    let wx = 0;
    for (let m = 48; m < highlight; m++) if (!isBlack(m)) wx += 34;
    return { x: wx, w: 34, black: false };
  }, [highlight]);

  return (
    <div className="overflow-x-auto rounded-xl border border-slate-200 bg-slate-100 p-2">
      <svg width={36*37} height={150}>
        <defs>
          <linearGradient id="pw" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#ffffff" />
            <stop offset="1" stopColor="#f1f5f9" />
          </linearGradient>
        </defs>
        {keys.whites}
        {hlPos && !hlPos.black && <rect x={hlPos.x} y={0} width={hlPos.w} height={150} rx={4} fill="rgba(225,29,72,0.35)" pointerEvents="none" />}
        {keys.blacks}
        {hlPos && hlPos.black && <rect x={hlPos.x} y={0} width={hlPos.w} height={92} rx={3} fill="#e11d48" pointerEvents="none" />}
        {keys.hitW}
        {keys.hitB}
      </svg>
    </div>
  );
});

const MusicBox = React.memo(function MusicBox({ pieces, onDelete, onLoad, onPlay, playingId }) {
  return (
    <div className="space-y-3">
      {pieces.map((p) => (
        <div key={p.id}
          className={`flex flex-wrap items-center gap-3 rounded-xl border p-3 shadow-sm transition ${
            playingId === p.id ? "border-rose-300 bg-rose-50" : "border-slate-200 bg-white"}`}>
          <div className="min-w-0 flex-1">
            <input value={p.title}
              onChange={(e) => onPlay.retitle(p.id, e.target.value)}
              className="w-full bg-transparent font-semibold text-slate-800 outline-none focus:bg-rose-50 rounded px-1"
              aria-label="曲目標題" />
            <div className="text-xs text-slate-500">
              {p.date} · {p.notes.length} 音 · {p.bpm} BPM{p.hasAudio ? " · 含原始錄音" : ""}
              {playingId === p.id && <span className="ml-2 text-rose-500">♫ 播放中</span>}
            </div>
          </div>
          {p.audio && (
            <audio controls src={p.audio} preload="none" className="h-8 w-full max-w-[220px]" aria-label="原始錄音" />
          )}
          <button onClick={() => onPlay.play(p)}
            className="inline-flex items-center gap-1.5 rounded-full bg-indigo-600 px-4 py-1.5 text-sm font-medium text-white hover:bg-indigo-700 transition">
            <IconMediaPlay className="h-4 w-4" aria-hidden="true" />{playingId === p.id ? "停止" : "播放"}
          </button>
          <button onClick={() => onLoad(p)}
            className="inline-flex items-center gap-1.5 rounded-full border border-slate-300 px-4 py-1.5 text-sm text-slate-600 hover:bg-slate-100 transition">
            <IconMusicNotes className="h-4 w-4" aria-hidden="true" />載入編輯
          </button>
          <button onClick={() => onPlay.export(p)}
            className="inline-flex items-center gap-1.5 rounded-full border border-slate-300 px-4 py-1.5 text-sm text-slate-600 hover:bg-slate-100 transition">
            <IconFileDownload className="h-4 w-4" aria-hidden="true" />ABC
          </button>
          <button onClick={() => onPlay.exportMidi(p)}
            className="inline-flex items-center gap-1.5 rounded-full border border-slate-300 px-4 py-1.5 text-sm text-slate-600 hover:bg-slate-100 transition">
            <IconDownload className="h-4 w-4" aria-hidden="true" />MIDI
          </button>
          {p.audio && (
            <button onClick={() => onPlay.exportAudio(p)}
              className="inline-flex items-center gap-1.5 rounded-full border border-slate-300 px-4 py-1.5 text-sm text-slate-600 hover:bg-slate-100 transition">
              <IconDownload className="h-4 w-4" aria-hidden="true" />錄音WAV
            </button>
          )}
          <button onClick={() => onDelete(p.id)}
            className="inline-flex items-center gap-1.5 rounded-full border border-slate-300 px-4 py-1.5 text-sm text-rose-600 hover:bg-rose-50 transition">
            <IconTrash className="h-4 w-4" aria-hidden="true" />刪除
          </button>
        </div>
      ))}
    </div>
  );
});

const Dashboard = React.memo(function Dashboard({ pieces, practiceLog, earLog, onGoStudio }) {
  // 練習趨勢與規則式建議（零算力：以最近紀錄統計推論，不連線）
  const pr = useMemo(() => {
    const log = practiceLog || [];
    const recent = log.slice(0, 8);
    const last10 = log.slice(0, 10);
    const avg = (arr, f) => arr.length ? Math.round(arr.reduce((s, x) => s + (f(x) || 0), 0) / arr.length) : null;
    const pitchAvg = avg(last10, x => x.pitch);
    const rhythmKnown = last10.filter(x => typeof x.rhythm === "number");
    const rhythmAvg = rhythmKnown.length ? avg(rhythmKnown, x => x.rhythm) : null;
    const timeouts = last10.reduce((s, x) => s + (x.timeouts || 0), 0);
    const totalNotes = last10.reduce((s, x) => s + (x.total || 0), 0);
    const trend = log.length >= 6
      ? avg(log.slice(0, 3), x => x.pitch) - avg(log.slice(-3), x => x.pitch)
      : null;
    const tips = [];
    if (!log.length) tips.push("完成一次跟彈練習後，此處將彙整您的趨勢與個人化建議。");
    else {
      if (pitchAvg !== null && pitchAvg < 70) tips.push(`近期音準平均 ${pitchAvg}%：建議開啟步進模式逐音慢練，先求彈對再求節奏。`);
      if (rhythmAvg !== null && rhythmAvg < 60) tips.push(`近期節奏平均 ${rhythmAvg}%：建議開啟內建節拍器，並以較慢 BPM 練習穩定起音間隔。`);
      if (totalNotes > 0 && timeouts > totalNotes * 0.25) tips.push("逾時換音比例偏高：建議調降 BPM 至可從容反應之速度，再逐次調回。");
      if (typeof trend === "number" && trend >= 10) tips.push(`音準較三日前提升約 ${trend}%，進步明顯，建議維持目前練習節奏。`);
      if (!tips.length) tips.push("各項指標穩定：建議逐步提高 BPM 或關閉步進模式挑戰完整跟彈。");
    }
    const chartData = log.slice(0, 20).reverse().map((x, i) => ({
      name: `#${log.slice(0, 20).length - i}`,
      pitch: x.pitch,
      rhythm: typeof x.rhythm === "number" ? x.rhythm : null,
    }));
    return { recent, tips, chartData, pitchAvg, rhythmAvg, count: log.length };
  }, [practiceLog]);
  const stats = useMemo(() => {
    let totalNotes = 0, totalSec = 0;
    const keyCount = {}, meterCount = {}, rangeCount = {};
    const durCount = { "十六分": 0, "八分": 0, "四分": 0, "二分": 0, "全音符": 0 };
    for (const p of pieces) {
      totalNotes += p.notes.length;
      for (const n of p.notes) {
        totalSec += quantize(n.beats) * 60 / p.bpm;
        durCount[DUR_LABELS[quantize(n.beats)]]++;
      }
      const k = analyzeKey(p.notes);
      if (k) keyCount[k.full] = (keyCount[k.full] || 0) + 1;
      const mm = analyzeMeter(p.notes).meter;
      meterCount[mm] = (meterCount[mm] || 0) + 1;
      const r = analyzeRange(p.notes);
      if (r) {
        const oct = Math.floor(r.lo / 12) * 12;
        const label = `${midiToName(oct)}–${midiToName(oct + 11)}`;
        rangeCount[label] = (rangeCount[label] || 0) + 1;
      }
    }
    return {
      totalPieces: pieces.length, totalNotes, totalSec,
      avgNotes: pieces.length ? Math.round(totalNotes / pieces.length) : 0,
      keyData: Object.entries(keyCount).map(([name, count]) => ({ name, count })).sort((a, b) => b.count - a.count),
      meterData: Object.entries(meterCount).map(([name, count]) => ({ name, count })),
      durData: [
        { name: "十六分", count: durCount["十六分"] },
        { name: "八分", count: durCount["八分"] },
        { name: "四分", count: durCount["四分"] },
        { name: "二分", count: durCount["二分"] },
        { name: "全音符", count: durCount["全音符"] },
      ],
      rangeData: Object.entries(rangeCount).map(([name, count]) => ({ name, count })),
    };
  }, [pieces]);

  if (!pieces.length && !pr.count) {
    return (
      <div className="flex flex-col items-center gap-4 rounded-2xl border-2 border-dashed border-slate-200 bg-white/70 p-12 text-center">
        <span className="flex h-16 w-16 items-center justify-center rounded-full bg-slate-100">
          <IconChart2 className="h-8 w-8 text-slate-300" aria-hidden="true" />
        </span>
        <div>
          <p className="text-sm font-semibold text-slate-600">尚無統計資料</p>
          <p className="mt-1 text-xs text-slate-400">完成第一次「聆聽即錄製」後，代理將自動彙整您的練習數據。</p>
        </div>
        {onGoStudio && (
          <button onClick={onGoStudio}
            className="rounded-full bg-slate-800 px-5 py-2 text-sm font-medium text-white shadow hover:bg-slate-900 transition">
            前往工作室錄製
          </button>
        )}
      </div>
    );
  }

  const fmtMin = (s) => `${Math.floor(s / 60)} 分 ${String(Math.round(s % 60)).padStart(2, "0")} 秒`;
  const COLORS = ["#e11d48", "#4f46e5", "#059669", "#d97706", "#7c3aed", "#0891b2", "#be185d"];
  return (
    <div className="space-y-4">
      {/* 練習報告彙整（趨勢與建議） */}
      <div className="rounded-2xl border border-emerald-200 bg-emerald-50/50 p-4 shadow-sm">
        <div className="flex flex-wrap items-center gap-3">
          <span className="text-sm font-semibold text-emerald-800">練習報告</span>
          <span className="text-xs text-slate-500">累積 {pr.count} 次練習{pr.pitchAvg !== null && ` · 近期音準平均 ${pr.pitchAvg}%`}{pr.rhythmAvg !== null && ` · 節奏平均 ${pr.rhythmAvg}%`}</span>
        </div>
        <ul className="mt-2 space-y-1">
          {pr.tips.map((t, i) => (
            <li key={i} className="flex items-start gap-1.5 text-xs text-slate-600"><span className="text-emerald-500">•</span>{t}</li>
          ))}
        </ul>
        {pr.chartData.length >= 2 && (
          <div className="mt-3 h-40">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={pr.chartData} margin={{ top: 4, right: 8, left: -18, bottom: 0 }}>
                <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 10 }} />
                <Tooltip />
                <Line type="monotone" dataKey="pitch" name="音準 %" stroke="#059669" strokeWidth={2} dot={false} connectNulls />
                <Line type="monotone" dataKey="rhythm" name="節奏 %" stroke="#0284c7" strokeWidth={2} dot={false} connectNulls />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
        {pr.recent.length > 0 && (
          <div className="mt-2 overflow-x-auto">
            <table className="w-full text-xs text-slate-600">
              <thead>
                <tr className="border-b border-emerald-200 text-left text-emerald-800">
                  <th className="py-1 pr-2 font-semibold">時間</th>
                  <th className="py-1 pr-2 font-semibold">模式</th>
                  <th className="py-1 pr-2 font-semibold">音準</th>
                  <th className="py-1 pr-2 font-semibold">節奏</th>
                  <th className="py-1 pr-2 font-semibold">命中／誤彈／逾時</th>
                  <th className="py-1 font-semibold">時長</th>
                </tr>
              </thead>
              <tbody>
                {pr.recent.map((x, i) => (
                  <tr key={i} className="border-b border-emerald-100 last:border-0">
                    <td className="py-1 pr-2">{new Date(x.t).toLocaleString("zh-TW", { hour12: false })}</td>
                    <td className="py-1 pr-2">{x.step ? "步進" : "跟彈"}{x.hand ? `（${x.hand === "L" ? "左手" : "右手"}）` : ""}{x.bpm ? ` · ${x.bpm} BPM` : ""}</td>
                    <td className="py-1 pr-2 font-mono text-emerald-700">{x.pitch}%</td>
                    <td className="py-1 pr-2 font-mono text-sky-700">{typeof x.rhythm === "number" ? `${x.rhythm}%` : "—"}</td>
                    <td className="py-1 pr-2 font-mono">{x.hits}／{x.misses}／{x.timeouts}</td>
                    <td className="py-1 font-mono">{x.dur}s</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
      {/* 聽力訓練報告（十一式聽寫成績彙整） */}
      {(earLog || []).length > 0 && (
        <div className="rounded-2xl border border-fuchsia-200 bg-fuchsia-50/50 p-4 shadow-sm">
          <div className="flex flex-wrap items-center gap-3">
            <span className="text-sm font-semibold text-fuchsia-800">聽力訓練報告</span>
            <span className="text-xs text-slate-500">
              累積 {earLog.length} 題・整體正確率 {Math.round(earLog.filter(x => x.ok).length / earLog.length * 100)}%
            </span>
          </div>
          <div className="mt-2 flex flex-wrap gap-2">
            {["和聲聽寫", "旋律聽寫", "終止式聽辨", "節奏聽寫", "音程聽辨", "音階聽辨", "調式聽寫", "和弦轉位聽辨", "和弦品質聽辨", "和弦進行聽辨", "拍子聽寫"].map(type => {
              const seg = earLog.filter(x => x.type === type);
              if (!seg.length) return null;
              const acc = Math.round(seg.filter(x => x.ok).length / seg.length * 100);
              return (
                <span key={type} className={`rounded-full px-3 py-1 text-xs font-medium ${acc >= 70 ? "bg-emerald-100 text-emerald-700" : acc >= 40 ? "bg-amber-100 text-amber-700" : "bg-rose-100 text-rose-700"}`}>
                  {type}：{seg.length} 題・{acc}%
                </span>
              );
            })}
          </div>
          <ul className="mt-2 space-y-1 text-xs text-slate-600">
            {(() => {
              const weakest = ["和聲聽寫", "旋律聽寫", "終止式聽辨", "節奏聽寫", "音程聽辨", "音階聽辨", "調式聽寫", "和弦轉位聽辨", "和弦品質聽辨", "和弦進行聽辨", "拍子聽寫"]
                .map(type => ({ type, seg: earLog.filter(x => x.type === type) }))
                .filter(x => x.seg.length >= 3)
                .map(x => ({ type: x.type, acc: x.seg.filter(y => y.ok).length / x.seg.length }))
                .sort((a, b) => a.acc - b.acc)[0];
              const tips = [];
              if (weakest) tips.push(`${weakest.type}正確率最低（${Math.round(weakest.acc * 100)}%），建議優先加練該項目`);
              const lastT = earLog[earLog.length - 1];
              tips.push(`最近一次：${new Date(lastT.t).toLocaleString("zh-TW", { hour12: false })}・${lastT.type}${lastT.ok ? "答對" : "答錯"}`);
              if (earLog.length >= 10) {
                const half = Math.floor(earLog.length / 2);
                const a = earLog.slice(0, half).filter(x => x.ok).length / half;
                const b = earLog.slice(half).filter(x => x.ok).length / (earLog.length - half);
                if (b - a > 0.1) tips.push("後半正確率高於前半逾一成，聽力正穩定進步");
                else if (a - b > 0.1) tips.push("近期正確率下滑，建議降低難度回到基礎項目鞏固");
              }
              return tips.map((t, i) => <li key={i} className="flex items-start gap-1.5"><span className="text-fuchsia-500">•</span>{t}</li>);
            })()}
          </ul>
          <div className="mt-2 overflow-x-auto">
            <table className="w-full text-xs text-slate-600">
              <thead>
                <tr className="border-b border-fuchsia-200 text-left text-fuchsia-800">
                  <th className="py-1 pr-2 font-semibold">時間</th>
                  <th className="py-1 pr-2 font-semibold">訓練項目</th>
                  <th className="py-1 font-semibold">結果</th>
                </tr>
              </thead>
              <tbody>
                {earLog.slice(-8).reverse().map((x, i) => (
                  <tr key={i} className="border-b border-fuchsia-100 last:border-0">
                    <td className="py-1 pr-2">{new Date(x.t).toLocaleString("zh-TW", { hour12: false })}</td>
                    <td className="py-1 pr-2">{x.type}</td>
                    <td className={`py-1 font-mono ${x.ok ? "text-emerald-700" : "text-rose-600"}`}>{x.ok ? "答對" : "答錯"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        {[
          { label: "收藏曲目", value: `${stats.totalPieces} 首` },
          { label: "累積音符", value: `${stats.totalNotes} 音` },
          { label: "演奏總時長", value: fmtMin(stats.totalSec) },
          { label: "平均每曲", value: `${stats.avgNotes} 音` },
        ].map((k, i) => (
          <div key={i} className="rounded-xl border border-slate-200 bg-white p-3 text-center shadow-sm">
            <div className="text-lg font-bold text-slate-800">{k.value}</div>
            <div className="mt-0.5 text-xs text-slate-500">{k.label}</div>
          </div>
        ))}
      </div>
      <div className="grid gap-3 md:grid-cols-2">
        {stats.keyData.length > 1 && (
          <div className="rounded-xl border border-slate-200 bg-white p-3 shadow-sm">
            <div className="mb-1 text-xs font-semibold text-slate-500">調性分布</div>
            <div className="h-40">
              <ResponsiveContainer>
                <BarChart data={stats.keyData}>
                  <XAxis dataKey="name" tick={{ fontSize: 10 }} interval={0} angle={-30} textAnchor="end" height={38} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 10 }} width={24} />
                  <Tooltip />
                  <Bar dataKey="count" name="曲目數">
                    {stats.keyData.map((_, i) => <Cell key={i} fill={COLORS[i % COLORS.length]} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
        <div className="rounded-xl border border-slate-200 bg-white p-3 shadow-sm">
          <div className="mb-1 text-xs font-semibold text-slate-500">時值類型分布（全部曲目）</div>
          <div className="h-40">
            <ResponsiveContainer>
              <BarChart data={stats.durData}>
                <XAxis dataKey="name" tick={{ fontSize: 10 }} interval={0} />
                <YAxis allowDecimals={false} tick={{ fontSize: 10 }} width={24} />
                <Tooltip />
                <Bar dataKey="count" name="音符數" fill="#4f46e5" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-3 shadow-sm">
          <div className="mb-1 text-xs font-semibold text-slate-500">音域分布（依起始八度）</div>
          <div className="h-40">
            <ResponsiveContainer>
              <BarChart data={stats.rangeData}>
                <XAxis dataKey="name" tick={{ fontSize: 10 }} interval={0} />
                <YAxis allowDecimals={false} tick={{ fontSize: 10 }} width={24} />
                <Tooltip />
                <Bar dataKey="count" name="曲目數" fill="#059669" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
        {stats.meterData.length > 1 && (
          <div className="rounded-xl border border-slate-200 bg-white p-3 shadow-sm">
            <div className="mb-1 text-xs font-semibold text-slate-500">拍號分布</div>
            <div className="h-40">
              <ResponsiveContainer>
                <BarChart data={stats.meterData}>
                  <XAxis dataKey="name" tick={{ fontSize: 10 }} interval={0} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 10 }} width={24} />
                  <Tooltip />
                  <Bar dataKey="count" name="曲目數" fill="#d97706" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </div>
      <p className="text-center text-xs text-slate-400">
        統計由零算力代理即時彙整，資料範圍為音樂盒內全部曲目，不離開本機。
      </p>
    </div>
  );
});

// ---------- 列印版面 ----------
function PrintView({ notes, bpm, meter, keyInfo, title, composer, dual = false, marks = [], dyn = [], onExit, onPrint, onTitle, onComposer }) {
  return (
    <div className="fixed inset-0 z-50 overflow-y-auto bg-slate-100 p-4 md:p-8">
      <div className="mx-auto max-w-4xl">
        <div className="no-print mb-4 flex flex-wrap items-center gap-3">
          <button onClick={onPrint}
            className="inline-flex items-center gap-1.5 rounded-full bg-slate-800 px-5 py-2 text-sm font-semibold text-white hover:bg-slate-900 transition">
            <IconPrint className="h-4 w-4" aria-hidden="true" />列印 / 匯出 PDF
          </button>
          <input value={title} onChange={e => onTitle(e.target.value)}
            className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm" placeholder="曲名" />
          <input value={composer} onChange={e => onComposer(e.target.value)}
            className="w-40 rounded-lg border border-slate-300 px-3 py-2 text-sm" placeholder="作曲者" />
          <button onClick={onExit}
            className="rounded-full border border-slate-300 px-4 py-2 text-sm text-slate-600 hover:bg-white transition">
            返回編輯
          </button>
        </div>
        <div id="score-paper"
          className="rounded-lg border border-slate-300 bg-white p-8 md:p-12 shadow-lg"
          style={{ minHeight: "29.7cm" }}>
          <div className="text-center">
            <h1 className="text-2xl font-serif font-bold text-slate-900">{title || "未命名樂曲"}</h1>
            {composer && <p className="mt-1 text-sm text-slate-500 font-serif">{composer}</p>}
            <p className="mt-2 text-xs text-slate-400">
              {meter} · {bpm} BPM{keyInfo ? ` · ${keyInfo.full}` : ""}
            </p>
          </div>
          <div className="mt-8">
            <Staff notes={notes} beatsPerBar={beatsPerBarOf(meter)} dual={dual} marks={marks} dyn={dyn} onSelect={() => {}} />
          </div>
          <div className="mt-8 text-center text-xs text-slate-300">
            由琴聲音譜撰寫器自動記譜產生 · {new Date().toLocaleDateString("zh-TW")}
          </div>
        </div>
      </div>
    </div>
  );
}

/* ============================================================
 * 主應用
 * ============================================================ */

const VIEWS = [
  { id: "studio", label: "記譜工作室", icon: IconMusicPlayer },
  { id: "box", label: "音樂盒", icon: IconArchivePlus },
  { id: "stats", label: "統計儀表板", icon: IconChart2 },
  { id: "agent", label: "AI 代理台", icon: IconSparkle },
];

export default function App() {
  const init = useMemo(loadStore, []);
  const [notes, setNotes] = useState(init.notes);
  const [marks, setMarks] = useState(init.marks || []);
  const [dyn, setDyn] = useState(init.dyn || []); // 力度記號 {at, text}（錨定音符索引，持久化並隨復原還原）
  const [pieces, setPieces] = useState(init.pieces);
  const [suites, setSuites] = useState(init.suites || []); // 組曲：{id, title, order: [pieceId], date}
  const [practiceLog, setPracticeLog] = useState(init.practiceLog || []); // 練習紀錄（最近二百次）
  const [earLog, setEarLog] = useState(init.earLog || []); // 聽力訓練紀錄（十一式聽寫，最近二百次）
  const [recording, setRecording] = useState(false);
  const [status, setStatus] = useState("待機中");
  const [liveNote, setLiveNote] = useState(null);
  const [liveChord, setLiveChord] = useState("");
  const [lastFreq, setLastFreq] = useState(0);
  const [level, setLevel] = useState(0);
  const [conf, setConf] = useState(0);
  const confRef = useRef(0);
  const [bpm, setBpm] = useState(90);
  const [playRate, setPlayRate] = useState(init.settings?.playRate ?? 1); // 播放速度 50%–100%（慢速試聽）
  const [agentLog, setAgentLog] = useState([]);
  const [playingId, setPlayingId] = useState(null);
  const [playCursor, setPlayCursor] = useState(-1);
  const [selected, setSelected] = useState(-1);
  const [undoStack, setUndoStack] = useState([]);
  const [printMode, setPrintMode] = useState(false);
  const [showHelp, setShowHelp] = useState(false); // 協助面板（快捷鍵與功能導覽）
  const [title, setTitle] = useState(init.settings?.title ?? "未命名樂曲"); // 曲名（匯出與列印共用，隨設定持久化）
  const [composer, setComposer] = useState(init.settings?.composer ?? ""); // 作曲者（ABC C: 行／MusicXML／列印）
  const [recSecs, setRecSecs] = useState(0);
  const [view, setView] = useState("studio");
  const [autoSave, setAutoSave] = useState(true);
  const [autoStop, setAutoStop] = useState(true);
  const [metronome, setMetronome] = useState(false);
  const [poly, setPoly] = useState(false);
  const [voice, setVoice] = useState(false);
  const [gate, setGate] = useState(init.settings?.gate ?? 0.015);
  const [a4, setA4] = useState(init.settings?.a4 ?? 440); A4_REF = a4; // 參考音準（同步模組層頻率換算）
  const [quickStart, setQuickStart] = useState(!!init.settings?.quickStart); // 快速啟動：錄音略過三秒倒數
  const [metroSub, setMetroSub] = useState(init.settings?.metroSub ?? 1); // 節拍器細分拍：1=四分、2=八分
  const [night, setNight] = useState(!!init.settings?.night);
  const [bigText, setBigText] = useState(!!init.settings?.bigText); // 大字模式（root 字級放大）
  const [dual, setDual] = useState(!!init.settings?.dual);
  const [calib, setCalib] = useState(null); // { phase: quiet|play|done, ambient, signal, suggest }
  const [showLog, setShowLog] = useState(true);

  // refs（偵測迴圈全以 ref 存取，避免閉包重建）
  const ac = useRef(null), an = useRef(null), stream = useRef(null), raf = useRef(null);
  const cur = useRef(null), recStart = useRef(0), stable = useRef(0), silenceRef = useRef(0);
  const frameRef = useRef(0), metroRef = useRef(null), playRef = useRef(null);
  const metroBeatRef = useRef(0);
  const meterRef = useRef(4);
  const recorderRef = useRef(null), chunksRef = useRef([]), pendingArchiveRef = useRef(null);
  const staffWrap = useRef(null);
  const bufRef = useRef(null);
  const bpmRef = useRef(bpm);
  const polyRef = useRef(poly);
  const autoStopRef = useRef(autoStop);
  const voiceRef = useRef(voice);
  const gateRef = useRef(gate);
  const quickStartRef = useRef(quickStart);
  const metroSubRef = useRef(metroSub);
  const rateRef = useRef(playRate);
  const pcsRef = useRef(MAJOR_IV);
  bpmRef.current = bpm; polyRef.current = poly; autoStopRef.current = autoStop; voiceRef.current = voice; gateRef.current = gate; quickStartRef.current = quickStart; metroSubRef.current = metroSub; rateRef.current = playRate;

  const say = useCallback((msg) => {
    const time = new Date().toLocaleTimeString("zh-TW", { hour12: false });
    setAgentLog(prev => (prev.length >= 30 ? [...prev.slice(1), { time, msg }] : [...prev, { time, msg }]));
  }, []);

  const agentGreet = useRef(false);
  useEffect(() => {
    if (!agentGreet.current) {
      agentGreet.current = true;
      say("代理上線：零算力規則引擎已就緒，全程於本機運作，不連線雲端。");
      // 回訪續練引導：還原上次樂譜與練習摘要，縮短回訪旅途
      const restored = (init.notes || []).filter(n => !n.grace).length;
      if (restored > 0) {
        const lastLog = (init.practiceLog || [])[0];
        say(`已還原上次樂譜（${restored} 音）${lastLog ? `，最近練習音準 ${lastLog.pitch}%` : ""}，可直接續練或檢視統計儀表板。`);
      }
    }
  }, [say, init]);

  // 持久化（防抖）
  useEffect(() => {
    const id = setTimeout(() => {
      const ok = saveStore(pieces, notes, marks, dyn, suites, practiceLog, earLog, { gate: gateRef.current, a4: a4, quickStart: quickStart, metroSub: metroSub, night: night, dual: dual, playRate: playRate, bigText: bigText, title: title, composer: composer });
      if (!ok) say("本機儲存空間不足，代理已改為僅保存樂譜資料（不含原始錄音）。");
    }, 400);
    return () => clearTimeout(id);
  }, [pieces, notes, marks, dyn, suites, practiceLog, earLog, gate, a4, quickStart, metroSub, night, playRate, bigText, title, composer, say]);

  // 行動裝置回頂端浮鈕：捲動逾四百八十像素顯示
  const [showTop, setShowTop] = useState(false);  useEffect(() => {
    const onScroll = () => setShowTop(window.scrollY > 480);
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  // 示範曲庫即時篩選（旅途節點：五十首規模後快速尋曲）
  const [demoFilter, setDemoFilter] = useState("");
  const demoList = useMemo(() => {
    const q = demoFilter.trim().toLowerCase();
    return q ? DEMO_LIBRARY.filter(d => d.name.toLowerCase().includes(q)) : DEMO_LIBRARY;
  }, [demoFilter]);

  // 大字模式：放大 root 字級（Tailwind 全尺寸以 rem 為基準，整體等比縮放不破版）
  useEffect(() => {
    document.documentElement.style.fontSize = bigText ? "18px" : "";
    return () => { document.documentElement.style.fontSize = ""; };
  }, [bigText]);

  // 編輯（含復原／重做）
  const [redoStack, setRedoStack] = useState([]);
  const withUndo = useCallback((fn, marksFn, dynFn) => {
    // 快照同時保存音符、段落標記與力度記號，復原時一併還原
    setUndoStack(prev => (prev.length >= 30 ? [...prev.slice(1), { notes, marks, dyn }] : [...prev, { notes, marks, dyn }]));
    setRedoStack([]); // 新編輯使重做路徑失效
    setNotes(fn); // fn 為純更新函式，直接作為 setState updater（避免更新器內副作用）
    if (marksFn) setMarks(marksFn);
    if (dynFn) setDyn(dynFn);
  }, [notes, marks, dyn]);

  const undo = useCallback(() => {
    if (!undoStack.length) return;
    const target = undoStack[undoStack.length - 1];
    setUndoStack(prev => prev.slice(0, -1));
    setRedoStack(prev => [...prev, { notes, marks, dyn }]);
    setNotes(target.notes);
    if (target.marks) setMarks(target.marks);
    if (target.dyn) setDyn(target.dyn);
    setSelected(-1);
  }, [undoStack, notes, marks, dyn]);

  const redo = useCallback(() => {
    if (!redoStack.length) return;
    const target = redoStack[redoStack.length - 1];
    setRedoStack(prev => prev.slice(0, -1));
    setUndoStack(prev => [...prev, { notes, marks, dyn }]);
    setNotes(target.notes);
    if (target.marks) setMarks(target.marks);
    if (target.dyn) setDyn(target.dyn);
    setSelected(-1);
  }, [redoStack, notes, marks, dyn]);

  // 歸檔（可附原始錄音）
  const archive = useCallback((list, useBpm, audio) => {
    if (!list || list.length === 0) { say("樂譜為空，代理略過歸檔。"); return; }
    const now = new Date();
    const piece = {
      id: "p" + Date.now(),
      title: title.trim() || `旋律 ${now.toLocaleString("zh-TW", { hour12: false })}`,
      notes: list.map(n => ({ ...n })),
      bpm: useBpm,
      date: now.toLocaleDateString("zh-TW"),
      ...(audio ? { audio, hasAudio: true } : {}),
      ...(marks && marks.length ? { marks: marks.map(m => ({ ...m })) } : {}),
      ...(dyn && dyn.length ? { dyn: dyn.map(d => ({ ...d })) } : {}),
    };
    setPieces(prev => [piece, ...prev]);
    say(`「音樂聆聽即錄製」完成：${list.length} 音已歸檔至音樂盒${audio ? "（含原始錄音）" : ""}。`);
  }, [say, marks, dyn, title]);

  const stopMetro = useCallback(() => {
    if (metroRef.current) { clearInterval(metroRef.current); metroRef.current = null; }
  }, []);

  const commitNote = useCallback((midi, beats, grace, cval) => {
    setNotes(prev => [...prev, { midi, beats: Math.max(0.25, beats), ...(grace ? { grace: true } : {}), ...(cval !== undefined ? { conf: Math.round(cval * 100) / 100 } : {}) }]);
  }, []);

  // 複音和絃堆疊：暫存結束之複音音群，同時起音者合併為一個和絃音符
  const polyPend = useRef([]);
  const polyLastEnd = useRef(0);
  const flushPoly = useCallback(() => {
    const items = polyPend.current;
    if (!items.length) return [];
    polyPend.current = [];
    items.sort((a, b) => a.start - b.start || a.midi - b.midi);
    const groups = [];
    let g = null;
    for (const it of items) {
      if (!g || it.start - g.start > 0.09) { g = { start: it.start, end: it.end, midis: [it.midi] }; groups.push(g); }
      else { g.end = Math.max(g.end, it.end); g.midis.push(it.midi); }
    }
    return groups.map(gr => {
      const midis = [...new Set(gr.midis)].sort((a, b) => a - b);
      const dSec = gr.end - gr.start;
      const beats = Math.max(0.25, (dSec * bpmRef.current) / 60);
      const base = midis.length > 1 ? { midi: midis[0], beats, chord: midis.slice(1) } : { midi: midis[0], beats };
      return dSec < 0.11 ? { ...base, grace: true } : base;
    });
  }, []);
  const pushPoly = useCallback((midi, start, end) => {
    polyPend.current.push({ midi, start, end });
    polyLastEnd.current = end;
  }, []);

  const stop = useCallback(() => {
    if (raf.current) cancelAnimationFrame(raf.current);
    stopMetro();
    const now2 = (performance.now() - recStart.current) / 1000;
    const committed = [];
    if (cur.current) {
      const dur = ((now2 - cur.current.start) * bpmRef.current) / 60;
      const dSec = now2 - cur.current.start;
      committed.push({ midi: cur.current.midi, beats: Math.max(0.25, dur), ...(dSec < 0.11 ? { grace: true } : {}), conf: Math.round(confRef.current * 100) / 100 });
      cur.current = null;
    }
    for (const k of Object.keys(polyActive.current)) {
      pushPoly(+k, polyActive.current[+k], now2);
    }
    polyActive.current = {};
    const polyFlushed = flushPoly();
    setNotes(prev => {
      const all = [...prev, ...committed, ...polyFlushed];
      pendingArchiveRef.current = all;
      return all;
    });
    const rec = recorderRef.current;
    recorderRef.current = null;
    const finish = (audio) => {
      if (autoSaveRef.current) archive(pendingArchiveRef.current, bpmRef.current, audio);
      pendingArchiveRef.current = null;
    };
    if (rec && rec.state !== "inactive") {
      rec.onstop = async () => {
        const blob = new Blob(chunksRef.current, { type: rec.mimeType || "audio/webm" });
        chunksRef.current = [];
        let audio = null;
        if (blob.size > 0 && blob.size < 3 * 1024 * 1024) audio = await blobToDataURL(blob);
        else if (blob.size >= 3 * 1024 * 1024) say("原始錄音超過 3MB，代理僅歸檔樂譜，不含音檔。");
        finish(audio);
      };
      rec.stop();
    } else finish(null);
    if (stream.current) stream.current.getTracks().forEach(t => t.stop());
    if (ac.current && ac.current.state !== "closed") ac.current.close();
    ac.current = null; an.current = null; stream.current = null;
    setRecording(false);
    setLiveNote(null); setLiveChord(""); setLevel(0); setConf(0);
    setStatus("已停止");
    silenceRef.current = 0;
  }, [archive, stopMetro, pushPoly, flushPoly, say]);

  // 偵測迴圈（穩定閉包：僅依賴 stop 與 say）
  const polyActive = useRef({});
  const loop = useCallback(() => {
    if (!an.current) return;
    const sr = ac.current.sampleRate;
    if (!bufRef.current || bufRef.current.length !== an.current.fftSize) {
      bufRef.current = new Float32Array(an.current.fftSize);
    }
    const buf = bufRef.current;
    an.current.getFloatTimeDomainData(buf);
    frameRef.current++;
    const now = (performance.now() - recStart.current) / 1000;

    if (polyRef.current) {
      const { pitches, rms } = PitchEngine.detectChords(buf, sr);
      const g = gateRef.current;
      if (rms > g) silenceRef.current = 0;
      const active = polyActive.current;
      if (rms > g) {
        const set = pitches.length ? new Set(pitches) : null;
        for (const k of Object.keys(active)) {
          if (!set || !set.has(+k)) {
            pushPoly(+k, active[+k], now);
            delete active[+k];
          }
        }
        for (let i = 0; i < pitches.length; i++) {
          if (!(pitches[i] in active)) active[pitches[i]] = now;
        }
      } else {
        for (const k of Object.keys(active)) {
          pushPoly(+k, active[+k], now);
          delete active[+k];
        }
      }
      // 音群靜止逾 0.4 秒：沖刷暫存為和絃音符
      if (polyPend.current.length && !Object.keys(active).length && now - polyLastEnd.current > 0.4) {
        const flushed = flushPoly();
        if (flushed.length) setNotes(prev => [...prev, ...flushed]);
      }
      if ((frameRef.current & 3) === 0) {
        const cur = Object.keys(active).map(Number).sort((a, b) => a - b);
        const cn = cur.length >= 2 ? chordName(cur) : null;
        setLiveChord(cn ? `${cn} · ${cur.map(midiToName).join(" ")}` : cur.map(midiToName).join(" "));
        setLiveNote(cur.length ? cur[0] : null);
        setLastFreq(cur.length ? Math.round(midiToFreq(cur[0]) * 10) / 10 : 0);
        setLevel(Math.min(1, rms * 6));
      }
    } else {
      const { freq, rms, midi, conf } = PitchEngine.detect(buf, sr);
      const g = gateRef.current;
      if (rms > g) silenceRef.current = 0;
      if (midi !== null && rms > g) {
        let smooth = PitchEngine.pushHist(midi);
        if (voiceRef.current) smooth = snapToScale(smooth, pcsRef.current);
        confRef.current = conf;
        if ((frameRef.current & 3) === 0) {
          setLastFreq(Math.round(freq * 10) / 10);
          setLiveNote(smooth);
          setConf(Math.round(conf * 100) / 100);
          setLevel(Math.min(1, rms * 8));
        }
        if (cur.current && cur.current.midi === smooth) {
          stable.current++;
        } else {
          if (cur.current && stable.current >= 3) {
            const dSec = now - cur.current.start;
            commitNote(cur.current.midi, (dSec * bpmRef.current) / 60, dSec < 0.11, confRef.current);
          }
          cur.current = { midi: smooth, start: now };
          stable.current = 1;
        }
      } else if (cur.current && rms <= g * 0.8) {
        if (stable.current >= 3) {
          const dSec = now - cur.current.start;
          commitNote(cur.current.midi, (dSec * bpmRef.current) / 60, dSec < 0.11, confRef.current);
        }
        cur.current = null;
        stable.current = 0;
        PitchEngine.resetHist();
        setLiveNote(null);
      }
    }
    if (autoStopRef.current && silenceRef.current >= 6) {
      say("代理判定旋律已結束（靜音逾時），自動停止並歸檔至音樂盒。");
      stop();
      return;
    }
    raf.current = requestAnimationFrame(loop);
  }, [commitNote, pushPoly, flushPoly, stop, say]);

  const autoSaveRef = useRef(autoSave);
  autoSaveRef.current = autoSave;

  // 靜音計時
  useEffect(() => {
    if (!recording) { silenceRef.current = 0; return; }
    const id = setInterval(() => { silenceRef.current += 1; }, 1000);
    return () => clearInterval(id);
  }, [recording]);

  // 錄音計時器
  useEffect(() => {
    if (!recording) { setRecSecs(0); return; }
    const t0 = performance.now();
    const id = setInterval(() => setRecSecs(Math.floor((performance.now() - t0) / 1000)), 500);
    return () => clearInterval(id);
  }, [recording]);

  // 錄音中五線譜自動捲動
  useEffect(() => {
    if (!recording || !staffWrap.current) return;
    const el = staffWrap.current.querySelector(".overflow-x-auto");
    if (el) el.scrollLeft = el.scrollWidth;
  }, [notes.length, recording]);

  const startMetro = useCallback(() => {
    if (!metronome) return;
    const ctx = ac.current;
    if (!ctx) return;
    metroBeatRef.current = 0;
    const sub = metroSubRef.current || 1; // 細分拍：1=四分拍、2=八分拍
    metroRef.current = setInterval(() => {
      // 強弱拍：每小節第一拍加重；音頻 1800/2200Hz 高於偵測上限（1400Hz），
      // 避免節拍器聲音被麥克風誤判為音高；八分細分拍較輕（0.05）以區分層次
      const tk = metroBeatRef.current;
      if (sub === 2) {
        const isQuarter = tk % 2 === 0;
        const beat = tk / 2;
        const accent = isQuarter && beat % meterRef.current === 0;
        toneAt(ctx, accent ? 2200 : 1800, 0.06, accent ? 0.2 : isQuarter ? 0.1 : 0.05);
      } else {
        const accent = tk % meterRef.current === 0;
        toneAt(ctx, accent ? 2200 : 1800, 0.06, accent ? 0.2 : 0.1);
      }
      metroBeatRef.current++;
    }, 60000 / (bpmRef.current * sub));
  }, [metronome]);

  const start = useCallback(async () => {
    try {
      setStatus("請求麥克風權限…");
      stream.current = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false }
      });
      ac.current = new (window.AudioContext || window.webkitAudioContext)();
      const src = ac.current.createMediaStreamSource(stream.current);
      an.current = ac.current.createAnalyser();
      an.current.fftSize = 4096;
      src.connect(an.current);
      if (quickStartRef.current) { setStatus("錄音中：請彈奏鋼琴旋律"); }
      else {
        setStatus("3"); await new Promise(r => setTimeout(r, 800));
        setStatus("2"); await new Promise(r => setTimeout(r, 800));
        setStatus("1"); await new Promise(r => setTimeout(r, 800));
      }
      recStart.current = performance.now();
      cur.current = null;
      stable.current = 0;
      silenceRef.current = 0;
      polyActive.current = {};
      PitchEngine.resetHist();
      setLiveChord("");
      setRecording(true);
      setStatus("錄音中：請彈奏鋼琴旋律");
      try {
        const mr = new MediaRecorder(stream.current);
        chunksRef.current = [];
        mr.ondataavailable = e => { if (e.data && e.data.size) chunksRef.current.push(e.data); };
        mr.start(1000);
        recorderRef.current = mr;
      } catch (e) { recorderRef.current = null; }
      say(polyRef.current
        ? "代理已啟動複音聆聽管線：FFT → 諧波積多音高偵測（最多三音）→ 逐音切分 → 記譜歸檔。"
        : "代理已啟動聆聽管線：音高偵測 → 中位數平滑 → 音符切分 → 量化記譜 → 音樂盒歸檔。");
      startMetro();
      raf.current = requestAnimationFrame(loop);
    } catch (e) {
      setStatus("無法存取麥克風：" + (e.message || e));
      setRecording(false);
      say("麥克風權限失敗，代理建議改用虛擬鋼琴手動記譜。");
    }
  }, [loop, say, startMetro]);

  // 卸載清理
  useEffect(() => () => {
    if (raf.current) cancelAnimationFrame(raf.current);
    if (playRef.current) playRef.current.cancel();
    if (recorderRef.current && recorderRef.current.state !== "inactive") recorderRef.current.stop();
    stopMetro();
    if (stream.current) stream.current.getTracks().forEach(t => t.stop());
    if (ac.current && ac.current.state !== "closed") ac.current.close();
  }, [stopMetro]);

  // 匯入 ABC 樂譜（往返編輯）
  const importABCFile = useCallback(async (file) => {    try {
      const text = await file.text();
      const parsed = parseABC(text);
      if (!parsed.notes.length) {
        say("ABC 檔未解析出任何音符，請確認檔案格式。");
        return;
      }
      setUndoStack(prev => [...prev.slice(-29), { notes, marks }]);
      setNotes(parsed.notes);
      setMarks([]); setDyn([]); // 匯入之新譜不沿用舊段落標記與力度記號，復原時一併還原
      setSelected(-1);
      if (parsed.bpm) setBpm(parsed.bpm);
      if (parsed.hands) setDual(true);
      setStatus("ABC 匯入完成");
      say(`ABC 匯入完成：「${parsed.title || file.name.replace(/\.[^.]+$/, "")}」共 ${parsed.notes.length} 音（拍號 ${parsed.meter}${parsed.bpm ? `、速度 ${parsed.bpm} BPM` : ""}）${parsed.hands ? "，偵測到雙聲部，已自動啟用雙手譜面" : ""}${parsed.restWarn ? "；樂譜含休止符，已以前一音延長近似" : ""}。`);
    } catch (e) {
      say("ABC 檔讀取失敗，請確認為純文字之 ABC 檔。");
    }
  }, [notes, marks, say]);

  // 載入示範曲（內建練習曲庫，走 ABC 解析管線）
  const loadDemo = useCallback((demo) => {
    try {
      const parsed = parseABC(demo.abc);
      if (!parsed.notes.length) { say("示範曲載入失敗，請稍後再試。"); return; }
      setUndoStack(prev => [...prev.slice(-29), { notes, marks }]);
      setNotes(parsed.notes);
      setMarks([]); setDyn([]);
      setSelected(-1);
      if (parsed.bpm) setBpm(parsed.bpm);
      setStatus("示範曲載入完成");
      say(`已載入示範曲「${demo.name}」共 ${parsed.notes.length} 音（${parsed.bpm} BPM），可直接試聽或進入教學模式練習。`);
    } catch (e) {
      say("示範曲載入失敗。");
    }
  }, [notes, marks, say]);

  // 匯入標準 MIDI 檔（SMF Type 0/1 轉譜）
  const importMidiFile = useCallback(async (file) => {
    try {
      const parsed = parseMidi(new Uint8Array(await file.arrayBuffer()));
      if (!parsed) {
        say("MIDI 檔未解析出任何音符，請確認為標準 SMF 檔（Type 0/1）。");
        return;
      }
      setUndoStack(prev => [...prev.slice(-29), { notes, marks }]);
      setNotes(parsed.notes);
      setMarks([]); setDyn([]);
      setBpm(parsed.bpm);
      setSelected(-1);
      setStatus("MIDI 匯入完成");
      say(`MIDI 轉譜完成：${parsed.notes.length} 音已載入編輯區（${parsed.bpm} BPM，同拍音符已合併為和絃）。`);
    } catch (e) {
      say("MIDI 檔讀取失敗。");
    }
  }, [notes, marks, say]);

  // 匯入音訊離線轉譯
  const importAudio = useCallback(async (file) => {
    try {
      say(`代理開始離線轉譯「${file.name}」：解碼音訊 → 逐框音高偵測 → 音符切分 → 記譜。`);
      setStatus("離線轉譯中… 0%");
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const ab = await file.arrayBuffer();
      const buf = await ctx.decodeAudioData(ab);
      const durSec = Math.round(buf.duration * 10) / 10;
      const list = transcribeBuffer(buf, bpmRef.current, polyRef.current, p => {
        setStatus(`離線轉譯中… ${Math.round(p * 100)}%`);
      });
      ctx.close();
      if (!list.length) {
        setStatus("待機中");
        say("轉譯完成，但未偵測到足夠音高（可能音量過低、太短，或非鋼琴單音）。");
        return;
      }
      let audio = null;
      if (file.size > 0 && file.size < 3 * 1024 * 1024) {
        audio = await blobToDataURL(file);
        say("原始音訊檔已一併保存至音樂盒。");
      }
      setUndoStack(prev => [...prev.slice(-29), { notes, marks }]);
      setNotes(list);
      setMarks([]); setDyn([]); // 轉譯之新譜不沿用舊段落標記與力度記號，復原時一併還原
      setSelected(-1);
      setStatus("離線轉譯完成");
      say(`離線轉譯完成：${durSec} 秒音訊轉為 ${list.length} 音，已記入樂譜${autoSaveRef.current ? "並歸檔音樂盒" : ""}。`);
      if (autoSaveRef.current) archive(list, bpmRef.current, audio);
    } catch (e) {
      setStatus("待機中");
      say("音訊解碼失敗，請確認為瀏覽器支援之格式（mp3、wav、m4a、ogg）。");
    }
  }, [notes, archive, say]);

  // 播放引擎（共用單例音訊環境）
  const playSequence = useCallback((seq, useBpm, onStep, onEnd) => {
    const ctx = ensureAudioCtx();
    const timers = [];
    const oscs = [];
    let idx = 0, alive = true;
    const beatSec = 60 / useBpm;
    const step = () => {
      if (!alive) return;
      if (idx >= seq.length) { alive = false; onEnd && onEnd(); return; }
      const n = seq[idx];
      onStep && onStep(idx, n.midi);
      const durSec = n.grace ? 0.09 : Math.max(0.12, n.beats * beatSec);
      const midis = n.chord && n.chord.length ? [n.midi, ...n.chord] : [n.midi];
      for (const m of midis) {
        const o = ctx.createOscillator();
        const g = ctx.createGain();
        o.type = "triangle";
        o.frequency.value = midiToFreq(m);
        g.gain.setValueAtTime(0.22, ctx.currentTime);
        g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + durSec);
        o.connect(g); g.connect(ctx.destination);
        o.start(); o.stop(ctx.currentTime + durSec);
        oscs.push(o);
      }
      idx++;
      timers.push(setTimeout(step, durSec * 1000));
    };
    step();
    return {
      cancel: () => {
        if (!alive) return;
        alive = false;
        timers.forEach(clearTimeout);
        for (const o of oscs) { try { o.stop(); } catch (e) {} }
        onEnd && onEnd();
      }
    };
  }, []);

  // ---------- 自動校正精靈（取樣環境噪音與彈奏訊號，計算最佳門檻） ----------
  const calibRef = useRef({ ac: null, an: null, stream: null, raf: null, quiet: [], play: [], phase: null, t0: 0 });
  const stopCalib = useCallback((keepCalib) => {
    const c = calibRef.current;
    if (c.raf) cancelAnimationFrame(c.raf);
    if (c.stream) c.stream.getTracks().forEach(t => t.stop());
    if (c.ac && c.ac.state !== "closed") c.ac.close();
    c.ac = null; c.an = null; c.stream = null; c.raf = null; c.phase = null;
    if (!keepCalib) setCalib(null);
  }, []);
  const runCalibSample = useCallback(() => {
    const c = calibRef.current;
    if (!c.an || !c.phase) return;
    const buf = new Float32Array(c.an.fftSize);
    c.an.getFloatTimeDomainData(buf);
    let rms = 0;
    for (let i = 0; i < buf.length; i++) rms += buf[i] * buf[i];
    rms = Math.sqrt(rms / buf.length);
    (c.phase === "quiet" ? c.quiet : c.play).push(rms);
    const el = (performance.now() - c.t0) / 1000;
    setCalib(prev => (prev && prev.phase === c.phase) ? { ...prev, secs: el, live: rms } : prev);
    c.raf = requestAnimationFrame(runCalibSample);
  }, []);
  const startCalib = useCallback(async () => {
    if (recording) { say("錄音進行中，請先停止錄音再執行自動校正。"); return; }
    try {
      say("校正精靈啟動：第一階段取樣環境噪音（請保持安靜）。");
      setCalib({ phase: "quiet", secs: 0, live: 0 });
      const c = calibRef.current;
      c.quiet = []; c.play = [];
      c.stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false }
      });
      c.ac = new (window.AudioContext || window.webkitAudioContext)();
      const src = c.ac.createMediaStreamSource(c.stream);
      c.an = c.ac.createAnalyser();
      c.an.fftSize = 2048;
      src.connect(c.an);
      c.phase = "quiet";
      c.t0 = performance.now();
      c.raf = requestAnimationFrame(runCalibSample);
      // 三秒後自動進入第二階段
      setTimeout(async () => {
        if (c.phase !== "quiet") return;
        c.phase = "play";
        c.t0 = performance.now();
        setCalib({ phase: "play", secs: 0, live: 0 });
        say("第二階段：請以中等力度彈奏幾個音（三秒）。");
        setTimeout(() => {
          if (c.phase !== "play") return;
          // 計算建議值
          const q = [...c.quiet].sort((a, b) => a - b);
          const ambient = q.length ? q[Math.floor(q.length * 0.95)] : 0.008;
          const signal = c.play.length ? Math.max(...c.play) : 0.05;
          let suggest = ambient * 2.2 + 0.002;
          suggest = Math.min(suggest, signal * 0.5);
          suggest = Math.max(0.006, Math.min(0.035, suggest));
          const snr = ambient > 0 ? signal / ambient : 99;
          stopCalib(true);
          setCalib({ phase: "done", ambient, signal, suggest, snr });
          say(snr < 3
            ? `校正完成：訊噪比偏低（${snr.toFixed(1)}），建議改善環境後再錄音。建議門檻 ${suggest.toFixed(3)}。`
            : `校正完成：訊噪比 ${snr.toFixed(1)}，偵測條件良好。建議門檻 ${suggest.toFixed(3)}。`);
        }, 3000);
      }, 3000);
    } catch (e) {
      stopCalib(false);
      say("校正精靈無法存取麥克風，已取消。");
    }
  }, [recording, runCalibSample, stopCalib, say]);
  useEffect(() => () => stopCalib(false), [stopCalib]);

  // ---------- 教學模式：跟彈練習與評分 ----------
  const [practice, setPractice] = useState(null); // {active, idx, total, hits, misses, timeouts, finished}

  // 錄音或練習進行中之離開頁面防護（瀏覽器原生確認對話方塊）
  useEffect(() => {
    if (!recording && !practice?.active) return;
    const onBeforeUnload = (e) => { e.preventDefault(); e.returnValue = ""; };
    window.addEventListener("beforeunload", onBeforeUnload);
    return () => window.removeEventListener("beforeunload", onBeforeUnload);
  }, [recording, practice?.active]);
  const [stepMode, setStepMode] = useState(false); // 步進模式：彈對才換音、不計節奏、不逾時
  const practiceRef = useRef({ raf: null, ac: null, an: null, stream: null, buf: null, idx: 0, hold: 0, hits: 0, last: 0, wrongAt: 0, metro: null, mbeat: 0 });
  const notesRef = useRef(notes);
  notesRef.current = notes;

  const stopPractice = useCallback((finished) => {
    const p = practiceRef.current;
    if (p.raf) cancelAnimationFrame(p.raf);
    if (p.metro) { clearInterval(p.metro); p.metro = null; }
    if (p.stream) p.stream.getTracks().forEach(t => t.stop());
    if (p.ac && p.ac.state !== "closed") p.ac.close();
    p.raf = null; p.ac = null; p.an = null; p.stream = null;
    // 完成之練習寫入練習紀錄（供儀表板趨勢與建議彙整）
    if (finished && p.seqLen) {
      const r = p.rhythmCount ? Math.max(0, Math.round((1 - p.rhythmErrSum / p.rhythmCount) * 100)) : null;
      setPracticeLog(prev => [{
        t: Date.now(),
        total: p.seqLen, hits: p.hits, misses: p.missCount || 0, timeouts: p.timeoutCount || 0,
        pitch: Math.round((p.hits / p.seqLen) * 100), rhythm: r,
        step: !!p.step, hand: p.hand || null, bpm: bpmRef.current,
        dur: Math.max(1, Math.round((performance.now() - (p.t0 || performance.now())) / 1000)),
      }, ...prev].slice(0, 200));
      say("練習紀錄已彙整至統計儀表板。");
      // 完成慶祝觸覺回饋：依成績星級給予漸強式震動（不支援裝置靜默略過）
      const acc = p.hits / p.seqLen;
      try { if (typeof navigator !== "undefined" && navigator.vibrate) navigator.vibrate(acc >= 0.9 ? [40, 60, 40, 60, 80] : acc >= 0.6 ? [30, 70, 30] : [20]); } catch (e) {}
    }
    setStatus(prev => (prev === "練習中" ? "待機中" : prev));
    setPractice(prev => prev ? { ...prev, active: false, finished: !!finished } : prev);
  }, []);
  useEffect(() => () => stopPractice(false), [stopPractice]);

  const practiceLoop = useCallback(() => {
    const p = practiceRef.current;
    if (!p.an) return;
    const sr = p.ac.sampleRate;
    if (!p.buf || p.buf.length !== p.an.fftSize) p.buf = new Float32Array(p.an.fftSize);
    p.an.getFloatTimeDomainData(p.buf);
    const { midi, rms } = PitchEngine.detect(p.buf, sr);
    const now = performance.now();
    const exp = notesRef.current[p.idxMap[p.idx]];
    if (exp) {
      const g = gateRef.current * 0.9;
      if (midi !== null && rms > g) {
        if (midi === exp.midi) {
          p.hold++;
          if (p.hold >= 4) {
            // 節奏評分：以連續命中之起音間隔（IOI）對比前一音之應有時值
            if (p.prevHitAt > 0 && p.idx > 0 && !p.step) {
              const prev = notesRef.current[p.idxMap[p.idx - 1]];
              const expMs = Math.max(150, prev.beats * 60000 / bpmRef.current);
              const actMs = now - p.prevHitAt;
              p.rhythmErrSum += Math.abs(actMs - expMs) / expMs;
              p.rhythmCount++;
            }
            p.prevHitAt = now;
            p.idx++; p.hold = 0; p.last = now; p.hits++;
            // 倚音不列入跟彈目標
            while (p.idx < p.seqLen && notesRef.current[p.idxMap[p.idx]].grace) p.idx++;
            setPractice(prev => ({ ...prev, idx: p.idx, hits: prev.hits + 1,
              rhythmAcc: p.rhythmCount ? Math.max(0, Math.round((1 - p.rhythmErrSum / p.rhythmCount) * 100)) : null }));
            try { toneAt(ensureAudioCtx(), midiToFreq(exp.midi), 0.2, 0.15); } catch (e) {}
            try { if (typeof navigator !== "undefined" && navigator.vibrate) navigator.vibrate(15); } catch (e) {}
            if (p.idx >= p.seqLen) {
              const acc = Math.round((p.hits / p.seqLen) * 100);
              const r = p.rhythmCount ? Math.max(0, Math.round((1 - p.rhythmErrSum / p.rhythmCount) * 100)) : null;
              say(`練習完成：命中 ${p.hits} 音，音準 ${acc}%${r !== null ? `，節奏 ${r}%` : ""}。`);
              setPractice(prev => ({ ...prev, rhythmAcc: r }));
              stopPractice(true);
              return;
            }
          }
        } else {
          p.hold = 0;
          if (now - p.wrongAt > 600) {
            p.wrongAt = now;
            p.missCount = (p.missCount || 0) + 1;
            setPractice(prev => ({ ...prev, misses: prev.misses + 1 }));
            try { if (typeof navigator !== "undefined" && navigator.vibrate) navigator.vibrate([40, 60, 40]); } catch (e) {}
          }
        }
      }
      // 步進模式不逾時：靜候使用者彈對該音才前進
      if (!p.step && now - p.last > 5000) {
        p.idx++; p.last = now; p.hold = 0;
        p.timeoutCount = (p.timeoutCount || 0) + 1;
        while (p.idx < p.seqLen && notesRef.current[p.idxMap[p.idx]].grace) p.idx++;
        setPractice(prev => ({ ...prev, idx: p.idx, timeouts: (prev.timeouts || 0) + 1 }));
        if (p.idx >= p.seqLen) {
          const acc = Math.round((p.hits / p.seqLen) * 100);
          const r = p.rhythmCount ? Math.max(0, Math.round((1 - p.rhythmErrSum / p.rhythmCount) * 100)) : null;
          say(`練習完成：命中 ${p.hits} 音，音準 ${acc}%${r !== null ? `，節奏 ${r}%` : ""}。`);
          setPractice(prev => ({ ...prev, rhythmAcc: r }));
          stopPractice(true);
          return;
        }
      }
    }
    p.raf = requestAnimationFrame(practiceLoop);
  }, [stopPractice, say]);

  const startPractice = useCallback(async (hand = null) => {
    if (recording) { say("錄音進行中，請先停止再開始練習。"); return; }
    if (!notes.length) { say("樂譜為空，請先記譜再練習。"); return; }
    // 雙手練習：依聲部篩選跟彈目標（idxMap 對映回原始音符索引）
    const handOf = (n) => n.hand || (n.midi < 60 ? "L" : "R");
    const idxMap = hand && dual
      ? notes.map((n, i) => [handOf(n), i]).filter(([h]) => h === hand).map(([, i]) => i)
      : notes.map((_, i) => i);
    if (!idxMap.length) { say("此聲部沒有音符，請改練另一手。"); return; }
    try {
      setStatus("練習中");
      const p = practiceRef.current;
      p.stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false }
      });
      p.ac = new (window.AudioContext || window.webkitAudioContext)();
      const src = p.ac.createMediaStreamSource(p.stream);
      p.an = p.ac.createAnalyser();
      p.an.fftSize = 4096;
      src.connect(p.an);
      p.idx = 0; p.hold = 0; p.hits = 0; p.last = performance.now(); p.wrongAt = 0;
      p.prevHitAt = 0; p.rhythmErrSum = 0; p.rhythmCount = 0;
      p.idxMap = idxMap; p.seqLen = idxMap.length; p.step = stepMode;
      p.hand = hand; p.t0 = performance.now(); p.missCount = 0; p.timeoutCount = 0;
      while (p.idx < p.seqLen && notes[p.idxMap[p.idx]].grace) p.idx++;
      // 教學模式內建節拍器：依代理設定啟用，強弱拍與錄音節拍器一致
      // 步進模式不啟動節拍器（不計節奏，節拍器反而干擾慢練）
      p.mbeat = 0;
      if (metronome && !stepMode) {
        const sub = metroSubRef.current || 1; // 與錄音節拍器同步之細分拍
        p.metro = setInterval(() => {
          const tk = p.mbeat;
          if (sub === 2) {
            const isQuarter = tk % 2 === 0;
            const beat = tk / 2;
            const accent = isQuarter && beat % meterRef.current === 0;
            try { toneAt(p.ac, accent ? 2200 : 1800, 0.06, accent ? 0.2 : isQuarter ? 0.1 : 0.05); } catch (e) {}
          } else {
            const accent = tk % meterRef.current === 0;
            try { toneAt(p.ac, accent ? 2200 : 1800, 0.06, accent ? 0.2 : 0.1); } catch (e) {}
          }
          p.mbeat++;
        }, 60000 / (bpmRef.current * sub));
      }
      say(stepMode
        ? `教學模式（步進）啟動${hand ? `（${hand === "L" ? "左手" : "右手"}聲部）` : ""}：逐音慢練，彈對正確音後才前進，不限時、不計節奏。`
        : metronome
        ? `教學模式啟動${hand ? `（${hand === "L" ? "左手" : "右手"}聲部）` : ""}：請跟隨高亮音符依序彈奏，逾時五秒自動換下一音；節拍器已同步啟用。`
        : `教學模式啟動${hand ? `（${hand === "L" ? "左手" : "右手"}聲部）` : ""}：請跟隨高亮音符依序彈奏，逾時五秒自動換下一音。`);
      setPractice({ active: true, idx: 0, total: idxMap.length, hand, idxMap, hits: 0, misses: 0, timeouts: 0, step: stepMode, finished: false });
      p.raf = requestAnimationFrame(practiceLoop);
    } catch (e) {
      say("教學模式無法存取麥克風，已取消。");
    }
  }, [recording, notes, metronome, stepMode, practiceLoop, say]);

  // ---------- 電鋼琴 Web MIDI 直連 ----------
  const [midiOn, setMidiOn] = useState(false);
  const midiRef = useRef({ access: null, hold: {} });
  const toggleMidi = useCallback(async (on) => {
    if (!on) {
      const m = midiRef.current;
      if (m.access) { for (const inp of m.access.inputs.values()) inp.onmidimessage = null; }
      if (m.flushTimer) { clearTimeout(m.flushTimer); m.flushTimer = null; }
      m.pending = []; m.hold = {};
      m.access = null;
      setMidiOn(false);
      say("已停用 MIDI 直連。");
      return;
    }
    if (!navigator.requestMIDIAccess) { say("此瀏覽器不支援 Web MIDI，無法直連。"); return; }
    try {
      const access = await navigator.requestMIDIAccess({ sysex: false });
      midiRef.current.access = access;
      const names = [];
      for (const inp of access.inputs.values()) {
        names.push(inp.name || "MIDI 裝置");
        inp.onmidimessage = (e) => {
          const cmd = e.data[0] & 0xf0, note = e.data[1], vel = e.data[2];
          const m = midiRef.current;
          if (cmd === 0x90 && vel > 0) {
            m.hold[note] = { t: performance.now(), vel };
            try { toneAt(ensureAudioCtx(), midiToFreq(note), 0.25, 0.2); } catch (err) {}
          } else if (cmd === 0x80 || (cmd === 0x90 && vel === 0)) {
            const hv = m.hold[note];
            if (hv !== undefined) {
              const holdMs = performance.now() - hv.t;
              // 和絃堆疊：同時按下（起音 90ms 內）之鍵俟全數離鍵後合併為和絃音符
              (m.pending = m.pending || []).push({ midi: note, start: hv.t, beats: Math.max(0.25, (holdMs * bpmRef.current) / 60000), grace: holdMs < 110, vel: hv.vel });
              delete m.hold[note];
              if (m.flushTimer) clearTimeout(m.flushTimer);
              m.flushTimer = setTimeout(() => {
                m.flushTimer = null;
                const items = (m.pending || []).sort((a, b) => a.start - b.start || a.midi - b.midi);
                m.pending = [];
                const groups = [];
                let g = null;
                for (const it of items) {
                  if (!g || it.start - g.start > 90) { g = { start: it.start, midis: [it.midi], beats: it.beats, grace: it.grace, vel: it.vel }; groups.push(g); }
                  else { g.midis.push(it.midi); g.beats = Math.max(g.beats, it.beats); g.grace = g.grace && it.grace; if (it.vel != null) g.vel = g.vel != null ? (g.vel + it.vel) / 2 : it.vel; }
                }
                const out = groups.map(gr => {
                  const midis = [...new Set(gr.midis)].sort((a, b) => a - b);
                  const base = midis.length > 1
                    ? { midi: midis[0], beats: gr.beats, chord: midis.slice(1) }
                    : { midi: midis[0], beats: gr.beats };
                  return { ...(gr.grace ? { ...base, grace: true } : base), ...(gr.vel != null ? { vel: Math.round(gr.vel) } : {}) };
                });
                if (out.length) setNotes(prev => [...prev, ...out]);
              }, 60);
            }
          } else if (cmd === 0xb0 && note === 64) {
            // 延音踏板（CC64）狀態記錄：踩放即時回報，供記譜與代理日誌對照
            const down = vel > 0;
            if (down !== !!m.sustain) { m.sustain = down; say(down ? "延音踏板踩下。" : "延音踏板放開。"); }
          }
        };
      }
      setMidiOn(true);
      say(names.length ? `MIDI 直連已啟動：${names.join("、")}。彈奏即記譜，同時按下之和弦自動堆疊為和絃記譜。` : "MIDI 已啟動，但未偵測到輸入裝置。");
    } catch (e) {
      say("MIDI 存取被拒或連線失敗。");
    }
  }, [commitNote, say]);

  const stopPlayback = useCallback(() => {
    if (suiteCtl.current) { suiteCtl.current.alive = false; suiteCtl.current = null; } // 組曲連續播放一併中止
    if (loopCtl.current) { loopCtl.current.alive = false; loopCtl.current = null; } // A-B 循環試聽一併中止
    if (playRef.current) { playRef.current.cancel(); playRef.current = null; }
    if (dictCtl.current) { dictCtl.current.cancel(); dictCtl.current = null; } // 和聲聽寫播放一併中止
    if (melCtl.current) { melCtl.current.cancel(); melCtl.current = null; } // 旋律聽寫播放一併中止
    if (cadCtl.current) { cadCtl.current.cancel(); cadCtl.current = null; } // 終止式聽辨播放一併中止
    if (rhyCtl.current) { rhyCtl.current.cancel(); rhyCtl.current = null; } // 節奏聽寫播放一併中止
    if (intCtl.current) { intCtl.current.cancel(); intCtl.current = null; } // 音程聽辨播放一併中止
    if (scaleCtl.current) { scaleCtl.current.cancel(); scaleCtl.current = null; } // 音階聽辨播放一併中止
    if (modeCtl.current) { modeCtl.current.cancel(); modeCtl.current = null; } // 調式聽寫播放一併中止
    if (invCtl.current) { invCtl.current.cancel(); invCtl.current = null; } // 和弦轉位聽辨播放一併中止
    if (meterCtl.current) { meterCtl.current.cancel(); meterCtl.current = null; } // 拍子聽寫播放一併中止
    if (chqCtl.current) { chqCtl.current.cancel(); chqCtl.current = null; } // 和弦品質聽辨播放一併中止
    if (progCtl.current) { progCtl.current.cancel(); progCtl.current = null; } // 和弦進行聽辨播放一併中止
    if (examCtl.current) { examCtl.current.cancel(); examCtl.current = null; } // 綜合模擬測驗播放一併中止
    setPlayingId(null); setPlayCursor(-1);
  }, []);

  // A-B 區段循環試聽：以選取音符標記 A／B 兩點，播放時往返循環至手動停止
  const loopCtl = useRef(null);
  const [loopA, setLoopA] = useState(-1);
  const [loopB, setLoopB] = useState(-1);
  const playScore = useCallback(() => {
    if (playCursor >= 0) {
      if (loopCtl.current) { loopCtl.current.alive = false; loopCtl.current = null; }
      playRef.current.cancel(); playRef.current = null; setPlayCursor(-1); return;
    }
    if (!notes.length) return;
    // 播放採量化後時值，與畫面記譜一致（倚音仍以短音處理）；有段落標記時依演奏順序展開
    const scored = notes.map(n => n.grace ? n : { ...n, beats: quantize(n.beats) });
    const ord = expandMarksOrder(scored.length, marks);
    const useBpm = Math.round(bpmRef.current * rateRef.current);
    const hasLoop = loopA >= 0 && loopB >= 0 && loopA !== loopB;
    if (hasLoop) {
      const a = Math.min(loopA, loopB), b = Math.max(loopA, loopB);
      const keys = ord ? ord.filter(k => k >= a && k <= b) : scored.map((_, i) => i).filter(i => i >= a && i <= b);
      if (keys.length) {
        const ctl = { alive: true };
        loopCtl.current = ctl;
        say(`試聽循環播放：第 ${a + 1} 至 ${b + 1} 音（再次點按試聽即可停止）。`);
        const playRound = () => {
          if (!ctl.alive) return;
          playRef.current = playSequence(keys.map(k => scored[k]), useBpm,
            (idx) => setPlayCursor(keys[idx]),
            () => { if (ctl.alive) playRound(); else { setPlayCursor(-1); playRef.current = null; } });
        };
        playRound();
        return;
      }
    }
    say("代理正在播放目前樂譜以供核對。");
    if (ord) {
      playRef.current = playSequence(ord.map(k => scored[k]), useBpm,
        (idx) => setPlayCursor(ord[idx]),
        () => { setPlayCursor(-1); playRef.current = null; });
    } else {
      playRef.current = playSequence(scored, useBpm,
        (idx) => setPlayCursor(idx),
        () => { setPlayCursor(-1); playRef.current = null; });
    }
  }, [notes, marks, loopA, loopB, playCursor, playSequence, say]);

  const pushManual = useCallback((midi) => {
    withUndo(ns => [...ns, { midi, beats: 1 }]);
    try { toneAt(ensureAudioCtx(), midiToFreq(midi), 0.8); } catch (e) {}
  }, [withUndo]);

  // 匯出與剪貼簿
  const download = useCallback((text, filename) => {
    try {
      const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url; a.download = filename;
      document.body.appendChild(a); a.click();
      document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      say(`已匯出檔案「${filename}」（ABC 記譜格式，可匯入 MuseScore 等樂譜軟體）。`);
    } catch (e) {
      say("檔案匯出失敗。");
    }
  }, [say]);

  const downloadBin = useCallback((bytes, filename) => {
    try {
      const blob = new Blob([bytes], { type: "audio/midi" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url; a.download = filename;
      document.body.appendChild(a); a.click();
      document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      say(`已匯出「${filename}」（標準 MIDI 檔，可匯入任何編曲軟體）。`);
    } catch (e) {
      say("MIDI 檔匯出失敗。");
    }
  }, [say]);

  const exportMidi = useCallback((list, useBpm, meter, keyInfo, pieceTitle) => {
    if (!list || list.length === 0) { say("樂譜為空，無法匯出 MIDI。"); return; }
    const bytes = notesToSMF(list, useBpm, meter, keyInfo ? keyInfo.fifths : 0, keyInfo ? keyInfo.mode === "minor" : false);
    downloadBin(bytes, `${pieceTitle}.mid`);
  }, [downloadBin, say]);

  const copyText = useCallback(async (text, label) => {
    try {
      await navigator.clipboard.writeText(text);
      say(`${label}已複製到剪貼簿。`);
    } catch (e) {
      say(`${label}複製失敗，請手動選取文字複製。`);
    }
  }, [say]);

  // 音符編輯
  // 段落標記編輯（錨定音符索引，與選取編輯並用）
  const toggleMark = useCallback((kind) => {
    if (selected < 0) return;
    withUndo(ns => ns, prev => {
      const at = prev.find(m => m.at === selected && m.kind === kind);
      if (at) return prev.filter(m => m !== at);
      return [...prev, { at: selected, kind }];
    });
    say(kind === "|:" ? "已於選取音前插入反覆開始標記。"
      : kind === ":|" ? "已於選取音前插入反覆結束標記。"
      : kind === "|1" ? "已插入第一結尾（房屋 1）標記。"
      : kind === "DC" ? "已插入 D.C. 從頭反覆標記（奏至此處後回到開頭再奏一次）。"
      : kind === "FINE" ? "已插入 Fine 終止標記（D.C. 反覆後至此停止）。"
      : "已插入第二結尾（房屋 2）標記。");
  }, [selected, withUndo, say]);
  const clearMark = useCallback(() => {
    if (selected < 0) return;
    withUndo(ns => ns, prev => prev.filter(m => m.at !== selected));
    say("已清除該位置之段落標記。");
  }, [selected, withUndo, say]);
  // 力度記號：錨定選取音，再次點按同名力度取消；同一音僅保留一個力度
  const toggleDyn = useCallback((text) => {
    if (selected < 0) return;
    withUndo(ns => ns, undefined, prev => {
      const at = prev.find(d => d.at === selected && d.text === text);
      if (at) return prev.filter(d => d !== at);
      return [...prev.filter(d => d.at !== selected), { at: selected, text }];
    });
    say(`已於第 ${selected + 1} 音標記力度 ${text}（再次點按取消）。`);
  }, [selected, withUndo, say]);
  // 一鍵套用力度建議：寫入力度記號系統（同音建議覆寫、異音既有標記保留，可復原）
  const dynSug = useMemo(() => dynSuggest(notes), [notes]); // 動態力度建議（與力度記號系統整合）
  const applyDynSuggest = useCallback(() => {
    if (!dynSug || !dynSug.length) return;
    withUndo(ns => ns, undefined, prev => {
      const next = prev.filter(d => !dynSug.some(s => s.at === d.at));
      return [...next, ...dynSug.map(s => ({ at: s.at, text: s.text }))].sort((a, b) => a.at - b.at);
    });
    say(`已套用 ${dynSug.length} 個力度建議（開端、高潮與結尾），Ctrl+Z 可復原。`);
  }, [dynSug, withUndo, say]);
  // MIDI 力度記譜：電鋼琴直連之鍵速力度一鍵轉為力度標記（可復原）
  const applyMidiVel = useCallback(() => {
    const picks = notes.map((n, i) => ({ n, i })).filter(x => x.n.vel != null);
    if (!picks.length) { say("目前樂譜無 MIDI 力度紀錄（需以電鋼琴直連記譜後使用）。"); return; }
    const mk = picks.map(x => ({ at: x.i, text: x.n.vel >= 100 ? "f" : x.n.vel >= 80 ? "mf" : x.n.vel >= 55 ? "mp" : "p" }));
    withUndo(ns => ns, undefined, prev => {
      const next = prev.filter(d => !mk.some(s => s.at === d.at));
      return [...next, ...mk].sort((a, b) => a.at - b.at);
    });
    say(`已依 MIDI 力度套用 ${mk.length} 個力度標記（p／mp／mf／f），Ctrl+Z 可復原。`);
  }, [notes, withUndo, say]);
  const toggleGrace = useCallback(() => {
    if (selected < 0) return;
    withUndo(ns => ns.map((n, i) => i === selected ? (n.grace ? { ...n, grace: undefined } : { ...n, grace: true }) : n));
    say("已切換選取音之倚音標記。");
  }, [selected, withUndo, say]);
  const nudge = useCallback((d) => {
    setNotes(ns => ns.map((n, i) => i === selected
      ? (n.chord
        ? { ...n, midi: Math.min(96, Math.max(36, n.midi + d)), chord: n.chord.map(m => Math.min(96, Math.max(36, m + d))) }
        : { ...n, midi: Math.min(96, Math.max(36, n.midi + d)) })
      : n));
  }, [selected]);
  const cycleDur = useCallback((dir) => {
    setNotes(ns => ns.map((n, i) => {
      if (i !== selected) return n;
      const q = quantize(n.beats);
      const ni = Math.min(DUR_OPTIONS.length - 1, Math.max(0, DUR_OPTIONS.indexOf(q) + dir));
      return { ...n, beats: DUR_OPTIONS[ni] };
    }));
  }, [selected]);
  const deleteSel = useCallback(() => {
    if (selected < 0) return;
    // 標記索引平移：刪音後，後方標記前移一位，錨定之標記一併移除（與音符同快照，可一併復原）
    withUndo(ns => ns.filter((_, i) => i !== selected),
      prev => prev.filter(m => m.at !== selected).map(m => m.at > selected ? { ...m, at: m.at - 1 } : m),
      prev => prev.filter(d => d.at !== selected).map(d => d.at > selected ? { ...d, at: d.at - 1 } : d));
    setSelected(-1);
  }, [selected, withUndo]);
  const transpose = useCallback((d) => {
    if (!notes.length) return;
    const cl = (m) => Math.min(96, Math.max(36, m + d));
    withUndo(ns => ns.map(n => n.chord
      ? { ...n, midi: cl(n.midi), chord: n.chord.map(cl) }
      : { ...n, midi: cl(n.midi) }));
    say(`代理已將全曲移調 ${d > 0 ? "升" : "降"} ${Math.abs(d)} 個半音。`);
  }, [notes.length, withUndo, say]);

  // 選取音符資訊
  const selNote = selected >= 0 && selected < notes.length ? notes[selected] : null;

  // 衍生資料（記憶化）
  const notated = useMemo(() => notes.map(n => ({ ...n, q: quantize(n.beats) })), [notes]);
  // 指法建議（規則式）：右手 1–5 指（拇指居低）、左手鏡像；雙手譜面關閉時全曲以右手計
  const fingering = useMemo(() => suggestFingering(notated, dual), [notated, dual]);
  const keyInfo = useMemo(() => analyzeKey(notes), [notes]);
  const meterInfo = useMemo(() => analyzeMeter(notes), [notes]);
  // 和聲進行與終止式分析（零算力規則式，每小節聚合）
  const harmony = useMemo(() => analyzeHarmony(notes, keyInfo, beatsPerBarOf(meterInfo.meter)), [notes, keyInfo, meterInfo]);
  // 轉調偵測與旋律輪廓（零算力規則式）
  const modulations = useMemo(() => detectModulations(notes, beatsPerBarOf(meterInfo.meter), keyInfo), [notes, meterInfo, keyInfo]);
  const contour = useMemo(() => analyzeContour(notes), [notes]);
  const intervals = useMemo(() => analyzeIntervals(notes), [notes]);
  const form = useMemo(() => analyzeForm(notes, beatsPerBarOf(meterInfo.meter)), [notes, meterInfo]);
  const hRhythm = useMemo(() => harmonicRhythm(harmony.chords), [harmony]);
  const difficulty = useMemo(() => estimateDifficulty(notes, bpm, dual, beatsPerBarOf(meterInfo.meter)), [notes, bpm, dual, meterInfo]);
  const climax = useMemo(() => analyzeClimax(notes), [notes]);
  const anacrusis = useMemo(() => detectAnacrusis(notes, beatsPerBarOf(meterInfo.meter)), [notes, meterInfo]);
  const handsInfo = useMemo(() => analyzeHands(notes, dual), [notes, dual]);
  const modeInfo = useMemo(() => analyzeMode(notes, keyInfo), [notes, keyInfo]);
  const progressions = useMemo(() => detectProgressions(harmony.chords), [harmony]);
  const fnInfo = useMemo(() => analyzeFunctions(harmony.chords), [harmony]);
  const rhythmCell = useMemo(() => analyzeRhythmCells(notes), [notes]);
  const transpo = useMemo(() => suggestTransposition(notes), [notes]);
  const dynSugg = useMemo(() => dynamicSuggestions(notes, beatsPerBarOf(meterInfo.meter)), [notes, meterInfo]);
  const chroma = useMemo(() => chromaticNotes(notes, keyInfo), [notes, keyInfo]);
  const hotspots = useMemo(() => analyzeHotspots(notes, beatsPerBarOf(meterInfo.meter)), [notes, meterInfo]);
  const coverage = useMemo(() => scaleCoverage(notes, keyInfo), [notes, keyInfo]);
  const regularity = useMemo(() => analyzeRegularity(form), [form]);
  const singability = useMemo(() => singabilityIndex(notes), [notes]);
  const hTimeline = useMemo(() => harmonyTimeline(harmony.chords, Math.max(1, Math.ceil(notes.filter(n => !n.grace).reduce((a, n) => a + Math.max(0.25, Math.round(n.beats * 4) / 4), 0) / beatsPerBarOf(meterInfo.meter)))), [harmony, notes, meterInfo]);
  const bDensity = useMemo(() => barDensity(notes, beatsPerBarOf(meterInfo.meter)), [notes, meterInfo]);
  const motifFam = useMemo(() => motifFamilies(notes), [notes]);
  const verticalIv = useMemo(() => verticalIntervals(notes, dual), [notes, dual]);
  const pitchHist = useMemo(() => pitchHistogram(notes), [notes]);
  const stability = useMemo(() => keyStability(notes, beatsPerBarOf(meterInfo.meter), keyInfo), [notes, meterInfo, keyInfo]);
  const trajectory = useMemo(() => melodyTrajectory(notes, beatsPerBarOf(meterInfo.meter), dual), [notes, meterInfo, dual]);
  const polyRh = useMemo(() => polyrhythmTendency(notes, beatsPerBarOf(meterInfo.meter), dual), [notes, meterInfo, dual]);
  const chromaTrend = useMemo(() => chromaticismTrend(notes, keyInfo), [notes, keyInfo]);
  const tempoSugg = useMemo(() => suggestPracticeTempo(bpm, difficulty?.score ?? null, difficulty?.density ?? 0), [bpm, difficulty]);
  const hrTrend = useMemo(() => harmonicRhythmTrend(harmony), [harmony]);
  const leapPos = useMemo(() => leapPlacement(notes), [notes]);
  const ending = useMemo(() => endingCheck(notes, harmony, keyInfo), [notes, harmony, keyInfo]);
  const evenness = useMemo(() => rhythmEvenness(notes), [notes]);
  const dirPref = useMemo(() => directionPreference(notes), [notes]);
  const energy = useMemo(() => energyCurve(notes, beatsPerBarOf(meterInfo.meter)), [notes, meterInfo]);
  const tempoTerm = useMemo(() => tempoTermOf(bpm), [bpm]); // 速度術語對照（義大利文術語）
  const ornaments = useMemo(() => findOrnaments(notes), [notes]); // 裝飾音辨識（震音／迴音／倚音）
  const outerVoices = useMemo(() => outerVoiceAnalysis(notes), [notes]); // 和聲外聲部（縱向切片之上下聲部）
  const cpScore = useMemo(() => counterpointScore(outerVoices), [outerVoices]); // 對位評分（平行五八度與聲部獨立性）
  const motifTx = useMemo(() => motifTransforms(notes), [notes]); // 動機變形語法（原形／移調／倒影／逆行／逆行倒影／增減值）
  const tension = useMemo(() => tensionCurve(notes, beatsPerBarOf(meterInfo.meter)), [notes, meterInfo]); // 和聲張力曲線（每小節不協和度）
  const harmonize = useMemo(() => harmonizationSuggest(notes, beatsPerBarOf(meterInfo.meter), keyInfo), [notes, meterInfo, keyInfo]); // 和聲配置建議
  const fnTimeline = useMemo(() => functionalTimeline(notes, beatsPerBarOf(meterInfo.meter), keyInfo), [notes, meterInfo, keyInfo]); // 全曲和聲功能時間軸
  const chromaDepth = useMemo(() => chromaticDepth(notes, keyInfo), [notes, keyInfo]); // 調外音與離調深度
  const structPlan = useMemo(() => structurePlan(notes, beatsPerBarOf(meterInfo.meter), fnTimeline), [notes, meterInfo, fnTimeline]); // 起承轉合結構判定
  const voicing = useMemo(() => chordVoicingStats(notes), [notes]); // 和弦轉位與品質分布
  const pedal = useMemo(() => pedalHints(notes, beatsPerBarOf(meterInfo.meter)), [notes, meterInfo]); // 踏板提示
  const kMood = useMemo(() => keyMood(keyInfo), [keyInfo]); // 調性色彩情緒
  const texture = useMemo(() => textureAdvice(notes), [notes]); // 聲部編織建議
  const pSegs = useMemo(() => practiceSegments(notes, beatsPerBarOf(meterInfo.meter)), [notes, meterInfo]); // 練習分段策略
  const handPos = useMemo(() => handPositionAdvice(notes), [notes]); // 手位安排建議
  const hBal = useMemo(() => handsBalance(notes), [notes]); // 雙手力度平衡建議
  const tpTargets = useMemo(() => transpositionPractice(notes, keyInfo), [notes, keyInfo]); // 調性轉換練習
  const figures = useMemo(() => figureDetection(notes), [notes]); // 琶音與音階音型偵測
  const exprTerms = useMemo(() => expressionTerms(keyInfo, tempoTerm, evenness), [keyInfo, tempoTerm, evenness]); // 表情術語建議
  const phraseInfo = useMemo(() => phraseArcs(notes), [notes]); // 樂句弧線建議
  const artic = useMemo(() => articulationAdvice(notes), [notes]); // 斷奏連奏建議
  const mStats = useMemo(() => motifStats(notes, beatsPerBarOf(meterInfo.meter)), [notes, meterInfo]); // 主題發展密度統計
  const selfSim = useMemo(() => selfSimilarity(notes, beatsPerBarOf(meterInfo.meter)), [notes, meterInfo]); // 全曲相似度自比對
  const nct = useMemo(() => nonchordTones(notes, beatsPerBarOf(meterInfo.meter), keyInfo), [notes, meterInfo, keyInfo]); // 和聲外音辨識
  const mood = useMemo(() => moodMap(notes, beatsPerBarOf(meterInfo.meter), keyInfo), [notes, meterInfo, keyInfo]); // 樂曲情緒地圖
  const mirror = useMemo(() => mirrorAnalysis(notes), [notes]); // 旋律鏡像對稱分析
  const endings = useMemo(() => phraseEndings(notes, keyInfo), [notes, keyInfo]); // 樂句收束音級統計
  const accents = useMemo(() => accentAdvice(notes, meterInfo.meter), [notes, meterInfo]); // 強弱拍重音與拍點對位建議
  const rubato = useMemo(() => rubatoAdvice(notes), [notes]); // 彈性速度詮釋建議
  const skeleton = useMemo(() => melodySkeleton(notes, beatsPerBarOf(meterInfo.meter)), [notes, meterInfo]); // 旋律骨幹音提取
  const lint = useMemo(() => scoreLint(notes), [notes]); // 樂譜健檢
  const contours = useMemo(() => phraseContours(notes), [notes]); // 樂句輪廓逐句統計
  const bass = useMemo(() => bassLine(notes, beatsPerBarOf(meterInfo.meter)), [notes, meterInfo]); // 低音線條分析
  const prhythm = useMemo(() => phraseRhythm(notes), [notes]); // 樂句長度句法分析
  const memoIdx = useMemo(() => memorabilityIndex(notes), [notes]); // 旋律可記憶性指標
  const rhot = useMemo(() => rhythmHotspots(notes, beatsPerBarOf(meterInfo.meter)), [notes, meterInfo]); // 節奏複雜度逐小節熱點
  const sightRd = useMemo(() => sightReadingLevel(notes, bpm, keyInfo, handPos ? handPos.shifts : 0), [notes, bpm, keyInfo, handPos]); // 視奏難度評估
  const [dict, setDict] = useState(null); // 和聲聽寫訓練：{roman, midis, options, answered, asked, hits}
  const [earLevel, setEarLevel] = useState(2); // 聽寫難度分級：1 初級、2 中級、3 高級（九式訓練與模擬測驗通用）
  const dictCtl = useRef(null);
  // 聽力訓練答題記錄（上限二百筆，隨設定持久化）
  const logEar = useCallback((type, ok) => {
    setEarLog(prev => [...prev.slice(-199), { t: Date.now(), type, ok: ok ? 1 : 0 }]);
  }, []);
  const nextDict = useCallback(() => {
    if (dictCtl.current) { dictCtl.current.cancel(); dictCtl.current = null; }
    const r = dictRound(keyInfo, earLevel);
    dictCtl.current = playSequence([{ midi: r.midis[0], beats: 2, chord: r.midis.slice(1) }], 60);
    setDict(prev => ({ ...r, answered: null, asked: (prev?.asked || 0) + 1, hits: prev?.hits || 0 }));
    say("和聲聽寫：請聽和弦後辨別其級數。");
  }, [keyInfo, earLevel, playSequence, say]);
  const replayDict = useCallback(() => {
    if (!dict) return;
    if (dictCtl.current) { dictCtl.current.cancel(); dictCtl.current = null; }
    dictCtl.current = playSequence([{ midi: dict.midis[0], beats: 2, chord: dict.midis.slice(1) }], 60);
    say("已重播聽寫和弦。");
  }, [dict, playSequence, say]);
  const answerDict = useCallback((roman) => {
    if (!dict || dict.answered) return;
    const ok = roman === dict.roman;
    setDict(prev => ({ ...prev, answered: roman, hits: prev.hits + (ok ? 1 : 0) }));
    logEar("和聲聽寫", ok);
    say(ok ? `答對了，這是 ${dict.roman} 級和弦。` : `再聽聽看，正解是 ${dict.roman} 級和弦。`);
  }, [dict, say, logEar]);
  // 旋律聽寫訓練：隨機四音調內旋律，辨別級進方向與距離
  const [melQuiz, setMelQuiz] = useState(null);
  const melCtl = useRef(null);
  const nextMel = useCallback(() => {
    if (melCtl.current) { melCtl.current.cancel(); melCtl.current = null; }
    const r = melodicRound(keyInfo, earLevel);
    melCtl.current = playSequence(r.midis.map(m => ({ midi: m, beats: 0.5 })), 120);
    setMelQuiz(prev => ({ ...r, answered: null, asked: (prev?.asked || 0) + 1, hits: prev?.hits || 0 }));
    say("旋律聽寫：請聽四音旋律後辨別其級進走向。");
  }, [keyInfo, earLevel, playSequence, say]);
  const replayMel = useCallback(() => {
    if (!melQuiz) return;
    if (melCtl.current) { melCtl.current.cancel(); melCtl.current = null; }
    melCtl.current = playSequence(melQuiz.midis.map(m => ({ midi: m, beats: 0.5 })), 120);
    say("已重播聽寫旋律。");
  }, [melQuiz, playSequence, say]);
  const answerMel = useCallback((label) => {
    if (!melQuiz || melQuiz.answered) return;
    const ok = label === melQuiz.label;
    setMelQuiz(prev => ({ ...prev, answered: label, hits: prev.hits + (ok ? 1 : 0) }));
    logEar("旋律聽寫", ok);
    say(ok ? `答對了，旋律走向為 ${melQuiz.label}。` : `再聽聽看，正解是 ${melQuiz.label}。`);
  }, [melQuiz, say, logEar]);
  // 終止式聽辨訓練：隨機兩和弦終止式，辨別四大終止類型
  const [cadQuiz, setCadQuiz] = useState(null);
  const cadCtl = useRef(null);
  const nextCad = useCallback(() => {
    if (cadCtl.current) { cadCtl.current.cancel(); cadCtl.current = null; }
    const r = cadenceRound(keyInfo, earLevel);
    cadCtl.current = playSequence(r.seq.map(c => ({ midi: c[0], beats: 2, chord: c.slice(1) })), 90);
    setCadQuiz(prev => ({ ...r, answered: null, asked: (prev?.asked || 0) + 1, hits: prev?.hits || 0 }));
    say("終止式聽辨：請聽兩和弦進行後辨別終止類型。");
  }, [keyInfo, earLevel, playSequence, say]);
  const replayCad = useCallback(() => {
    if (!cadQuiz) return;
    if (cadCtl.current) { cadCtl.current.cancel(); cadCtl.current = null; }
    cadCtl.current = playSequence(cadQuiz.seq.map(c => ({ midi: c[0], beats: 2, chord: c.slice(1) })), 90);
    say("已重播終止式進行。");
  }, [cadQuiz, playSequence, say]);
  const answerCad = useCallback((name) => {
    if (!cadQuiz || cadQuiz.answered) return;
    const ok = name === cadQuiz.answer;
    setCadQuiz(prev => ({ ...prev, answered: name, hits: prev.hits + (ok ? 1 : 0) }));
    logEar("終止式聽辨", ok);
    say(ok ? `答對了，這是${cadQuiz.answer}。` : `再聽聽看，正解是${cadQuiz.answer}。`);
  }, [cadQuiz, say, logEar]);
  // 節奏聽寫訓練：八種節奏型隨機，四選一辨別
  const [rhyQuiz, setRhyQuiz] = useState(null);
  const rhyCtl = useRef(null);
  const nextRhy = useCallback(() => {
    if (rhyCtl.current) { rhyCtl.current.cancel(); rhyCtl.current = null; }
    const r = rhythmRound(earLevel);
    rhyCtl.current = playSequence(r.beats.map(b => ({ midi: 67, beats: b })), 100);
    setRhyQuiz(prev => ({ ...r, answered: null, asked: (prev?.asked || 0) + 1, hits: prev?.hits || 0 }));
    say("節奏聽寫：請聽一段一小節節奏後辨別其型態。");
  }, [earLevel, playSequence, say]);
  const replayRhy = useCallback(() => {
    if (!rhyQuiz) return;
    if (rhyCtl.current) { rhyCtl.current.cancel(); rhyCtl.current = null; }
    rhyCtl.current = playSequence(rhyQuiz.beats.map(b => ({ midi: 67, beats: b })), 100);
    say("已重播節奏型態。");
  }, [rhyQuiz, playSequence, say]);
  const answerRhy = useCallback((label) => {
    if (!rhyQuiz || rhyQuiz.answered) return;
    const ok = label === rhyQuiz.answer;
    setRhyQuiz(prev => ({ ...prev, answered: label, hits: prev.hits + (ok ? 1 : 0) }));
    logEar("節奏聽寫", ok);
    say(ok ? `答對了，節奏為 ${rhyQuiz.answer}。` : `再聽聽看，正解是 ${rhyQuiz.answer}。`);
  }, [rhyQuiz, say, logEar]);
  // 音程聽辨訓練：六種常用音程隨機，辨別音程類別
  const [intQuiz, setIntQuiz] = useState(null);
  const intCtl = useRef(null);
  const nextInt = useCallback(() => {
    if (intCtl.current) { intCtl.current.cancel(); intCtl.current = null; }
    const r = intervalRound(earLevel);
    intCtl.current = playSequence(r.midis.map(m => ({ midi: m, beats: 1 })), 100);
    setIntQuiz(prev => ({ ...r, answered: null, asked: (prev?.asked || 0) + 1, hits: prev?.hits || 0 }));
    say("音程聽辨：請聽兩音後辨別其音程類別。");
  }, [earLevel, playSequence, say]);
  const replayInt = useCallback(() => {
    if (!intQuiz) return;
    if (intCtl.current) { intCtl.current.cancel(); intCtl.current = null; }
    intCtl.current = playSequence(intQuiz.midis.map(m => ({ midi: m, beats: 1 })), 100);
    say("已重播音程。");
  }, [intQuiz, playSequence, say]);
  const answerInt = useCallback((name) => {
    if (!intQuiz || intQuiz.answered) return;
    const ok = name === intQuiz.answer;
    setIntQuiz(prev => ({ ...prev, answered: name, hits: prev.hits + (ok ? 1 : 0) }));
    logEar("音程聽辨", ok);
    say(ok ? `答對了，這是${intQuiz.answer}。` : `再聽聽看，正解是${intQuiz.answer}。`);
  }, [intQuiz, say, logEar]);
  // 音階視奏訓練：隨機音階上行播放辨別，答後可載入編輯區練習視奏
  const [scaleQuiz, setScaleQuiz] = useState(null);
  const scaleCtl = useRef(null);
  const nextScale = useCallback(() => {
    if (scaleCtl.current) { scaleCtl.current.cancel(); scaleCtl.current = null; }
    const r = scaleRound(earLevel);
    scaleCtl.current = playSequence(r.midis.map(m => ({ midi: m, beats: 0.5 })), 110);
    setScaleQuiz(prev => ({ ...r, answered: null, asked: (prev?.asked || 0) + 1, hits: prev?.hits || 0 }));
    say("音階聽辨：請聽上行音階後辨別其類型。");
  }, [earLevel, playSequence, say]);
  const replayScale = useCallback(() => {
    if (!scaleQuiz) return;
    if (scaleCtl.current) { scaleCtl.current.cancel(); scaleCtl.current = null; }
    scaleCtl.current = playSequence(scaleQuiz.midis.map(m => ({ midi: m, beats: 0.5 })), 110);
    say("已重播音階。");
  }, [scaleQuiz, playSequence, say]);
  const answerScale = useCallback((label) => {
    if (!scaleQuiz || scaleQuiz.answered) return;
    const ok = label === scaleQuiz.answer;
    setScaleQuiz(prev => ({ ...prev, answered: label, hits: prev.hits + (ok ? 1 : 0) }));
    logEar("音階聽辨", ok);
    say(ok ? `答對了，這是${scaleQuiz.answer}。` : `再聽聽看，正解是${scaleQuiz.answer}。`);
  }, [scaleQuiz, say, logEar]);
  // 載入音階至編輯區（視奏練習）：快照可復原，標記與力度一併重置
  const loadScaleToStudio = useCallback(() => {
    if (!scaleQuiz || !scaleQuiz.answered) return;
    setUndoStack(prev => [...prev.slice(-29), { notes, marks, dyn }]);
    setNotes(scaleQuiz.midis.map(m => ({ midi: m, beats: 1 })));
    setMarks([]); setDyn([]);
    setSelected(-1);
    say(`已載入${scaleQuiz.answer}至編輯區，可進入教學模式練習視奏（Ctrl+Z 可復原）。`);
  }, [scaleQuiz, notes, marks, dyn, say]);
  // 調式聽寫訓練：同主音隨機調式六音短句，辨別教會調式
  const [modeQuiz, setModeQuiz] = useState(null);
  const modeCtl = useRef(null);
  const nextMode = useCallback(() => {
    if (modeCtl.current) { modeCtl.current.cancel(); modeCtl.current = null; }
    const r = modeRound(earLevel);
    modeCtl.current = playSequence(r.midis.map(m => ({ midi: m, beats: 0.5 })), 110);
    setModeQuiz(prev => ({ ...r, answered: null, asked: (prev?.asked || 0) + 1, hits: prev?.hits || 0 }));
    say("調式聽寫：請聽同主音調式短句後辨別其調式。");
  }, [earLevel, playSequence, say]);
  const replayMode = useCallback(() => {
    if (!modeQuiz) return;
    if (modeCtl.current) { modeCtl.current.cancel(); modeCtl.current = null; }
    modeCtl.current = playSequence(modeQuiz.midis.map(m => ({ midi: m, beats: 0.5 })), 110);
    say("已重播調式短句。");
  }, [modeQuiz, playSequence, say]);
  const answerMode = useCallback((label) => {
    if (!modeQuiz || modeQuiz.answered) return;
    const ok = label === modeQuiz.answer;
    setModeQuiz(prev => ({ ...prev, answered: label, hits: prev.hits + (ok ? 1 : 0) }));
    logEar("調式聽寫", ok);
    say(ok ? `答對了，這是${modeQuiz.answer}調式。` : `再聽聽看，正解是${modeQuiz.answer}調式。`);
  }, [modeQuiz, say, logEar]);
  // 和弦轉位聽辨：同一三和絃隨機轉位播放，辨別根音位置
  const [invQuiz, setInvQuiz] = useState(null);
  const invCtl = useRef(null);
  const nextInv = useCallback(() => {
    if (invCtl.current) { invCtl.current.cancel(); invCtl.current = null; }
    const r = inversionRound(earLevel);
    invCtl.current = playSequence([{ midi: r.midis[0], beats: 2, chord: r.midis.slice(1) }], 60);
    setInvQuiz(prev => ({ ...r, answered: null, asked: (prev?.asked || 0) + 1, hits: prev?.hits || 0 }));
    say("和弦轉位聽辨：請聽大三和絃後辨別其轉位。");
  }, [earLevel, playSequence, say]);
  const replayInv = useCallback(() => {
    if (!invQuiz) return;
    if (invCtl.current) { invCtl.current.cancel(); invCtl.current = null; }
    invCtl.current = playSequence([{ midi: invQuiz.midis[0], beats: 2, chord: invQuiz.midis.slice(1) }], 60);
    say("已重播和弦。");
  }, [invQuiz, playSequence, say]);
  const answerInv = useCallback((label) => {
    if (!invQuiz || invQuiz.answered) return;
    const ok = label === invQuiz.answer;
    setInvQuiz(prev => ({ ...prev, answered: label, hits: prev.hits + (ok ? 1 : 0) }));
    logEar("和弦轉位聽辨", ok);
    say(ok ? `答對了，這是${invQuiz.answer}。` : `再聽聽看，正解是${invQuiz.answer}。`);
  }, [invQuiz, say, logEar]);
  // 拍子聽寫：一小節強弱拍型態播放，辨別拍號
  const [meterQuiz, setMeterQuiz] = useState(null);
  const meterCtl = useRef(null);
  const nextMeter = useCallback(() => {
    if (meterCtl.current) { meterCtl.current.cancel(); meterCtl.current = null; }
    const r = meterRound(earLevel);
    meterCtl.current = playSequence(r.seq, 96);
    setMeterQuiz(prev => ({ ...r, answered: null, asked: (prev?.asked || 0) + 1, hits: prev?.hits || 0 }));
    say("拍子聽寫：請聽一小節強弱拍型態後辨別拍號。");
  }, [earLevel, playSequence, say]);
  // 和弦品質聽辨：隨機根音三和絃，辨別大・小・減・增品質
  const [chqQuiz, setChqQuiz] = useState(null);
  const chqCtl = useRef(null);
  const nextChq = useCallback(() => {
    if (chqCtl.current) { chqCtl.current.cancel(); chqCtl.current = null; }
    const r = chordQualityRound(earLevel);
    chqCtl.current = playSequence([{ midi: r.midis[0], beats: 2, chord: r.midis.slice(1) }], 60);
    setChqQuiz(prev => ({ ...r, answered: null, asked: (prev?.asked || 0) + 1, hits: prev?.hits || 0 }));
    say("和弦品質聽辨：請聽三和絃後辨別其品質。");
  }, [earLevel, playSequence, say]);
  const replayChq = useCallback(() => {
    if (!chqQuiz) return;
    if (chqCtl.current) { chqCtl.current.cancel(); chqCtl.current = null; }
    chqCtl.current = playSequence([{ midi: chqQuiz.midis[0], beats: 2, chord: chqQuiz.midis.slice(1) }], 60);
    say("已重播和弦。");
  }, [chqQuiz, playSequence, say]);
  const answerChq = useCallback((label) => {
    if (!chqQuiz || chqQuiz.answered) return;
    const ok = label === chqQuiz.answer;
    setChqQuiz(prev => ({ ...prev, answered: label, hits: prev.hits + (ok ? 1 : 0) }));
    logEar("和弦品質聽辨", ok);
    say(ok ? `答對了，這是${chqQuiz.answer}。` : `再聽聽看，正解是${chqQuiz.answer}。`);
  }, [chqQuiz, say, logEar]);
  // 和弦進行聽辨：依偵測調性播放三至四和弦進行，辨別進行模式
  const [progQuiz, setProgQuiz] = useState(null);
  const progCtl = useRef(null);
  const nextProg = useCallback(() => {
    if (progCtl.current) { progCtl.current.cancel(); progCtl.current = null; }
    const r = progressionRound(keyInfo, earLevel);
    progCtl.current = playSequence(r.seq.map(c => ({ midi: c[0], beats: 2, chord: c.slice(1) })), 80);
    setProgQuiz(prev => ({ ...r, answered: null, asked: (prev?.asked || 0) + 1, hits: prev?.hits || 0 }));
    say("和弦進行聽辨：請聽和弦序列後辨別其進行模式。");
  }, [keyInfo, earLevel, playSequence, say]);
  const replayProg = useCallback(() => {
    if (!progQuiz) return;
    if (progCtl.current) { progCtl.current.cancel(); progCtl.current = null; }
    progCtl.current = playSequence(progQuiz.seq.map(c => ({ midi: c[0], beats: 2, chord: c.slice(1) })), 80);
    say("已重播和弦進行。");
  }, [progQuiz, playSequence, say]);
  const answerProg = useCallback((label) => {
    if (!progQuiz || progQuiz.answered) return;
    const ok = label === progQuiz.answer;
    setProgQuiz(prev => ({ ...prev, answered: label, hits: prev.hits + (ok ? 1 : 0) }));
    logEar("和弦進行聽辨", ok);
    say(ok ? `答對了，這是${progQuiz.answer}進行。` : `再聽聽看，正解是${progQuiz.answer}進行。`);
  }, [progQuiz, say, logEar]);
  const replayMeter = useCallback(() => {
    if (!meterQuiz) return;
    if (meterCtl.current) { meterCtl.current.cancel(); meterCtl.current = null; }
    meterCtl.current = playSequence(meterQuiz.seq, 96);
    say("已重播拍子型態。");
  }, [meterQuiz, playSequence, say]);
  const answerMeter = useCallback((label) => {
    if (!meterQuiz || meterQuiz.answered) return;
    const ok = label === meterQuiz.answer;
    setMeterQuiz(prev => ({ ...prev, answered: label, hits: prev.hits + (ok ? 1 : 0) }));
    logEar("拍子聽寫", ok);
    say(ok ? `答對了，這是${meterQuiz.answer}。` : `再聽聽看，正解是${meterQuiz.answer}。`);
  }, [meterQuiz, say, logEar]);
  // 綜合模擬測驗：九式聽力訓練隨機抽題，每回十題，附回合成績報告
  const [exam, setExam] = useState(null); // {q, idx, total, score, log: [{type, ok}], answered, done}
  const examCtl = useRef(null);
  const [challenge, setChallenge] = useState(false); // 計時挑戰：六十秒內完成十題
  const [timeLeft, setTimeLeft] = useState(60);
  const startExamQ = useCallback((advance) => {
    if (examCtl.current) { examCtl.current.cancel(); examCtl.current = null; }
    if (!advance) setTimeLeft(60);
    const q = makeExamRound(keyInfo, earLevel);
    examCtl.current = playSequence(q.play, q.bpm);
    setExam(prev => {
      if (advance && prev && !prev.done) {
        return { q, idx: prev.idx + 1, total: prev.total, score: prev.score, log: prev.log, answered: null, done: false };
      }
      return { q, idx: 0, total: 10, score: 0, log: [], answered: null, done: false };
    });
    say("綜合模擬測驗：隨機抽出聽力訓練題，請作答。");
  }, [keyInfo, earLevel, playSequence, say]);
  const replayExam = useCallback(() => {
    if (!exam || !exam.q) return;
    if (examCtl.current) { examCtl.current.cancel(); examCtl.current = null; }
    examCtl.current = playSequence(exam.q.play, exam.q.bpm);
    say("已重播本題。");
  }, [exam, playSequence, say]);
  const answerExam = useCallback((label) => {
    if (!exam || exam.answered || exam.done) return;
    const ok = label === exam.q.answer;
    logEar(exam.q.type, ok);
    setExam(prev => ({ ...prev, answered: label, score: prev.score + (ok ? 1 : 0), log: [...prev.log, { type: prev.q.type, ok: ok ? 1 : 0 }], done: prev.idx + 1 >= prev.total }));
    say(ok ? "答對了。" : `答錯了，正解是 ${exam.q.answer}。`);
  }, [exam, say, logEar]);
  // 計時挑戰：每秒倒數，歸零即結束本回測驗
  useEffect(() => {
    if (!challenge || !exam || exam.done) return;
    const iv = setInterval(() => setTimeLeft(t => Math.max(0, t - 1)), 1000);
    return () => clearInterval(iv);
  }, [challenge, exam]);
  useEffect(() => {
    if (challenge && timeLeft === 0 && exam && !exam.done) {
      setExam(prev => ({ ...prev, done: true, timeUp: true }));
      say("時間到，測驗結束。");
    }
  }, [challenge, timeLeft, exam, say]);
  meterRef.current = beatsPerBarOf(meterInfo.meter);
  const rangeInfo = useMemo(() => analyzeRange(notes), [notes]);
  // 長錄音效能防護：錄音進行中且音符數超過 150 時，暫緩動機偵測與 DNA 指紋之
  // 全量重算（兩者皆為 O(n) 以上之逐次運算），停止錄音後自動恢復並補算
  const heavyOK = !(recording && notes.length > 150);
  const motifs = useMemo(() => (heavyOK ? findMotifs(notes) : []), [notes, heavyOK]);
  const dnaNotes = useMemo(() => (heavyOK ? notes : []), [notes, heavyOK]);
  // 曲庫旋律比對
  const [libMatch, setLibMatch] = useState(null);
  const runLibMatch = useCallback(() => {
    if (notes.length < 2) { say("樂譜音符不足，無法比對。"); return; }
    if (!pieces.length) { say("音樂盒曲目為空，請先歸檔樂曲再比對。"); return; }
    const res = matchLibrary(notes, pieces);
    setLibMatch(res);
    say(res.length
      ? `曲庫比對完成：最相近者為「${res[0].title}」，連續相符 ${res[0].matchedNotes} 音（覆蓋本曲 ${res[0].coverage}%），移調不影響判斷。`
      : "曲庫比對完成：未發現相近旋律。");
  }, [notes, pieces, say]);
  useEffect(() => { pcsRef.current = scalePcsOf(keyInfo); }, [keyInfo]);
  const abcScore = useMemo(
    () => exportABC(notes, bpm, title.trim() || "琴聲音譜", meterInfo.meter, abcKey(keyInfo), dual, marks, composer.trim(), dyn),
    [notes, bpm, meterInfo, keyInfo, dual, marks, title, composer, dyn]);
  // 匯出檔名：曲名淨化（去除系統禁用字元），未命名時回退預設
  const fileTitle = useMemo(() => title.trim().replace(/[\\/:*?"<>|]/g, "_") || "琴聲音譜", [title]);
  // 樂譜分享碼與 QR（樂譜 ↔ 緊湊二進位 ↔ base64url）
  const shareCode = useMemo(() => notes.length ? encodeShare(notes, bpm) : null, [notes, bpm]);
  const shareQr = useMemo(() => shareCode ? makeQrMatrix(Array.from(shareCode).map(c => c.charCodeAt(0) & 0xff)) : null, [shareCode]);
  const [shareIn, setShareIn] = useState("");
  const importShare = useCallback(() => {
    const parsed = decodeShare(shareIn);
    if (!parsed) { say("分享碼無法解析，請確認已完整複製（PSW1. 開頭之文字）。"); return; }
    stopPlayback();
    setUndoStack(prev => [...prev.slice(-29), { notes, marks }]);
    setNotes(parsed.notes);
    setMarks([]); setDyn([]); // 分享碼不攜帶段落標記與力度記號
    setBpm(parsed.bpm);
    setSelected(-1);
    setShareIn("");
    say(`已自分享碼匯入 ${parsed.notes.length} 音（${parsed.bpm} BPM）。`);
  }, [shareIn, notes, stopPlayback, say]);

  // 音樂盒操作（穩定參照，讓 memo 生效）
  const onDeletePiece = useCallback((id) => {
    setPieces(prev => prev.filter(p => p.id !== id));
    // 組曲樂章級聯清理：被刪曲目自所有組曲中移除
    setSuites(prev => prev.map(s => ({ ...s, order: s.order.filter(x => x !== id) })));
    say("代理已自音樂盒移除一首曲目（並同步自組曲中移除）。");
  }, [say]);
  // 曲庫跨曲重複檢查
  const [dupReport, setDupReport] = useState(null);
  const runDupScan = useCallback(() => {
    if (pieces.length < 2) { say("音樂盒曲目不足兩首，無法進行重複檢查。"); return; }
    const pairs = findDuplicatePairs(pieces);
    setDupReport(pairs);
    say(pairs.length ? `重複檢查完成：發現 ${pairs.length} 組疑似重複曲目（覆蓋較短曲六成以上），請檢視後決定保留何者。` : "重複檢查完成：曲庫中未發現重複曲目。");
  }, [pieces, say]);

  // ---------- 組曲（多樂章）管理 ----------
  const suiteCtl = useRef(null); // {alive, suiteId} 連續播放控制權杖
  const createSuite = useCallback(() => {
    if (pieces.length < 2) { say("音樂盒曲目不足兩首，無法組成組曲。"); return; }
    const now = new Date();
    const s = { id: "s" + Date.now(), title: `組曲 ${now.toLocaleDateString("zh-TW")}`, order: pieces.map(p => p.id), date: now.toLocaleDateString("zh-TW") };
    setSuites(prev => [s, ...prev]);
    say(`已以曲庫全部 ${pieces.length} 首曲目建立組曲「${s.title}」，可於組曲面板調整樂章順序。`);
  }, [pieces, say]);
  const retitleSuite = useCallback((id, t) => {
    setSuites(prev => prev.map(s => s.id === id ? { ...s, title: t } : s));
  }, []);
  const deleteSuite = useCallback((id) => {
    if (suiteCtl.current && suiteCtl.current.suiteId === id) stopPlayback();
    setSuites(prev => prev.filter(s => s.id !== id));
    say("已刪除組曲（曲庫曲目不受影響）。");
  }, [stopPlayback, say]);
  const moveMovement = useCallback((id, idx, dir) => {
    setSuites(prev => prev.map(s => {
      if (s.id !== id) return s;
      const o = [...s.order];
      const j = idx + dir;
      if (j < 0 || j >= o.length) return s;
      [o[idx], o[j]] = [o[j], o[idx]];
      return { ...s, order: o };
    }));
  }, []);
  const removeMovement = useCallback((id, idx) => {
    setSuites(prev => prev.map(s => s.id === id ? { ...s, order: s.order.filter((_, i) => i !== idx) } : s));
    say("已自組曲移除該樂章。");
  }, [say]);
  const playSuite = useCallback((suite) => {
    if (suiteCtl.current && suiteCtl.current.suiteId === suite.id) { stopPlayback(); return; }
    stopPlayback();
    const pieceOf = (pid) => pieces.find(p => p.id === pid);
    const movements = suite.order.map(pieceOf).filter(Boolean);
    if (!movements.length) { say("此組曲已無可播放之樂章。"); return; }
    const ctl = { alive: true, suiteId: suite.id };
    suiteCtl.current = ctl;
    setPlayingId(movements[0].id);
    say(`代理正在連續播放組曲「${suite.title}」（共 ${movements.length} 個樂章）。`);
    const playMovement = (k) => {
      if (!ctl.alive) return;
      if (k >= movements.length) { suiteCtl.current = null; setPlayingId(null); return; }
      const p = movements[k];
      setPlayingId(p.id);
      const ord = expandMarksOrder(p.notes.length, p.marks);
      const seq = ord ? ord.map(x => p.notes[x]) : p.notes;
      playRef.current = playSequence(seq, Math.round(p.bpm * rateRef.current), () => {}, () => {
        if (ctl.alive) playMovement(k + 1);
      });
    };
    playMovement(0);
  }, [pieces, stopPlayback, playSequence, say]);
  const exportSuiteABC = useCallback((suite) => {
    const pieceOf = (pid) => pieces.find(p => p.id === pid);
    const movements = suite.order.map(pieceOf).filter(Boolean);
    if (!movements.length) { say("此組曲已無樂章，無法匯出。"); return; }
    // ABC 書本格式：每樂章一個 X: 區塊（MuseScore 等可依序匯入多曲）
    const blocks = movements.map((p, i) => {
      const k = analyzeKey(p.notes), m = analyzeMeter(p.notes);
      return exportABC(p.notes, p.bpm, `第 ${i + 1} 樂章：${p.title}`, m.meter, abcKey(k), false, p.marks, "", p.dyn)
        .replace(/^X:1$/m, `X:${i + 1}`);
    });
    download(blocks.join("\n\n"), `${suite.title.replace(/[\\/:*?"<>|]/g, "_")}.abc`);
    say(`已匯出組曲「${suite.title}」之 ABC 檔（${movements.length} 個樂章、書本格式）。`);
  }, [pieces, download, say]);
  const onLoadPiece = useCallback((p) => {
    stopPlayback();
    setUndoStack(prev => [...prev.slice(-29), { notes, marks, dyn }]);
    setNotes(p.notes.map(n => ({ ...n })));
    setMarks(Array.isArray(p.marks) ? p.marks.map(m => ({ ...m })) : []);
    setDyn(Array.isArray(p.dyn) ? p.dyn.map(d => ({ ...d })) : []);
    setBpm(p.bpm);
    setSelected(-1);
    say(`已從音樂盒載入「${p.title}」至編輯區。`);
  }, [notes, stopPlayback, say]);
  const playPiece = useCallback((p) => {
    if (playingId === p.id) { stopPlayback(); return; }
    stopPlayback();
    setPlayingId(p.id);
    say(`代理正在於音樂盒播放「${p.title}」。`);
    // 曲內自帶段落標記時，依演奏順序展開播放
    const ord = expandMarksOrder(p.notes.length, p.marks);
    const seq = ord ? ord.map(k => p.notes[k]) : p.notes;
    playRef.current = playSequence(seq, Math.round(p.bpm * rateRef.current), () => {}, () => stopPlayback());
  }, [playingId, stopPlayback, playSequence, say]);
  const exportPieceABC = useCallback((p) => {
    const k = analyzeKey(p.notes), m = analyzeMeter(p.notes);
    download(exportABC(p.notes, p.bpm, p.title, m.meter, abcKey(k), dual, p.marks, "", p.dyn), `${p.title.replace(/[\\/:*?"<>|]/g, "_")}.abc`);
  }, [download, dual]);
  const exportPieceMidi = useCallback((p) => {
    exportMidi(p.notes, p.bpm, analyzeMeter(p.notes).meter, analyzeKey(p.notes), p.title.replace(/[\\/:*?"<>|]/g, "_"));
  }, [exportMidi]);
  // 原始錄音匯出為 WAV（瀏覽器解碼 dataURL 錄音 → 16-bit PCM WAV 下載）
  const exportPieceAudio = useCallback(async (p) => {
    if (!p.audio) { say("此曲目未保存原始錄音。"); return; }
    try {
      const ab = await (await fetch(p.audio)).arrayBuffer();
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const buf = await ctx.decodeAudioData(ab);
      ctx.close();
      const wav = encodeWav(Array.from({ length: buf.numberOfChannels }, (_, c) => buf.getChannelData(c)), buf.sampleRate);
      const url = URL.createObjectURL(new Blob([wav], { type: "audio/wav" }));
      const a = document.createElement("a");
      a.href = url; a.download = `${p.title.replace(/[\\/:*?"<>|]/g, "_")}.wav`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 4000);
      say(`已將「${p.title}」之原始錄音匯出為 WAV（${buf.sampleRate} Hz、${buf.numberOfChannels} 聲道、約 ${buf.duration.toFixed(1)} 秒）。`);
    } catch (e) {
      say("原始錄音解碼失敗，無法匯出 WAV。");
    }
  }, [say]);
  const retitle = useCallback((id, t) => {
    setPieces(prev => prev.map(p => p.id === id ? { ...p, title: t } : p));
  }, []);
  const mbHandlers = useMemo(() => ({ play: playPiece, export: exportPieceABC, exportMidi: exportPieceMidi, exportAudio: exportPieceAudio, retitle }), [playPiece, exportPieceABC, exportPieceMidi, exportPieceAudio, retitle]);
  const archiveManual = useCallback(() => archive(notes, bpmRef.current), [archive, notes]);

  // 鍵盤快捷鍵（refs 繞過閉包，監聽只註冊一次）
  const stopRef = useRef(stop); stopRef.current = stop;
  const startRef = useRef(start); startRef.current = start;
  const undoRef = useRef(undo); undoRef.current = undo;
  const redoRef = useRef(redo); redoRef.current = redo;
  const delRef = useRef(deleteSel); delRef.current = deleteSel;
  const recordingRef = useRef(recording); recordingRef.current = recording;
  const printModeRef = useRef(printMode); printModeRef.current = printMode;
  const showHelpRef = useRef(showHelp); showHelpRef.current = showHelp;
  const startPracticeRef = useRef(startPractice); startPracticeRef.current = startPractice;
  const stopPracticeRef = useRef(stopPractice); stopPracticeRef.current = stopPractice;
  const practiceActiveRef = useRef(false); practiceActiveRef.current = !!practice?.active;
  // 錄音時長保護：逾十分鐘自動停止，避免長時間佔用麥克風與記憶體（記譜安全閘）
  useEffect(() => {
    if (recording && recSecs >= 600 && stopRef.current) { say("錄音已達十分鐘上限，代理已自動停止錄音（已收錄內容完整保留）。"); stopRef.current(); }
  }, [recSecs, recording, say]);
  useEffect(() => {
    const onKey = (e) => {
      const tag = (e.target.tagName || "").toLowerCase();
      if (tag === "input" || tag === "textarea") return;
      if (e.key === "Escape" && showHelpRef.current) { setShowHelp(false); return; }
      if (printModeRef.current) return; // 列印檢視中不觸發快捷鍵
      if (e.code === "Space") { e.preventDefault(); recordingRef.current ? stopRef.current() : startRef.current(); }
      else if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === "z") { e.preventDefault(); redoRef.current(); }
      else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); undoRef.current(); }
      else if ((e.key === "Delete" || e.key === "Backspace")) { e.preventDefault(); delRef.current(); }
      else if (e.key.toLowerCase() === "p") { e.preventDefault(); if (practiceActiveRef.current) stopPracticeRef.current(false); else startPracticeRef.current(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  // 卸載保險：釋放麥克風與音訊資源
  useEffect(() => () => { if (recordingRef.current) stopRef.current(); }, []);

  const playCursorNote = playCursor >= 0 && playCursor < notated.length ? notated[playCursor].midi : -1;
  const practiceIdx = practice?.active ? (practice.idxMap?.[practice.idx] ?? practice.idx) : -1;

  return (
    <>
    <div id="app-root" className="flex min-h-screen flex-col bg-slate-50"
      style={{ minHeight: "100dvh", overflowX: "clip", ...(night ? { filter: "invert(1) hue-rotate(180deg)", background: "#0f172a" } : {}) }}>
      {/* 控制台頂欄 */}
      <div className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/85 shadow-sm backdrop-blur">
        <div id="top-bar-inner" className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-4 gap-y-2 px-4 py-2.5">
          <div className="flex items-center gap-2">
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-rose-500 text-white shadow">
              <IconMusicNotes className="h-5 w-5" aria-hidden="true" />
            </span>
            <div>
              <h1 className="bg-gradient-to-r from-indigo-700 via-slate-800 to-teal-700 bg-clip-text text-sm font-bold tracking-wide text-transparent">琴聲音譜撰寫器</h1>
              <p className="compact-hide text-xs text-slate-400">零算力AI代理 · 全程本機運作</p>
            </div>
          </div>
          <div className="ml-auto flex flex-wrap items-center gap-2 text-xs">
            {(() => {
              const stt = recording || /^[321]$/.test(status) ? {
                pill: "bg-rose-100 text-rose-700", dot: "bg-rose-500 animate-pulse" }
                : practice?.active ? { pill: "bg-emerald-100 text-emerald-700", dot: "bg-emerald-500 animate-pulse" }
                : /轉譯|校正|練習完成|ABC 匯入完成|離線轉譯完成/.test(status) ? { pill: "bg-amber-100 text-amber-700", dot: "bg-amber-500 animate-pulse" }
                : { pill: "bg-slate-100 text-slate-600", dot: "bg-slate-400" };
              return (
                <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 font-medium ${stt.pill}`}>
                  <span className={`inline-block h-2 w-2 rounded-full ${stt.dot}`} />
                  {status}{recording && ` · ${String(Math.floor(recSecs / 60)).padStart(2, "0")}:${String(recSecs % 60).padStart(2, "0")}`}
                </span>
              );
            })()}
            {recording && (
              <span className="flex h-6 w-24 items-end gap-0.5 rounded-full bg-slate-100 px-1.5 py-1" aria-label="音量表">
                {[0,1,2,3,4,5,6,7].map(i => (
                  <span key={i}
                    className={`w-1.5 rounded-sm transition-colors duration-100 ${level * 8 > i ? (i > 5 ? "bg-rose-500" : "bg-emerald-500") : "bg-slate-300"}`}
                    style={{ height: `${4 + (level * 8 > i ? 10 : 0)}px` }} />
                ))}
              </span>
            )}
            {liveNote !== null && (
              <span className="flex items-center gap-1.5 rounded-full bg-emerald-100 px-2.5 py-1 font-mono font-semibold text-emerald-700">
                {liveChord || midiToName(liveNote)} · {lastFreq} Hz{(() => { const rf = midiToFreq(liveNote); const ct = lastFreq > 0 && rf > 0 ? Math.round(1200 * Math.log2(lastFreq / rf)) : 0; return Math.abs(ct) >= 10 ? ` · ${ct > 0 ? "+" : ""}${ct}¢` : ""; })()}
                <span className={`text-xs ${conf >= 0.7 ? "text-emerald-600" : conf >= 0.45 ? "text-amber-600" : "text-rose-600"}`} title="偵測信心度">
                  {Math.round(conf * 100)}%
                </span>
              </span>
            )}
            <span className="hidden text-slate-400 sm:inline">{notes.length} 音{selected >= 0 ? ` · 第 ${selected + 1} 音已選` : ""}</span>
            <button onClick={() => { setNight(v => !v); say(v ? "已切換回日間模式。" : "夜間護眼模式已啟用。"); }}
              aria-label="切換夜間模式" title="切換夜間護眼模式"
              className={`flex h-8 w-8 items-center justify-center rounded-full transition ${
                night ? "bg-indigo-600 text-white shadow" : "bg-slate-100 text-slate-500 hover:bg-slate-200"}`}>
              <IconMoon className="h-4 w-4" aria-hidden="true" />
            </button>
            <button onClick={() => { setBigText(v => !v); say(v ? "已切換回標準字級。" : "大字模式已啟用（整體字級放大 12.5%）。"); }}
              aria-label="切換大字模式" title="大字模式（放大整體字級）"
              aria-pressed={bigText}
              className={`flex h-8 w-8 items-center justify-center rounded-full text-sm font-bold transition ${
                bigText ? "bg-indigo-600 text-white shadow" : "bg-slate-100 text-slate-500 hover:bg-slate-200 hover:text-slate-800"}`}>
              A
            </button>
            <button onClick={() => setShowHelp(true)}
              aria-label="開啟協助面板" title="快捷鍵與功能導覽"
              className="flex h-8 w-8 items-center justify-center rounded-full bg-slate-100 text-slate-500 transition hover:bg-slate-200 hover:text-slate-800">
              ?
            </button>
          </div>
        </div>
        <div id="tab-nav" className="no-scrollbar snap-x mx-auto flex max-w-6xl items-center gap-1 overflow-x-auto px-3 pb-2"
          style={{ scrollbarWidth: "none", WebkitOverflowScrolling: "touch" }}>
          {VIEWS.map(t => (
            <button key={t.id} onClick={() => setView(t.id)}
              className={`tap-target inline-flex shrink-0 snap-start items-center gap-1.5 rounded-full px-4 py-1.5 text-sm font-medium transition ${
                view === t.id ? "bg-slate-800 text-white shadow ring-1 ring-slate-900/10" : "text-slate-500 hover:bg-slate-100 hover:text-slate-800"}`}>
              <t.icon className="h-4 w-4" aria-hidden="true" />{t.label}{t.id === "box" && pieces.length ? ` (${pieces.length})` : ""}
            </button>
          ))}
        </div>
      </div>

      {/* 主內容區 */}
      <div className="mx-auto w-full max-w-6xl flex-1 space-y-4 p-4 pb-28 md:p-6 md:pb-24">
        {view === "agent" && (<motion.div key="agent" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }} className="space-y-4">
          <div className="rounded-2xl border border-amber-200 bg-amber-50/70 p-4 shadow-sm">
            <div className="grid grid-cols-2 gap-2 sm:flex sm:flex-wrap sm:items-center sm:gap-3">
              <span className="inline-flex items-center gap-2 rounded-full bg-amber-100 px-3 py-1 text-sm font-semibold text-amber-800 col-span-2 justify-self-center sm:col-span-1">
                <IconSparkle className="h-4 w-4" aria-hidden="true" />
                <span className="inline-block h-2 w-2 rounded-full bg-amber-500 animate-pulse" />零算力AI代理
              </span>
              <span className="col-span-2 text-[10px] font-bold uppercase tracking-widest text-amber-500/80 sm:col-span-1 sm:ml-2 sm:self-center">錄音</span>
              <label className="flex items-center gap-1.5 text-sm text-slate-600">
                <input type="checkbox" checked={autoSave} onChange={e => { setAutoSave(e.target.checked); say(e.target.checked ? "已啟用：錄音結束自動歸檔音樂盒。" : "已停用自動歸檔。"); }} />
                聆聽即歸檔
              </label>
              <label className="flex items-center gap-1.5 text-sm text-slate-600">
                <input type="checkbox" checked={autoStop} onChange={e => { setAutoStop(e.target.checked); say(e.target.checked ? "已啟用：靜音逾時自動停止。" : "已停用自動停止。"); }} />
                靜音自動停止
              </label>
              <label className="flex items-center gap-1.5 text-sm text-slate-600">
                <input type="checkbox" checked={metronome} onChange={e => { setMetronome(e.target.checked); say(e.target.checked ? "已啟用節拍器輔助錄音。" : "已停用節拍器。"); }} />
                節拍器
              </label>
              <label className="flex items-center gap-1.5 text-sm text-slate-600" title="啟用後略過三秒倒數，錄音立即開始">
                <input type="checkbox" checked={quickStart} onChange={e => { setQuickStart(e.target.checked); say(e.target.checked ? "已啟用快速啟動：錄音略過三秒倒數。" : "已恢復三秒倒數，預備後再開始。"); }} />
                快速啟動
              </label>
              <label className="flex items-center gap-1.5 text-sm text-slate-600" title="節拍器以八分音符細分噠滴（音量較輕），輔助複雜節奏練習；錄音與教學模式同步適用">
                <input type="checkbox" checked={metroSub === 2} onChange={e => { setMetroSub(e.target.checked ? 2 : 1); say(e.target.checked ? "節拍器已切換為八分細分拍。" : "節拍器已切回四分拍。"); }} />
                八分細分拍
              </label>
              <span className="col-span-2 mt-1 text-[10px] font-bold uppercase tracking-widest text-amber-500/80 sm:col-span-1 sm:ml-2 sm:self-center">偵測</span>
              <label className="flex items-center gap-1.5 text-sm text-slate-600">
                <input type="checkbox" checked={poly} onChange={e => { setPoly(e.target.checked); say(e.target.checked ? "已啟用和弦複音偵測（建議距麥克風較近、彈奏清晰之和弦）。" : "已切回單音偵測模式。"); }} />
                和弦複音偵測
              </label>
              <label className="flex items-center gap-1.5 text-sm text-slate-600">
                <input type="checkbox" checked={dual} onChange={e => { setDual(e.target.checked); say(e.target.checked ? "已啟用雙手譜面：C4 以下音符自動繪於低音譜號聲部。" : "已切回單一高音譜表。"); }} />
                雙手譜面
              </label>
              <label className="flex items-center gap-1.5 text-sm text-slate-600">
                <input type="checkbox" checked={voice} onChange={e => { setVoice(e.target.checked); say(e.target.checked ? "已啟用哼唱歸調：偵測音高將吸附至目前調式音級，哼唱即可記譜。" : "已停用哼唱歸調。"); }} />
                哼唱歸調
              </label>
              <label className="flex items-center gap-1.5 text-sm text-slate-600">
                <input type="checkbox" checked={midiOn} onChange={e => toggleMidi(e.target.checked)} />
                電鋼琴 MIDI 直連
              </label>
              <button onClick={applyMidiVel} title="將電鋼琴直連記錄之鍵速力度轉為力度標記"
                className="col-span-2 justify-self-center rounded-full border border-amber-300 bg-amber-100 px-3 py-1 text-xs font-medium text-amber-800 transition hover:bg-amber-200 sm:col-span-1 sm:justify-self-start">MIDI 力度 → 標記</button>
              <div className="col-span-2 rounded-xl bg-white/70 px-3 py-2 shadow-sm sm:col-span-2">
                <div className="flex items-center gap-2 text-xs text-slate-600">
                  <span className="font-semibold">自建設定 · 錄音靈敏度</span>
                  <input type="range" min={0.006} max={0.035} step={0.001} value={gate}
                    onChange={e => setGate(+e.target.value)}
                    onPointerUp={() => say(`錄音靈敏度已設為 ${gateRef.current.toFixed(3)}（數值越低越靈敏，雜訊環境請調高）。`)}
                    className="flex-1 accent-amber-500" aria-label="錄音靈敏度" />
                  <span className="w-12 text-right font-mono">{gate.toFixed(3)}</span>
                </div>
                <p className="mt-1 text-[10px] text-slate-400">安靜環境調低以捕捉弱音；吵雜環境調高以濾除背景音。設定自動保存。</p>
              </div>
              <div className="col-span-2 rounded-xl bg-white/70 px-3 py-2 shadow-sm sm:col-span-2">
                <div className="flex items-center gap-2 text-xs text-slate-600">
                  <span className="font-semibold">自建設定 · 參考音準 A4</span>
                  <input type="range" min={430} max={450} step={0.5} value={a4}
                    onChange={e => { const v = +e.target.value; setA4(v); A4_REF = v; }}
                    onPointerUp={() => say(`參考音準 A4 已設為 ${a4} Hz，偵測與播放同步套用。`)}
                    className="flex-1 accent-amber-500" aria-label="參考音準 A4" />
                  <span className="w-12 text-right font-mono">{a4.toFixed(1)}</span>
                </div>
                <p className="mt-1 text-[10px] text-slate-400">標準 440 Hz；鋼琴調至 442/443 或歷史音準場合據實調整，音高偵測、哼唱歸調與播放音準一併套用。設定自動保存。</p>
              </div>
              {/* 自動校正精靈 */}
              <div className="col-span-2 rounded-xl bg-white/70 px-3 py-2 shadow-sm sm:col-span-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs font-semibold text-slate-600">偵測門檻自動校正精靈</span>
                  {!calib ? (
                    <button onClick={startCalib} disabled={recording}
                      className="rounded-full bg-amber-500 px-3 py-1 text-xs font-medium text-white hover:bg-amber-600 transition disabled:opacity-50">
                      開始校正
                    </button>
                  ) : calib.phase !== "done" ? (
                    <button onClick={() => stopCalib(false)}
                      className="rounded-full border border-slate-300 px-3 py-1 text-xs text-slate-600 hover:bg-slate-100 transition">
                      取消
                    </button>
                  ) : (
                    <>
                      <button onClick={() => { setGate(calib.suggest); say(`已套用校正建議門檻 ${calib.suggest.toFixed(3)}。`); setCalib(null); }}
                        className="rounded-full bg-emerald-600 px-3 py-1 text-xs font-medium text-white hover:bg-emerald-700 transition">
                        套用建議（{calib.suggest.toFixed(3)}）
                      </button>
                      <button onClick={() => setCalib(null)}
                        className="rounded-full border border-slate-300 px-3 py-1 text-xs text-slate-600 hover:bg-slate-100 transition">
                        略過
                      </button>
                    </>
                  )}
                </div>
                {calib && calib.phase !== "done" && (
                  <div className="mt-1.5">
                    <p className="text-[11px] text-slate-500">
                      {calib.phase === "quiet"
                        ? `第一階段 · 取樣環境噪音中（${Math.min(3, calib.secs).toFixed(1)} / 3 秒）… 請保持安靜`
                        : `第二階段 · 擷取彈奏訊號中（${Math.min(3, calib.secs).toFixed(1)} / 3 秒）… 請彈奏幾個音`}
                    </p>
                    <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-slate-200">
                      <div className={`h-full rounded-full transition-[width] duration-150 ${calib.phase === "quiet" ? "bg-sky-500" : "bg-rose-500"}`}
                        style={{ width: `${Math.min(100, (calib.live / 0.12) * 100)}%` }} />
                    </div>
                  </div>
                )}
                {calib && calib.phase === "done" && (
                  <div className="mt-1.5 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-slate-500">
                    <span>環境噪音 <b className="font-mono text-slate-700">{calib.ambient.toFixed(4)}</b></span>
                    <span>彈奏訊號 <b className="font-mono text-slate-700">{calib.signal.toFixed(4)}</b></span>
                    <span>訊噪比 <b className={`font-mono ${calib.snr >= 3 ? "text-emerald-600" : "text-rose-600"}`}>{calib.snr.toFixed(1)}×</b></span>
                  </div>
                )}
              </div>
              <button onClick={() => setShowLog(v => !v)}
                className="col-span-2 rounded-full border border-amber-300 px-3 py-1 text-xs text-amber-800 hover:bg-amber-100 transition sm:ml-auto sm:col-span-1">
                {showLog ? "隱藏代理日誌" : "顯示代理日誌"}
              </button>
            </div>
            {showLog && (
              <div className="mt-3 max-h-32 overflow-y-auto rounded-lg border border-amber-200 bg-white/80 p-2 text-xs text-slate-600 space-y-0.5">
                {agentLog.length === 0 ? <div className="text-slate-400">代理待命中。</div> :
                  agentLog.map((l, i) => (
                    <div key={i} className="agent-log-row flex gap-2">
                      <span className="text-amber-500 shrink-0">[{l.time}]</span>
                      <span>{l.msg}</span>
                    </div>
                  ))}
              </div>
            )}
          </div>
        </motion.div>)}

        {view === "studio" && (<motion.div key="studio" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }} className="space-y-4">
          {/* 工作室工具列 */}
          <div className="flex flex-wrap items-center gap-1.5 rounded-2xl border border-slate-200/80 bg-white/85 p-3 shadow-lg backdrop-blur md:justify-start">
            {/* 曲名與作曲者 */}
            <span className="text-xs font-semibold text-slate-500">曲名</span>
            <input value={title} onChange={e => setTitle(e.target.value)}
              className="w-40 rounded-xl border border-slate-300 px-3 py-2 text-base text-slate-800 focus:outline-none focus:ring-2 focus:ring-violet-300" placeholder="未命名樂曲" />
            <span className="text-xs font-semibold text-slate-500">作曲者</span>
            <input value={composer} onChange={e => setComposer(e.target.value)}
              className="w-32 rounded-xl border border-slate-300 px-3 py-2 text-base text-slate-800 focus:outline-none focus:ring-2 focus:ring-violet-300" placeholder="可留空" />
            <div className="mx-1 hidden h-6 w-px bg-slate-200 md:block" />
            <ToolBtn icon={IconArrowRotateAnticlockwise} label="復原（Ctrl+Z）" onClick={undo} disabled={undoStack.length === 0} />
            <ToolBtn icon={IconArrowRotateAnticlockwise} label="重做（Ctrl+Y）" onClick={redo} disabled={redoStack.length === 0} />
            <ToolBtn icon={IconEraser} label="清除樂譜" onClick={() => { withUndo(() => []); setSelected(-1); say("代理已清除編輯區樂譜。"); }} />
            <ToolBtn icon={IconArrowUp} label="全曲移調升半音" onClick={() => transpose(1)} />
            <ToolBtn icon={IconArrowDown} label="全曲移調降半音" onClick={() => transpose(-1)} />
            <div className="mx-1 hidden h-6 w-px bg-slate-200 md:block" />
            <span className="hidden text-xs font-semibold text-slate-400 md:inline">旋律變形</span>
            <button onClick={() => { withUndo(retrograde); say("代理已套用逆行變形（樂譜倒序）。"); }}
              className="rounded-full border border-slate-300 px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-100 transition">↔ 逆行</button>
            <button onClick={() => { withUndo(inversion); say("代理已套用倒影變形（以首音為軸鏡像）。"); }}
              className="rounded-full border border-slate-300 px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-100 transition">⇅ 倒影</button>
            <button onClick={() => { withUndo(ns => ns.map(n => ({ ...n, beats: Math.min(4, n.beats * 2) }))); say("代理已將全曲時值倍長。"); }}
              className="rounded-full border border-slate-300 px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-100 transition">⏱ 倍長</button>
            <button onClick={() => { withUndo(ns => ns.map(n => ({ ...n, beats: Math.max(0.25, n.beats / 2) }))); say("代理已將全曲時值減半。"); }}
              className="rounded-full border border-slate-300 px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-100 transition">⏱ 減半</button>
            <div className="mx-1 hidden h-6 w-px bg-slate-200 md:block" />
            <ToolBtn icon={IconFileDownload} label="複製 ABC" onClick={() => copyText(abcScore, "ABC 樂譜")} />
            <ToolBtn icon={IconDownload} label="下載 .abc 樂譜" onClick={() => notes.length && download(abcScore, `${fileTitle}.abc`)} />
            <ToolBtn icon={IconDownload} label="下載 MIDI" tone="primary" onClick={() => exportMidi(notes, bpm, meterInfo.meter, keyInfo, fileTitle)} />
            <ToolBtn icon={IconDownload} label="下載 MusicXML" onClick={() => notes.length && download(exportMusicXML(notes, fileTitle, meterInfo.meter, keyInfo?.fifths ?? 0, dual), `${fileTitle}.musicxml`)} />
            <ToolBtn icon={IconPrint} label="列印版面" tone="violet"
              onClick={() => notes.length ? setPrintMode(true) : say("樂譜為空，無法進入列印版面。")} />
          </div>

          {/* 教學模式 */}
          {notes.length > 0 && (
            <div className="rounded-2xl border border-emerald-200 bg-emerald-50/60 p-3 shadow-sm">
              {!practice ? (
                <div className="flex flex-wrap items-center gap-3">
                  <span className="text-sm font-semibold text-emerald-800">🎓 教學模式：跟彈練習與評分</span>
                  {dual && notes.some(n => (n.hand || (n.midi < 60 ? "L" : "R")) === "L") && notes.some(n => (n.hand || (n.midi < 60 ? "L" : "R")) === "R") ? (
                    <>
                      <button onClick={() => startPractice(null)} disabled={recording}
                        className="rounded-full bg-emerald-600 px-4 py-1.5 text-sm font-medium text-white shadow hover:bg-emerald-700 transition disabled:opacity-50">
                        全部
                      </button>
                      <button onClick={() => startPractice("R")} disabled={recording}
                        className="rounded-full border border-emerald-400 px-4 py-1.5 text-sm font-medium text-emerald-700 hover:bg-emerald-100 transition disabled:opacity-50">
                        練右手
                      </button>
                      <button onClick={() => startPractice("L")} disabled={recording}
                        className="rounded-full border border-sky-400 px-4 py-1.5 text-sm font-medium text-sky-700 hover:bg-sky-100 transition disabled:opacity-50">
                        練左手
                      </button>
                      <span className="text-xs text-slate-500">雙手譜面已啟用，可分手練習</span>
                    </>
                  ) : (
                    <button onClick={() => startPractice(null)} disabled={recording}
                      className="rounded-full bg-emerald-600 px-4 py-1.5 text-sm font-medium text-white shadow hover:bg-emerald-700 transition disabled:opacity-50">
                      開始練習
                    </button>
                  )}
                  <button onClick={() => { setStepMode(s => !s); say(stepMode ? "步進模式已關閉，回復計時跟彈與節奏評分。" : "步進模式已開啟：彈對才換音，不限時、不計節奏，適合逐音慢練。"); }}
                    className={`rounded-full px-3 py-1.5 text-xs font-medium transition ${stepMode ? "bg-emerald-600 text-white shadow" : "border border-emerald-300 text-emerald-700 hover:bg-emerald-100"}`}
                    title="步進模式：彈對正確音後才前進，不逾時、不計節奏">
                    {stepMode ? "步進模式：開" : "步進模式：關"}
                  </button>
                  <span className="text-xs text-slate-500">共 {notes.length} 音 · {stepMode ? "步進慢練 · 彈對才換音" : "逐音跟彈 · 逾時五秒自動換音"}</span>
                </div>
              ) : !practice.finished ? (
                <div className="flex flex-wrap items-center gap-4">
                  <span className="text-sm font-semibold text-emerald-800">{practice.step ? "步進慢練" : "練習中"}{practice.hand ? `（${practice.hand === "L" ? "左手" : "右手"}聲部）` : ""} · 第 {Math.min(practice.idx + 1, practice.total)} / {practice.total} 音</span>
                  {notated[practiceIdx] && (
                    <span className="flex items-center gap-1.5 rounded-full bg-white px-3 py-1 shadow-sm" aria-live="polite">
                      <span className="text-[10px] text-slate-400">請彈奏</span>
                      <b className="text-lg font-bold text-emerald-700">{midiToName(notated[practiceIdx].midi)}</b>
                      {fingering[practiceIdx] && (
                        <span className="rounded-full bg-emerald-100 px-2 py-0.5 text-xs font-bold text-emerald-800">
                          建議 {fingering[practiceIdx].h === "L" ? "左手 " : ""}第 {fingering[practiceIdx].f} 指
                        </span>
                      )}
                    </span>
                  )}
                  <div className="h-2 flex-1 min-w-[120px] overflow-hidden rounded-full bg-white">
                    <div className="h-full rounded-full bg-emerald-500 transition-[width] duration-300"
                      style={{ width: `${(practice.idx / practice.total) * 100}%` }} />
                  </div>
                  <span className="font-mono text-xs text-emerald-700">命中 {practice.hits}</span>
                  <span className="font-mono text-xs text-rose-600">誤彈 {practice.misses}</span>
                  {!practice.step && <span className="font-mono text-xs text-amber-600">逾時 {practice.timeouts || 0}</span>}
                  {typeof practice.rhythmAcc === "number" && (
                    <span className="font-mono text-xs text-sky-600">節奏 {practice.rhythmAcc}%</span>
                  )}
                  <button onClick={() => { say("練習已中止。"); stopPractice(false); }}
                    className="rounded-full border border-emerald-300 px-3 py-1 text-xs text-emerald-700 hover:bg-emerald-100 transition">
                    中止
                  </button>
                </div>
              ) : (
                <div className="flex flex-wrap items-center gap-4">
                  <span className="text-2xl">
                    {practice.hits / practice.total >= 0.9 ? "★★★" : practice.hits / practice.total >= 0.75 ? "★★☆" : practice.hits / practice.total >= 0.6 ? "★☆☆" : "☆☆☆"}
                  </span>
                  <div>
                    <p className="text-sm font-bold text-emerald-800">音準 {Math.round((practice.hits / practice.total) * 100)}%</p>
                    <p className="text-xs text-slate-500">命中 {practice.hits} · 誤彈 {practice.misses} · 逾時 {practice.timeouts || 0}</p>
                    {typeof practice.rhythmAcc === "number" && (
                      <p className="text-xs font-semibold text-sky-700">節奏準確度 {practice.rhythmAcc}%（依起音間隔對比時值）</p>
                    )}
                  </div>
                  <button onClick={() => startPractice()}
                    className="rounded-full bg-emerald-600 px-4 py-1.5 text-sm font-medium text-white shadow hover:bg-emerald-700 transition">
                    再練一次
                  </button>
                  <button onClick={() => setPractice(null)}
                    className="rounded-full border border-slate-300 px-3 py-1.5 text-xs text-slate-600 hover:bg-white transition">
                    關閉
                  </button>
                </div>
              )}
            </div>
          )}

          {/* 進階代理分析 + 樂曲 DNA（桌面雙欄，行動單欄） */}
          {notes.length >= 3 && (
            <div className="grid gap-3 lg:grid-cols-3">
              <div className="rounded-2xl border border-sky-200 bg-sky-50/70 p-4 shadow-sm lg:col-span-2">
                <h2 className="mb-2 flex items-center gap-2 text-sm font-semibold text-sky-800">
                  <span className="inline-block h-2 w-2 rounded-full bg-sky-500 animate-pulse" />
                  進階代理分析（調性與拍號自動偵測，ABC 匯出已自動套用）
                </h2>
                <div className="flex flex-wrap gap-3 text-sm">
                  {keyInfo && (
                    <span className="rounded-full bg-white px-3 py-1.5 shadow-sm">
                      調性：<b className="text-sky-700">{keyInfo.full}</b>
                      <span className="ml-1 text-xs text-slate-400">信心 {Math.round(keyInfo.score * 100)}%</span>
                    </span>
                  )}
                  <span className="rounded-full bg-white px-3 py-1.5 shadow-sm">
                    拍號：<b className="text-sky-700">{meterInfo.meter}</b>
                    <span className="ml-1 text-xs text-slate-400">{meterInfo.confidence}（3/4 得分 {meterInfo.scores?.["3/4"]} · 4/4 得分 {meterInfo.scores?.["4/4"]} · 6/8 得分 {meterInfo.scores?.["6/8"]}）</span>
                  </span>
                  {rangeInfo && (
                    <span className="rounded-full bg-white px-3 py-1.5 shadow-sm">
                      音域：<b className="text-sky-700">{midiToName(rangeInfo.lo)} – {midiToName(rangeInfo.hi)}</b>
                      <span className="ml-1 text-xs text-slate-400">跨 {rangeInfo.span} 個半音 · {rangeInfo.blackRatio}% 黑鍵</span>
                    </span>
                  )}
                </div>
                {motifs.length > 0 && (
                  <div className="mt-3 flex flex-wrap gap-2">
                    {motifs.map((m, i) => (
                      <button key={i} onClick={() => setSelected(m.starts[0])}
                        className="rounded-full bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white shadow-sm hover:bg-indigo-700 transition"
                        title="點擊跳至首次出現位置">
                        ♻ {motifLabel(m)}：首次出現於第 {m.starts[0] + 1} 音
                      </button>
                    ))}
                  </div>
                )}
              </div>
              <MelodyDNA notes={dnaNotes} />
              {/* 曲庫旋律比對 */}
              <div className="rounded-xl bg-white/70 p-3 shadow-sm">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs font-semibold text-slate-600">曲庫旋律比對</span>
                  <button onClick={runLibMatch}
                    className="rounded-full bg-teal-600 px-3 py-1 text-xs font-medium text-white shadow-sm hover:bg-teal-700 transition">
                    與音樂盒曲庫比對
                  </button>
                  {libMatch && libMatch.length === 0 && (
                    <span className="text-xs text-slate-400">曲庫中未發現相近旋律</span>
                  )}
                </div>
                {libMatch && libMatch.length > 0 && (
                  <div className="mt-2 flex flex-col gap-1">
                    {libMatch.map((r, i) => (
                      <span key={i} className="text-xs text-slate-600">
                        {i + 1}. 「{r.title}」連續相符 {r.matchedNotes} 音，本曲自第 {r.start + 1} 音起、曲庫自第 {r.pieceStart + 1} 音起，覆蓋本曲 {r.coverage}%
                      </span>
                    ))}
                    <span className="text-[10px] text-slate-400">比對基準：音級間隔序列（移調不變），容許單一半音內之偵測漂移。</span>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* 五線譜 */}
          <div>
            <div className="mb-3 flex flex-wrap gap-2" aria-label="區塊速覽">
              {[["sec-staff", "五線譜"], ["sec-harmony", "和聲分析"], ["sec-analysis", "樂理分析"], ["sec-notes", "音名序列"], ["sec-demo", "示範曲庫"], ["sec-abc", "ABC 記譜"]].map(([id, label]) => (
                <button key={id} onClick={() => document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" })}
                  className="rounded-full border border-indigo-200 bg-white px-3 py-1 text-[11px] font-medium text-indigo-700 hover:bg-indigo-50 transition">{label}</button>
              ))}
            </div>
            <h2 id="sec-staff" className="mb-2 text-sm font-semibold text-slate-500">五線譜（點擊音符即可選取編輯）</h2>
            {notes.length === 0 ? (
              <div className="flex flex-col items-center gap-4 rounded-2xl border-2 border-dashed border-slate-200 bg-white/70 p-12 text-center">
                <span className="animate-float flex h-16 w-16 items-center justify-center rounded-full bg-rose-50">
                  <IconMicrophone className="h-8 w-8 text-rose-300" aria-hidden="true" />
                </span>
                <div>
                  <p className="text-sm font-semibold text-slate-600">尚無音符，五線譜待譜寫</p>
                  <p className="mt-1 text-xs text-slate-400">點擊下方紅色錄音鈕開始聆聽，或直接以虛擬鋼琴手動輸入。</p>
                </div>
                <button onClick={start} disabled={status === "請求麥克風權限…" || /^[321]$/.test(status)}
                  className="rounded-full bg-rose-600 px-5 py-2 text-sm font-medium text-white shadow hover:bg-rose-700 transition disabled:opacity-50">
                  立即開始聆聽
                </button>
                <div className="flex flex-wrap items-center justify-center gap-2">
                  <button onClick={() => loadDemo(DEMO_LIBRARY[0])}
                    className="rounded-full border border-indigo-300 px-4 py-2 text-xs font-medium text-indigo-700 hover:bg-indigo-50 transition">載入示範曲（小星星）</button>
                  <button onClick={() => loadDemo(DEMO_LIBRARY[6])}
                    className="rounded-full border border-slate-300 px-4 py-2 text-xs font-medium text-slate-600 hover:bg-slate-50 transition">載入音階琶音練習曲</button>
                </div>
                <p className="text-[11px] text-slate-400">或切至音樂盒頁籤瀏覽五十首示範曲庫，並可匯入 ABC／MIDI 檔。</p>
              </div>
            ) : (
              <div ref={staffWrap}>
                <Staff notes={notated} highlight={practiceIdx >= 0 ? practiceIdx : playCursor} selected={selected} onSelect={setSelected} dual={dual} marks={marks} dyn={dyn}
                  beatsPerBar={beatsPerBarOf(meterInfo.meter)} />
              </div>
            )}
          </div>

          {/* 選取音符編輯器 */}
          {selNote && (
            <div className="flex flex-wrap items-center justify-center gap-2.5 rounded-2xl border border-violet-200 bg-violet-50/70 p-3 shadow-sm">
              <span className="text-sm font-semibold text-violet-700">第 {selected + 1} 音：{midiToName(selNote.midi)}（{DUR_LABELS[quantize(selNote.beats)]}）</span>
              <button onClick={() => nudge(-1)} className="rounded-full border border-violet-300 px-3 py-1 text-sm text-violet-700 hover:bg-violet-100 transition">降半音</button>
              <button onClick={() => nudge(1)} className="rounded-full border border-violet-300 px-3 py-1 text-sm text-violet-700 hover:bg-violet-100 transition">升半音</button>
              <button onClick={() => cycleDur(-1)} className="rounded-full border border-violet-300 px-3 py-1 text-sm text-violet-700 hover:bg-violet-100 transition">縮短時值</button>
              <button onClick={() => cycleDur(1)} className="rounded-full border border-violet-300 px-3 py-1 text-sm text-violet-700 hover:bg-violet-100 transition">增長時值</button>
              <button onClick={toggleGrace} className="rounded-full border border-violet-300 px-3 py-1 text-sm text-violet-700 hover:bg-violet-100 transition">標記／取消倚音</button>
              <span className="mx-1 h-6 w-px bg-violet-200" />
              <button onClick={() => toggleMark("|:")} className="rounded-full border border-emerald-300 px-3 py-1 text-sm text-emerald-700 hover:bg-emerald-100 transition" title="於此音前插入反覆開始">|:</button>
              <button onClick={() => toggleMark(":|")} className="rounded-full border border-emerald-300 px-3 py-1 text-sm text-emerald-700 hover:bg-emerald-100 transition" title="於此音前插入反覆結束">:|</button>
              <button onClick={() => toggleMark("|1")} className="rounded-full border border-emerald-300 px-3 py-1 text-sm text-emerald-700 hover:bg-emerald-100 transition" title="第一結尾（房屋 1）">|1</button>
              <button onClick={() => toggleMark("|2")} className="rounded-full border border-emerald-300 px-3 py-1 text-sm text-emerald-700 hover:bg-emerald-100 transition" title="第二結尾（房屋 2）">|2</button>
              <button onClick={() => toggleMark("DC")} className="rounded-full border border-amber-300 px-3 py-1 text-sm text-amber-700 hover:bg-amber-100 transition" title="D.C. 從頭反覆：奏至此處後回到開頭再奏一次">D.C.</button>
              <button onClick={() => toggleMark("FINE")} className="rounded-full border border-amber-300 px-3 py-1 text-sm text-amber-700 hover:bg-amber-100 transition" title="Fine 終止：D.C. 反覆後至此停止">Fine</button>
              <span className="mx-1 h-6 w-px bg-violet-200" />
              <span className="text-xs font-semibold text-violet-600">力度</span>
              {["p", "mp", "mf", "f", "ff", "cresc.", "dim."].map(t => (
                <button key={t} onClick={() => toggleDyn(t)} title={t === "cresc." ? "漸強" : t === "dim." ? "漸弱" : `力度 ${t}（再次點按取消）`}
                  className={`rounded-full px-3 py-1 text-sm font-medium italic transition ${dyn.some(d => d.at === selected && d.text === t) ? "bg-violet-600 text-white shadow" : "border border-violet-300 text-violet-700 hover:bg-violet-100"}`}>{t}</button>
              ))}
              <button onClick={clearMark} className="rounded-full border border-slate-300 px-3 py-1 text-sm text-slate-600 hover:bg-slate-100 transition">清除標記</button>
              <span className="mx-1 h-6 w-px bg-violet-200" />
              <button onClick={() => { setLoopA(v => v === selected ? -1 : selected); say(loopA === selected ? "已取消 A 點。" : `A 點已標於第 ${selected + 1} 音。`); }}
                className={`rounded-full px-3 py-1 text-sm font-medium transition ${loopA === selected ? "bg-indigo-600 text-white shadow" : "border border-indigo-300 text-indigo-700 hover:bg-indigo-100"}`}
                title="標記循環起始點">標A點</button>
              <button onClick={() => { setLoopB(v => v === selected ? -1 : selected); say(loopB === selected ? "已取消 B 點。" : `B 點已標於第 ${selected + 1} 音。`); }}
                className={`rounded-full px-3 py-1 text-sm font-medium transition ${loopB === selected ? "bg-indigo-600 text-white shadow" : "border border-indigo-300 text-indigo-700 hover:bg-indigo-100"}`}
                title="標記循環結束點">標B點</button>
              {(loopA >= 0 || loopB >= 0) && (
                <button onClick={() => { setLoopA(-1); setLoopB(-1); say("已清除 A-B 循環區段。"); }}
                  className="rounded-full border border-slate-300 px-3 py-1 text-sm text-slate-600 hover:bg-slate-100 transition">清除循環</button>
              )}
              {loopA >= 0 && loopB >= 0 && loopA !== loopB && (
                <span className="text-xs text-indigo-600">循環區段：第 {Math.min(loopA, loopB) + 1} – {Math.max(loopA, loopB) + 1} 音</span>
              )}
              <button onClick={deleteSel}
                className="inline-flex items-center gap-1.5 rounded-full bg-rose-600 px-4 py-1 text-sm font-medium text-white hover:bg-rose-700 transition">
                <IconTrash className="h-4 w-4" aria-hidden="true" />刪除此音
              </button>
            </div>
          )}

          {/* 分析面板雙欄（平板以上） */}
          <div className="grid items-start gap-4 md:grid-cols-2">
          {/* 和聲進行與終止式 */}
          {notes.length > 0 && (
            <div>
              <h2 id="sec-harmony" className="mb-2 text-sm font-semibold text-slate-500">和聲進行與終止式（調性：{keyInfo ? keyInfo.full : "未知"}）</h2>
              {harmony.chords.length === 0 ? (
                <p className="rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-400">單聲部旋律音級不足，無法聚合和弦；和弦、琶音或雙手譜面之樂譜可產生和聲分析。</p>
              ) : (
                <>
                  <div className="flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4">
                    {harmony.chords.map((c, i) => (
                      <div key={i} title={`第 ${c.bars[0]}${c.bars[1] > c.bars[0] ? `–${c.bars[1]}` : ""} 小節`}
                        className="flex min-w-16 flex-col items-center rounded-lg bg-amber-50 px-3 py-1.5">
                        <span className="text-sm font-bold text-amber-800">{c.rom}</span>
                        <span className="text-[10px] text-slate-400">小節 {c.bars[0]}{c.bars[1] > c.bars[0] ? `–${c.bars[1]}` : ""}</span>
                      </div>
                    ))}
                  </div>
                  {harmony.cadences.length > 0 && (
                    <div className="mt-2 flex flex-wrap gap-2">
                      {harmony.cadences.map((cd, i) => (
                        <span key={i} className="rounded-full bg-rose-100 px-3 py-1 text-xs font-medium text-rose-700">{cd.label}・第 {cd.bar} 小節</span>
                      ))}
                    </div>
                  )}
                </>
              )}
            </div>
          )}

          {/* 轉調偵測與旋律輪廓 */}
          {notes.length > 0 && (
            <div>
              <h2 id="sec-analysis" className="mb-2 text-sm font-semibold text-slate-500">樂理分析：轉調・輪廓・樂句曲式・音程</h2>
              {modulations.length === 0 ? (
                <p className="rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-400">未偵測到轉調（或樂曲不足八小節）。</p>
              ) : (
                <div className="mb-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4">
                  {modulations.map((m, i) => (
                    <span key={i} title={`相關度 ${m.key.score.toFixed(2)}`}
                      className="rounded-full bg-indigo-100 px-3 py-1 text-xs font-medium text-indigo-700">
                      第 {m.fromBar}–{m.toBar} 小節轉入 {m.key.full}（{m.rel}）
                    </span>
                  ))}
                </div>
              )}
              {contour && (
                <div className="flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-sky-100 px-3 py-1 font-medium text-sky-700">{contour.shape}</span>
                  <span>級進 {contour.steps} 次・跳進 {contour.leaps} 次</span>
                  {contour.maxLeap !== 0 && <span>最大音程 {contour.maxLeap > 0 ? "上行" : "下行"} {Math.abs(contour.maxLeap)} 半音</span>}
                  <span>方向比 上{contour.up}：下{contour.down}</span>
                </div>
              )}
              {form && (
                <div className="mb-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-emerald-100 px-3 py-1 font-medium text-emerald-700">{form.form}</span>
                  {form.phrases.map((p, i) => (
                    <span key={i} title={`第 ${p.fromBar}–${p.toBar} 小節`} className="rounded-full bg-slate-100 px-3 py-1 text-slate-600">
                      {p.label}（{p.fromBar}–{p.toBar}）
                    </span>
                  ))}
                </div>
              )}
              {intervals && (
                <div className="flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span>常用音程：{intervals.top.map(t => `${IV_NAMES[t.iv] ?? `超八度（${t.iv} 半音）`} × ${t.count}`).join("・")}</span>
                  <span>協和音程占比 {Math.round(intervals.ratio * 100)}%（和聲觀點）</span>
                </div>
              )}
              {hRhythm && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-amber-100 px-3 py-1 font-medium text-amber-700">{hRhythm.label}</span>
                  <span>和弦變化 {hRhythm.changes} 次・平均每和弦 {hRhythm.avgBars} 小節</span>
                </div>
              )}
              {difficulty && (
                <div className="mt-2 flex flex-wrap items-center gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-rose-100 px-3 py-1 font-medium text-rose-700">練習難度：{difficulty.level}（{difficulty.score} 分）</span>
                  <span>平均音程 {difficulty.avgIv} 半音・最大跳進 {difficulty.maxLeap} 半音</span>
                  <span>音符密度 {difficulty.density} 音／小節</span>
                  {difficulty.rhythm && difficulty.rhythm.syncCount > 0 && <span>切分音 {difficulty.rhythm.syncCount} 次</span>}
                  {difficulty.rhythm && difficulty.rhythm.dottedRatio > 0 && <span>附點節奏占比 {Math.round(difficulty.rhythm.dottedRatio * 100)}%</span>}
                  {difficulty.rhythm && difficulty.rhythm.sixteenthRatio > 0 && <span>十六分音符占比 {Math.round(difficulty.rhythm.sixteenthRatio * 100)}%</span>}
                </div>
              )}
              {climax && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-violet-100 px-3 py-1 font-medium text-violet-700">{climax.label}</span>
                  <span>最高音 {climax.peakNote}（全曲 {climax.ratio}% 處）</span>
                  {anacrusis && <span className="rounded-full bg-teal-100 px-3 py-1 font-medium text-teal-700">弱起拍（{anacrusis.pickupBeats} 拍）</span>}
                </div>
              )}
              {handsInfo && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-sky-100 px-3 py-1 font-medium text-sky-700">雙手對位</span>
                  {handsInfo.avgSep !== null && <span>聲部平均間隔 {handsInfo.avgSep} 半音・最小 {handsInfo.minSep} 半音</span>}
                  <span>左手音域 {handsInfo.lSpan} 半音・右手音域 {handsInfo.rSpan} 半音</span>
                  {handsInfo.crossings > 0 && <span className="rounded-full bg-rose-100 px-3 py-1 font-medium text-rose-700">偵測到雙手交越 {handsInfo.crossings} 次</span>}
                </div>
              )}
              {fnInfo && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-amber-100 px-3 py-1 font-medium text-amber-700">和聲功能：主 T {fnInfo.counts.T}・下屬 S {fnInfo.counts.S}・屬 D {fnInfo.counts.D}{fnInfo.counts.X > 0 ? `・其他 ${fnInfo.counts.X}` : ""}</span>
                  {fnInfo.cycles > 0 && <span>典型 T–S–D–T 完整進行 {fnInfo.cycles} 次</span>}
                </div>
              )}
              {rhythmCell && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-teal-100 px-3 py-1 font-medium text-teal-700">主要節奏型：{rhythmCell.pattern.map(p => `${p}拍`).join("–")}</span>
                  <span>出現 {rhythmCell.count} 次・覆蓋 {rhythmCell.ratio}%</span>
                </div>
              )}
              {transpo && transpo.semis !== 0 && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-sky-100 px-3 py-1 font-medium text-sky-700">移調建議</span>
                  <span>全曲中心音 {midiToName(Math.round(transpo.center))}，建議{transpo.semis > 0 ? "升" : "降"} {Math.abs(transpo.semis)} 半音移至入門舒適區（可用工具列移調鈕逐半音調整）。</span>
                </div>
              )}
              {dynSugg && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-violet-100 px-3 py-1 font-medium text-violet-700">力度建議</span>
                  {dynSugg.map(d => (
                    <span key={d.phrase} title={`第 ${d.bars[0]}–${d.bars[1]} 小節`}>樂句 {d.phrase}：{d.sugg}</span>
                  ))}
                </div>
              )}
              {chroma && chroma.length > 0 && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-rose-100 px-3 py-1 font-medium text-rose-700">變化音</span>
                  {chroma.map(c => (
                    <span key={c.pc}>{["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"][c.pc]} × {c.count}（調外半音）</span>
                  ))}
                </div>
              )}
              {hotspots.length > 0 && (
                <div className="mt-2 flex flex-wrap items-center gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-rose-100 px-3 py-1 font-medium text-rose-700">練習熱點</span>
                  {hotspots.map(h => (
                    <span key={h.bar} className="inline-flex items-center gap-1.5">
                      <span title="跳進、密度、切分與十六分之加權難度">第 {h.bar} 小節（{h.score} 分）</span>
                      <button onClick={() => { setLoopA(h.firstIdx); setLoopB(h.lastIdx); say(`已將第 ${h.bar} 小節設為 A-B 循環區段，點按試聽即可反覆練習。`); }}
                        className="rounded-full border border-indigo-300 px-2.5 py-0.5 text-indigo-700 hover:bg-indigo-50 transition">設為循環</button>
                    </span>
                  ))}
                </div>
              )}
              {coverage && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-teal-100 px-3 py-1 font-medium text-teal-700">音級覆蓋 {coverage.used}/7</span>
                  {coverage.missing.length > 0 && <span>未使用音級：{coverage.missing.map(d => ["I","ii","iii","IV","V","vi","vii°"][d]).join("、")}</span>}
                  {coverage.missing.length === 0 && <span>調內七音級全數使用</span>}
                </div>
              )}
              {regularity && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-amber-100 px-3 py-1 font-medium text-amber-700">樂句規律性</span>
                  <span>{regularity.regular ? "各樂句等長（規律結構）" : "樂句長度不一（自由結構）"}</span>
                  <span>素材重複度 {regularity.repetition}%</span>
                </div>
              )}
              {singability && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-violet-100 px-3 py-1 font-medium text-violet-700">歌唱性：{singability.label}（{singability.score} 分）</span>
                  <span>音域 {singability.range} 半音・平均音程 {singability.avgIv} 半音</span>
                </div>
              )}
              {hTimeline.some(Boolean) && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4">
                  <p className="mb-1.5 text-xs font-semibold text-slate-500">和聲功能時間軸（琥珀主・天藍下屬・玫紅屬）</p>
                  <svg viewBox={`0 0 ${Math.max(120, hTimeline.length * 34)} 40`} className="w-full" role="img" aria-label="和聲功能時間軸">
                    {hTimeline.map((c, i) => {
                      const fn = c ? (FN_OF[c.rom] || "X") : null;
                      const fill = fn === "T" ? "#fbbf24" : fn === "S" ? "#38bdf8" : fn === "D" ? "#fb7185" : "#e2e8f0";
                      return (
                        <g key={i}>
                          <rect x={i * 34 + 1} y={2} width={30} height={26} rx={4} fill={c ? fill : "#f1f5f9"} stroke="#e2e8f0" />
                          <text x={i * 34 + 16} y={19} textAnchor="middle" fontSize="9" fill={c ? "#312e81" : "#cbd5e1"} fontWeight="600">{c ? c.rom : "–"}</text>
                          <text x={i * 34 + 16} y={37} textAnchor="middle" fontSize="6" fill="#94a3b8">{i + 1}</text>
                        </g>
                      );
                    })}
                  </svg>
                </div>
              )}
              {bDensity.length >= 2 && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4">
                  <p className="mb-1.5 text-xs font-semibold text-slate-500">節奏密度趨勢（每小節音數）</p>
                  <svg viewBox={`0 0 ${Math.max(120, bDensity.length * 16)} 44`} className="w-full" role="img" aria-label="節奏密度趨勢圖">
                    {(() => {
                      const max = Math.max(...bDensity, 1);
                      return bDensity.map((d, i) => {
                        const h = Math.round(d / max * 30);
                        return (
                          <g key={i}>
                            <rect x={i * 16 + 3} y={32 - h} width={10} height={h} rx={2} fill={d === max ? "#6366f1" : "#a5b4fc"} />
                            <text x={i * 16 + 8} y={42} textAnchor="middle" fontSize="6" fill="#94a3b8">{i + 1}</text>
                          </g>
                        );
                      });
                    })()}
                  </svg>
                </div>
              )}
              {motifFam && motifFam.shapeCount >= 2 && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-indigo-100 px-3 py-1 font-medium text-indigo-700">動機發展</span>
                  <span>形狀輪廓「{motifFam.shape.replace(/\+/g, "升").replace(/-/g, "降").replace(/=/g, "平")}」出現 {motifFam.shapeCount} 次（變形含移調與增減）</span>
                  {motifFam.exactCount >= 2 && <span>其中精確重複 {motifFam.exactCount} 次</span>}
                </div>
              )}
              {verticalIv && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-sky-100 px-3 py-1 font-medium text-sky-700">縱向音程</span>
                  <span>協和占比 {verticalIv.consonantRatio}%（{verticalIv.total} 個雙手同時音）</span>
                  <span>主要音程：{verticalIv.top.map(t => `${IV_NAMES[t.iv] ?? `${t.iv} 半音`} × ${t.count}`).join("・")}</span>
                </div>
              )}
              {pitchHist && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-teal-100 px-3 py-1 font-medium text-teal-700">常用音符</span>
                  {pitchHist.map(h => (
                    <span key={h.midi} className={isBlack(h.midi) ? "text-rose-600" : ""}>{midiToName(h.midi)} × {h.count}</span>
                  ))}
                </div>
              )}
              {stability && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-indigo-100 px-3 py-1 font-medium text-indigo-700">調性穩定度 {stability.avg}%</span>
                  <span>{stability.trend}（逐四小節視窗對全曲調性剖面之平均相關度）</span>
                </div>
              )}
              {trajectory && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4">
                  <p className="mb-1.5 text-xs font-semibold text-slate-500">旋律軌跡圖{trajectory.dual ? "（藍右手・綠左手）" : ""}</p>
                  <svg viewBox={`0 0 ${trajectory.W} ${trajectory.H}`} className="w-full" preserveAspectRatio="none" role="img" aria-label="旋律軌跡折線圖">
                    {trajectory.gridlines.map((x, i) => (
                      <line key={i} x1={x} y1={0} x2={x} y2={trajectory.H} stroke="#e2e8f0" strokeWidth={0.4} />
                    ))}
                    {trajectory.dual && <polyline points={trajectory.lines.L} fill="none" stroke="#10b981" strokeWidth={0.7} strokeLinejoin="round" />}
                    <polyline points={trajectory.lines.R} fill="none" stroke="#6366f1" strokeWidth={0.7} strokeLinejoin="round" />
                  </svg>
                </div>
              )}
              {polyRh && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-rose-100 px-3 py-1 font-medium text-rose-700">複節奏傾向</span>
                  <span>雙手每小節音符密度差異達 {polyRh.ratio}%，建議先分手慢練再合手。</span>
                </div>
              )}
              {chromaTrend && (chromaTrend.first > 0 || chromaTrend.second > 0) && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-rose-100 px-3 py-1 font-medium text-rose-700">半音化趨勢</span>
                  <span>前半 {chromaTrend.first}%・後半 {chromaTrend.second}%（調外音占比），{chromaTrend.trend}。</span>
                </div>
              )}
              {tempoSugg && notes.length >= 4 && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-emerald-100 px-3 py-1 font-medium text-emerald-700">建議練習速度</span>
                  <span>由 {tempoSugg.startBpm} BPM 起步（目標 {tempoSugg.targetBpm} BPM 之 {tempoSugg.factor}%），穩定後逐次調升。</span>
                </div>
              )}
              {hrTrend && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-amber-100 px-3 py-1 font-medium text-amber-700">和聲節奏趨勢</span>
                  <span>前半變化 {hrTrend.first} 次・後半 {hrTrend.second} 次，{hrTrend.trend}。</span>
                </div>
              )}
              {leapPos && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-sky-100 px-3 py-1 font-medium text-sky-700">大跳位置</span>
                  <span>逾五半音大跳：主拍 {leapPos.onBeat} 次・非主拍 {leapPos.offBeat} 次{leapPos.offBeat > leapPos.onBeat ? "（大跳多落於弱拍，留意切分感）" : ""}。</span>
                </div>
              )}
              {ending && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-emerald-100 px-3 py-1 font-medium text-emerald-700">結尾確認</span>
                  <span>末音{ending.lastNote ? "落於主音" : "未落於主音"}{ending.lastChordRom ? `・末和弦 ${ending.lastChordRom}${ending.lastChordTonic ? "（主和弦）" : ""}` : ""}。</span>
                </div>
              )}
              {evenness && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-teal-100 px-3 py-1 font-medium text-teal-700">{evenness.label}</span>
                  <span>時值變異係數 {evenness.cv}（越小越規律）</span>
                </div>
              )}
              {dirPref && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-sky-100 px-3 py-1 font-medium text-sky-700">方向偏好</span>
                  <span>{dirPref.label}（上行音程占比 {dirPref.upRatio}%）</span>
                </div>
              )}
              {tempoTerm && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-rose-100 px-3 py-1 font-medium text-rose-700">速度術語：{tempoTerm.term}</span>
                  <span>{tempoTerm.zh}（{tempoTerm.range} BPM）・目前 {bpm} BPM</span>
                </div>
              )}
              {ornaments && ornaments.total > 0 && (
                <div className="mt-2 flex flex-wrap items-center gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-fuchsia-100 px-3 py-1 font-medium text-fuchsia-700">裝飾音辨識</span>
                  <span>震音 {ornaments.trills} 組・迴音 {ornaments.turns} 處・倚音 {ornaments.graces} 個</span>
                  {ornaments.first >= 0 && (
                    <button onClick={() => setSelected(ornaments.first)} className="rounded-full border border-fuchsia-300 px-2.5 py-1 text-fuchsia-700 hover:bg-fuchsia-50 transition">跳至首處</button>
                  )}
                </div>
              )}
              {outerVoices && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-cyan-100 px-3 py-1 font-medium text-cyan-700">和聲外聲部</span>
                  <span>縱向切片 {outerVoices.slices} 個・外聲部平均間隔 {outerVoices.avgGap} 半音</span>
                  <span>平行五度 {outerVoices.par5} 次・平行八度 {outerVoices.par8} 次・反行占比 {Math.round((outerVoices.contrary / (outerVoices.contrary + outerVoices.similar || 1)) * 100)}%</span>
                </div>
              )}
              {cpScore && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-amber-100 px-3 py-1 font-medium text-amber-700">對位評分：{cpScore.score} 分</span>
                    <span>{cpScore.grade}</span>
                  </div>
                  {cpScore.tips.length > 0 && (
                    <ul className="mt-1.5 space-y-0.5">
                      {cpScore.tips.map((t, i) => <li key={i}>• {t}</li>)}
                    </ul>
                  )}
                </div>
              )}
              {motifTx && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-violet-100 px-3 py-1 font-medium text-violet-700">動機變形語法</span>
                  <span>原形 {motifTx.counts["原形"]}・移調 {motifTx.counts["移調"]}・倒影 {motifTx.counts["倒影"]}・逆行 {motifTx.counts["逆行"]}・逆行倒影 {motifTx.counts["逆行倒影"]}</span>
                  <span>增值 {motifTx.aug}・減值 {motifTx.dim}（計 {motifTx.total} 對音窗關係）</span>
                </div>
              )}
              {tension && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4">
                  <p className="mb-1.5 text-xs font-semibold text-slate-500">和聲張力曲線（每小節不協和音程密度，二度・三全音・七度計權）</p>
                  <svg viewBox={`0 0 ${Math.max(60, tension.length * 16)} 44`} className="w-full" role="img" aria-label="和聲張力曲線圖">
                    {(() => {
                      const max = Math.max(...tension, 1);
                      const pts = tension.map((v, i) => `${i * 16 + 8},${36 - (v / max) * 28}`).join(" ");
                      return <polyline points={pts} fill="none" stroke="#e11d48" strokeWidth={1.4} strokeLinejoin="round" strokeLinecap="round" />;
                    })()}
                  </svg>
                </div>
              )}
              {harmonize && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-emerald-100 px-3 py-1 font-medium text-emerald-700">和聲配置建議</span>
                  {harmonize.bars.map((b, i) => (
                    <span key={i} className="rounded-full bg-emerald-50 px-2.5 py-1 text-emerald-800">第 {b.bar} 小節 {b.chord}（{b.roman}）</span>
                  ))}
                  {harmonize.endsTonic && <span className="text-emerald-600">末段以 V–I 收束配置</span>}
                </div>
              )}
              {fnTimeline && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-indigo-100 px-3 py-1 font-medium text-indigo-700">和聲功能時間軸</span>
                    {fnTimeline.seq.map((s, i) => (
                      <span key={i} className={`rounded-full px-2.5 py-1 ${s.fn === "主" ? "bg-emerald-50 text-emerald-800" : s.fn === "屬" ? "bg-rose-50 text-rose-800" : s.fn === "下屬" ? "bg-sky-50 text-sky-800" : "bg-slate-100 text-slate-700"}`}>{s.bar}: {s.roman}（{s.fn}）</span>
                    ))}
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {fnTimeline.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {chromaDepth && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-fuchsia-100 px-3 py-1 font-medium text-fuchsia-700">調外音與離調深度（{chromaDepth.items.length} 音）</span>
                    {chromaDepth.items.slice(0, 12).map((it, i) => (
                      <button key={i} onClick={() => setSelected(it.idx)} className="rounded-full border border-fuchsia-300 px-2.5 py-1 text-fuchsia-700 hover:bg-fuchsia-50 transition"
                        title={it.kind}>第 {it.idx + 1} 音 {it.name}</button>
                    ))}
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {chromaDepth.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {structPlan && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-teal-100 px-3 py-1 font-medium text-teal-700">起承轉合結構判定</span>
                    {structPlan.groups.map((g, i) => (
                      <span key={i} className="rounded-full bg-teal-50 px-2.5 py-1 text-teal-800">{g.label}（第 {g.from}–{g.to} 小節，跨度 {g.range} 半音）</span>
                    ))}
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {structPlan.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {voicing && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-cyan-100 px-3 py-1 font-medium text-cyan-700">和弦轉位與品質分布（{voicing.total} 和絃）</span>
                    {Object.entries(voicing.inv).filter(([, v]) => v > 0).map(([k, v]) => (
                      <span key={k} className="rounded-full bg-cyan-50 px-2.5 py-1 text-cyan-800">{k} {v}</span>
                    ))}
                    {Object.entries(voicing.qual).sort((a, b) => b[1] - a[1]).map(([k, v]) => (
                      <span key={k} className="rounded-full bg-slate-100 px-2.5 py-1 text-slate-700">{k} {v}</span>
                    ))}
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {voicing.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {pedal && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-lime-100 px-3 py-1 font-medium text-lime-700">踏板提示</span>
                    <span>和聲邊界約 {pedal.changes} 次・半音經過段 {pedal.runs} 段</span>
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {pedal.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {kMood && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-indigo-100 px-3 py-1 font-medium text-indigo-700">調性色彩：{keyInfo.full}・{kMood.word}</span>
                  <span>情緒傾向：{kMood.mood}</span>
                </div>
              )}
              {dynSug && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-sky-100 px-3 py-1 font-medium text-sky-700">動態力度建議</span>
                    {dynSug.map((s, i) => (
                      <button key={i} onClick={() => setSelected(s.at)} className="rounded-full border border-sky-300 px-2.5 py-1 text-sky-700 hover:bg-sky-50 transition" title={s.reason}>第 {s.at + 1} 音・{s.text}</button>
                    ))}
                    <button onClick={applyDynSuggest} className="rounded-full bg-sky-600 px-3 py-1 font-medium text-white shadow hover:bg-sky-700 transition">一鍵套用力度</button>
                  </div>
                  <p className="mt-1.5 text-slate-500">{dynSug.map(s => s.reason).join("；")}。套用後記號繪於五線譜上方，可逐個點選調整。</p>
                </div>
              )}
              {texture && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-teal-100 px-3 py-1 font-medium text-teal-700">聲部編織：{texture.texture}</span>
                    <span>縱向發聲時刻占比 {texture.verticalRatio}%</span>
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {texture.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {pSegs && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-orange-100 px-3 py-1 font-medium text-orange-700">練習分段策略</span>
                    {pSegs.segments.map((s, i) => (
                      <span key={i} className="inline-flex items-center gap-1.5">
                        <button onClick={() => setSelected(s.firstIdx)} className="rounded-full border border-orange-300 px-2.5 py-1 text-orange-700 hover:bg-orange-50 transition" title={`${s.count} 音・大跳 ${s.leaps} 次・難度 ${s.difficulty}`}>{s.label}（{s.range}）</button>
                        <button onClick={() => { setLoopA(s.firstIdx); setLoopB(s.lastIdx); say(`已將${s.label}（${s.range}）設為 A-B 循環區段。`); }}
                          className="rounded-full border border-indigo-300 px-2.5 py-1 text-indigo-700 hover:bg-indigo-50 transition">設為循環</button>
                      </span>
                    ))}
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {pSegs.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {handPos && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-emerald-100 px-3 py-1 font-medium text-emerald-700">手位安排建議（{handPos.shifts} 次轉換）</span>
                    {handPos.blocks.map((b, i) => (
                      <button key={i} onClick={() => setSelected(b.from)} className="rounded-full border border-emerald-300 px-2.5 py-1 text-emerald-700 hover:bg-emerald-50 transition"
                        title={`第 ${b.from + 1}–${b.to + 1} 音・跨度 ${b.hi - b.lo} 半音・${b.count} 音`}>手位 {i + 1}（第 {b.from + 1}–{b.to + 1} 音）</button>
                    ))}
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {handPos.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {hBal && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-amber-100 px-3 py-1 font-medium text-amber-700">雙手力度平衡建議</span>
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {hBal.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {tpTargets && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-rose-100 px-3 py-1 font-medium text-rose-700">調性轉換練習</span>
                    {tpTargets.map((t, i) => (
                      <button key={i} onClick={() => { transpose(t.steps); say(`已移調至 ${t.name}（${t.steps > 0 ? "+" : ""}${t.steps} 半音），調性轉換練習開始，Ctrl+Z 可復原。`); }}
                        className="rounded-full border border-rose-300 px-2.5 py-1 text-rose-700 hover:bg-rose-50 transition"
                        title={`移調 ${t.steps} 半音至 ${t.name}`}>{t.label}：{t.name}</button>
                    ))}
                  </div>
                  <p className="mt-1.5 text-slate-500">移調視奏可強化鍵盤熟悉度與調性色彩感知；先於原調練穩，再依序轉換，結束以 Ctrl+Z 逐步復原。</p>
                </div>
              )}
              {sightRd && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-violet-100 px-3 py-1 font-medium text-violet-700">視奏難度：第 {sightRd.level} 級（{sightRd.band}）</span>
                  {sightRd.aspects.map((a, i) => (
                    <span key={i} className="rounded-full bg-violet-50 px-2.5 py-1 text-violet-800">{a.label} {a.sub}／8（{a.note}）</span>
                  ))}
                </div>
              )}
              {notes.length > 0 && (
                <div className="mt-2 flex flex-wrap items-center gap-2 rounded-xl border border-slate-200 bg-white p-3 text-xs text-slate-600">
                  <span className="font-semibold text-slate-500">聽寫難度分級</span>
                  {["初級", "中級", "高級"].map((name, li) => (
                    <button key={name} onClick={() => { setEarLevel(li + 1); say(`聽寫難度切換為${name}。`); }}
                      className={`rounded-full px-3 py-1 font-medium transition ${earLevel === li + 1 ? "bg-fuchsia-600 text-white shadow" : "border border-slate-300 text-slate-600 hover:bg-slate-50"}`}>{name}</button>
                  ))}
                  <span className="text-slate-400">
                    {earLevel === 1 ? "和弦僅 I・IV・V、旋律級進、節奏型簡單、音程與拍號四選" : earLevel === 2 ? "調內六和弦、旋律二級進退、八種節奏型、六式音程" : "含減三和絃 vii°、旋律三級進退、九式音程含小音程與大七度"}
                  </span>
                </div>
              )}
              {notes.length > 0 && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-fuchsia-100 px-3 py-1 font-medium text-fuchsia-700">和聲聽寫訓練</span>
                    <button onClick={nextDict} className="rounded-full bg-fuchsia-600 px-3 py-1 font-medium text-white shadow hover:bg-fuchsia-700 transition">{dict ? "下一題" : "開始聽寫"}</button>
                    {dict && <button onClick={replayDict} className="rounded-full border border-fuchsia-300 px-2.5 py-1 text-fuchsia-700 hover:bg-fuchsia-50 transition">重播和弦</button>}
                    {dict && dict.asked > 0 && <span>已答 {dict.asked} 題・答對 {dict.hits} 題</span>}
                  </div>
                  {dict && (
                    <div className="mt-1.5 flex flex-wrap gap-2">
                      {dict.options.map(o => (
                        <button key={o} onClick={() => answerDict(o)} disabled={!!dict.answered}
                          className={`rounded-full px-3 py-1 font-medium transition ${
                            dict.answered
                              ? o === dict.roman ? "bg-emerald-600 text-white"
                                : o === dict.answered ? "bg-rose-500 text-white" : "border border-slate-200 text-slate-400"
                              : "border border-fuchsia-300 text-fuchsia-700 hover:bg-fuchsia-50"}`}>{o}</button>
                      ))}
                      {dict.answered && <span className="self-center text-slate-500">{dict.answered === dict.roman ? "答對了" : `正解：${dict.roman}`}，點「下一題」繼續。</span>}
                    </div>
                  )}
                  <p className="mt-1.5 text-slate-500">依偵測調性隨機播放調內三和絃，訓練和聲級數聽辨；作答後顯示正解與計分。</p>
                </div>
              )}
              {notes.length > 0 && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-sky-100 px-3 py-1 font-medium text-sky-700">旋律聽寫訓練</span>
                    <button onClick={nextMel} className="rounded-full bg-sky-600 px-3 py-1 font-medium text-white shadow hover:bg-sky-700 transition">{melQuiz ? "下一題" : "開始聽寫"}</button>
                    {melQuiz && <button onClick={replayMel} className="rounded-full border border-sky-300 px-2.5 py-1 text-sky-700 hover:bg-sky-50 transition">重播旋律</button>}
                    {melQuiz && melQuiz.asked > 0 && <span>已答 {melQuiz.asked} 題・答對 {melQuiz.hits} 題</span>}
                  </div>
                  {melQuiz && (
                    <div className="mt-1.5 flex flex-wrap gap-2">
                      {melQuiz.options.map(o => (
                        <button key={o} onClick={() => answerMel(o)} disabled={!!melQuiz.answered}
                          className={`rounded-full px-3 py-1 font-medium transition ${
                            melQuiz.answered
                              ? o === melQuiz.label ? "bg-emerald-600 text-white"
                                : o === melQuiz.answered ? "bg-rose-500 text-white" : "border border-slate-200 text-slate-400"
                              : "border border-sky-300 text-sky-700 hover:bg-sky-50"}`}>{o}</button>
                      ))}
                      {melQuiz.answered && <span className="self-center text-slate-500">{melQuiz.answered === melQuiz.label ? "答對了" : `正解：${melQuiz.label}`}，點「下一題」繼續。</span>}
                    </div>
                  )}
                  <p className="mt-1.5 text-slate-500">依偵測調性隨機播放四音級進旋律，訓練音程走向聽辨（級距以調內音級計）。</p>
                </div>
              )}
              {notes.length > 0 && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-emerald-100 px-3 py-1 font-medium text-emerald-700">終止式聽辨訓練</span>
                    <button onClick={nextCad} className="rounded-full bg-emerald-600 px-3 py-1 font-medium text-white shadow hover:bg-emerald-700 transition">{cadQuiz ? "下一題" : "開始聽辨"}</button>
                    {cadQuiz && <button onClick={replayCad} className="rounded-full border border-emerald-300 px-2.5 py-1 text-emerald-700 hover:bg-emerald-50 transition">重播進行</button>}
                    {cadQuiz && cadQuiz.asked > 0 && <span>已答 {cadQuiz.asked} 題・答對 {cadQuiz.hits} 題</span>}
                  </div>
                  {cadQuiz && (
                    <div className="mt-1.5 flex flex-wrap gap-2">
                      {cadQuiz.options.map(o => (
                        <button key={o} onClick={() => answerCad(o)} disabled={!!cadQuiz.answered}
                          className={`rounded-full px-3 py-1 font-medium transition ${
                            cadQuiz.answered
                              ? o === cadQuiz.answer ? "bg-emerald-600 text-white"
                                : o === cadQuiz.answered ? "bg-rose-500 text-white" : "border border-slate-200 text-slate-400"
                              : "border border-emerald-300 text-emerald-700 hover:bg-emerald-50"}`}>{o}</button>
                      ))}
                      {cadQuiz.answered && <span className="self-center text-slate-500">{cadQuiz.answered === cadQuiz.answer ? "答對了" : `正解：${cadQuiz.answer}`}，點「下一題」繼續。</span>}
                    </div>
                  )}
                  <p className="mt-1.5 text-slate-500">隨機播放兩和弦終止式進行（正格、教會、半終止、假終止），訓練和聲終止聽辨。</p>
                </div>
              )}
              {notes.length > 0 && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-amber-100 px-3 py-1 font-medium text-amber-700">節奏聽寫訓練</span>
                    <button onClick={nextRhy} className="rounded-full bg-amber-600 px-3 py-1 font-medium text-white shadow hover:bg-amber-700 transition">{rhyQuiz ? "下一題" : "開始聽寫"}</button>
                    {rhyQuiz && <button onClick={replayRhy} className="rounded-full border border-amber-300 px-2.5 py-1 text-amber-700 hover:bg-amber-50 transition">重播節奏</button>}
                    {rhyQuiz && rhyQuiz.asked > 0 && <span>已答 {rhyQuiz.asked} 題・答對 {rhyQuiz.hits} 題</span>}
                  </div>
                  {rhyQuiz && (
                    <div className="mt-1.5 flex flex-wrap gap-2">
                      {rhyQuiz.options.map(o => (
                        <button key={o} onClick={() => answerRhy(o)} disabled={!!rhyQuiz.answered}
                          className={`rounded-full px-3 py-1 font-medium transition ${
                            rhyQuiz.answered
                              ? o === rhyQuiz.answer ? "bg-emerald-600 text-white"
                                : o === rhyQuiz.answered ? "bg-rose-500 text-white" : "border border-slate-200 text-slate-400"
                              : "border border-amber-300 text-amber-700 hover:bg-amber-50"}`}>{o}</button>
                      ))}
                      {rhyQuiz.answered && <span className="self-center text-slate-500">{rhyQuiz.answered === rhyQuiz.answer ? "答對了" : `正解：${rhyQuiz.answer}`}，點「下一題」繼續。</span>}
                    </div>
                  )}
                  <p className="mt-1.5 text-slate-500">隨機播放一小節節奏型態（八種型態池），四選一作答計分（單位為拍）。</p>
                </div>
              )}
              {notes.length > 0 && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-teal-100 px-3 py-1 font-medium text-teal-700">音程聽辨訓練</span>
                    <button onClick={nextInt} className="rounded-full bg-teal-600 px-3 py-1 font-medium text-white shadow hover:bg-teal-700 transition">{intQuiz ? "下一題" : "開始聽辨"}</button>
                    {intQuiz && <button onClick={replayInt} className="rounded-full border border-teal-300 px-2.5 py-1 text-teal-700 hover:bg-teal-50 transition">重播音程</button>}
                    {intQuiz && intQuiz.asked > 0 && <span>已答 {intQuiz.asked} 題・答對 {intQuiz.hits} 題</span>}
                  </div>
                  {intQuiz && (
                    <div className="mt-1.5 flex flex-wrap gap-2">
                      {intQuiz.options.map(o => (
                        <button key={o} onClick={() => answerInt(o)} disabled={!!intQuiz.answered}
                          className={`rounded-full px-3 py-1 font-medium transition ${
                            intQuiz.answered
                              ? o === intQuiz.answer ? "bg-emerald-600 text-white"
                                : o === intQuiz.answered ? "bg-rose-500 text-white" : "border border-slate-200 text-slate-400"
                              : "border border-teal-300 text-teal-700 hover:bg-teal-50"}`}>{o}</button>
                      ))}
                      {intQuiz.answered && <span className="self-center text-slate-500">{intQuiz.answered === intQuiz.answer ? "答對了" : `正解：${intQuiz.answer}`}，點「下一題」繼續。</span>}
                    </div>
                  )}
                  <p className="mt-1.5 text-slate-500">隨機播放兩音（大二、大三、完全四、完全五、大六、完全八度），訓練旋律音程聽辨。</p>
                </div>
              )}
              {notes.length > 0 && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-indigo-100 px-3 py-1 font-medium text-indigo-700">音階視奏訓練</span>
                    <button onClick={nextScale} className="rounded-full bg-indigo-600 px-3 py-1 font-medium text-white shadow hover:bg-indigo-700 transition">{scaleQuiz ? "下一題" : "開始聽辨"}</button>
                    {scaleQuiz && <button onClick={replayScale} className="rounded-full border border-indigo-300 px-2.5 py-1 text-indigo-700 hover:bg-indigo-50 transition">重播音階</button>}
                    {scaleQuiz && scaleQuiz.asked > 0 && <span>已答 {scaleQuiz.asked} 題・答對 {scaleQuiz.hits} 題</span>}
                    {scaleQuiz && scaleQuiz.answered && <button onClick={loadScaleToStudio} className="rounded-full bg-violet-600 px-3 py-1 font-medium text-white shadow hover:bg-violet-700 transition">載入音階練習視奏</button>}
                  </div>
                  {scaleQuiz && (
                    <div className="mt-1.5 flex flex-wrap gap-2">
                      {scaleQuiz.options.map(o => (
                        <button key={o} onClick={() => answerScale(o)} disabled={!!scaleQuiz.answered}
                          className={`rounded-full px-3 py-1 font-medium transition ${
                            scaleQuiz.answered
                              ? o === scaleQuiz.answer ? "bg-emerald-600 text-white"
                                : o === scaleQuiz.answered ? "bg-rose-500 text-white" : "border border-slate-200 text-slate-400"
                              : "border border-indigo-300 text-indigo-700 hover:bg-indigo-50"}`}>{o}</button>
                      ))}
                      {scaleQuiz.answered && <span className="self-center text-slate-500">{scaleQuiz.answered === scaleQuiz.answer ? "答對了" : `正解：${scaleQuiz.answer}`}，可載入編輯區練習。</span>}
                    </div>
                  )}
                  <p className="mt-1.5 text-slate-500">隨機調上行播放五種音階（大調、自然小、和聲小、五聲、藍調），答後可載入編輯區練習視奏與跟彈。</p>
                </div>
              )}
              {notes.length > 0 && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-cyan-100 px-3 py-1 font-medium text-cyan-700">調式聽寫訓練</span>
                    <button onClick={nextMode} className="rounded-full bg-cyan-600 px-3 py-1 font-medium text-white shadow hover:bg-cyan-700 transition">{modeQuiz ? "下一題" : "開始聽寫"}</button>
                    {modeQuiz && <button onClick={replayMode} className="rounded-full border border-cyan-300 px-2.5 py-1 text-cyan-700 hover:bg-cyan-50 transition">重播短句</button>}
                    {modeQuiz && modeQuiz.asked > 0 && <span>已答 {modeQuiz.asked} 題・答對 {modeQuiz.hits} 題</span>}
                  </div>
                  {modeQuiz && (
                    <div className="mt-1.5 flex flex-wrap gap-2">
                      {modeQuiz.options.map(o => (
                        <button key={o} onClick={() => answerMode(o)} disabled={!!modeQuiz.answered}
                          className={`rounded-full px-3 py-1 font-medium transition ${
                            modeQuiz.answered
                              ? o === modeQuiz.answer ? "bg-emerald-600 text-white"
                                : o === modeQuiz.answered ? "bg-rose-500 text-white" : "border border-slate-200 text-slate-400"
                              : "border border-cyan-300 text-cyan-700 hover:bg-cyan-50"}`}>{o}</button>
                      ))}
                      {modeQuiz.answered && <span className="self-center text-slate-500">{modeQuiz.answered === modeQuiz.answer ? "答對了" : `正解：${modeQuiz.answer}`}，點「下一題」繼續。</span>}
                    </div>
                  )}
                  <p className="mt-1.5 text-slate-500">同主音播放隨機教會調式六音短句（多利安、弗里吉安、利迪安、米索利迪安、伊奧利安、洛克里安），訓練調式色彩聽辨。</p>
                </div>
              )}
              {notes.length > 0 && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-violet-100 px-3 py-1 font-medium text-violet-700">和弦轉位聽辨</span>
                    <button onClick={nextInv} className="rounded-full bg-violet-600 px-3 py-1 font-medium text-white shadow hover:bg-violet-700 transition">{invQuiz ? "下一題" : "開始聽辨"}</button>
                    {invQuiz && <button onClick={replayInv} className="rounded-full border border-violet-300 px-2.5 py-1 text-violet-700 hover:bg-violet-50 transition">重播和弦</button>}
                    {invQuiz && invQuiz.asked > 0 && <span>已答 {invQuiz.asked} 題・答對 {invQuiz.hits} 題</span>}
                  </div>
                  {invQuiz && (
                    <div className="mt-1.5 flex flex-wrap gap-2">
                      {invQuiz.options.map(o => (
                        <button key={o} onClick={() => answerInv(o)} disabled={!!invQuiz.answered}
                          className={`rounded-full px-3 py-1 font-medium transition ${
                            invQuiz.answered
                              ? o === invQuiz.answer ? "bg-emerald-600 text-white"
                                : o === invQuiz.answered ? "bg-rose-500 text-white" : "border border-slate-200 text-slate-400"
                              : "border border-violet-300 text-violet-700 hover:bg-violet-50"}`}>{o}</button>
                      ))}
                      {invQuiz.answered && <span className="self-center text-slate-500">{invQuiz.answered === invQuiz.answer ? "答對了" : `正解：${invQuiz.answer}`}，點「下一題」繼續。</span>}
                    </div>
                  )}
                  <p className="mt-1.5 text-slate-500">隨機調大三和絃以根音位置、第一轉位（六和弦）或第二轉位（四六和弦）播放，訓練低音聲部與和絃結構聽辨。</p>
                </div>
              )}
              {notes.length > 0 && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-orange-100 px-3 py-1 font-medium text-orange-700">拍子聽寫</span>
                    <button onClick={nextMeter} className="rounded-full bg-orange-600 px-3 py-1 font-medium text-white shadow hover:bg-orange-700 transition">{meterQuiz ? "下一題" : "開始聽寫"}</button>
                    {meterQuiz && <button onClick={replayMeter} className="rounded-full border border-orange-300 px-2.5 py-1 text-orange-700 hover:bg-orange-50 transition">重播型態</button>}
                    {meterQuiz && meterQuiz.asked > 0 && <span>已答 {meterQuiz.asked} 題・答對 {meterQuiz.hits} 題</span>}
                  </div>
                  {meterQuiz && (
                    <div className="mt-1.5 flex flex-wrap gap-2">
                      {meterQuiz.options.map(o => (
                        <button key={o} onClick={() => answerMeter(o)} disabled={!!meterQuiz.answered}
                          className={`rounded-full px-3 py-1 font-medium transition ${
                            meterQuiz.answered
                              ? o === meterQuiz.answer ? "bg-emerald-600 text-white"
                                : o === meterQuiz.answered ? "bg-rose-500 text-white" : "border border-slate-200 text-slate-400"
                              : "border border-orange-300 text-orange-700 hover:bg-orange-50"}`}>{o}</button>
                      ))}
                      {meterQuiz.answered && <span className="self-center text-slate-500">{meterQuiz.answered === meterQuiz.answer ? "答對了" : `正解：${meterQuiz.answer}`}，點「下一題」繼續。</span>}
                    </div>
                  )}
                  <p className="mt-1.5 text-slate-500">播放一小節強弱拍型態（強拍高音、弱拍低音），辨別 4/4、3/4 與 6/8 拍號之拍感差異。</p>
                </div>
              )}
              {notes.length > 0 && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-fuchsia-100 px-3 py-1 font-medium text-fuchsia-700">和弦品質聽辨</span>
                    <button onClick={nextChq} className="rounded-full bg-fuchsia-600 px-3 py-1 font-medium text-white shadow hover:bg-fuchsia-700 transition">{chqQuiz ? "下一題" : "開始聽辨"}</button>
                    {chqQuiz && <button onClick={replayChq} className="rounded-full border border-fuchsia-300 px-2.5 py-1 text-fuchsia-700 hover:bg-fuchsia-50 transition">重播和弦</button>}
                    {chqQuiz && chqQuiz.asked > 0 && <span>已答 {chqQuiz.asked} 題・答對 {chqQuiz.hits} 題</span>}
                  </div>
                  {chqQuiz && (
                    <div className="mt-1.5 flex flex-wrap gap-2">
                      {chqQuiz.options.map(o => (
                        <button key={o} onClick={() => answerChq(o)} disabled={!!chqQuiz.answered}
                          className={`rounded-full px-3 py-1 font-medium transition ${
                            chqQuiz.answered
                              ? o === chqQuiz.answer ? "bg-emerald-600 text-white"
                                : o === chqQuiz.answered ? "bg-rose-500 text-white" : "border border-slate-200 text-slate-400"
                              : "border border-fuchsia-300 text-fuchsia-700 hover:bg-fuchsia-50"}`}>{o}</button>
                      ))}
                      {chqQuiz.answered && <span className="self-center text-slate-500">{chqQuiz.answered === chqQuiz.answer ? "答對了" : `正解：${chqQuiz.answer}`}，點「下一題」繼續。</span>}
                    </div>
                  )}
                  <p className="mt-1.5 text-slate-500">隨機根音播放三和絃，辨別大三、小三、減三與增三品質；初級限大小二選，高級四式全開，成績計入儀表板聽力訓練報告。</p>
                </div>
              )}
              {notes.length > 0 && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-emerald-100 px-3 py-1 font-medium text-emerald-700">和弦進行聽辨</span>
                    <button onClick={nextProg} className="rounded-full bg-emerald-600 px-3 py-1 font-medium text-white shadow hover:bg-emerald-700 transition">{progQuiz ? "下一題" : "開始聽辨"}</button>
                    {progQuiz && <button onClick={replayProg} className="rounded-full border border-emerald-300 px-2.5 py-1 text-emerald-700 hover:bg-emerald-50 transition">重播進行</button>}
                    {progQuiz && progQuiz.asked > 0 && <span>已答 {progQuiz.asked} 題・答對 {progQuiz.hits} 題</span>}
                  </div>
                  {progQuiz && (
                    <div className="mt-1.5 flex flex-wrap gap-2">
                      {progQuiz.options.map(o => (
                        <button key={o} onClick={() => answerProg(o)} disabled={!!progQuiz.answered}
                          className={`rounded-full px-3 py-1 font-medium transition ${
                            progQuiz.answered
                              ? o === progQuiz.answer ? "bg-emerald-600 text-white"
                                : o === progQuiz.answered ? "bg-rose-500 text-white" : "border border-slate-200 text-slate-400"
                              : "border border-emerald-300 text-emerald-700 hover:bg-emerald-50"}`}>{o}</button>
                      ))}
                      {progQuiz.answered && <span className="self-center text-slate-500">{progQuiz.answered === progQuiz.answer ? "答對了" : `正解：${progQuiz.answer}`}，點「下一題」繼續。</span>}
                    </div>
                  )}
                  <p className="mt-1.5 text-slate-500">依偵測調性播放三至四和弦進行（I–IV–V–I、I–V–vi–IV、ii–V–I、I–vi–IV–V），辨別進行模式；初級二選，高級四選，成績計入儀表板聽力訓練報告。</p>
                </div>
              )}
              {notes.length > 0 && (
                <div className="mt-2 rounded-xl border-2 border-dashed border-slate-300 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-slate-800 px-3 py-1 font-medium text-white">綜合模擬測驗</span>
                    {exam && !exam.done && <span className="font-semibold text-slate-700">第 {exam.idx + 1}／{exam.total} 題・{exam.q.type}</span>}
                    {exam && !exam.done && <span>目前得分 {exam.score}</span>}
                    <button onClick={() => startExamQ(false)} className="rounded-full bg-slate-800 px-3 py-1 font-medium text-white shadow hover:bg-slate-700 transition">{exam ? "重新開始" : "開始測驗（十題）"}</button>
                    {exam && !exam.done && <button onClick={replayExam} className="rounded-full border border-slate-300 px-2.5 py-1 text-slate-700 hover:bg-slate-100 transition">重播本題</button>}
                    {exam && !exam.done && exam.answered && !exam.done && exam.idx + 1 < exam.total && (
                      <button onClick={() => startExamQ(true)} className="rounded-full bg-slate-700 px-3 py-1 font-medium text-white shadow hover:bg-slate-800 transition">下一題</button>
                    )}
                    <button onClick={() => { setChallenge(c => !c); say(challenge ? "已關閉計時挑戰。" : "已開啟計時挑戰：六十秒內完成十題。"); }}
                      className={`rounded-full px-3 py-1 font-medium transition ${challenge ? "bg-rose-600 text-white shadow hover:bg-rose-700" : "border border-rose-300 text-rose-700 hover:bg-rose-50"}`}>{challenge ? "計時挑戰：開" : "計時挑戰：關"}</button>
                    {challenge && exam && !exam.done && <span className={timeLeft <= 10 ? "font-semibold text-rose-600" : ""}>剩餘 {timeLeft} 秒</span>}
                  </div>
                  {exam && !exam.done && (
                    <div className="mt-1.5 flex flex-wrap gap-2">
                      {exam.q.options.map(o => (
                        <button key={o} onClick={() => answerExam(o)} disabled={!!exam.answered}
                          className={`rounded-full px-3 py-1 font-medium transition ${
                            exam.answered
                              ? o === exam.q.answer ? "bg-emerald-600 text-white"
                                : o === exam.answered ? "bg-rose-500 text-white" : "border border-slate-200 text-slate-400"
                              : "border border-slate-300 text-slate-700 hover:bg-slate-100"}`}>{o}</button>
                      ))}
                      {exam.answered && <span className="self-center text-slate-500">正解：{exam.q.answer}</span>}
                    </div>
                  )}
                  {exam && exam.done && (
                    <div className="mt-2">
                      <p className="mb-1 font-semibold text-slate-700">測驗完成：{exam.score}／{exam.total} 題答對（{Math.round(exam.score / exam.total * 100)}%）{exam.timeUp ? "・時間到結束" : ""}</p>
                      <div className="flex flex-wrap gap-2">
                        {exam.log.map((x, i) => (
                          <span key={i} className={`rounded-full px-2.5 py-1 ${x.ok ? "bg-emerald-100 text-emerald-700" : "bg-rose-100 text-rose-700"}`}>{x.type}{x.ok ? "✓" : "✗"}</span>
                        ))}
                      </div>
                      <p className="mt-1.5 text-slate-500">成績已計入聽力訓練報告；可點「重新開始」再測一回。</p>
                    </div>
                  )}
                  <p className="mt-1.5 text-slate-500">十一式聽力訓練隨機抽題，每回十題模擬測驗，作答後逐題揭示正解，回合成績回報至儀表板。</p>
                </div>
              )}
              {figures && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-emerald-100 px-3 py-1 font-medium text-emerald-700">音型偵測（琶音與跑動）</span>
                    <span>琶音 {figures.arps} 段・音階跑動 {figures.runs} 段</span>
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {figures.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {exprTerms && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-rose-100 px-3 py-1 font-medium text-rose-700">表情術語建議</span>
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {exprTerms.map((t, i) => <li key={i} className="italic text-rose-800">• {t}</li>)}
                  </ul>
                </div>
              )}
              {phraseInfo && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4">
                  <p className="mb-1.5 text-xs font-semibold text-slate-500">樂句弧線建議（休止或長音切分，弧線示意連句範圍）</p>
                  <svg viewBox="0 0 600 64" className="w-full" role="img" aria-label={`樂句弧線示意圖，共 ${phraseInfo.segs.length} 個樂句`}>
                    <line x1="0" y1="48" x2="600" y2="48" stroke="#e2e8f0" strokeWidth="2" />
                    {phraseInfo.segs.map((p, i) => {
                      const x1 = p.x1 * 600;
                      const x2 = p.x2 * 600;
                      const mid = (x1 + x2) / 2;
                      return (
                        <g key={i}>
                          <path d={`M ${x1} 48 Q ${mid} ${48 - Math.max(18, Math.min(30, (x2 - x1) / 4))} ${x2} 48`} fill="none" stroke="#0f766e" strokeWidth="2" />
                          <text x={mid} y="12" textAnchor="middle" fontSize="10" fill="#0f766e">{`樂句 ${i + 1}`}</text>
                        </g>
                      );
                    })}
                  </svg>
                  <ul className="mt-1.5 space-y-0.5 text-xs text-slate-600">
                    {phraseInfo.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {artic && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-teal-100 px-3 py-1 font-medium text-teal-700">斷奏連奏建議</span>
                    <span>分離比例 {Math.round(artic.ratio * 100)}%</span>
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {artic.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {mStats && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4">
                  <div className="mb-1.5 flex flex-wrap items-center gap-2">
                    <p className="text-xs font-semibold text-slate-500">主題發展密度統計（動機覆蓋率 {Math.round(mStats.coverage * 100)}%）</p>
                    {mStats.rows.map((r, i) => (
                      <span key={i} className="rounded-full bg-teal-100 px-2.5 py-0.5 text-xs font-medium text-teal-700">{r.label}</span>
                    ))}
                  </div>
                  <svg viewBox={`0 0 ${Math.max(60, mStats.bars * 16)} 36`} className="w-full" role="img" aria-label="主題發展密度分布圖">
                    {(() => {
                      const peak = Math.max(...mStats.barHit, 1);
                      return mStats.barHit.map((h, i) => {
                        const bh = (h / peak) * 26;
                        return <rect key={i} x={i * 16 + 3} y={30 - bh} width={10} height={bh} rx={1.5} fill={h > 0 ? "#0f766e" : "#e2e8f0"} />;
                      });
                    })()}
                  </svg>
                  <ul className="mt-1.5 space-y-0.5 text-xs text-slate-600">
                    {mStats.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {selfSim && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4">
                  <p className="mb-1.5 text-xs font-semibold text-slate-500">全曲相似度自比對（逐小節音程指紋，色深即相似）</p>
                  <div className="flex flex-wrap items-start gap-4">
                    <svg viewBox={`0 0 ${selfSim.N * 12} ${selfSim.N * 12}`} className="h-40 w-40 shrink-0" role="img" aria-label="全曲自相似矩陣熱點圖">
                      {selfSim.M.map((row, i) => row.map((s, j) => (
                        <rect key={`${i}-${j}`} x={j * 12} y={i * 12} width={11} height={11} rx={1}
                          fill={i === j ? "#0f766e" : s >= 0.6 ? "#14b8a6" : s >= 0.4 ? "#5eead4" : s >= 0.2 ? "#99f6e4" : "#f1f5f9"} />
                      )))}
                    </svg>
                    <ul className="min-w-0 flex-1 space-y-0.5 text-xs text-slate-600">
                      {selfSim.tips.map((t, i) => <li key={i}>• {t}</li>)}
                    </ul>
                  </div>
                </div>
              )}
              {nct && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-rose-100 px-3 py-1 font-medium text-rose-700">和聲外音辨識</span>
                    {nct.res.pass.length > 0 && <span className="rounded-full bg-rose-50 px-2.5 py-1">經過音 {nct.res.pass.length}</span>}
                    {nct.res.appog.length > 0 && <span className="rounded-full bg-rose-50 px-2.5 py-1">倚音 {nct.res.appog.length}</span>}
                    {nct.res.anticip.length > 0 && <span className="rounded-full bg-rose-50 px-2.5 py-1">先現音 {nct.res.anticip.length}</span>}
                    {nct.res.other.length > 0 && <span className="rounded-full bg-slate-100 px-2.5 py-1">其他 {nct.res.other.length}</span>}
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {nct.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {mood && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4">
                  <p className="mb-1.5 text-xs font-semibold text-slate-500">樂曲情緒地圖（依音域、密度與調式逐小節分類）</p>
                  <svg viewBox={`0 0 ${Math.max(60, mood.rows.length * 40)} 22`} className="w-full" role="img" aria-label="樂曲情緒地圖時間軸">
                    {mood.rows.map((r, i) => (
                      <g key={i}>
                        <rect x={i * 40} y="4" width="36" height="14" rx="3" fill={r.color} />
                        <text x={i * 40 + 18} y="14" textAnchor="middle" fontSize="9" fill="#ffffff">{r.label}</text>
                      </g>
                    ))}
                  </svg>
                  <ul className="mt-1.5 space-y-0.5 text-xs text-slate-600">
                    {mood.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {mirror && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-cyan-100 px-3 py-1 font-medium text-cyan-700">旋律鏡像對稱</span>
                    <span>對稱度 {Math.round(mirror.sym * 100)}%</span>
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {mirror.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {endings && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-amber-100 px-3 py-1 font-medium text-amber-700">樂句收束音級</span>
                    {endings.entries.map(([k, v]) => (
                      <span key={k} className="rounded-full bg-amber-50 px-2.5 py-1">{k}×{v}</span>
                    ))}
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {endings.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {accents && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-orange-100 px-3 py-1 font-medium text-orange-700">強弱拍重音建議</span>
                    <span>拍點音 {Math.round(accents.onRatio * 100)}%・拍外音 {Math.round(accents.offRatio * 100)}%</span>
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {accents.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {rubato && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-rose-100 px-3 py-1 font-medium text-rose-700">彈性速度詮釋建議</span>
                    {rubato.points.map((p, i) => (
                      <span key={i} className="rounded-full bg-rose-50 px-2.5 py-1">{p.where}：{p.advice}</span>
                    ))}
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {rubato.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {skeleton && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-sky-100 px-3 py-1 font-medium text-sky-700">旋律骨幹音</span>
                    {skeleton.names.slice(0, 12).map((nm, i) => (
                      <span key={i} className="rounded-full bg-sky-50 px-2.5 py-1 font-medium">{nm}</span>
                    ))}
                    {skeleton.names.length > 12 && <span>…共 {skeleton.names.length} 個</span>}
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {skeleton.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {lint && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className={`rounded-full px-3 py-1 font-medium ${lint.warn.length ? "bg-rose-100 text-rose-700" : "bg-emerald-100 text-emerald-700"}`}>樂譜健檢</span>
                    <span>{lint.warn.length ? `發現 ${lint.warn.length} 類潛在問題` : "全部通過"}</span>
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {[...lint.tips, ...lint.warn].map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {contours && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-indigo-100 px-3 py-1 font-medium text-indigo-700">樂句走向逐句統計</span>
                    {contours.labels.map(l => (
                      <span key={l.i} className="rounded-full bg-indigo-50 px-2.5 py-1">第 {l.i} 句 {l.label}</span>
                    ))}
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {contours.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {bass && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-emerald-100 px-3 py-1 font-medium text-emerald-700">低音線條分析</span>
                    {bass.names.map((nm, i) => (
                      <span key={i} className="rounded-full bg-emerald-50 px-2.5 py-1 font-medium">{nm}</span>
                    ))}
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {bass.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {prhythm && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-violet-100 px-3 py-1 font-medium text-violet-700">句法節奏分析</span>
                    {prhythm.beats.map((b, i) => (
                      <span key={i} className="rounded-full bg-violet-50 px-2.5 py-1">第 {i + 1} 句 {b} 拍</span>
                    ))}
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {prhythm.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {memoIdx && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className={`rounded-full px-3 py-1 font-medium ${memoIdx.score >= 65 ? "bg-emerald-100 text-emerald-700" : memoIdx.score >= 40 ? "bg-amber-100 text-amber-700" : "bg-rose-100 text-rose-700"}`}>可記憶性指標 {memoIdx.score}/100</span>
                    <span>動機覆蓋 {Math.round(memoIdx.cov * 100)}%・句法規律 {Math.round(memoIdx.reg * 100)}%・對稱度 {Math.round(memoIdx.sym * 100)}%</span>
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {memoIdx.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {rhot && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-amber-100 px-3 py-1 font-medium text-amber-700">節奏複雜度熱點</span>
                    {rhot.top.map(t => (
                      <span key={t.bar} className="rounded-full bg-amber-50 px-2.5 py-1">第 {t.bar} 小節 {t.score.toFixed(1)} 分</span>
                    ))}
                  </div>
                  <ul className="mt-1.5 space-y-0.5">
                    {rhot.tips.map((t, i) => <li key={i}>• {t}</li>)}
                  </ul>
                </div>
              )}
              {energy && (
                <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4">
                  <p className="mb-1.5 text-xs font-semibold text-slate-500">能量曲線（每小節密度 × 音高）</p>
                  <svg viewBox={`0 0 ${Math.max(60, energy.length * 16)} 44`} className="w-full" role="img" aria-label="能量曲線圖">
                    {(() => {
                      const max = Math.max(...energy, 1), min = Math.min(...energy);
                      const span = Math.max(1, max - min);
                      const pts = energy.map((v, i) => `${i * 16 + 8},${36 - ((v - min) / span) * 28}`).join(" ");
                      return <polyline points={pts} fill="none" stroke="#f59e0b" strokeWidth={1.4} strokeLinejoin="round" strokeLinecap="round" />;
                    })()}
                  </svg>
                </div>
              )}
              {modeInfo && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  <span className="rounded-full bg-indigo-100 px-3 py-1 font-medium text-indigo-700">調式：{modeInfo.name}</span>
                  <span>信心度 {modeInfo.confidence}%（調內音級時值占比減調外）</span>
                </div>
              )}
              {progressions.length > 0 && (
                <div className="mt-2 flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
                  {progressions.map((p, i) => (
                    <span key={i} className="rounded-full bg-emerald-100 px-3 py-1 font-medium text-emerald-700">{p.type}（第 {p.fromBar}–{p.toBar} 小節）</span>
                  ))}
                </div>
              )}
              {keyInfo && (
                <div className="mt-2 flex flex-wrap items-center gap-4 rounded-xl border border-slate-200 bg-white p-4">
                  <svg viewBox="0 0 200 200" className="h-44 w-44 shrink-0" role="img" aria-label={`五度圈，全曲調性 ${keyInfo.full}`}>
                    <circle cx="100" cy="100" r="94" fill="none" stroke="#e2e8f0" strokeWidth="2" />
                    <circle cx="100" cy="100" r="60" fill="none" stroke="#e2e8f0" strokeWidth="1" />
                    {circleOfFifthsNodes().map(nd => {
                      const isTonic = keyInfo.name === (keyInfo.mode === "major" ? nd.name : nd.minor);
                      const isMod = modulations.some(m => m.key.name === (m.key.mode === "major" ? nd.name : nd.minor));
                      return (
                        <g key={nd.i}>
                          {isTonic && <circle cx={nd.x} cy={nd.y} r="11" fill="#6366f1" />}
                          {isMod && !isTonic && <circle cx={nd.x} cy={nd.y} r="11" fill="#c7d2fe" />}
                          <text x={nd.x} y={nd.y + 3.5} textAnchor="middle" fontSize="9" fill={isTonic ? "#ffffff" : "#334155"} fontWeight={isTonic ? 700 : 400}>{nd.name}</text>
                          <text x={nd.mx} y={nd.my + 3} textAnchor="middle" fontSize="7" fill="#94a3b8">{nd.minor}m</text>
                        </g>
                      );
                    })}
                    <text x="100" y="103" textAnchor="middle" fontSize="8" fill="#94a3b8">五度圈</text>
                  </svg>
                  <div className="text-xs leading-5 text-slate-500">
                    <p>靛藍節點為全曲調性{keyInfo.full}；淡紫節點為轉調區段之新調。</p>
                    <p>外圈為大調（依五度序排列），內圈為對應關係小調。</p>
                  </div>
                </div>
              )}
            </div>
          )}

          </div>

          {/* 音名序列 */}
          {notes.length > 0 && (
            <div>
              <h2 id="sec-notes" className="mb-2 text-sm font-semibold text-slate-500">音名序列（可複製，<span className="text-emerald-700">綠字為建議指法</span>）</h2>
              <div className="rounded-xl border border-slate-200 bg-white p-4 font-mono text-sm text-slate-700 leading-7 break-words">
                {notated.map((n, i) => (
                  <span key={i} onClick={() => setSelected(i)} className="cursor-pointer hover:bg-violet-100 rounded">
                    <span className={isBlack(n.midi) ? "text-rose-600" : ""}>{midiToName(n.midi)}</span>
                    <span className="text-slate-400">（{DUR_LABELS[n.q]}）</span>
                    {fingering[i] && <sup className="text-emerald-700 font-bold">{fingering[i].h === "L" ? "左" : ""}{fingering[i].f}</sup>}{i < notated.length - 1 && " · "}
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* 示範曲庫 */}
          <div>
            <h2 id="sec-demo" className="mb-2 text-sm font-semibold text-slate-500">示範曲庫（內建經典練習曲 {DEMO_LIBRARY.length} 首，一鍵載入）</h2>
            <div className="mb-2 flex flex-wrap items-center gap-2">
              <input value={demoFilter} onChange={e => setDemoFilter(e.target.value)} aria-label="篩選示範曲庫"
                placeholder="輸入曲名或作曲者即時篩選，例如：巴哈、圓舞曲"
                className="w-full max-w-sm grow rounded-full border border-slate-300 bg-white px-4 py-2 text-sm text-slate-700 outline-none transition focus:border-teal-500 focus:ring-2 focus:ring-teal-100" />
              <button onClick={() => loadDemo(DEMO_LIBRARY[Math.floor(Math.random() * DEMO_LIBRARY.length)])}
                aria-label="隨機載入一首示範曲"
                className="rounded-full border border-teal-300 px-4 py-2 text-xs font-medium text-teal-700 hover:bg-teal-50 transition">隨機一曲</button>
            </div>
            <div className="flex flex-wrap gap-2" aria-live="polite">
              {demoList.map(d => (
                <button key={d.name} onClick={() => loadDemo(d)}
                  className="rounded-full bg-teal-600 px-4 py-1.5 text-xs font-medium text-white shadow hover:bg-teal-700 transition">
                  {d.name}
                </button>
              ))}
              {demoList.length === 0 && <span className="text-xs text-slate-400">無符合「{demoFilter.trim()}」之示範曲，請換個關鍵字。</span>}
            </div>
            <p className="mt-1.5 text-xs text-slate-400">顯示 {demoList.length}／{DEMO_LIBRARY.length} 首。載入後即取代現行樂譜（可 Ctrl+Z 復原），適合初次練習與功能示範。</p>
          </div>

          {/* 匯出面板雙欄（平板以上） */}
          <div className="grid items-start gap-4 md:grid-cols-2">
          {/* ABC 原始碼 */}
          {notes.length > 0 && (
            <div>
              <h2 id="sec-abc" className="mb-2 text-sm font-semibold text-slate-500">ABC 記譜（MuseScore 等軟體可直接匯入）</h2>
              <pre className="max-h-40 overflow-auto rounded-xl border border-slate-200 bg-slate-900 p-4 text-xs leading-5 text-emerald-200">{abcScore}</pre>
            </div>
          )}

          {/* 樂譜分享碼（QR） */}
          {notes.length > 0 && (
            <div className="rounded-2xl border border-violet-200 bg-violet-50/60 p-4 shadow-sm">
              <div className="flex flex-wrap items-center gap-3">
                <span className="text-sm font-semibold text-violet-800">樂譜分享碼（QR）</span>
                {shareCode ? (
                  <>
                    <code className="max-w-full truncate rounded-lg bg-white px-2 py-1 text-xs text-slate-600 shadow-sm">{shareCode}</code>
                    <button onClick={() => copyText(shareCode, "分享碼")}
                      className="rounded-full border border-violet-300 px-3 py-1.5 text-xs font-medium text-violet-700 hover:bg-violet-100 transition">複製分享碼</button>
                    <span className="text-xs text-slate-500">QR 版本 {shareQr?.ver}（{shareQr?.size}×{shareQr?.size} 模組，等級 L）</span>
                  </>
                ) : (
                  <span className="text-xs text-slate-500">樂譜過長（含和弦音逾一百六十項），超出 QR 容量，請刪減後再分享。</span>
                )}
              </div>
              {shareQr && (
                <div className="mt-3 flex flex-wrap items-start gap-4">
                  <svg width={shareQr.size * 4 + 32} height={shareQr.size * 4 + 32}
                    viewBox={`0 0 ${shareQr.size * 4 + 32} ${shareQr.size * 4 + 32}`} className="rounded-xl bg-white p-1 shadow-sm" aria-label="樂譜分享 QR 碼">
                    <rect x="0" y="0" width={shareQr.size * 4 + 32} height={shareQr.size * 4 + 32} fill="#ffffff" />
                    {shareQr.modules.map((row, r) => row.map((d, c) => d
                      ? <rect key={`q${r}_${c}`} x={16 + c * 4} y={16 + r * 4} width={4} height={4} fill="#1e293b" />
                      : null))}
                  </svg>
                  <p className="max-w-xs text-xs leading-5 text-slate-500">
                    以手機相機或任何 QR 掃描器讀取，即可取得分享碼文字；於另一裝置開啟本應用，貼至下方「匯入分享碼」即可載入樂譜（含 BPM、倚音、聲部與和弦，段落標記不隨碼傳遞）。
                  </p>
                </div>
              )}
              <div className="mt-3 flex flex-wrap items-center gap-2">
                <input value={shareIn} onChange={(e) => setShareIn(e.target.value)}
                  placeholder="貼上 PSW1. 分享碼以匯入樂譜"
                  className="min-w-[220px] flex-1 rounded-full border border-violet-200 bg-white px-3 py-1.5 text-xs text-slate-700 outline-none focus:border-violet-400" />
                <button onClick={importShare}
                  className="rounded-full bg-violet-600 px-4 py-1.5 text-xs font-medium text-white shadow hover:bg-violet-700 transition">匯入分享碼</button>
              </div>
            </div>
          )}
          </div>
        </motion.div>)}

        {view === "box" && (<motion.div key="box" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }} className="space-y-4">
          <div>
            <h2 className="mb-2 flex items-center gap-1.5 text-sm font-semibold text-slate-500">
              <IconArchivePlus className="h-4 w-4 text-slate-400" aria-hidden="true" />
              音樂盒（聆聽即錄製之旋律收藏，自動保存於本機）
            </h2>
            {pieces.length === 0 && (
              <div className="flex flex-col items-center gap-4 rounded-2xl border-2 border-dashed border-slate-200 bg-white/70 p-12 text-center">
                <span className="flex h-16 w-16 items-center justify-center rounded-full bg-slate-100">
                  <IconArchivePlus className="h-8 w-8 text-slate-300" aria-hidden="true" />
                </span>
                <div>
                  <p className="text-sm font-semibold text-slate-600">音樂盒目前是空的</p>
                  <p className="mt-1 text-xs text-slate-400">完成第一次「聆聽即錄製」後，旋律會自動歸檔至此；亦可於工作室手動加入。</p>
                </div>
                <button onClick={() => setView("studio")}
                  className="rounded-full bg-slate-800 px-5 py-2 text-sm font-medium text-white shadow hover:bg-slate-900 transition">
                  前往工作室錄製
                </button>
                <p className="text-[11px] text-slate-400">工作室空譜狀態亦提供示範曲一鍵快捷載入，先試玩再錄製。</p>
              </div>
            )}
            {pieces.length > 0 && (
              <>
                {/* 組曲管理（多樂章） */}
                <div className="rounded-2xl border border-amber-200 bg-amber-50/60 p-3 shadow-sm">
                  <div className="flex flex-wrap items-center gap-3">
                    <span className="text-sm font-semibold text-amber-800">組曲管理（多樂章）</span>
                    <button onClick={createSuite}
                      className="rounded-full bg-amber-600 px-4 py-1.5 text-sm font-medium text-white shadow hover:bg-amber-700 transition">
                      以全部曲目建立組曲
                    </button>
                    {suites.length === 0 && <span className="text-xs text-slate-500">尚無組曲；建立後可調整樂章順序、連續播放或整冊匯出</span>}
                  </div>
                  {suites.map((s) => {
                    const mv = s.order.map(id => pieces.find(p => p.id === id)).filter(Boolean);
                    const playingSuite = suiteCtl.current?.suiteId === s.id;
                    return (
                      <div key={s.id} className="mt-2 rounded-xl border border-amber-200 bg-white p-3 shadow-sm">
                        <div className="flex flex-wrap items-center gap-2">
                          <input value={s.title}
                            onChange={(e) => retitleSuite(s.id, e.target.value)}
                            className="min-w-[140px] flex-1 bg-transparent font-semibold text-slate-800 outline-none focus:bg-amber-50 rounded px-1"
                            aria-label="組曲標題" />
                          <span className="text-xs text-slate-500">{mv.length} 樂章</span>
                          <button onClick={() => playSuite(s)} disabled={!mv.length}
                            className="rounded-full bg-indigo-600 px-4 py-1.5 text-sm font-medium text-white shadow hover:bg-indigo-700 transition disabled:opacity-50">
                            {playingSuite ? "停止" : "連續播放"}
                          </button>
                          <button onClick={() => exportSuiteABC(s)} disabled={!mv.length}
                            className="rounded-full border border-slate-300 px-3 py-1.5 text-sm text-slate-600 hover:bg-slate-100 transition disabled:opacity-50">
                            匯出 ABC
                          </button>
                          <button onClick={() => deleteSuite(s.id)}
                            className="rounded-full border border-rose-300 px-3 py-1.5 text-sm text-rose-600 hover:bg-rose-50 transition">
                            刪除組曲
                          </button>
                        </div>
                        {mv.length > 0 ? (
                          <div className="mt-2 flex flex-col gap-1">
                            {mv.map((p, i) => (
                              <div key={`${s.id}_${i}`} className="flex flex-wrap items-center gap-2 rounded-lg bg-slate-50 px-2 py-1 text-xs text-slate-600">
                                <span className="font-semibold text-slate-700">樂章 {i + 1}</span>
                                <span className="min-w-0 flex-1 truncate">{p.title}</span>
                                {playingId === p.id && <span className="text-rose-500">♫ 播放中</span>}
                                <button onClick={() => moveMovement(s.id, i, -1)} disabled={i === 0}
                                  className="rounded-full border border-slate-200 px-2 py-0.5 hover:bg-white disabled:opacity-30" title="上移">↑</button>
                                <button onClick={() => moveMovement(s.id, i, 1)} disabled={i === mv.length - 1}
                                  className="rounded-full border border-slate-200 px-2 py-0.5 hover:bg-white disabled:opacity-30" title="下移">↓</button>
                                <button onClick={() => removeMovement(s.id, i)}
                                  className="rounded-full border border-rose-200 px-2 py-0.5 text-rose-600 hover:bg-rose-50" title="自組曲移除（曲庫保留）">移除</button>
                              </div>
                            ))}
                          </div>
                        ) : (
                          <p className="mt-2 text-xs text-slate-400">此組曲目前無樂章（曲目可能已刪除或移除）。</p>
                        )}
                      </div>
                    );
                  })}
                </div>
                <div className="rounded-2xl border border-teal-200 bg-teal-50/60 p-3 shadow-sm">
                  <div className="flex flex-wrap items-center gap-3">
                    <span className="text-sm font-semibold text-teal-800">曲庫重複檢查</span>
                    <button onClick={runDupScan}
                      className="rounded-full bg-teal-600 px-4 py-1.5 text-sm font-medium text-white shadow hover:bg-teal-700 transition">
                      掃描重複曲目
                    </button>
                    {dupReport !== null && dupReport.length === 0 && (
                      <span className="text-xs text-slate-500">未發現重複曲目</span>
                    )}
                  </div>
                  {dupReport && dupReport.length > 0 && (
                    <div className="mt-2 space-y-2">
                      {dupReport.map((d, k) => (
                        <div key={k} className="flex flex-wrap items-center gap-2 text-xs text-slate-600">
                          <span>「{d.a.title}」與「{d.b.title}」：連續相符 {d.matched} 音（覆蓋較短曲 {d.coverage}%）</span>
                          <button onClick={() => { onDeletePiece(d.a.id); setDupReport(prev => prev ? prev.filter(x => !(x.a.id === d.a.id || x.b.id === d.a.id)) : prev); }}
                            className="rounded-full border border-rose-300 px-2.5 py-0.5 text-rose-600 hover:bg-rose-50 transition">
                            刪「{d.a.title}」
                          </button>
                          <button onClick={() => { onDeletePiece(d.b.id); setDupReport(prev => prev ? prev.filter(x => !(x.a.id === d.b.id || x.b.id === d.b.id)) : prev); }}
                            className="rounded-full border border-rose-300 px-2.5 py-0.5 text-rose-600 hover:bg-rose-50 transition">
                            刪「{d.b.title}」
                          </button>
                        </div>
                      ))}
                      <p className="text-[10px] text-slate-400">比對基準與曲庫旋律比對一致（音級間隔、移調不變、容許單半音漂移）；判定後請自行決定保留何者，刪除即時生效。</p>
                    </div>
                  )}
                </div>
                <MusicBox pieces={pieces} onDelete={onDeletePiece} onLoad={onLoadPiece} onPlay={mbHandlers} playingId={playingId} />
              </>
            )}
          </div>
        </motion.div>)}

        {view === "stats" && (<motion.div key="stats" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }} className="space-y-4">
          <div>
            <h2 className="mb-2 flex items-center gap-1.5 text-sm font-semibold text-slate-500">
              <IconSparkle className="h-4 w-4 text-slate-400" aria-hidden="true" />
              使用儀表板（練習統計彙整）
            </h2>
            <Dashboard pieces={pieces} practiceLog={practiceLog} earLog={earLog} onGoStudio={() => setView("studio")} />
          </div>
        </motion.div>)}

        {view === "studio" && (<motion.div key="piano" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }} className="space-y-4">
          <div>
            <h2 className="mb-2 flex items-center gap-1.5 text-sm font-semibold text-slate-500">
              <IconKeyboard4 className="h-4 w-4 text-slate-400" aria-hidden="true" />
              虛擬鋼琴（點擊手動記譜，每音預設一拍）
            </h2>
            <Piano onNote={pushManual} highlight={practiceIdx >= 0 && notated[practiceIdx] ? notated[practiceIdx].midi : playCursorNote} />
          </div>
        </motion.div>)}

        <p className="pb-4 text-center text-xs text-slate-400">
          快捷鍵：空白鍵開始或停止錄音 · P 開始跟彈練習 · Ctrl+Z 復原 · Delete 刪除選取音符。
        </p>
        <p className="-mt-3 pb-4 text-center text-xs text-slate-400">
          零算力AI代理：全程於瀏覽器內以規則引擎運作，不連線雲端、不上傳任何音訊。音高偵測採自相關演算法並經中位數平滑，建議在安靜環境中演奏單音旋律。
        </p>
      </div>

      {/* 行動裝置回頂端浮鈕（疊於底部走帶列上方，避開 iOS 安全區） */}
      {showTop && (
        <button onClick={() => window.scrollTo({ top: 0, behavior: "smooth" })} aria-label="回到頂端" title="回到頂端"
          className="fixed right-4 z-40 flex h-11 w-11 items-center justify-center rounded-full border border-slate-200 bg-white/90 text-slate-600 shadow-lg backdrop-blur transition hover:bg-white active:scale-95 md:hidden"
          style={{ bottom: "calc(96px + env(safe-area-inset-bottom, 0px))" }}>
          <IconArrowUp className="h-5 w-5" aria-hidden="true" />
        </button>
      )}
      {/* 底部常駐走帶控制列（含 iOS 安全區域） */}
      <div className="fixed bottom-0 left-0 right-0 z-30 border-t border-slate-200 bg-white/90 backdrop-blur"
        style={{ paddingBottom: "env(safe-area-inset-bottom, 0px)" }}>
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-center gap-2 px-3 py-2.5">
          {!recording ? (
            <button onClick={start} disabled={status === "請求麥克風權限…" || /^[321]$/.test(status) || practice?.active}
              aria-label="開始聆聽" title="開始聆聽（空白鍵）"
              className={`flex h-12 w-12 items-center justify-center rounded-full bg-rose-600 text-white shadow-lg shadow-rose-200 transition hover:scale-105 hover:bg-rose-700 active:scale-95 disabled:opacity-50 ${/^[321]$/.test(status) ? "animate-pulse" : ""}`}>
              <IconMediaRecord className="h-5 w-5" aria-hidden="true" />
            </button>
          ) : (
            <button onClick={stop} aria-label="停止錄音" title="停止錄音（空白鍵）"
              className="flex h-12 w-12 animate-pulse items-center justify-center rounded-full bg-slate-900 text-white shadow-lg transition hover:scale-105 active:scale-95">
              <IconMediaStop className="h-4 w-4" aria-hidden="true" />
            </button>
          )}
          <div className="mx-1 flex items-center gap-1 rounded-full border border-slate-200 px-2 py-1" title="BPM">
            <button onClick={() => setBpm(b => Math.max(40, b - 5))} aria-label="降 5 BPM" className="flex h-8 w-8 items-center justify-center rounded-full text-slate-400 hover:bg-slate-100 hover:text-slate-700 select-none">−</button>
            <span className="min-w-[54px] text-center text-sm font-bold text-slate-800">{bpm}<span className="ml-0.5 text-[10px] font-medium text-slate-400">BPM</span></span>
            <button onClick={() => setBpm(b => Math.min(220, b + 5))} aria-label="升 5 BPM" className="flex h-8 w-8 items-center justify-center rounded-full text-slate-400 hover:bg-slate-100 hover:text-slate-700 select-none">＋</button>
          </div>
          <div className="mx-1 flex items-center gap-1 rounded-full border border-slate-200 px-2 py-1" title="播放速度（試聽／音樂盒／組曲播放適用，50%–100% 慢速試聽）">
            <button onClick={() => setPlayRate(r => Math.max(0.5, Math.round((r - 0.1) * 10) / 10))} aria-label="調慢播放速度" className="flex h-8 w-8 items-center justify-center rounded-full text-slate-400 hover:bg-slate-100 hover:text-slate-700 select-none">−</button>
            <span className="min-w-[44px] text-center text-sm font-bold text-slate-800">{Math.round(playRate * 100)}<span className="ml-0.5 text-[10px] font-medium text-slate-400">%</span></span>
            <button onClick={() => setPlayRate(r => Math.min(1, Math.round((r + 0.1) * 10) / 10))} aria-label="調快播放速度" className="flex h-8 w-8 items-center justify-center rounded-full text-slate-400 hover:bg-slate-100 hover:text-slate-700 select-none">＋</button>
          </div>
          <ToolBtn icon={IconMediaPlay} label={playCursor >= 0 ? "停止試聽" : "試聽樂譜"} tone="indigo" onClick={playScore} />
          <label title="匯入音訊檔轉譯" className="group relative flex h-11 w-11 cursor-pointer items-center justify-center rounded-full bg-sky-600 text-white shadow transition hover:scale-105 hover:bg-sky-700 active:scale-95" aria-label="匯入音訊檔轉譯">
            <IconFileDownload className="h-5 w-5" aria-hidden="true" />
            <input type="file" accept="audio/*,.abc,.txt,.mid,.midi" className="hidden"
              onChange={e => { const f = e.target.files?.[0]; if (f) (/\.(mid|midi)$/i.test(f.name) ? importMidiFile(f) : /\.(abc|txt)$/i.test(f.name) ? importABCFile(f) : importAudio(f)); e.target.value = ""; }} />
            <span className="pointer-events-none absolute -top-9 left-1/2 -translate-x-1/2 whitespace-nowrap rounded-md bg-slate-900 px-2 py-1 text-xs text-white opacity-0 transition group-hover:opacity-100">匯入音訊、ABC 樂譜或 MIDI 檔</span>
          </label>
          <ToolBtn icon={IconArchivePlus} label="加入音樂盒" tone="emerald" onClick={archiveManual} />
        </div>
      </div>
    </div>
    {showHelp && (
      <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4 backdrop-blur-sm" onClick={() => setShowHelp(false)}>
        <div className="max-h-[85vh] w-full max-w-2xl overflow-y-auto rounded-2xl bg-white p-6 shadow-2xl" onClick={e => e.stopPropagation()}>
          <div className="mb-4 flex items-center justify-between">
            <h2 className="text-lg font-bold text-slate-800">協助面板：快捷鍵與功能導覽</h2>
            <button onClick={() => setShowHelp(false)} aria-label="關閉協助面板"
              className="rounded-full bg-slate-100 px-3 py-1 text-sm text-slate-500 hover:bg-slate-200 hover:text-slate-800">關閉</button>
          </div>
          <h3 className="mb-2 text-sm font-semibold text-indigo-700">鍵盤快捷鍵</h3>
          <table className="mb-4 w-full text-left text-xs text-slate-600">
            <tbody>
              {[
                ["空白鍵", "開始／停止錄音"],
                ["Ctrl + Z", "復原（音符與段落標記一併還原）"],
                ["Ctrl + Y 或 Ctrl + Shift + Z", "重做"],
                ["Delete 或 Backspace", "刪除選取音符（後方標記索引自動前移）"],
                ["P", "開始跟彈練習（練習中再按即停止）"],
                ["Esc", "關閉本面板"],
              ].map(([k, v]) => (
                <tr key={k} className="border-b border-slate-100 last:border-0">
                  <td className="w-56 py-1.5 pr-2 font-mono font-semibold text-slate-800">{k}</td>
                  <td className="py-1.5">{v}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <h3 className="mb-2 text-sm font-semibold text-indigo-700">四大頁籤</h3>
          <ul className="mb-4 space-y-1 text-xs leading-5 text-slate-600">
            <li>• 記譜工作室：錄音、五線譜編輯、教學模式、分析與匯出。</li>
            <li>• 音樂盒：曲目收藏、組曲多樂章管理、曲庫重複清理。</li>
            <li>• 統計儀表板：曲目與音符統計、練習報告（趨勢與個人化建議）、聽力訓練報告（十一式聽寫正確率與建議）。</li>
            <li>• AI 代理台：零算力規則引擎開關（自動歸檔、節拍器、複音、雙手譜面等）與代理日誌。</li>
            <li>• 行動裝置：捲動逾一頁後右下浮現「回到頂端」鈕，疊於走帶列上方並避開 iOS 安全區；空譜狀態提供示範曲一鍵快捷載入；工作室頁首提供區塊速覽錨點（五線譜、和聲、樂理、音名、曲庫、ABC）。</li>
          </ul>
          <h3 className="mb-2 text-sm font-semibold text-indigo-700">輸入與匯出</h3>
          <ul className="mb-4 space-y-1 text-xs leading-5 text-slate-600">
            <li>• 輸入四管線：麥克風即時偵測、音訊檔離線轉譯、ABC 文字譜、標準 MIDI 檔。</li>
            <li>• 匯出六式：ABC、MIDI、MusicXML、WAV 錄音、QR 分享碼、列印版面。</li>
            <li>• 示範曲庫：五十首內建經典與技巧練習曲，一鍵載入（Ctrl+Z 可復原）。</li>
          </ul>
          <h3 className="mb-2 text-sm font-semibold text-indigo-700">和聲分析說明</h3>
          <ul className="mb-4 space-y-1 text-xs leading-5 text-slate-600">
            <li>• 工作室「和聲進行與終止式」面板以每小節聚合之音級命名和弦，依偵測調性標記羅馬數字。</li>
            <li>• 自動辨識正格（V–I）、教會（IV–I）、騙終止（V–vi）與半終止（止於 V）四類終止式。</li>
            <li>• 單聲部旋律音級不足時無法命名和弦；和弦、琶音或雙手譜面之樂譜效果最佳。</li>
            <li>• 轉調偵測以八小節滑動視窗比對區域調性，持續逾四小節方回報，並分類屬調、下屬調等關係。</li>
            <li>• 旋律輪廓統計級進跳進與方向，分類拱形、整體上下行或平穩進行。</li>
            <li>• 分析面板另含七十二項樂理分析：和聲功能時間軸、調外音與離調深度、起承轉合結構判定、雙手力度平衡等，各面板於音符充足時自動顯示。</li>
          </ul>
          <h3 className="mb-2 text-sm font-semibold text-indigo-700">建議練習工作流</h3>
          <ol className="list-decimal space-y-1 pl-5 text-xs leading-5 text-slate-600">
            <li>錄音或匯入樂譜後，先以播放速度 70%–80% 試聽核對。</li>
            <li>疑難樂句以「標A點／標B點」循環試聽，配合慢速反覆。</li>
            <li>進教學模式：先步進慢練（彈對才換音），再回計時跟彈並開節拍器練節奏。</li>
            <li>至統計儀表板檢視練習報告，依代理建議調整下一步。</li>
            <li>聽力訓練：依難度分級（初／中／高）練習各式聽寫，以綜合模擬測驗與計時挑戰驗收。</li>
          </ol>
        </div>
      </div>
    )}
    {printMode && (
      <PrintView
        notes={notated}
        bpm={bpm}
        meter={meterInfo.meter}
        keyInfo={keyInfo}
        title={title} composer={composer} dual={dual} marks={marks} dyn={dyn}
        onTitle={setTitle} onComposer={setComposer}
        onExit={() => setPrintMode(false)}
        onPrint={() => window.print()} />
    )}
    <style>{`
      @media print {
        #app-root { display: none !important; }
        .no-print { display: none !important; }
        body { background: #fff !important; }
      }
      html { scroll-behavior: smooth; }
      /* RWD 最終補齊：固定字級（防 iOS 橫向膨脹）、防下拉重整干擾錄音 */
      html { -webkit-text-size-adjust: 100%; text-size-adjust: 100%; }
      body { overscroll-behavior-y: none; }
      ::selection { background: #e0f2fe; }
      /* 介面精緻度：柔光背景、卡片細陰影與標題字距（一體性層次） */
      body { background: radial-gradient(1200px 480px at 50% -8%, rgba(99, 102, 241, 0.10), transparent 62%), linear-gradient(180deg, #f8fafc, #f1f5f9 300px, #f8fafc); background-attachment: fixed; }
      h1, h2, h3 { letter-spacing: -0.015em; }
      .rounded-xl.border { box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05), 0 1px 3px rgba(15, 23, 42, 0.04); }
      .rounded-2xl.border-2 { box-shadow: 0 8px 30px rgba(15, 23, 42, 0.08); }
      /* 表格一體性：斑馬紋與列懸浮層次 */
      table tbody tr:nth-child(even) { background: rgba(248, 250, 252, 0.6); }
      table tbody tr:hover { background: #f1f5f9; }
      /* 空譜插圖輕浮動效（減少動態偏好停用） */
      @keyframes pswFloat { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-6px); } }
      .animate-float { animation: pswFloat 3.2s ease-in-out infinite; }
      @media (prefers-reduced-motion: reduce) { .animate-float { animation: none; } }
      /* 圖表一體性：工具提示圓角陰影、格線淡色化、軸字級 */
      .recharts-default-tooltip { border-radius: 12px !important; box-shadow: 0 4px 16px rgba(15, 23, 42, 0.12) !important; border: 1px solid #e2e8f0 !important; }
      .recharts-cartesian-grid line { stroke: #eef2f7; }
      .recharts-cartesian-axis-tick text { font-size: 11px; fill: #64748b; }
      /* 代理日誌進場淡入（最新訊息即時浮現；減少動態停用） */
      @keyframes pswFadeIn { from { opacity: 0; transform: translateY(2px); } to { opacity: 1; transform: translateY(0); } }
      .agent-log-row { animation: pswFadeIn 0.3s ease-out; }
      @media (prefers-reduced-motion: reduce) { .agent-log-row { animation: none; } }
      /* 頁籤列捲動暗示：左右緣淡出，提示可橫向捲動 */
      #tab-nav { -webkit-mask-image: linear-gradient(to right, transparent 0, #000 10px, #000 calc(100% - 10px), transparent 100%); mask-image: linear-gradient(to right, transparent 0, #000 10px, #000 calc(100% - 10px), transparent 100%); }
      *:focus-visible { outline: 2px solid #6366f1; outline-offset: 2px; border-radius: 9999px; }
      ::-webkit-scrollbar { height: 8px; width: 8px; }
      ::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 8px; }
      ::-webkit-scrollbar-thumb:hover { background: #94a3b8; }
      ::-webkit-scrollbar-track { background: transparent; }
      @media (max-width: 640px) {
        input[type="range"] { min-width: 120px; }
        /* iOS 聚焦縮放防護：輸入元件至少 16px */
        input:not([type="range"]):not([type="file"]):not([type="checkbox"]), select, textarea { font-size: 16px !important; }
        /* 觸控熱區：主要操作鈕至少 40px */
        .tap-target { min-height: 40px; }
      }
      /* 觸控裝置：去除系統點擊高亮與延遲，增強按壓回饋 */
      @media (hover: none) {
        button, label[role="button"], .group { -webkit-tap-highlight-color: transparent; touch-action: manipulation; }
      }
      /* 減少動態偏好：關閉脈動與過場動畫 */
      @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after { animation-duration: 0.01ms !important; animation-iteration-count: 1 !important; transition-duration: 0.01ms !important; scroll-behavior: auto !important; }
      }
      /* 捲軸列隱藏（頁籤列） */
      .no-scrollbar::-webkit-scrollbar { display: none; }
      .no-scrollbar { -ms-overflow-style: none; scrollbar-width: none; }
      /* 手機橫向模式：頂欄緊湊化，最大化可視內容 */
      @media (orientation: landscape) and (max-height: 520px) {
        .compact-hide { display: none !important; }
        #top-bar-inner { padding-top: 0.25rem; padding-bottom: 0.25rem; row-gap: 0.25rem; }
        #tab-nav { padding-bottom: 0.125rem; }
      }
    `}</style>
    </>
  );
}
// 建置觸發標記：2026-12-13（CI 自動建置管線首次運行，重建 app payload）
