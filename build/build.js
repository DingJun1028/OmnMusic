#!/usr/bin/env node
/**
 * OmnMusic 單機 APP 建置器（CI 用）
 * 將 src/App.jsx 編譯為純 JS（Babel react preset，classic runtime），
 * gzip+base64 後回寫 index.html 之 PSW_B64.app payload（其餘四段 payload 不動）。
 * 用法：npm install --no-save @babel/standalone && node build/build.js
 * 設計依據：4eh 建置管線（正則移除 import、注入圖示與 motion 樁、DecompressionStream 載入）。
 */
const fs = require("fs");
const zlib = require("zlib");
const Babel = require("@babel/standalone");

const src = fs.readFileSync("src/App.jsx", "utf8");

// 1) 移除 ESM import（React、nucleo-sharp、recharts、framer-motion）
let code = src.replace(/import[\s\S]*?from\s+"[^"]+";/g, "");
code = code.replace("export default function App()", "function App()");

// 2) 注入 shim：全域繫結與圖示樁（沿用既有部署版之樁設計，畫面行為一致）
const ICONS = ["IconMediaRecord","IconMediaStop","IconMediaPlay","IconMicrophone","IconMusicNotes",
  "IconArchivePlus","IconDownload","IconFileDownload","IconPrint","IconTrash","IconEraser",
  "IconArrowRotateAnticlockwise","IconSparkle","IconKeyboard4","IconArrowUp","IconArrowDown",
  "IconChart2","IconMusicPlayer","IconMoon"];
const shim = [
  'const { useState, useRef, useEffect, useCallback, useMemo } = React;',
  ICONS.map(n => 'const ' + n + ' = function (props) { return React.createElement("svg", Object.assign({ viewBox: "0 0 16 16", width: 16, height: 16, fill: "currentColor", "aria-hidden": true }, props)); };').join("\n"),
  'const { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell, LineChart, Line } = Recharts;',
  'const motion = new Proxy({}, { get: function (_, tag) { return React.forwardRef(function (props, ref) { var p = Object.assign({}, props); delete p.initial; delete p.animate; delete p.exit; delete p.transition; delete p.whileTap; delete p.whileHover; delete p.variants; p.ref = ref; return React.createElement(tag, p); }); } });',
].join("\n");

// 3) Babel 編譯（JSX → React.createElement）
const compiled = Babel.transform(shim + "\n" + code, { presets: [["react", { runtime: "classic" }]], filename: "app.jsx" }).code;

// 4) 掛載區塊（沿用既有 createRoot 流程，附載入失敗提示）
const mount = '\n;(function(){ try { ReactDOM.createRoot(document.getElementById("root")).render(React.createElement(App)); } catch (e) { var el = document.getElementById("root"); if (el) el.innerHTML = "載入失敗：" + (e && e.message ? e.message : String(e)); } })();\n';
const full = compiled + mount;

// 5) 語法檢查（僅解析不執行）與完整性檢查
new Function("React", "Recharts", "ReactDOM", full);
if (!/createRoot/.test(full) || !/function App/.test(full)) throw new Error("編譯產物完整性檢查未通過");

// 6) gzip + base64，1000 字元分段字串相加（避免超長行，沿用 4ej 教訓）
const gz = zlib.gzipSync(Buffer.from(full, "utf8")).toString("base64");
const chunks = gz.match(/.{1,1000}/g) || [];
const entry = chunks.map(c => '"' + c + '"').join(" +\n");

// 7) 回寫 index.html（僅替換 app payload，鍵序 react/reactdom/recharts/tailwind/app）
const html = fs.readFileSync("index.html", "utf8");
const anchor = 'app: "';
const i = html.indexOf(anchor);
const tw = html.indexOf('tailwind: "');
if (i < 0 || tw < 0 || i < tw) throw new Error("找不到 app payload 錨點");
const j = html.indexOf("\n};", i);
if (j < 0) throw new Error("找不到 payload 物件結尾");
const out = html.slice(0, i) + "app: " + entry + html.slice(j);
fs.writeFileSync("index.html", out);
console.log("建置完成：app payload " + gz.length + " bytes（gzip+base64），index.html " + out.length + " bytes");
