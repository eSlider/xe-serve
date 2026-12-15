// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

namespace xe2::launcher {

inline constexpr const char* kLauncherUiHtml = R"XE_UI(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>xe-serve launcher</title>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 128 128'%3E%3Cdefs%3E%3ClinearGradient id='a' x1='0' y1='0' x2='1' y2='1'%3E%3Cstop offset='0' stop-color='%239ef0ff'/%3E%3Cstop offset='.45' stop-color='%233ad7ff'/%3E%3Cstop offset='1' stop-color='%233c6bff'/%3E%3C/linearGradient%3E%3ClinearGradient id='b' x1='0' y1='0' x2='1' y2='1'%3E%3Cstop offset='0' stop-color='%233c6bff'/%3E%3Cstop offset='1' stop-color='%231b2f86'/%3E%3C/linearGradient%3E%3C/defs%3E%3Cg transform='scale(2) rotate(45 32 32)'%3E%3Crect x='12' y='12' width='18.5' height='18.5' rx='3' fill='url(%23a)'/%3E%3Crect x='33.5' y='12' width='18.5' height='18.5' rx='3' fill='url(%23b)'/%3E%3Crect x='12' y='33.5' width='18.5' height='18.5' rx='3' fill='url(%23b)' opacity='.85'/%3E%3Crect x='34.4' y='34.4' width='16.7' height='16.7' rx='2.4' fill='%233ad7ff' fill-opacity='.1' stroke='url(%23a)' stroke-width='1.8'/%3E%3C/g%3E%3C/svg%3E">
<style>
:root{
  color-scheme:dark;
  --bg:#0b0f17;--bg-glow:radial-gradient(900px 380px at 18% -10%,rgba(56,189,248,.09),transparent 65%),radial-gradient(700px 320px at 88% -8%,rgba(59,130,246,.07),transparent 60%);
  --surface:#111722;--raised:#171f2e;--overlay:#1f293c;--soft:#0d131d;
  --border:#222c3d;--input-border:#324058;
  --fg:#eef2f8;--muted:#9aa7bd;--dim:#6e7b91;
  --acc:#38bdf8;--acc2:#2563eb;--acc-ink:#041a26;--acc-soft:rgba(56,189,248,.13);--ring:rgba(56,189,248,.30);
  --ok:#34d399;--ok-soft:rgba(52,211,153,.13);
  --warn:#f59e0b;--warn-soft:rgba(245,158,11,.13);
  --bad:#f87171;--bad-soft:rgba(248,113,113,.13);
  --shadow:0 1px 0 rgba(255,255,255,.04) inset,0 12px 32px rgba(0,0,0,.32);
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
:root[data-theme=light]{
  color-scheme:light;
  --bg:#f4f7fb;--bg-glow:radial-gradient(900px 360px at 18% -12%,rgba(14,165,233,.09),transparent 65%),radial-gradient(700px 300px at 88% -10%,rgba(37,99,235,.06),transparent 60%);
  --surface:#ffffff;--raised:#f8fafd;--overlay:#eef3f9;--soft:#f1f5f9;
  --border:#dde4ef;--input-border:#c2cde0;
  --fg:#0f172a;--muted:#475569;--dim:#64748b;
  --acc:#0284c7;--acc2:#2563eb;--acc-ink:#ffffff;--acc-soft:rgba(2,132,199,.10);--ring:rgba(2,132,199,.25);
  --ok:#059669;--ok-soft:rgba(5,150,105,.10);
  --warn:#d97706;--warn-soft:rgba(217,119,6,.11);
  --bad:#dc2626;--bad-soft:rgba(220,38,38,.10);
  --shadow:0 1px 2px rgba(15,23,42,.05),0 8px 24px rgba(15,23,42,.06);
}
*{box-sizing:border-box}
[hidden]{display:none!important}
html{font-size:15px;-webkit-font-smoothing:antialiased}
body{margin:0;min-height:100vh;background:var(--bg);background-image:var(--bg-glow);background-attachment:fixed;color:var(--fg);font:14px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.mono,pre,code,.num,.ver{font-family:var(--mono);font-variant-numeric:tabular-nums}
svg.i{width:15px;height:15px;fill:none;stroke:currentColor;stroke-width:1.85;stroke-linecap:round;stroke-linejoin:round;flex:none}
button,input,select{font:inherit;color:inherit}
button{display:inline-flex;align-items:center;justify-content:center;gap:7px;min-height:36px;padding:7px 13px;border:1px solid var(--input-border);border-radius:9px;background:var(--raised);font-size:13px;font-weight:500;cursor:pointer;transition:background .14s,border-color .14s,transform .1s,filter .14s}
button:hover:not(:disabled){background:var(--overlay);border-color:var(--acc)}
button:active:not(:disabled){transform:translateY(1px)}
button:disabled{opacity:.48;cursor:not-allowed}
button.pri{background:linear-gradient(135deg,var(--acc),var(--acc2));border-color:transparent;color:#fff;font-weight:600;box-shadow:0 4px 18px var(--acc-soft)}
button.pri:hover:not(:disabled){filter:brightness(1.08);background:linear-gradient(135deg,var(--acc),var(--acc2))}
button.warnbtn{background:var(--warn-soft);border-color:var(--warn);color:var(--warn);font-weight:600}
button.warnbtn:hover:not(:disabled){background:var(--warn);color:#111}
button.dng{background:var(--bad-soft);border-color:var(--bad);color:var(--bad);font-weight:600}
button.dng:hover:not(:disabled){background:var(--bad);color:#fff}
button.ghost{background:transparent;border-color:var(--border);color:var(--muted)}
button.ghost:hover:not(:disabled){color:var(--fg);background:var(--raised);border-color:var(--input-border)}
button.sm{min-height:28px;padding:3px 10px;font-size:12px;border-radius:7px}
input,select{min-height:38px;padding:7px 11px;border:1px solid var(--border);border-radius:8px;background:var(--soft);color:var(--fg);font-size:13.5px;width:100%;transition:border-color .14s,box-shadow .14s}
input:hover,select:hover{border-color:var(--input-border)}
input:focus-visible,select:focus-visible,button:focus-visible{outline:none;border-color:var(--acc);box-shadow:0 0 0 3px var(--ring)}
input[type=checkbox]{width:16px;height:16px;min-height:0;accent-color:var(--acc);flex:none}
select{appearance:none;-webkit-appearance:none;padding-inline-end:30px;cursor:pointer;background:var(--soft) url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 10 10'%3E%3Cpath d='M2 3.5 5 6.5 8 3.5' fill='none' stroke='%239aa7bd' stroke-width='1.5' stroke-linecap='round'/%3E%3C/svg%3E") no-repeat right 10px center/10px 10px}

/* Header */
header{position:sticky;top:0;z-index:10;display:flex;align-items:center;gap:12px 16px;flex-wrap:wrap;padding:11px 22px;background:var(--surface);border-bottom:1px solid var(--border);backdrop-filter:blur(10px)}
.brand{display:flex;align-items:center;gap:10px;min-width:0}
.brand-mark{width:30px;height:30px;flex:none;filter:drop-shadow(0 2px 8px rgba(56,189,248,.28))}
.brand-txt{display:flex;flex-direction:column;line-height:1.15}
.brand-name{display:flex;align-items:center;gap:7px;font-size:15.5px;font-weight:700;letter-spacing:-.2px}
.ver{font-size:10.5px;font-weight:600;color:var(--acc);background:var(--acc-soft);border:1px solid var(--ring);padding:1px 7px;border-radius:99px}
.brand-sub{font-size:11px;color:var(--dim)}
.sp{flex:1}
.hwchips{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.chip{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:8px;border:1px solid var(--border);background:var(--soft);font-size:12px;color:var(--muted);white-space:nowrap}
.chip b{color:var(--fg);font-weight:600}
.chip .dot{width:7px;height:7px;border-radius:50%;background:var(--ok);flex:none}
.chip .ktag{font-size:10px;font-weight:700;letter-spacing:.4px;text-transform:uppercase;padding:0 5px;border-radius:4px;border:1px solid var(--border)}
.chip .ktag.ok{color:var(--ok);border-color:var(--ok);background:var(--ok-soft)}
.chip .ktag.warn{color:var(--warn);border-color:var(--warn);background:var(--warn-soft)}
.status-pill{display:inline-flex;align-items:center;gap:7px;padding:5px 12px;border-radius:99px;border:1px solid var(--border);background:var(--soft);font-size:12px;font-weight:600;color:var(--muted)}
.status-pill .dot{width:8px;height:8px;border-radius:50%;background:var(--dim)}
.status-pill.running{color:var(--ok);border-color:var(--ok);background:var(--ok-soft)}.status-pill.running .dot{background:var(--ok);box-shadow:0 0 8px var(--ok)}
.status-pill.starting{color:var(--warn);border-color:var(--warn);background:var(--warn-soft)}.status-pill.starting .dot{background:var(--warn);animation:pulse 1s infinite}
.status-pill.error{color:var(--bad);border-color:var(--bad);background:var(--bad-soft)}.status-pill.error .dot{background:var(--bad)}
@keyframes pulse{50%{opacity:.3}}
.iconbtn{min-height:34px;width:34px;padding:0;border-radius:8px;background:var(--soft);border-color:var(--border);color:var(--muted)}
.iconbtn:hover:not(:disabled){color:var(--fg)}

/* Shell */
.shell{max-width:1380px;margin:0 auto;padding:18px 22px 32px}
#auth{display:none;align-items:center;flex-wrap:wrap;gap:10px;padding:12px 16px;margin-bottom:16px;border-radius:12px;border:1px solid var(--warn);background:var(--surface)}
#auth input{flex:1;min-width:200px}
#toast{display:none;padding:10px 14px;margin-bottom:16px;border-radius:10px;border:1px solid var(--bad);background:var(--bad-soft);color:var(--bad);font-size:13px;font-weight:500}
.layout{display:grid;grid-template-columns:332px minmax(0,1fr);gap:18px;align-items:stretch}
.panel{background:var(--surface);border:1px solid var(--border);border-radius:14px;box-shadow:var(--shadow);min-width:0}

/* Left Sidebar: Model Library */
.library{position:sticky;top:68px;display:flex;flex-direction:column;max-height:calc(100vh - 88px);padding:14px}
.lib-head{display:flex;align-items:center;justify-content:space-between;margin-bottom:10px}
.lib-head h2{margin:0;font-size:14px;font-weight:700;letter-spacing:-.1px}
.lib-count{font-size:11.5px;color:var(--dim)}
.search-wrap{position:relative;margin-bottom:10px}
.search-wrap svg{position:absolute;left:10px;top:50%;transform:translateY(-50%);color:var(--dim);pointer-events:none}
.search-wrap input{padding-left:32px;min-height:34px;font-size:13px}
.seg{display:flex;gap:3px;padding:3px;border-radius:9px;background:var(--soft);border:1px solid var(--border);margin-bottom:12px}
.seg button{flex:1;min-height:28px;padding:3px 8px;border:0;border-radius:6px;background:transparent;color:var(--muted);font-size:12px;font-weight:500}
.seg button:hover{color:var(--fg);background:var(--raised)}
.seg button.on{background:var(--overlay);color:var(--fg);box-shadow:0 1px 2px rgba(0,0,0,.22)}
.lib-list{display:flex;flex-direction:column;gap:12px;overflow-y:auto;padding-right:2px}
.grp-h{display:flex;align-items:center;gap:7px;padding:2px 6px 4px;font-size:11px;font-weight:700;letter-spacing:.07em;text-transform:uppercase;color:var(--dim)}
.grp-h svg{width:14px;height:14px;flex:none}
.grp-items{display:flex;flex-direction:column;gap:4px}
.mitem{position:relative;display:grid;grid-template-columns:22px minmax(0,1fr);gap:2px 9px;align-items:center;width:100%;text-align:left;padding:9px 10px;border-radius:10px;border:1px solid transparent;background:transparent;min-height:0;font-weight:400}
.mitem:hover{background:var(--raised);border-color:var(--border)}
.mitem.sel{background:var(--raised);border-color:var(--acc);box-shadow:0 0 0 1px var(--acc-soft)}
.mitem .ico{grid-row:1/3;width:22px;height:22px;display:flex;align-items:center;justify-content:center}
.mitem .ico svg{width:20px;height:20px}
.mitem .top{display:flex;align-items:center;gap:6px;min-width:0}
.mitem .nm{font-size:13px;font-weight:600;color:var(--fg);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.mitem .bot{display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:11.5px;color:var(--dim)}
.mitem .st{display:inline-flex;align-items:center;gap:5px;font-size:11px;font-weight:600;white-space:nowrap}
.mitem .st i{width:6px;height:6px;border-radius:50%;display:inline-block}
.st.run{color:var(--ok)}.st.run i{background:var(--ok);box-shadow:0 0 6px var(--ok)}
.st.ok{color:var(--ok)}.st.ok i{background:var(--ok)}
.st.dl{color:var(--warn)}.st.dl i{background:var(--warn)}
.st.no{color:var(--dim)}.st.no i{border:1px solid var(--dim)}
.pick{font-size:10px;font-weight:700;padding:1px 6px;border-radius:99px;color:var(--acc);background:var(--acc-soft);border:1px solid var(--ring);flex:none}

/* Right Workspace */
.workspace{display:flex;flex-direction:column;gap:16px}
#session:empty{display:none}
.ws-card{padding:20px 22px}
.lib-foot{margin-top:auto;padding-top:12px;border-top:1px solid var(--border);font-size:11.5px;color:var(--dim);display:flex;align-items:center;justify-content:space-between;gap:8px}

/* Active Session Banner */
.session{padding:16px 20px}
.session.running{border-color:rgba(52,211,153,.45)}
.session.starting{border-color:rgba(245,158,11,.45)}
.session.error{border-color:rgba(248,113,113,.45)}
.sess-top{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
.sess-title{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.sess-title h2{margin:0;font-size:16px;font-weight:700}
.sess-meta{display:flex;align-items:center;gap:8px 14px;flex-wrap:wrap;margin-top:4px;font-size:12.5px;color:var(--muted)}
.sess-meta b{color:var(--fg);font-weight:600}
.kvwrap{margin-top:14px;padding:10px 12px;border-radius:10px;background:var(--soft);border:1px solid var(--border)}
.kvhead{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;font-size:12px;color:var(--muted);margin-bottom:7px}
.kvbar{position:relative;height:10px;border-radius:99px;background:var(--raised);border:1px solid var(--border);overflow:visible}
.kvbar i{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,var(--ok),#10b981);transition:width .35s}
.kvbar.amber i{background:linear-gradient(90deg,var(--warn),#fbbf24)}
.kvbar.red i{background:linear-gradient(90deg,var(--bad),#ef4444)}
.kvbar u{position:absolute;top:-4px;bottom:-4px;width:2px;background:var(--fg);border-radius:2px}
.agents{margin-top:14px;padding-top:14px;border-top:1px solid var(--border)}
.ag-head{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:8px}
.ag-head span{font-size:11.5px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:var(--dim)}
.ag-tabs{display:flex;flex-wrap:wrap;gap:4px}
.ag-tabs button{min-height:26px;padding:2px 10px;font-size:12px;border-radius:99px;background:var(--soft);border-color:var(--border);color:var(--muted)}
.ag-tabs button.on{background:var(--acc-soft);border-color:var(--acc);color:var(--acc);font-weight:600}

/* Selected Recipe Hero */
.hero{display:flex;align-items:flex-start;gap:14px;justify-content:space-between;flex-wrap:wrap}
.hero-left{display:flex;align-items:flex-start;gap:13px;min-width:0}
.hero-ico{width:42px;height:42px;border-radius:11px;background:var(--raised);border:1px solid var(--border);display:flex;align-items:center;justify-content:center;flex:none}
.hero-ico svg{width:26px;height:26px}
.hero h1{margin:0;font-size:20px;font-weight:700;letter-spacing:-.3px;line-height:1.25}
.hero-sub{color:var(--muted);font-size:13px;margin-top:2px}
.badges{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
.badge{display:inline-flex;align-items:center;gap:5px;font-size:11px;font-weight:600;padding:2px 9px;border-radius:99px;border:1px solid var(--border);background:var(--soft);color:var(--muted)}
.badge.acc{color:var(--acc);border-color:var(--ring);background:var(--acc-soft)}
.badge.ok{color:var(--ok);border-color:var(--ok);background:var(--ok-soft)}
.badge.warn{color:var(--warn);border-color:var(--warn);background:var(--warn-soft)}
.badge.bad{color:var(--bad);border-color:var(--bad);background:var(--bad-soft)}

/* Fact Metrics Strip */
.facts{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-top:16px}
.fact{padding:10px 12px;border-radius:10px;background:var(--soft);border:1px solid var(--border)}
.fact span{display:block;font-size:10.5px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:var(--dim)}
.fact b{display:block;margin-top:3px;font-size:14.5px;font-weight:700;color:var(--fg)}
.fact small{display:block;margin-top:1px;font-size:11px;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}

/* Guided Steps */
.step{margin-top:18px;padding-top:16px;border-top:1px solid var(--border)}
.step-h{display:flex;align-items:center;gap:8px;margin-bottom:10px}
.step-n{width:20px;height:20px;border-radius:50%;background:var(--acc-soft);border:1px solid var(--ring);color:var(--acc);font-size:11px;font-weight:700;display:inline-flex;align-items:center;justify-content:center;flex:none}
.step-n.done{background:var(--ok-soft);border-color:var(--ok);color:var(--ok)}
.step-h h3{margin:0;font-size:12px;font-weight:700;letter-spacing:.07em;text-transform:uppercase;color:var(--muted)}
.step-h .hint{margin-left:auto;font-size:12px;color:var(--dim)}

/* Availability / Files Banner */
.avail{display:flex;flex-direction:column;gap:10px;padding:12px 14px;border-radius:10px;background:var(--soft);border:1px solid var(--border)}
.avail.ok{border-color:rgba(52,211,153,.35)}.avail.dl{border-color:rgba(245,158,11,.35)}.avail.dlg{border-color:rgba(56,189,248,.4)}.avail.bad{border-color:rgba(248,113,113,.35)}
.avail-top{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.avail-lead{display:inline-flex;align-items:center;gap:8px;font-weight:600;font-size:13px}
.avail-lead .dot{width:8px;height:8px;border-radius:50%}
.avail.ok .dot{background:var(--ok)}.avail.dl .dot{background:var(--warn)}.avail.dlg .dot{background:var(--acc);animation:pulse 1s infinite}.avail.bad .dot{background:var(--bad)}
.parts{display:flex;flex-wrap:wrap;gap:7px;align-items:center}
.part{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:99px;font-size:12px;border:1px solid var(--border);background:var(--surface)}
.part.ok{color:var(--ok);border-color:var(--ok);background:var(--ok-soft)}
button.part{min-height:28px;color:var(--acc);border-color:var(--ring);background:var(--acc-soft)}
button.part:hover:not(:disabled){border-color:var(--acc);background:var(--overlay)}
.loadbar{height:5px;border-radius:99px;background:var(--raised);overflow:hidden}
.loadbar i{display:block;height:100%;width:35%;border-radius:99px;background:linear-gradient(90deg,var(--acc),var(--acc2));animation:slide 1.5s ease-in-out infinite}
@keyframes slide{0%{transform:translateX(-110%)}100%{transform:translateX(310%)}}
.warnbox{display:flex;align-items:flex-start;gap:9px;padding:10px 12px;margin-top:10px;border-radius:9px;border:1px solid var(--warn);background:var(--warn-soft);color:var(--warn);font-size:12.5px}
.warnbox svg{margin-top:2px}

/* Configuration Form */
.fields{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px 16px}
.field{display:flex;flex-direction:column;gap:4px}
.field.full{grid-column:1/-1}
.field label{font-size:12px;font-weight:600;color:var(--muted);display:flex;justify-content:space-between;gap:8px}
.field .subh{font-size:11.5px;color:var(--dim)}
.presets{display:flex;flex-wrap:wrap;gap:5px;margin-top:4px}
.presets button{min-height:24px;padding:1px 9px;font-size:11.5px;border-radius:6px;background:var(--soft);border-color:var(--border);color:var(--muted)}
.presets button.on{border-color:var(--acc);color:var(--acc);background:var(--acc-soft)}
.chkrow{display:flex;align-items:center;justify-content:flex-start!important;gap:9px;padding:9px 12px;border-radius:8px;border:1px solid var(--border);background:var(--soft);font-size:13px;font-weight:500!important;color:var(--fg)!important;cursor:pointer}
.chkrow:hover{border-color:var(--input-border)}
.speedstrip{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-top:10px;padding:8px 12px;border-radius:9px;background:var(--soft);border:1px solid var(--border);font-size:12.5px;color:var(--muted)}
.speedstrip b{color:var(--fg);font-weight:600}

/* Primary Action Footer */
.action-bar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-top:18px;padding-top:16px;border-top:1px solid var(--border)}
.action-bar .pri,.action-bar .warnbtn{min-width:210px;min-height:42px;font-size:14px;padding:9px 18px}
.action-guide{font-size:12.5px;color:var(--muted);flex:1;min-width:180px}
.cmdbox{position:relative;margin-top:12px}
.cmdbox pre{margin:0;padding:11px 74px 11px 13px;border-radius:9px;background:var(--soft);border:1px solid var(--border);font-size:12px;line-height:1.45;white-space:pre-wrap;word-break:break-all;max-height:180px;overflow:auto;color:var(--fg)}
.cmdbox button{position:absolute;top:7px;right:7px}

/* Console Drawer */
.console{overflow:hidden}
.console summary{display:flex;align-items:center;gap:8px;padding:12px 16px;cursor:pointer;font-size:13px;font-weight:600;list-style:none;user-select:none}
.console summary::-webkit-details-marker{display:none}
.console summary .chev{transition:transform .15s;color:var(--dim)}
.console[open] summary .chev{transform:rotate(90deg)}
.console-body{padding:0 16px 14px;border-top:1px solid var(--border)}
.logbar{display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:10px 0}
.logbar label{display:inline-flex;align-items:center;gap:5px;font-size:12px;color:var(--muted)}
#log{margin:0;height:220px;overflow:auto;padding:11px 12px;border-radius:9px;background:var(--soft);border:1px solid var(--border);font-size:12px;line-height:1.45;white-space:pre-wrap;word-break:break-all;color:var(--muted)}
.empty{padding:24px;text-align:center;color:var(--dim);font-size:13px}
.errline{margin-top:10px;padding:9px 12px;border-radius:8px;border:1px solid var(--bad);background:var(--bad-soft);color:var(--bad);font-size:12.5px;white-space:pre-wrap}

@media (max-width:940px){.layout{grid-template-columns:1fr}.library{position:static;max-height:none}.facts{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:600px){header{padding:10px 14px}.shell{padding:14px}.fields{grid-template-columns:1fr}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
</head>
<body>
<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
  <linearGradient id="xs-top" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#9ef0ff"/><stop offset=".45" stop-color="#3ad7ff"/><stop offset="1" stop-color="#3c6bff"/></linearGradient>
  <linearGradient id="xs-side" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#3c6bff"/><stop offset="1" stop-color="#1b2f86"/></linearGradient>
  <linearGradient id="qwen-g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#7c3aed"/><stop offset="1" stop-color="#6366f1"/></linearGradient>
  <linearGradient id="ds-g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#38bdf8"/><stop offset="1" stop-color="#2563eb"/></linearGradient>
  <linearGradient id="gem-g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#34d399"/><stop offset="1" stop-color="#0ea5e9"/></linearGradient>
  <linearGradient id="llm-g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#60a5fa"/><stop offset="1" stop-color="#3b82f6"/></linearGradient>
  <symbol id="logo-xs" viewBox="0 0 128 128"><g transform="scale(2) rotate(45 32 32)"><rect x="12" y="12" width="18.5" height="18.5" rx="3" fill="url(#xs-top)"/><rect x="13.4" y="13.4" width="15.7" height="15.7" rx="2.2" fill="none" stroke="#fff" stroke-opacity=".35" stroke-width=".6"/><rect x="33.5" y="12" width="18.5" height="18.5" rx="3" fill="url(#xs-side)"/><rect x="12" y="33.5" width="18.5" height="18.5" rx="3" fill="url(#xs-side)" opacity=".85"/><rect x="34.4" y="34.4" width="16.7" height="16.7" rx="2.4" fill="#3ad7ff" fill-opacity=".08" stroke="url(#xs-top)" stroke-width="1.8"/></g></symbol>
  <symbol id="f-qwen" viewBox="0 0 24 24"><path fill="url(#qwen-g)" d="M12.6 1.34l1.17 2.08c.03.05.09.09.16.09h5.55c.17 0 .32.11.45.33l1.45 2.57c.19.34.24.48.02.84l-1.13 1.96c-.1.2-.22.28-.04.51l2.65 4.64c.17.3.11.49-.04.77l-1.33 2.34c-.16.27-.35.37-.68.37h-2.33a.1.1 0 00-.08.05l-2.7 4.74c-.17.29-.38.36-.73.36h-3.02a.54.54 0 01-.46-.27l-1.34-2.32a.09.09 0 00-.08-.05H4.98c-.29.03-.55 0-.8-.09L2.57 17.5a.54.54 0 010-.54l1.2-2.12a.2.2 0 000-.2L1.11 9.98c-.16-.31-.17-.5.1-.97L2.6 6.57c.13-.23.3-.33.58-.33h2.59a.12.12 0 00.11-.06l2.8-4.9a.49.49 0 01.42-.24l2.6-.01c.34 0 .72.03.9.34zm-3.43.4a.06.06 0 00-.05.03L6.25 6.79a.16.16 0 01-.13.08H3.25c-.06 0-.07.02-.04.07l5.81 10.16c.03.04.01.06-.03.06l-2.8.02a.22.22 0 00-.2.11l-1.32 2.31c-.04.08-.02.12.07.12l5.72.01c.04 0 .08.02.1.06l1.4 2.45c.05.08.09.08.14 0l5.79-10.14a.06.06 0 01.1 0l1.42 2.53c.02.04.06.06.11.06l2.76-.02c.04 0 .05-.03.03-.06l-2.9-5.09a.11.11 0 010-.11l1.41-2.48c.02-.04.01-.06-.03-.06H9.2c-.06 0-.07-.03-.04-.08l1.43-2.5a.11.11 0 000-.11L9.22 1.77a.06.06 0 00-.05-.03zm6.29 8.02c.05 0 .06.02.03.06l-3.44 6.05a.06.06 0 01-.1 0L8.5 9.84c-.02-.03-.01-.05.03-.05l6.93-.03z"/></symbol>
  <symbol id="f-deepseek" viewBox="0 0 24 24"><path fill="url(#ds-g)" d="M4.2 14.5c.8-3.8 4.4-6.9 8.8-6.9 2.3 0 4.3.8 5.7 2.1.7-.9 1.6-1.5 2.6-1.7-.4 1.6-.9 2.9-1.7 3.9.4 1 .6 2.1.5 3.3-.4 3.4-3.7 5.8-8.1 5.8-4.7 0-8.6-2.5-7.8-6.5zm4.6-2.1a1.4 1.4 0 100 2.8 1.4 1.4 0 000-2.8z"/><path fill="none" stroke="url(#ds-g)" stroke-width="1.6" stroke-linecap="round" d="M2.5 11.5c1.5-4.3 5.7-7.2 10.6-7.2"/></symbol>
  <symbol id="f-gemma" viewBox="0 0 24 24"><path fill="url(#gem-g)" d="M12 2c.7 5.2 4.8 9.3 10 10-5.2.7-9.3 4.8-10 10-.7-5.2-4.8-9.3-10-10 5.2-.7 9.3-4.8 10-10z"/></symbol>
  <symbol id="f-llama" viewBox="0 0 24 24"><path fill="none" stroke="url(#llm-g)" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round" d="M6.8 6C3.5 6 2 9.4 2 12.6c0 3 1.6 5.4 4.1 5.4 2.5 0 4.2-2.2 5.9-5.5 1.7-3.3 3.4-5.5 5.6-5.5 2.4 0 4.4 2.2 4.4 5.5 0 3.2-1.7 5.5-4.1 5.5-2.3 0-4.1-2-5.9-5.5C10.3 9 8.9 6 6.8 6z"/></symbol>
  <symbol id="i-search" viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></symbol>
  <symbol id="i-sun" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></symbol>
  <symbol id="i-copy" viewBox="0 0 24 24"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 012-2h8"/></symbol>
  <symbol id="i-check" viewBox="0 0 24 24"><path d="M4.5 12.5l5 5L19.5 6.5"/></symbol>
  <symbol id="i-dl" viewBox="0 0 24 24"><path d="M12 3v12M7 10l5 5 5-5M4 20h16"/></symbol>
  <symbol id="i-play" viewBox="0 0 24 24"><path d="M7 4l13 8-13 8z"/></symbol>
  <symbol id="i-stop" viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="1.5"/></symbol>
  <symbol id="i-warn" viewBox="0 0 24 24"><path d="M12 3l10 18H2z"/><path d="M12 10v4.5M12 17.5v.5"/></symbol>
  <symbol id="i-term" viewBox="0 0 24 24"><path d="M4 17l6-5-6-5M12 19h8"/></symbol>
  <symbol id="i-chev" viewBox="0 0 24 24"><path d="M9 6l6 6-6 6"/></symbol>
  <symbol id="i-gpu" viewBox="0 0 24 24"><rect x="3" y="6" width="18" height="12" rx="2"/><circle cx="9" cy="12" r="2.2"/><circle cx="15.5" cy="12" r="2.2"/><path d="M7 18v2M12 18v2M17 18v2"/></symbol>
  <symbol id="i-ram" viewBox="0 0 24 24"><rect x="3" y="7" width="18" height="10" rx="1.5"/><path d="M7 17v2M11 17v2M15 17v2M17 17v2M7 10v4M12 10v4M17 10v4"/></symbol>
  <symbol id="i-disk" viewBox="0 0 24 24"><rect x="4" y="4" width="16" height="16" rx="2"/><circle cx="12" cy="11" r="3"/><path d="M8 17h8"/></symbol>
</defs></svg>

<header>
  <div class="brand">
    <svg class="brand-mark"><use href="#logo-xs"/></svg>
    <div class="brand-txt">
      <div class="brand-name">xe-serve <span class="ver" id="ver">v0.15.0</span></div>
      <div class="brand-sub">Intel Arc Xe2 Launcher</div>
    </div>
  </div>
  <div class="sp"></div>
  <div class="hwchips" id="hw"></div>
  <span class="status-pill" id="pill"><span class="dot"></span><span id="pilltxt">Connecting…</span></span>
  <button class="iconbtn" id="theme" title="Toggle light / dark theme" aria-label="Toggle theme"><svg class="i"><use href="#i-sun"/></svg></button>
</header>

<main class="shell">
  <div id="auth"><span>This launcher requires an API key.</span><input type="password" id="keyin" placeholder="Bearer API key" autocomplete="off"><button class="pri" data-act="savekey">Unlock</button></div>
  <div id="toast" role="alert"></div>
  <div class="layout">
    <aside class="panel library">
      <div class="lib-head"><h2>Model Library</h2><span class="lib-count" id="libcnt"></span></div>
      <div class="search-wrap"><svg class="i"><use href="#i-search"/></svg><input type="search" id="search" placeholder="Search model or quant…"></div>
      <div class="seg" id="filters"></div>
      <div class="lib-list" id="liblist"></div>
      <div class="lib-foot"><span>Pure C++20 · Level-Zero</span><span class="mono" id="libfoot">Xe2 0-spill</span></div>
    </aside>
    <section class="workspace">
      <div id="session"></div>
      <div class="panel ws-card" id="ws"></div>
      <details class="panel console" id="conbox">
        <summary><svg class="i chev"><use href="#i-chev"/></svg><svg class="i"><use href="#i-term"/></svg><span>Live Console</span><span class="lib-count" id="constat" style="margin-left:auto"></span></summary>
        <div class="console-body">
          <div class="logbar">
            <div class="ag-tabs" id="logtabs"></div>
            <span class="sp"></span>
            <span class="lib-count mono" id="dlstat"></span>
            <label><input type="checkbox" id="auto" checked> Auto-scroll</label>
            <button class="sm ghost" data-act="copylog"><svg class="i"><use href="#i-copy"/></svg>Copy</button>
            <button class="sm dng" data-act="dlcancel" id="dlcancel" hidden>Cancel download</button>
          </div>
          <pre id="log" class="mono"></pre>
        </div>
      </details>
    </section>
  </div>
</main>

<script>
"use strict";
const $=(s,r)=>(r||document).querySelector(s);
const esc=s=>String(s==null?"":s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const store={get(k){try{return localStorage.getItem(k)}catch(e){return null}},set(k,v){try{localStorage.setItem(k,v)}catch(e){}}};
const ic=n=>'<svg class="i"><use href="#i-'+n+'"/></svg>';
const famIco=f=>{const k=famKey({family:f});return'<svg><use href="#f-'+k+'"/></svg>'};

let ST=null,KEY=store.get("xe-key")||"",FILT="all",QUERY="",SEL="",AGENT="claude",LOGTAB="server",OV={},SHOW_CLI=false,SHOW_HF=false,needKey=false,offline=false,timer=0,lastLog="",lastSig="",autoOpenedCon=false;
const AGENTS=[["claude","Claude Code"],["codex","Codex"],["opencode","OpenCode"],["pi","Pi"],["curl","curl"]];
const FAM_META={qwen:["Qwen","qwen"],deepseek:["DeepSeek","deepseek"],gemma:["Gemma","gemma"],llama:["Llama","llama"]};

function applyTheme(t){const r=document.documentElement;if(t==="light"||t==="dark")r.setAttribute("data-theme",t)}
function toggleTheme(){const r=document.documentElement;const cur=r.getAttribute("data-theme")||"dark";const n=cur==="dark"?"light":"dark";store.set("xe-theme",n);applyTheme(n)}
applyTheme(store.get("xe-theme"));

function toast(m){const t=$("#toast");t.textContent=m;t.style.display="block";clearTimeout(toast.h);toast.h=setTimeout(()=>{t.style.display="none"},8000)}
function showAuth(on){$("#auth").style.display=on?"flex":"none"}
async function api(path,body){
  const h={};if(body!==undefined)h["Content-Type"]="application/json";if(KEY)h.Authorization="Bearer "+KEY;
  const r=await fetch(path,{method:body===undefined?"GET":"POST",headers:h,body:body===undefined?undefined:JSON.stringify(body)});
  if(r.status===401){needKey=true;showAuth(true);throw new Error("auth")}
  let j=null;try{j=await r.json()}catch(e){}
  if(!r.ok){const m=j&&(j.error||j.message);throw new Error(m?(typeof m==="string"?m:JSON.stringify(m)):"HTTP "+r.status)}
  return j;
}
async function refresh(){
  if(needKey)return;
  try{ST=await api("/api/state");offline=false;showAuth(false);pickDefault();render()}
  catch(e){if(e.message!=="auth"){offline=true;renderHead()}}
}
function schedule(){clearTimeout(timer);timer=setTimeout(async()=>{await refresh();schedule()},document.hidden?10000:2000)}
async function act(path,body){
  try{await api(path,body)}catch(e){if(e.message!=="auth")toast(e.message);return}
  await refresh();
}
function copyText(t,btn){
  if(navigator.clipboard&&window.isSecureContext){navigator.clipboard.writeText(t).catch(()=>fb(t))}else fb(t);
  function fb(s){const a=document.createElement("textarea");a.value=s;a.style.position="fixed";a.style.opacity="0";document.body.appendChild(a);a.select();try{document.execCommand("copy")}catch(e){}a.remove()}
  if(btn){const old=btn.innerHTML;btn.innerHTML=ic("check")+"Copied";setTimeout(()=>{btn.innerHTML=old},1200)}
}
const num=(v,d)=>v==null||v===""||isNaN(+v)?d:+v;
const gb=v=>v==null?"–":(Math.round(+v*10)/10)+" GB";
function fmtUp(s){s=Math.max(0,Math.floor(s||0));const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return h?h+"h "+String(m).padStart(2,"0")+"m":m?m+"m "+String(s%60).padStart(2,"0")+"s":s+"s"}
const srvOn=()=>ST&&ST.server&&(ST.server.status==="running"||ST.server.status==="starting");
const recipeOf=id=>ST&&(ST.recipes||[]).find(r=>r.id===id);
function famKey(r){const f=((r&&r.family)||(r&&r.name)||"").toLowerCase();return f.includes("qwen")?"qwen":f.includes("deepseek")?"deepseek":f.includes("gemma")?"gemma":"llama"}

function pickDefault(){
  const rs=(ST&&ST.recipes)||[];
  if(!rs.length)return;
  if(SEL&&recipeOf(SEL))return;
  if(srvOn()&&ST.server.recipe_id&&recipeOf(ST.server.recipe_id)){SEL=ST.server.recipe_id;return}
  const instRec=rs.find(r=>r.installed&&r.recommended);
  const rec=rs.find(r=>r.recommended);
  SEL=(instRec||rec||rs[0]).id;
}

function ovOf(r){
  const d=r.defaults||{};
  const base={max_seq:d.max_seq,moe_host_gb:d.moe_host_gb,kv_quant:d.kv_quant,spec_k:d.spec_k,compact_threshold:d.compact_threshold,port:ST.serve_port||8000,expose_lan:ST.serve_host==="0.0.0.0"};
  return Object.assign(base,OV[r.id]||{});
}
function cmdFor(r){
  const o=ovOf(r),d=r.defaults||{},add=[];
  let c=r.serve_cmd||("xe-serve serve "+(r.serve_args||[]).join(" "));
  if(o.max_seq!=null&&o.max_seq!==d.max_seq)add.push("--max-seq "+o.max_seq);
  if(d.moe_host_gb>=0&&o.moe_host_gb!=null&&o.moe_host_gb!==d.moe_host_gb)add.push("--moe-host-gb "+o.moe_host_gb);
  if(d.kv_quant&&o.kv_quant&&o.kv_quant!==d.kv_quant)add.push("--kv-quant "+o.kv_quant);
  const sf={mtp:"--mtp-k",dflash:"--dflash-k",dspark:"--dspark"}[d.spec_mode];
  if(sf&&o.spec_k!=null&&o.spec_k!==d.spec_k)add.push(sf+" "+o.spec_k);
  if(o.compact_threshold!=null&&o.compact_threshold!==d.compact_threshold)add.push("--compact-threshold "+o.compact_threshold);
  if(o.port&&o.port!==(ST.serve_port||8000))add.push("--port "+o.port);
  if(o.expose_lan&&ST.serve_host!=="0.0.0.0")add.push("--host 0.0.0.0");
  return add.length?c+" "+add.join(" "):c;
}

function renderHead(){
  const s=ST&&ST.server,h=ST&&ST.hardware;
  if(ST&&ST.version)$("#ver").textContent=String(ST.version).charAt(0)==="v"?ST.version:"v"+ST.version;
  if(h){
    let lbl=String(h.card_label||"Intel Arc GPU");
    if(!/^\d+x\s/i.test(lbl)&&(h.gpus||0)>1)lbl=h.gpus+"× "+lbl;
    const gpu='<span class="chip">'+ic("gpu")+'<b>'+esc(lbl)+'</b> · '+gb(h.total_vram_gb)+'</span>';
    const ram='<span class="chip">'+ic("ram")+'RAM <b>'+gb(h.host_ram_gb)+'</b>'+(h.host_ram_avail_gb!=null?' ('+gb(h.host_ram_avail_gb)+' free)':'')+'</span>';
    const sk=h.storage_kind||"";
    const disk='<span class="chip">'+ic("disk")+'Disk <b>'+gb(h.disk_free_gb)+'</b> free'+(sk&&sk!=="unknown"?' <span class="ktag '+(/nvme/i.test(sk)?"ok":"warn")+'">'+esc(sk)+'</span>':'')+'</span>';
    $("#hw").innerHTML=gpu+ram+disk;
  }
  let cls="",txt="Stopped";
  if(offline)txt="Offline";
  else if(!ST)txt="Connecting…";
  else{const st=s.status;cls=st;txt=st==="running"?"Running :"+(s.port||ST.serve_port):st==="starting"?"Starting…":st==="error"?"Error":"Stopped"}
  $("#pill").className="status-pill "+cls;$("#pilltxt").textContent=txt;
}

function renderSession(){
  const el=$("#session");
  if(!ST||ST.server.status==="stopped"){el.innerHTML="";return}
  const s=ST.server,hl=s.health||{},r=recipeOf(s.recipe_id);
  const max=hl.effective_max_seq||hl.kv_pool_capacity_tokens||0,used=hl.kv_pool_used_tokens||0;
  const pct=max?Math.min(100,used/max*100):0,tick=max&&hl.compact_at_tokens?Math.min(100,hl.compact_at_tokens/max*100):0;
  const cls=hl.compact_at_tokens&&used>=hl.compact_at_tokens?"red":(tick&&pct>=tick*0.8)?"amber":"";
  const host=location.hostname||"127.0.0.1",port=s.port||ST.serve_port||8000;
  const ep="http://"+host+":"+port+"/v1";
  const name=r?r.name:(s.recipe_id||"Active model");
  const stLbl=s.status==="running"?"Live":s.status==="starting"?"Starting…":"Exited";
  let kv="";
  if(s.status==="running"&&hl.reachable){
    kv='<div class="kvwrap"><div class="kvhead"><span>KV context budget</span><span class="mono">'+used.toLocaleString()+' / '+max.toLocaleString()+' tok'+(hl.kv_pool_free_tokens!=null?' · '+hl.kv_pool_free_tokens.toLocaleString()+' free':'')+(hl.compact_at_tokens?' · compact @ '+hl.compact_at_tokens.toLocaleString():'')+' · active '+(hl.active_requests||0)+'</span></div><div class="kvbar '+cls+'"><i style="width:'+pct.toFixed(1)+'%"></i>'+(tick?'<u style="left:'+tick.toFixed(1)+'%" title="Auto-compact threshold"></u>':'')+'</div></div>';
  }else if(s.status==="starting"){
    kv='<div class="kvwrap"><div class="kvhead"><span>Loading weights &amp; warming Xe2 kernels…</span><span>Check Live Console below</span></div><div class="loadbar"><i></i></div></div>';
  }
  const ag=ST.agents||{};
  let agv=ag[AGENT]==null?"":typeof ag[AGENT]==="string"?ag[AGENT]:JSON.stringify(ag[AGENT],null,2);
  if(ST.serve_port&&port!==ST.serve_port)agv=agv.replace(new RegExp("--port\\s+"+ST.serve_port,"g"),"--port "+port).replace(new RegExp(":"+ST.serve_port+"/v1","g"),":"+port+"/v1");
  const agents=s.status==="running"?'<div class="agents"><div class="ag-head"><span>Connect your coding agent</span><div class="ag-tabs">'+AGENTS.map(a=>'<button class="'+(a[0]===AGENT?"on":"")+'" data-act="agent" data-v="'+a[0]+'">'+a[1]+'</button>').join("")+'</div></div><div class="cmdbox"><pre>'+esc(agv)+'</pre><button class="sm" data-act="copy">'+ic("copy")+'Copy</button></div></div>':"";
  el.innerHTML='<div class="panel session '+esc(s.status)+'"><div class="sess-top"><div><div class="sess-title"><span class="status-pill '+esc(s.status)+'"><span class="dot"></span>'+stLbl+'</span><h2>'+esc(name)+'</h2></div><div class="sess-meta mono"><span>PID <b>'+esc(s.pid||"–")+'</b></span><span>up <b>'+fmtUp(s.uptime_s)+'</b></span><span><b>'+esc(ep)+'</b></span><button class="sm ghost" data-act="copyep" data-v="'+esc(ep)+'">'+ic("copy")+'Copy URL</button></div></div><button class="dng" data-act="stop">'+ic("stop")+'Stop server</button></div>'+kv+(s.last_error?'<div class="errline">'+esc(s.last_error)+'</div>':'')+agents+'</div>';
}

function renderLibrary(){
  const rs=(ST&&ST.recipes)||[],q=QUERY.trim().toLowerCase();
  const filtDefs=[["all","All"],["recommended","Recommended"],["ready","Ready"]];
  $("#filters").innerHTML=filtDefs.map(f=>'<button class="'+(f[0]===FILT?"on":"")+'" data-act="filt" data-v="'+f[0]+'">'+f[1]+'</button>').join("");
  const list=rs.filter(r=>{
    if(FILT==="recommended"&&!r.recommended)return false;
    if(FILT==="ready"&&!r.installed)return false;
    if(q&&!(r.name+" "+r.subtitle+" "+r.family+" "+r.id).toLowerCase().includes(q))return false;
    return true;
  });
  $("#libcnt").textContent=list.length+" of "+rs.length;
  if(!list.length){$("#liblist").innerHTML='<div class="empty">No matching models.</div>';return}
  const order=["qwen","deepseek","gemma","llama"];
  const by={};list.forEach(r=>{const k=famKey(r);(by[k]=by[k]||[]).push(r)});
  let html="";
  order.forEach(k=>{
    const items=by[k];if(!items||!items.length)return;
    html+='<div class="grp"><div class="grp-h">'+famIco(k)+'<span>'+FAM_META[k][0]+'</span></div><div class="grp-items">';
    items.forEach(r=>{
      const run=srvOn()&&ST.server.recipe_id===r.id;
      const st=run?["run","Running"]:r.installed?["ok","Ready"]:r.fits===false?["no","Too large"]:["dl","Download"];
      const meta=gb(r.vram_gb)+" VRAM"+(r.ram_gb?" · "+gb(r.ram_gb)+" RAM":"");
      html+='<button class="mitem'+(r.id===SEL?" sel":"")+'" data-act="sel" data-id="'+esc(r.id)+'">'+
        '<span class="ico">'+famIco(k)+'</span>'+
        '<span class="top"><span class="nm">'+esc(r.name)+'</span>'+(r.recommended?'<span class="pick">Pick</span>':'')+'</span>'+
        '<span class="bot"><span>'+esc(meta)+'</span><span class="st '+st[0]+'"><i></i>'+st[1]+'</span></span></button>';
    });
    html+='</div></div>';
  });
  $("#liblist").innerHTML=html;
}

function renderWorkspace(){
  const r=recipeOf(SEL);
  if(!r){$("#ws").innerHTML='<div class="empty">Select a model from the library.</div>';return}
  const s=ST.server,dl=ST.download||{},dlBusy=dl.status==="running",mine=srvOn()&&s.recipe_id===r.id,other=srvOn()&&!mine;
  const d=r.defaults||{},o=ovOf(r),ds=r.downloads||[],missing=ds.filter(x=>!x.installed);
  const missGb=missing.reduce((a,x)=>a+(+x.size_gb||0),0);

  // Hero badges
  const badges=[];
  if(r.recommended)badges.push('<span class="badge acc">'+esc(r.badge||"Recommended")+'</span>');
  else if(r.badge)badges.push('<span class="badge">'+esc(r.badge)+'</span>');
  badges.push(r.fits===false?'<span class="badge bad">Does not fit</span>':'<span class="badge ok">Fits hardware</span>');
  if(r.installed)badges.push('<span class="badge ok">Installed</span>');
  if(r.provenance)badges.push('<span class="badge">'+esc(r.provenance)+'</span>');

  // Facts strip
  const vramLbl=d.tp>=2?gb(r.vram_gb)+"/GPU":gb(r.vram_gb);
  const ctxLbl=(o.max_seq>=1048576?"1M":Math.round((o.max_seq||d.max_seq)/1024)+"K")+" ctx";
  const ramSub=r.family==="deepseek_v41"?"Pinned expert cache":(d.moe_host_gb>=0?"Expert cache + PLE":r.ram_gb?"Host PLE table":"Resident in VRAM");
  const specShort=d.spec_mode==="dspark"?"DSpark K="+d.spec_k:d.spec_mode==="dflash"?"Glimpse DFlash-"+d.spec_k:d.spec_mode==="mtp"?"1207 MTP-K"+d.spec_k:"Standard decode";
  const facts='<div class="facts">'+
    '<div class="fact"><span>GPU VRAM</span><b class="num">'+vramLbl+'</b><small>'+(d.tp>=2?"TP=2 sharded":d.pp==="auto"?"PP=auto pipeline":"Single GPU")+'</small></div>'+
    '<div class="fact"><span>Host RAM</span><b class="num">'+(r.ram_gb?gb(r.ram_gb):"Minimal")+'</b><small>'+ramSub+'</small></div>'+
    '<div class="fact"><span>Disk footprint</span><b class="num">'+gb(r.disk_gb)+'</b><small>'+(r.installed?"All parts ready":missGb?gb(missGb)+" to download":"Convert locally")+'</small></div>'+
    '<div class="fact"><span>Context &amp; Spec</span><b class="num">'+ctxLbl+'</b><small>'+specShort+'</small></div>'+
    '</div>'+(r.speed_hint?'<div class="speedstrip"><span><b>Measured speed:</b> '+esc(r.speed_hint)+'</span>'+(r.provenance?'<span class="badge">'+esc(r.provenance)+'</span>':'')+'</div>':'');

  // Step 1: Files & Availability
  const thisDl=dlBusy&&dl.recipe_id===r.id;
  const avCls=thisDl?"dlg":r.installed?"ok":r.fits===false?"bad":"dl";
  const avTxt=thisDl?"Downloading "+(dl.part_id||"files")+"…":r.installed?"Ready on disk":!ds.length?"Manual conversion required":"Download required"+(missGb?" · "+gb(missGb)+" missing":"");
  const pills=ds.map(p=>{
    if(p.installed)return'<span class="part ok">'+ic("check")+esc(p.label)+(p.size_gb?' · '+gb(p.size_gb):'')+'</span>';
    return'<button class="part" data-act="dl" data-id="'+esc(r.id)+'" data-part="'+esc(p.id)+'"'+(dlBusy?' disabled':'')+'>'+ic("dl")+esc(p.label)+(p.size_gb?' · '+gb(p.size_gb):'')+'</button>';
  }).join("");
  const cmds=missing.filter(x=>x.cmd).map(x=>x.cmd).join("\n");
  const availBtns=thisDl?'<button class="sm dng" data-act="dlcancel">Cancel download</button>':
    (missing.length&&!r.installed?'<button class="sm warnbtn" data-act="dl" data-id="'+esc(r.id)+'" data-part="all"'+(dlBusy?' disabled':'')+'>'+ic("dl")+'Download '+(missing.length>1?'all missing':'now')+'</button>':'')+
    (cmds?'<button class="sm ghost" data-act="togglehf">'+(SHOW_HF?"Hide":"Copy")+' hf commands</button>':'');
  const step1='<div class="step"><div class="step-h"><span class="step-n'+(r.installed?" done":"")+'">'+(r.installed?"✓":"1")+'</span><h3>Model Files</h3><span class="hint">'+esc(r.fit_note||"")+'</span></div>'+
    '<div class="avail '+avCls+'"><div class="avail-top"><span class="avail-lead"><span class="dot"></span>'+esc(avTxt)+'</span><div class="parts">'+availBtns+'</div></div>'+
    (thisDl?'<div class="loadbar"><i></i></div>':'')+
    (pills?'<div class="parts">'+pills+'</div>':'')+
    (SHOW_HF&&cmds?'<div class="cmdbox"><pre>'+esc(cmds)+'</pre><button class="sm" data-act="copy">'+ic("copy")+'Copy</button></div>':'')+
    '</div>'+(r.storage_warning?'<div class="warnbox">'+ic("warn")+'<span>'+esc(r.storage_warning)+'</span></div>':'')+'</div>';

  // Step 2: Configuration (only valid controls for this recipe!)
  const ctxPresets=r.family==="qwen4"?[32768,131072,262144,524288]:r.family==="deepseek_v41"?[32768,65536,131072]:[32768,65536,131072];
  const kvOpts=(r.kv_quant_options&&r.kv_quant_options.length)?r.kv_quant_options:(d.kv_quant?["bf16","int8","int4","k8v4"]:[]);
  const specLbl={mtp:"MTP draft steps (--mtp-k)",dflash:"DFlash draft steps (--dflash-k)",dspark:"DSpark draft steps (--dspark)"}[d.spec_mode];
  const specMax={mtp:7,dflash:15,dspark:5}[d.spec_mode]||7;
  let fields='';
  fields+='<div class="field"><label><span>Context length (--max-seq)</span><span class="subh">Default '+Number(d.max_seq||32768).toLocaleString()+'</span></label><input data-k="max_seq" type="number" min="1024" max="1048576" step="1024" value="'+esc(o.max_seq)+'"><div class="presets">'+ctxPresets.map(v=>'<button type="button" class="'+(+o.max_seq===v?"on":"")+'" data-act="preset" data-id="'+esc(r.id)+'" data-k="max_seq" data-v="'+v+'">'+(v>=1048576?"1M":(v/1024)+"K")+'</button>').join("")+'</div></div>';
  if(d.moe_host_gb>=0){
    fields+='<div class="field"><label><span>Host RAM cache (--moe-host-gb)</span><span class="subh">Safe default '+d.moe_host_gb+' GB</span></label><input data-k="moe_host_gb" type="number" min="0" max="1024" step="1" value="'+esc(o.moe_host_gb)+'"><span class="subh">Pinned host RAM for warm MoE experts</span></div>';
  }
  if(kvOpts.length){
    fields+='<div class="field"><label><span>KV cache quant (--kv-quant)</span><span class="subh">Default '+esc(d.kv_quant)+'</span></label><select data-k="kv_quant">'+kvOpts.map(v=>'<option'+(v===o.kv_quant?' selected':'')+'>'+esc(v)+'</option>').join("")+'</select></div>';
  }
  if(specLbl){
    fields+='<div class="field"><label><span>'+specLbl+'</span><span class="subh">0 = off · default '+d.spec_k+'</span></label><input data-k="spec_k" type="number" min="0" max="'+specMax+'" step="1" value="'+esc(o.spec_k)+'"></div>';
  }
  fields+='<div class="field"><label><span>Auto-compact threshold</span><span class="subh">Signals client before KV fills</span></label><input data-k="compact_threshold" type="number" min="0.1" max="1" step="0.05" value="'+esc(o.compact_threshold)+'"></div>';
  fields+='<div class="field"><label><span>Server port</span><span class="subh">OpenAI · Anthropic · Responses API</span></label><input data-k="port" type="number" min="1024" max="65535" step="1" value="'+esc(o.port)+'"></div>';
  fields+='<div class="field full"><label class="chkrow"><input data-k="expose_lan" type="checkbox"'+(o.expose_lan?" checked":"")+'><span>Expose server on LAN / Tailscale (<code class="mono">0.0.0.0</code>)</span></label></div>';
  const step2='<div class="step"><div class="step-h"><span class="step-n">2</span><h3>Configuration</h3><span class="hint">Pre-tuned for your hardware</span></div><div class="fields" data-id="'+esc(r.id)+'">'+fields+'</div></div>';

  // Step 3: Guided Primary Action Bar
  let cta="",guide="";
  if(mine){
    cta='<button class="dng" data-act="stop">'+ic("stop")+'Stop model</button><button class="ghost" disabled>'+ic("check")+'Running on :'+(s.port||ST.serve_port)+'</button>';
    guide="Server is live above — copy an agent command to connect.";
  }else if(other){
    const orec=recipeOf(s.recipe_id);
    cta='<button class="pri" disabled>'+ic("play")+'Launch model</button><button class="dng" data-act="stop">'+ic("stop")+'Stop '+esc(orec?orec.name:"running server")+'</button>';
    guide="Only one model runs on the GPUs at a time. Stop the active server first.";
  }else if(!r.installed){
    if(ds.length){
      cta='<button class="warnbtn" data-act="dl" data-id="'+esc(r.id)+'" data-part="all"'+(dlBusy?' disabled':'')+'>'+ic("dl")+(thisDl?'Downloading…':'Download required files'+(missGb?' ('+gb(missGb)+')':''))+'</button>';
      guide="Download the missing files in Step 1 first — Launch unlocks automatically once complete.";
    }else{
      cta='<button class="pri" disabled>'+ic("play")+'Waiting for local folder</button>';
      guide="Convert this checkpoint into your models directory; the launcher detects it automatically.";
    }
  }else{
    cta='<button class="pri" data-act="start" data-id="'+esc(r.id)+'">'+ic("play")+'Launch model</button>';
    guide="Ready to serve OpenAI Chat, Anthropic /v1/messages & Responses API with tool calling.";
  }
  const cliBtn='<button class="ghost" data-act="togglecli">'+ic("term")+(SHOW_CLI?"Hide CLI":"Preview CLI")+'</button>';
  const cliBox=SHOW_CLI?'<div class="cmdbox"><pre id="clipv">'+esc(cmdFor(r))+'</pre><button class="sm" data-act="copy">'+ic("copy")+'Copy</button></div>':"";

  $("#ws").innerHTML='<div class="hero"><div class="hero-left"><div class="hero-ico">'+famIco(r.family)+'</div><div><h1>'+esc(r.name)+'</h1><div class="hero-sub">'+esc(r.subtitle||"")+'</div><div class="badges">'+badges.join("")+'</div></div></div></div>'+
    facts+step1+step2+
    '<div class="action-bar">'+cta+cliBtn+'<span class="action-guide">'+esc(guide)+'</span></div>'+cliBox;
}

function renderLogs(){
  const dl=ST.download||{},dlRun=dl.status==="running";
  if((srvOn()||ST.server.status==="error"||dlRun)&&!autoOpenedCon){$("#conbox").open=true;autoOpenedCon=true}
  if(dlRun&&LOGTAB==="server"&&!(ST.server.logs&&ST.server.logs.length))LOGTAB="download";
  $("#logtabs").innerHTML=[["server","Server logs"],["download","Download progress"]].map(t=>'<button class="'+(t[0]===LOGTAB?"on":"")+'" data-act="logtab" data-v="'+t[0]+'">'+t[1]+'</button>').join("");
  $("#dlcancel").hidden=!dlRun;
  $("#dlstat").textContent=dl.status&&dl.status!=="idle"?"download: "+dl.status+(dl.part_id?" · "+dl.part_id:""):"";
  const lines=(LOGTAB==="server"?ST.server.logs:dl.logs)||[];
  let txt=lines.join("\n");
  if(LOGTAB==="download"&&dl.last_error)txt+=(txt?"\n":"")+"error: "+dl.last_error;
  $("#constat").textContent=lines.length?lines.length+" lines":"idle";
  const key=LOGTAB+"|"+txt.length+"|"+txt.slice(-64);
  if(key===lastLog)return;lastLog=key;
  const el=$("#log");el.textContent=txt||"(no output yet)";
  if($("#auto").checked)el.scrollTop=el.scrollHeight;
}

function render(){
  renderHead();renderSession();renderLogs();
  const sig=JSON.stringify([SEL,FILT,QUERY,SHOW_CLI,SHOW_HF,ST.recipes,ST.server.status,ST.server.recipe_id,ST.server.port,ST.download.status,ST.download.recipe_id,ST.download.part_id,OV[SEL]]);
  if(sig!==lastSig){lastSig=sig;renderLibrary();renderWorkspace()}
}

document.addEventListener("click",e=>{
  const b=e.target.closest("[data-act]");if(!b)return;
  const a=b.dataset.act,v=b.dataset.v;
  if(a==="copy"){const p=$("pre",b.parentNode);if(p)copyText(p.textContent,b)}
  else if(a==="copyep")copyText(v,b);
  else if(a==="copylog")copyText($("#log").textContent,b);
  else if(a==="filt"){FILT=v;lastSig="";render()}
  else if(a==="sel"){SEL=b.dataset.id;SHOW_HF=false;lastSig="";render()}
  else if(a==="agent"){AGENT=v;renderSession()}
  else if(a==="logtab"){LOGTAB=v;lastLog="";renderLogs()}
  else if(a==="togglecli"){SHOW_CLI=!SHOW_CLI;lastSig="";render()}
  else if(a==="togglehf"){SHOW_HF=!SHOW_HF;lastSig="";render()}
  else if(a==="preset"){const id=b.dataset.id,k=b.dataset.k;OV[id]=OV[id]||{};OV[id][k]=+v;lastSig="";render()}
  else if(a==="stop")act("/api/stop",{});
  else if(a==="dlcancel")act("/api/download/cancel",{});
  else if(a==="dl"){LOGTAB="download";$("#conbox").open=true;act("/api/download",{recipe_id:b.dataset.id,part_id:b.dataset.part})}
  else if(a==="start"){
    const r=recipeOf(b.dataset.id);if(!r)return;
    const d=r.defaults||{},o=ovOf(r),ov={};
    if(o.max_seq!=null&&o.max_seq!=="")ov.max_seq=+o.max_seq;
    if(d.moe_host_gb>=0&&o.moe_host_gb!=null&&o.moe_host_gb!=="")ov.moe_host_gb=+o.moe_host_gb;
    if(d.kv_quant&&o.kv_quant)ov.kv_quant=o.kv_quant;
    if(d.spec_mode&&d.spec_mode!=="none"&&o.spec_k!=null&&o.spec_k!=="")ov.spec_k=+o.spec_k;
    if(o.compact_threshold!=null&&o.compact_threshold!=="")ov.compact_threshold=+o.compact_threshold;
    if(o.port!=null&&o.port!=="")ov.port=+o.port;
    ov.expose_lan=!!o.expose_lan;
    LOGTAB="server";$("#conbox").open=true;
    act("/api/start",{recipe_id:r.id,overrides:ov});
  }
  else if(a==="savekey"){KEY=$("#keyin").value.trim();store.set("xe-key",KEY);needKey=false;refresh()}
});
document.addEventListener("input",e=>{
  const t=e.target;
  if(t.id==="search"){QUERY=t.value;lastSig="";render();return}
  const k=t.dataset&&t.dataset.k;if(!k)return;
  const box=t.closest(".fields");if(!box)return;
  const id=box.dataset.id,r=recipeOf(id);if(!r)return;
  const o=OV[id]=OV[id]||{};
  o[k]=t.type==="checkbox"?t.checked:t.type==="number"?num(t.value,null):t.value;
  const pv=$("#clipv");if(pv)pv.textContent=cmdFor(r);
});
document.addEventListener("visibilitychange",()=>{if(!document.hidden){refresh();schedule()}});
$("#theme").addEventListener("click",toggleTheme);
$("#keyin").addEventListener("keydown",e=>{if(e.key==="Enter")$("[data-act=savekey]").click()});
refresh().then(schedule);
</script>
</body>
</html>
)XE_UI";

} // namespace xe2::launcher
