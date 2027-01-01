#!/usr/bin/env python3
"""G1 人类盲评本地小前端（键盘一键评分、自动保存回 CSV、防泄底、三组评完一键裁决）。

启动（默认自动打开浏览器）：
    python scripts/blind_review_server.py
    python scripts/blind_review_server.py --port 8765 --no-browser

设计约束：
  - 只读写 `data/voice_route_ab/sheet_{A0,A1,A2}_vs_B1.csv` 的公开列，列顺序与 `utf-8-sig` 编码保持不变。
  - 前端按行位置 `pos`（0..54）索引，不返回 `pair_id`、左右臂归属或 `dup_of`，隐藏 15 道复评题身份。
  - 评完三组全部 40 道正样本前，`/api/score` 返回 400 且不透露任何臂归属或胜率；解锁前不读 `blind_key` 给前端。
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
# When launched as `python scripts/blind_review_server.py`, sys.path[0] is scripts/ rather than repo root.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_OUT_DIR = ROOT / "data" / "voice_route_ab"
DEFAULT_DECISION_DOC = ROOT / "docs" / "VOICE_ROUTE_DECISION.md"
FIELDNAMES = [
    "pair_id", "category", "question", "left_reply", "right_reply",
    "choice", "left_ooc", "right_ooc",
]
# Opaque frontend sheet IDs so tabs are just 第1/2/3组 and do not prime A0/A1/A2 labels.
SHEET_IDS: dict[str, tuple[str, str]] = {
    "s1": ("A0", "第 1 组"),
    "s2": ("A1", "第 2 组"),
    "s3": ("A2", "第 3 组"),
}


class RateIn(BaseModel):
    sheet_id: Literal["s1", "s2", "s3"]
    pos: int = Field(ge=0, lt=500)
    choice: Literal["L", "R", "T", ""]
    left_ooc: Literal[0, 1] = 0
    right_ooc: Literal[0, 1] = 0


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv_atomic(path: Path, rows: list[dict[str, str]]) -> None:
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in FIELDNAMES})
    os.replace(tmp, path)


def create_blind_review_app(
    out_dir: Path | None = None,
    decision_doc: Path | None = None,
) -> FastAPI:
    data_dir = (out_dir or DEFAULT_OUT_DIR).resolve()
    doc_path = (decision_doc or DEFAULT_DECISION_DOC).resolve()
    app = FastAPI(title="G1 Blind Review Tool", docs_url=None, redoc_url=None)
    lock = threading.RLock()

    @app.exception_handler(Exception)
    async def on_unhandled(_req: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"detail": f"服务器内部错误 {type(exc).__name__}：{str(exc)[:200]}"},
        )

    def csv_path(sheet_id: str) -> Path:
        if sheet_id not in SHEET_IDS:
            raise HTTPException(status_code=404, detail="未知分组")
        arm = SHEET_IDS[sheet_id][0]
        return data_dir / f"sheet_{arm}_vs_B1.csv"

    def sheet_stats() -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for sid, (_, title) in SHEET_IDS.items():
            p = csv_path(sid)
            rows = _read_csv(p) if p.exists() else []
            rated = sum(1 for r in rows if r.get("choice", "").strip().upper() in ("L", "R", "T"))
            result.append({
                "id": sid, "title": title, "rated": rated, "total": len(rows),
                "done": rated == len(rows) and len(rows) > 0,
            })
        return result

    def unrated_counts_by_arm() -> dict[str, int]:
        counts: dict[str, int] = {}
        for sid, (arm, _) in SHEET_IDS.items():
            rows = _read_csv(csv_path(sid))
            counts[arm] = sum(1 for r in rows if r.get("choice", "").strip().upper() not in ("L", "R", "T"))
        return counts

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return INDEX_HTML

    @app.get("/api/sheets")
    async def get_sheets() -> dict[str, Any]:
        with lock:
            stats = sheet_stats()
        return {
            "sheets": stats,
            "total_rated": sum(s["rated"] for s in stats),
            "total_items": sum(s["total"] for s in stats),
            "all_done": all(s["done"] for s in stats),
            "decision_doc": str(doc_path),
        }

    @app.get("/api/sheets/{sheet_id}/items")
    async def get_items(sheet_id: str) -> dict[str, Any]:
        p = csv_path(sheet_id)
        if not p.exists():
            raise HTTPException(status_code=404, detail="盲评 CSV 不存在")
        with lock:
            rows = _read_csv(p)
        items = [
            {
                "pos": i,
                "category": r.get("category", ""),
                "question": r.get("question", ""),
                "left_reply": r.get("left_reply", ""),
                "right_reply": r.get("right_reply", ""),
                "choice": r.get("choice", "").strip().upper(),
                "left_ooc": 1 if str(r.get("left_ooc", "0")).strip() == "1" else 0,
                "right_ooc": 1 if str(r.get("right_ooc", "0")).strip() == "1" else 0,
            }
            for i, r in enumerate(rows)
        ]
        return {"sheet_id": sheet_id, "title": SHEET_IDS[sheet_id][1], "items": items}

    @app.post("/api/rate")
    async def rate(body: RateIn) -> dict[str, Any]:
        p = csv_path(body.sheet_id)
        if not p.exists():
            raise HTTPException(status_code=404, detail="盲评 CSV 不存在")
        with lock:
            rows = _read_csv(p)
            if body.pos >= len(rows):
                raise HTTPException(status_code=400, detail="行号超出范围")
            row = rows[body.pos]
            row["choice"] = body.choice
            row["left_ooc"] = str(body.left_ooc)
            row["right_ooc"] = str(body.right_ooc)
            _write_csv_atomic(p, rows)
            rated = sum(1 for r in rows if r.get("choice", "").strip().upper() in ("L", "R", "T"))
        return {"ok": True, "pos": body.pos, "rated": rated, "total": len(rows)}

    @app.post("/api/score")
    async def score() -> dict[str, Any]:
        from evals.voice_route_ab import score_and_write_decision

        with lock:
            for sid in SHEET_IDS:
                if not csv_path(sid).exists():
                    raise HTTPException(status_code=400, detail="缺少盲评 CSV 文件")
            remaining = unrated_counts_by_arm()
            if sum(remaining.values()) > 0:
                # Only return aggregate remaining counts per tab, never pair_id or key info.
                tabs = {sid: remaining[SHEET_IDS[sid][0]] for sid in SHEET_IDS}
                raise HTTPException(
                    status_code=400,
                    detail={"message": "还有未选偏好的题目（含复评题也建议一并评完），请先完成后再解锁结果。", "unrated_by_tab": tabs},
                )
            try:
                out = score_and_write_decision(data_dir, doc_path)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"评分未完成或文件校验失败：{type(exc).__name__}") from exc
        return {
            "ok": True,
            "decision": out["decision"],
            "chosen_single_stage_arm": out["chosen_single_stage_arm"],
            "human_scores": out["human_scores"],
            "candidates": out["candidates"],
            "decision_doc": str(doc_path),
            "decision_json": str(data_dir / "g1_decision.json"),
        }

    return app


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>G1 语气盲评工作台</title>
<style>
  :root {
    --bg: #f4f6fb; --panel: #ffffff; --text: #1f2937; --muted: #6b7280;
    --line: #e5e7eb; --primary: #4f46e5; --primary-soft: #eef2ff;
    --good: #059669; --good-soft: #ecfdf5; --warn: #d97706; --warn-soft: #fffbeb;
    --danger: #dc2626; --danger-soft: #fef2f2;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Microsoft YaHei", "PingFang SC", system-ui, sans-serif; background: var(--bg); color: var(--text); }
  header { position: sticky; top: 0; z-index: 20; background: rgba(255,255,255,.96); backdrop-filter: blur(8px); border-bottom: 1px solid var(--line); padding: 12px 24px; }
  .topbar { max-width: 1280px; margin: 0 auto; display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap; }
  h1 { font-size: 18px; margin: 0; font-weight: 700; }
  .overall { font-size: 14px; color: var(--muted); }
  .progress-track { max-width: 1280px; margin: 10px auto 0; height: 7px; background: #e5e7eb; border-radius: 99px; overflow: hidden; }
  .progress-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #6366f1, #10b981); transition: width .2s ease; }
  .tabs { max-width: 1280px; margin: 10px auto 0; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  .tab { border: 1px solid var(--line); background: #fff; padding: 7px 14px; border-radius: 999px; cursor: pointer; font-size: 14px; font-weight: 600; }
  .tab.active { background: var(--primary); color: #fff; border-color: var(--primary); }
  .tab .cnt { font-size: 12px; opacity: .8; margin-left: 6px; }
  .save-state { margin-left: auto; font-size: 13px; color: var(--good); font-weight: 600; }
  main { max-width: 1280px; margin: 18px auto 120px; padding: 0 24px; }
  .shortcuts { font-size: 13px; color: var(--muted); background: #fff; border: 1px solid var(--line); border-radius: 10px; padding: 9px 14px; margin-bottom: 14px; display: flex; flex-wrap: wrap; gap: 6px 18px; }
  kbd { background: #f3f4f6; border: 1px solid #d1d5db; border-bottom-width: 2px; border-radius: 5px; padding: 1px 6px; font-size: 12px; font-family: inherit; color: #374151; }
  .q-card { background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 18px 22px; margin-bottom: 16px; box-shadow: 0 2px 6px rgba(0,0,0,.03); }
  .q-meta { display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; }
  .q-num { font-size: 14px; font-weight: 700; color: var(--primary); }
  .chip { background: #f3f4f6; color: #4b5563; font-size: 12px; padding: 3px 10px; border-radius: 999px; margin-left: 8px; }
  .q-text { font-size: 20px; font-weight: 700; line-height: 1.55; white-space: pre-wrap; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  .side { background: var(--panel); border: 3px solid transparent; border-radius: 14px; padding: 18px 22px; box-shadow: 0 2px 6px rgba(0,0,0,.03); transition: all .15s; display: flex; flex-direction: column; }
  .side.sel-left { border-color: var(--primary); background: #f8faff; }
  .side.sel-right { border-color: var(--primary); background: #f8faff; }
  .side-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px; }
  .side-title { font-size: 17px; font-weight: 800; }
  .btn-pick { border: none; background: var(--primary); color: #fff; font-size: 14px; font-weight: 700; padding: 8px 16px; border-radius: 9px; cursor: pointer; }
  .btn-pick:hover { background: #4338ca; }
  .side.ooc-flag .btn-pick { background: #6b7280; }
  .reply { font-size: 18px; line-height: 1.8; white-space: pre-wrap; flex: 1; min-height: 120px; }
  .side-foot { margin-top: 16px; padding-top: 12px; border-top: 1px dashed var(--line); display: flex; align-items: center; justify-content: space-between; }
  .ooc-btn { border: 1px solid var(--line); background: #fff; color: var(--muted); padding: 5px 11px; border-radius: 8px; font-size: 13px; cursor: pointer; }
  .ooc-btn.on { background: var(--danger-soft); border-color: #fca5a5; color: var(--danger); font-weight: 700; }
  .tie-bar { margin-top: 16px; display: flex; justify-content: center; }
  .btn-tie { border: 2px solid #cbd5e1; background: #fff; color: #334155; font-size: 16px; font-weight: 700; padding: 12px 34px; border-radius: 12px; cursor: pointer; }
  .btn-tie.sel { background: #334155; border-color: #334155; color: #fff; }
  .banner { background: var(--good-soft); border: 1px solid #a7f3d0; color: #065f46; padding: 14px 18px; border-radius: 12px; margin-bottom: 16px; font-weight: 600; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px; }
  footer { position: fixed; bottom: 0; left: 0; right: 0; z-index: 20; background: rgba(255,255,255,.97); border-top: 1px solid var(--line); padding: 12px 24px; }
  .foot-inner { max-width: 1280px; margin: 0 auto; display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
  .nav-btns { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .btn { border: 1px solid #d1d5db; background: #fff; color: #374151; padding: 9px 15px; border-radius: 9px; cursor: pointer; font-size: 14px; font-weight: 600; }
  .btn:hover { background: #f9fafb; }
  .btn-primary { background: var(--primary); color: #fff; border-color: var(--primary); }
  .btn-primary:hover { background: #4338ca; }
  .btn-gold { background: #f59e0b; color: #1f2937; border-color: #f59e0b; font-size: 15px; padding: 10px 18px; }
  label.chk { font-size: 13px; color: var(--muted); display: flex; align-items: center; gap: 5px; cursor: pointer; }
  .modal-mask { position: fixed; inset: 0; background: rgba(15,23,42,.5); z-index: 50; display: none; align-items: center; justify-content: center; padding: 24px; }
  .modal { background: #fff; max-width: 860px; width: 100%; max-height: 88vh; overflow: auto; border-radius: 16px; padding: 28px; box-shadow: 0 20px 50px rgba(0,0,0,.2); }
  table { width: 100%; border-collapse: collapse; margin: 16px 0; font-size: 14px; }
  th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--line); }
  th { background: #f8fafc; }
  .toast { position: fixed; bottom: 80px; left: 50%; transform: translateX(-50%); background: #111827; color: #fff; padding: 10px 20px; border-radius: 99px; font-size: 14px; opacity: 0; pointer-events: none; transition: opacity .2s; z-index: 60; }
</style>
</head>
<body>
<header>
  <div class="topbar">
    <h1>🎧 G1 语气盲评工作台</h1>
    <div class="overall" id="overallText">加载中…</div>
  </div>
  <div class="progress-track"><div class="progress-fill" id="overallBar"></div></div>
  <div class="tabs" id="tabs"></div>
</header>

<main>
  <div class="shortcuts">
    <span>快捷键：</span>
    <span><kbd>←</kbd> / <kbd>L</kbd> / <kbd>1</kbd> 选左</span>
    <span><kbd>→</kbd> / <kbd>R</kbd> / <kbd>2</kbd> 选右</span>
    <span><kbd>↓</kbd> / <kbd>T</kbd> / <kbd>3</kbd> 平局</span>
    <span><kbd>A</kbd> 切左 OOC</span>
    <span><kbd>S</kbd> 切右 OOC</span>
    <span><kbd>Backspace</kbd> 上一题</span>
  </div>
  <div id="doneBanner"></div>
  <div class="q-card">
    <div class="q-meta">
      <div><span class="q-num" id="qNum">-</span><span class="chip" id="qCat">-</span></div>
      <div style="font-size:13px;color:var(--muted)" id="curState"></div>
    </div>
    <div class="q-text" id="qText"></div>
  </div>
  <div class="grid">
    <div class="side" id="leftCard">
      <div class="side-head">
        <span class="side-title">◀ 左边的回答</span>
        <button class="btn-pick" id="pickL" onclick="pick('L')">选左边好（L / ←）</button>
      </div>
      <div class="reply" id="leftText"></div>
      <div class="side-foot">
        <button class="ooc-btn" id="oocLBtn" onclick="toggleOoc('left')">标记左边 OOC / 病句（A）</button>
        <span style="font-size:12px;color:var(--muted)">1=有 OOC，0=正常</span>
      </div>
    </div>
    <div class="side" id="rightCard">
      <div class="side-head">
        <span class="side-title">右边的回答 ▶</span>
        <button class="btn-pick" onclick="pick('R')">选右边好（R / →）</button>
      </div>
      <div class="reply" id="rightText"></div>
      <div class="side-foot">
        <button class="ooc-btn" id="oocRBtn" onclick="toggleOoc('right')">标记右边 OOC / 病句（S）</button>
        <span style="font-size:12px;color:var(--muted)">不影响 L/R/T 选择</span>
      </div>
    </div>
  </div>
  <div class="tie-bar">
    <button class="btn-tie" id="tieBtn" onclick="pick('T')">两边差不多 / 平局（T / ↓）</button>
  </div>
</main>

<footer>
  <div class="foot-inner">
    <div class="nav-btns">
      <button class="btn" onclick="stepRel(-1)">← 上一题</button>
      <button class="btn" onclick="stepRel(1)">下一题 →</button>
      <button class="btn" onclick="jumpUnrated()">跳到未评题</button>
      <button class="btn" onclick="clearChoice()">清空本题</button>
      <label class="chk"><input type="checkbox" id="autoNext" checked /> 选完自动跳下一道未评题</label>
    </div>
    <div class="nav-btns">
      <button class="btn btn-gold" id="scoreBtn" style="display:none" onclick="unlockScore()">三组已评完：解锁并计算 G1 裁决 🎯</button>
    </div>
  </div>
</footer>

<div class="toast" id="toast"></div>
<div class="modal-mask" id="modalMask">
  <div class="modal" id="modalBody"></div>
</div>

<script>
const TABS = [
  {id: 's1', title: '第 1 组'},
  {id: 's2', title: '第 2 组'},
  {id: 's3', title: '第 3 组'},
];
let tabIdx = 0;
let curPos = 0;
let items = [];
let summary = null;
let advanceTimer = null;

function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.style.opacity = '1';
  setTimeout(() => { t.style.opacity = '0'; }, 1800);
}

async function api(url, opts) {
  const r = await fetch(url, opts);
  const raw = await r.text();
  let data = null;
  try { data = JSON.parse(raw); } catch (_) { data = null; }
  if (!r.ok || data === null) {
    let msg = (data && data.detail)
      ? (typeof data.detail === 'string' ? data.detail : (data.detail.message || JSON.stringify(data.detail)))
      : ('服务器异常 (HTTP ' + r.status + ')：' + raw.slice(0, 120));
    throw new Error(msg);
  }
  return data;
}

async function refreshSummary() {
  summary = await api('/api/sheets');
  const pct = summary.total_items ? (100 * summary.total_rated / summary.total_items) : 0;
  document.getElementById('overallText').textContent =
    `总进度 ${summary.total_rated} / ${summary.total_items}（${pct.toFixed(1)}%） ｜ 每组含随机复评题，凭第一感觉作答即可`;
  document.getElementById('overallBar').style.width = pct + '%';
  const tabsEl = document.getElementById('tabs');
  tabsEl.innerHTML = '';
  summary.sheets.forEach((s, i) => {
    const b = document.createElement('button');
    b.className = 'tab' + (i === tabIdx ? ' active' : '');
    b.innerHTML = `${s.title} <span class="cnt">${s.rated}/${s.total}${s.done ? ' ✓' : ''}</span>`;
    b.onclick = () => switchTab(i);
    tabsEl.appendChild(b);
  });
  document.getElementById('scoreBtn').style.display = summary.all_done ? 'inline-block' : 'none';
}

async function loadTab(keepPos) {
  const sid = TABS[tabIdx].id;
  const data = await api(`/api/sheets/${sid}/items`);
  items = data.items;
  curPos = (keepPos != null) ? keepPos : 0;
  if (keepPos == null) {
    const firstUn = items.findIndex(it => !it.choice);
    if (firstUn >= 0) curPos = firstUn;
  }
  renderItem();
}

function switchTab(i) {
  if (advanceTimer) clearTimeout(advanceTimer);
  tabIdx = i;
  loadTab(null);
  refreshSummary();
}

function renderItem() {
  if (!items.length) return;
  const it = items[curPos];
  document.getElementById('qNum').textContent = `${TABS[tabIdx].title} · 第 ${curPos + 1} / ${items.length} 题`;
  document.getElementById('qCat').textContent = it.category || '场景';
  document.getElementById('qText').textContent = it.question;
  document.getElementById('leftText').textContent = it.left_reply;
  document.getElementById('rightText').textContent = it.right_reply;

  document.getElementById('leftCard').className = 'side' + (it.choice === 'L' ? ' sel-left' : '');
  document.getElementById('rightCard').className = 'side' + (it.choice === 'R' ? ' sel-right' : '');
  document.getElementById('tieBtn').className = 'btn-tie' + (it.choice === 'T' ? ' sel' : '');

  const oL = document.getElementById('oocLBtn');
  oL.className = 'ooc-btn' + (it.left_ooc ? ' on' : '');
  oL.textContent = (it.left_ooc ? '⚠ 左边已标 OOC（点击取消）' : '标记左边 OOC / 病句（A）');
  const oR = document.getElementById('oocRBtn');
  oR.className = 'ooc-btn' + (it.right_ooc ? ' on' : '');
  oR.textContent = (it.right_ooc ? '⚠ 右边已标 OOC（点击取消）' : '标记右边 OOC / 病句（S）');

  const st = document.getElementById('curState');
  const label = it.choice === 'L' ? '已选左边' : it.choice === 'R' ? '已选右边' : it.choice === 'T' ? '已选平局' : '未选择';
  st.textContent = `当前状态：${label} · 已实时保存到 CSV`;
  st.style.color = it.choice ? '#059669' : '#9ca3af';

  const allDone = items.every(x => x.choice);
  const banner = document.getElementById('doneBanner');
  if (allDone) {
    const hasNextTab = tabIdx < 2;
    banner.innerHTML = `<div>✅ ${TABS[tabIdx].title} 已全部评完！${summary && summary.all_done ? '三组都已完成，点击下方黄色按钮解锁 G1 结果。' : ''}</div>
      ${hasNextTab ? `<button class="btn btn-primary" onclick="switchTab(${tabIdx + 1})">进入下一组 →</button>` : ''}`;
    banner.style.display = 'flex';
  } else {
    banner.style.display = 'none';
    banner.innerHTML = '';
  }
}

async function saveCurrent() {
  const it = items[curPos];
  await api('/api/rate', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      sheet_id: TABS[tabIdx].id, pos: it.pos, choice: it.choice || '',
      left_ooc: it.left_ooc ? 1 : 0, right_ooc: it.right_ooc ? 1 : 0,
    }),
  });
  await refreshSummary();
}

function pick(c) {
  if (!items.length) return;
  if (advanceTimer) clearTimeout(advanceTimer);
  const it = items[curPos];
  it.choice = c;
  renderItem();
  saveCurrent().then(() => {
    if (document.getElementById('autoNext').checked) {
      advanceTimer = setTimeout(() => { goNextUnrated(); }, 140);
    }
  }).catch(e => showToast('保存失败：' + e.message));
}

function toggleOoc(side) {
  if (!items.length) return;
  const it = items[curPos];
  if (side === 'left') it.left_ooc = it.left_ooc ? 0 : 1;
  else it.right_ooc = it.right_ooc ? 0 : 1;
  renderItem();
  saveCurrent().catch(e => showToast('保存失败：' + e.message));
}

function clearChoice() {
  if (!items.length) return;
  if (advanceTimer) clearTimeout(advanceTimer);
  const it = items[curPos];
  it.choice = '';
  renderItem();
  saveCurrent();
}

function goNextUnrated() {
  const nextUn = items.findIndex((x, i) => i > curPos && !x.choice);
  if (nextUn >= 0) { curPos = nextUn; renderItem(); return; }
  const wrapUn = items.findIndex(x => !x.choice);
  if (wrapUn >= 0) { curPos = wrapUn; renderItem(); }
  else {
    // All rated in this sheet: jump to next unfinished tab if any.
    const nextTab = summary && summary.sheets.findIndex((s, i) => i > tabIdx && !s.done);
    if (nextTab >= 0) switchTab(nextTab);
  }
}

function jumpUnrated() {
  const un = items.findIndex(x => !x.choice);
  if (un >= 0) { curPos = un; renderItem(); }
  else showToast('本组已经全部评完啦！');
}

function stepRel(d) {
  if (!items.length) return;
  if (advanceTimer) clearTimeout(advanceTimer);
  curPos = Math.min(items.length - 1, Math.max(0, curPos + d));
  renderItem();
}

async function unlockScore() {
  try {
    const res = await api('/api/score', {method: 'POST'});
    const names = {A0: 'A0（无风格样例）', A1: 'A1（风格样例 top_k=2）', A2: 'A2（短导演提示）'};
    let rowsHtml = '';
    for (const arm of ['A0', 'A1', 'A2']) {
      const s = res.human_scores[arm];
      const c = res.candidates.find(x => x.arm === arm);
      rowsHtml += `<tr>
        <td><b>${names[arm]}</b></td>
        <td>${(s.win_rate_with_half_tie * 100).toFixed(1)}%（胜 ${s.win} / 平 ${s.tie} / 负 ${s.loss}）</td>
        <td>${(s.ooc_rate * 100).toFixed(1)}% vs ${(s.b1_ooc_rate * 100).toFixed(1)}%</td>
        <td>${s.self_consistency != null ? (s.self_consistency * 100).toFixed(1) + '%' : '-'}</td>
        <td>${c.passes_all ? '✅ 达标' : '未全达标'}</td>
      </tr>`;
    }
    const descMap = {
      'LOCK_SINGLE_STAGE': '锁定单阶段默认路径，采用胜出臂：' + (names[res.chosen_single_stage_arm] || ''),
      'NO_CLEAR_WINNER_SINGLE_STAGE_DEFAULT': '无明确单一胜出臂（维持当前单阶段默认，不采用二段改写）',
      'KEEP_B1_NON_DEFAULT_ONLY': '二段式 B1 优势显著（保留为非默认特殊模式）',
    };
    const escHtml = (v) => String(v ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
    const desc = res.decision.startsWith('LOCK_SINGLE_STAGE')
      ? descMap['LOCK_SINGLE_STAGE'] : (descMap[res.decision] || '');
    document.getElementById('modalBody').innerHTML = `
      <h2 style="margin-top:0">G1 人类盲评裁决结果</h2>
      <p style="font-size:20px;font-weight:800;color:#4f46e5">${escHtml(res.decision)}</p>
      <p>${escHtml(desc)}</p>
      <table>
        <thead><tr><th>单阶段方案</th><th>人类胜率(含半平)</th><th>OOC 率(本方案 vs B1)</th><th>自一致率</th><th>G1 综合条件</th></tr></thead>
        <tbody>${rowsHtml}</tbody>
      </table>
      <p style="font-size:13px;color:#6b7280">裁决文档已写入：${escHtml(res.decision_doc)}<br/>结构化结果：${escHtml(res.decision_json)}<br/>现在可以查看 blind_key.json 或把裁决结果发给我继续收口。</p>
      <button class="btn btn-primary" onclick="document.getElementById('modalMask').style.display='none'">关闭</button>
    `;
    document.getElementById('modalMask').style.display = 'flex';
  } catch (e) {
    const escErr = (v) => String(v ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
    showToast(e.message || '评分未完成');
    document.getElementById('modalBody').innerHTML = `<h3>暂时不能生成裁决</h3><p>${escErr(e.message || '评分未完成')}</p><button class="btn btn-primary" onclick="document.getElementById('modalMask').style.display='none'">返回检查</button>`;
    document.getElementById('modalMask').style.display = 'flex';
  }
}

document.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (['INPUT', 'TEXTAREA'].includes(document.activeElement && document.activeElement.tagName)) return;
  const k = e.key;
  if (k === 'ArrowLeft' || k === 'l' || k === 'L' || k === '1') { e.preventDefault(); pick('L'); }
  else if (k === 'ArrowRight' || k === 'r' || k === 'R' || k === '2') { e.preventDefault(); pick('R'); }
  else if (k === 'ArrowDown' || k === 't' || k === 'T' || k === '3') { e.preventDefault(); pick('T'); }
  else if (k === 'a' || k === 'A') { e.preventDefault(); toggleOoc('left'); }
  else if (k === 's' || k === 'S') { e.preventDefault(); toggleOoc('right'); }
  else if (k === 'Backspace') { e.preventDefault(); stepRel(-1); }
});

(async function init() {
  await refreshSummary();
  await loadTab(null);
})();
</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="G1 本地盲评小前端")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args(argv)

    import uvicorn

    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    print(f"G1 盲评工作台已启动：{url}（关闭请按 Ctrl+C）")
    print("键盘提示：←/L/1 选左，→/R/2 选右，↓/T/3 平局，A/S 标 OOC，每次选择自动保存。")
    out_dir = Path(os.environ["BLIND_REVIEW_OUT_DIR"]) if os.environ.get("BLIND_REVIEW_OUT_DIR") else None
    doc_path = Path(os.environ["BLIND_REVIEW_DECISION_DOC"]) if os.environ.get("BLIND_REVIEW_DECISION_DOC") else None
    uvicorn.run(create_blind_review_app(out_dir=out_dir, decision_doc=doc_path), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
