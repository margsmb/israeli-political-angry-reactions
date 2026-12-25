"""
Build comfortable, offline, RTL Hebrew HTML coding pages inside GITIGNORED
outputs/private_coding/ so the user can manually label:
  1. dev_semantic_audit_coding.html (120 stratified Dev posts for construct validity)
  2. error_analysis_100_coding.html (50 FP + 50 FN stratified test errors)

Both apps:
  - Work completely offline (zero external requests, zero servers)
  - Auto-save progress to browser localStorage
  - Support one-click UTF-8-BOM CSV export ready for Excel and Python aggregation scripts
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.preprocessing import DEFAULT_OUTPUT_DIR

PRIVATE_DIR = DEFAULT_OUTPUT_DIR / "private_coding"


def _build_dev_audit_html(csv_path: Path, out_html: Path) -> None:
    df = pd.read_csv(csv_path, dtype=str).fillna("")
    records = df.to_dict(orient="records")
    data_json = json.dumps(records, ensure_ascii=False).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="he" dir="rtl">
<head>
<meta charset="UTF-8">
<title>ביקורת סמנטית ידנית — 120 פוסטים מ־Dev</title>
<style>
  body {{ font-family: "Segoe UI", Arial, sans-serif; background: #f4f6f9; color: #1f2937; margin: 0; padding: 0; }}
  .topbar {{ position: sticky; top: 0; z-index: 100; background: #1B365D; color: #fff; padding: 14px 24px; box-shadow: 0 2px 8px rgba(0,0,0,0.12); display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }}
  .topbar h1 {{ margin: 0; font-size: 19px; }}
  .progress-wrap {{ display: flex; align-items: center; gap: 10px; font-size: 14px; }}
  .bar {{ width: 180px; height: 10px; background: rgba(255,255,255,0.25); border-radius: 6px; overflow: hidden; }}
  .bar-fill {{ height: 100%; background: #34d399; width: 0%; transition: width 0.2s; }}
  .btn {{ border: none; border-radius: 6px; padding: 8px 14px; font-size: 14px; font-weight: 600; cursor: pointer; }}
  .btn-export {{ background: #10b981; color: #fff; }}
  .btn-export:hover {{ background: #059669; }}
  .btn-reset {{ background: rgba(255,255,255,0.15); color: #fff; }}
  .container {{ max-width: 960px; margin: 20px auto; padding: 0 16px 40px; }}
  .guide {{ background: #fff7ed; border: 1px solid #fdba74; border-radius: 8px; padding: 14px 18px; margin-bottom: 16px; line-height: 1.6; font-size: 14px; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }}
  .tab {{ background: #e5e7eb; color: #1f2937; padding: 8px 14px; border-radius: 20px; border: none; cursor: pointer; font-size: 14px; font-weight: 600; }}
  .tab.active {{ background: #1B365D; color: #fff; }}
  .card {{ background: #fff; border-radius: 10px; padding: 18px 20px; margin-bottom: 14px; box-shadow: 0 1px 4px rgba(0,0,0,0.06); border-right: 5px solid #cbd5e1; }}
  .card.done {{ border-right-color: #10b981; }}
  .meta {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 13px; color: #4b5563; margin-bottom: 10px; }}
  .badge {{ background: #e0f2fe; color: #0369a1; padding: 2px 9px; border-radius: 12px; font-weight: 600; }}
  .badge-tok {{ background: #fef3c7; color: #92400e; padding: 2px 9px; border-radius: 12px; font-weight: 600; }}
  .post-text {{ font-size: 16px; line-height: 1.75; background: #f8fafc; padding: 12px 14px; border-radius: 8px; border: 1px solid #e2e8f0; margin-bottom: 12px; white-space: pre-wrap; }}
  mark {{ background: #fde047; color: #111827; padding: 0 3px; border-radius: 3px; font-weight: 700; }}
  .controls {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; align-items: end; }}
  .q-label {{ font-size: 13px; font-weight: 700; margin-bottom: 6px; color: #1f2937; }}
  .toggle-group {{ display: flex; gap: 8px; }}
  .opt-btn {{ flex: 1; padding: 7px 10px; border: 1px solid #cbd5e1; background: #fff; border-radius: 6px; cursor: pointer; font-size: 14px; font-weight: 600; }}
  .opt-btn.yes.selected {{ background: #dcfce7; border-color: #16a34a; color: #166534; }}
  .opt-btn.no.selected {{ background: #fee2e2; border-color: #dc2626; color: #991b1b; }}
  input.note-input {{ width: 100%; box-sizing: border-box; padding: 7px 10px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 13px; }}
</style>
</head>
<body>
<div class="topbar">
  <h1>ביקורת סמנטית ידנית (Dev בלבד — 120 פוסטים)</h1>
  <div class="progress-wrap">
    <span id="progText">0 / 120 הושלמו</span>
    <div class="bar"><div class="bar-fill" id="barFill"></div></div>
    <button class="btn btn-export" onclick="exportCSV()">הורד CSV מוכן</button>
    <button class="btn btn-reset" onclick="resetAll()">איפוס</button>
  </div>
</div>
<div class="container">
  <div class="guide">
    <strong>איך ממלאים?</strong> (נשמר אוטומטית בדפדפן! בסיום לחצי על <b>"הורד CSV מוכן"</b> ושמרי בתיקיית <code>outputs/private_coding/</code> בשם <code>dev_semantic_audit_coded.csv</code>)<br>
    • <strong>התאמה מילולית נכונה (match_correct):</strong> האם המילה המודגשת בצהוב אכן בעלת המשמעות שהקטגוריה מתכוונת אליה? (למשל לא משמעות כפולה/התנגשות שורש).<br>
    • <strong>הלימה הקשרית (contextual_alignment):</strong> האם הפוסט כולו אכן מביע את הרעיון של הקטגוריה (למשל מתקפה/כעס/קבוצת־חוץ, ולא רק אזכור טכני או ציטוט מנוגד)?
  </div>
  <div class="tabs" id="tabs"></div>
  <div id="cards"></div>
</div>
<script>
const STORAGE_KEY = "nlp_seminar_dev_audit_v2";
const RAW = {data_json};
const CAT_LABELS = {{
  "ALL": "הכל",
  "lex_outgroup_rival": "יריבים / קבוצת־חוץ (40)",
  "lex_antielite_corrupt": "אנטי־אליטיזם / שחיתות (40)",
  "lex_direct_anger": "כעס ישיר / טון שלילי (40)"
}};
let state = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");
let currentTab = "ALL";

function saveState() {{
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  updateProgress();
}}

function escapeHtml(s) {{
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}}

function highlightText(text, tokensStr) {{
  let safe = escapeHtml(text);
  const toks = tokensStr.split(";").map(t => t.trim()).filter(Boolean).sort((a,b) => b.length - a.length);
  for (const tok of toks) {{
    const escTok = tok.replace(/[.*+?^${{}}()|[\\]\\\\]/g, "\\\\$&");
    const re = new RegExp(`(?<![א-ת])${{escTok}}(?![א-ת])`, "g");
    safe = safe.replace(re, m => `<mark>${{m}}</mark>`);
  }}
  return safe;
}}

function setVal(id, field, val) {{
  if (!state[id]) state[id] = {{}};
  state[id][field] = val;
  saveState();
  renderCards();
}}

function updateProgress() {{
  let done = 0;
  for (const r of RAW) {{
    const s = state[r.sample_id] || {{}};
    if (s.match_correct !== undefined && s.match_correct !== "" && s.contextual_alignment !== undefined && s.contextual_alignment !== "") done++;
  }}
  document.getElementById("progText").textContent = `${{done}} / ${{RAW.length}} הושלמו`;
  document.getElementById("barFill").style.width = `${{Math.round(100 * done / RAW.length)}}%`;
}}

function renderTabs() {{
  const tabsEl = document.getElementById("tabs");
  tabsEl.innerHTML = "";
  for (const key of ["ALL", "lex_outgroup_rival", "lex_antielite_corrupt", "lex_direct_anger"]) {{
    const b = document.createElement("button");
    b.className = "tab" + (currentTab === key ? " active" : "");
    b.textContent = CAT_LABELS[key];
    b.onclick = () => {{ currentTab = key; renderTabs(); renderCards(); }};
    tabsEl.appendChild(b);
  }}
}}

function renderCards() {{
  const wrap = document.getElementById("cards");
  wrap.innerHTML = "";
  const list = currentTab === "ALL" ? RAW : RAW.filter(r => r.target_category === currentTab);
  for (const r of list) {{
    const s = state[r.sample_id] || {{}};
    const mc = s.match_correct ?? r.match_correct ?? "";
    const ca = s.contextual_alignment ?? r.contextual_alignment ?? "";
    const note = s.notes ?? r.notes ?? "";
    const isDone = (mc === "0" || mc === "1") && (ca === "0" || ca === "1");
    const div = document.createElement("div");
    div.className = "card" + (isDone ? " done" : "");
    div.innerHTML = `
      <div class="meta">
        <strong>${{r.sample_id}}</strong>
        <span>• ${{escapeHtml(r.PageName)}}</span>
        <span>• ${{r.parsed_date.slice(0,10)}}</span>
        <span class="badge">${{CAT_LABELS[r.target_category] || r.target_category}}</span>
        <span class="badge-tok">נמצאו: ${{escapeHtml(r.matched_tokens)}}</span>
      </div>
      <div class="post-text">${{highlightText(r.clean_text, r.matched_tokens)}}</div>
      <div class="controls">
        <div>
          <div class="q-label">1. התאמה מילולית נכונה?</div>
          <div class="toggle-group">
            <button class="opt-btn yes ${{mc==='1'?'selected':''}}" onclick="setVal('${{r.sample_id}}','match_correct','1')">כן (1)</button>
            <button class="opt-btn no ${{mc==='0'?'selected':''}}" onclick="setVal('${{r.sample_id}}','match_correct','0')">לא (0)</button>
          </div>
        </div>
        <div>
          <div class="q-label">2. הלימה הקשרית לפוסט?</div>
          <div class="toggle-group">
            <button class="opt-btn yes ${{ca==='1'?'selected':''}}" onclick="setVal('${{r.sample_id}}','contextual_alignment','1')">כן (1)</button>
            <button class="opt-btn no ${{ca==='0'?'selected':''}}" onclick="setVal('${{r.sample_id}}','contextual_alignment','0')">לא (0)</button>
          </div>
        </div>
        <div>
          <div class="q-label">3. הערה קצרה (אופציונלי)</div>
          <input class="note-input" type="text" value="${{escapeHtml(note)}}" placeholder="למשל: ציטוט של יריב / משמעות ניטרלית"
                 oninput="if(!state['${{r.sample_id}}'])state['${{r.sample_id}}']={{}}; state['${{r.sample_id}}'].notes=this.value; saveState();" />
        </div>
      </div>
    `;
    wrap.appendChild(div);
  }}
}}

function csvEsc(v) {{
  const s = String(v ?? "");
  return (s.includes(",") || s.includes('"') || s.includes("\\n")) ? '"' + s.replace(/"/g,'""') + '"' : s;
}}

function exportCSV() {{
  const cols = ["sample_id","Post_ID","PageName","parsed_date","word_count","target_category","matched_tokens","clean_text","match_correct","contextual_alignment","notes","coder2_match_correct"];
  const lines = [cols.join(",")];
  for (const r of RAW) {{
    const s = state[r.sample_id] || {{}};
    const row = Object.assign({{}}, r, {{
      match_correct: s.match_correct ?? r.match_correct ?? "",
      contextual_alignment: s.contextual_alignment ?? r.contextual_alignment ?? "",
      notes: s.notes ?? r.notes ?? ""
    }});
    lines.push(cols.map(c => csvEsc(row[c])).join(","));
  }}
  const blob = new Blob(["\\uFEFF" + lines.join("\\r\\n")], {{type: "text/csv;charset=utf-8;"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "dev_semantic_audit_coded.csv";
  a.click();
}}

function resetAll() {{
  if (confirm("לאפס את כל הסימונים השמורים בדפדפן?")) {{
    state = {{}};
    localStorage.removeItem(STORAGE_KEY);
    updateProgress();
    renderCards();
  }}
}}

renderTabs();
updateProgress();
renderCards();
</script>
</body>
</html>"""
    out_html.write_text(html, encoding="utf-8")


def _build_error_100_html(csv_path: Path, out_html: Path) -> None:
    df = pd.read_csv(csv_path, dtype=str).fillna("")
    records = df.to_dict(orient="records")
    data_json = json.dumps(records, ensure_ascii=False).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="he" dir="rtl">
<head>
<meta charset="UTF-8">
<title>ניתוח שגיאות ידני — 50 FP + 50 FN</title>
<style>
  body {{ font-family: "Segoe UI", Arial, sans-serif; background: #f4f6f9; color: #1f2937; margin: 0; padding: 0; }}
  .topbar {{ position: sticky; top: 0; z-index: 100; background: #7c2d12; color: #fff; padding: 14px 24px; box-shadow: 0 2px 8px rgba(0,0,0,0.12); display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }}
  .topbar h1 {{ margin: 0; font-size: 19px; }}
  .progress-wrap {{ display: flex; align-items: center; gap: 10px; font-size: 14px; }}
  .bar {{ width: 180px; height: 10px; background: rgba(255,255,255,0.25); border-radius: 6px; overflow: hidden; }}
  .bar-fill {{ height: 100%; background: #fde047; width: 0%; transition: width 0.2s; }}
  .btn {{ border: none; border-radius: 6px; padding: 8px 14px; font-size: 14px; font-weight: 600; cursor: pointer; }}
  .btn-export {{ background: #10b981; color: #fff; }}
  .btn-reset {{ background: rgba(255,255,255,0.15); color: #fff; }}
  .container {{ max-width: 980px; margin: 20px auto; padding: 0 16px 40px; }}
  .guide {{ background: #eff6ff; border: 1px solid #93c5fd; border-radius: 8px; padding: 14px 18px; margin-bottom: 16px; line-height: 1.6; font-size: 14px; }}
  .tabs {{ display: flex; gap: 8px; margin-bottom: 16px; }}
  .tab {{ background: #e5e7eb; color: #1f2937; padding: 8px 16px; border-radius: 20px; border: none; cursor: pointer; font-size: 14px; font-weight: 600; }}
  .tab.active {{ background: #7c2d12; color: #fff; }}
  .card {{ background: #fff; border-radius: 10px; padding: 18px 20px; margin-bottom: 14px; box-shadow: 0 1px 4px rgba(0,0,0,0.06); border-right: 5px solid #cbd5e1; }}
  .card.done {{ border-right-color: #10b981; }}
  .meta {{ display: flex; flex-wrap: wrap; gap: 8px; font-size: 12.5px; color: #374151; margin-bottom: 10px; align-items: center; }}
  .badge {{ padding: 2px 8px; border-radius: 10px; font-weight: 700; }}
  .b-fp {{ background: #fee2e2; color: #991b1b; }}
  .b-fn {{ background: #fef3c7; color: #92400e; }}
  .b-flag {{ background: #e0e7ff; color: #3730a3; }}
  .stats {{ font-size: 13px; background: #f1f5f9; padding: 7px 12px; border-radius: 6px; margin-bottom: 10px; direction: ltr; text-align: left; }}
  .post-text {{ font-size: 15.5px; line-height: 1.72; background: #f8fafc; padding: 12px 14px; border-radius: 8px; border: 1px solid #e2e8f0; margin-bottom: 12px; white-space: pre-wrap; }}
  .mech-grid {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }}
  .mech-btn {{ padding: 5px 10px; border: 1px solid #cbd5e1; background: #fff; border-radius: 16px; cursor: pointer; font-size: 12.5px; font-weight: 600; }}
  .mech-btn.selected {{ background: #1B365D; border-color: #1B365D; color: #fff; }}
  .row-inputs {{ display: grid; grid-template-columns: 1fr 180px; gap: 10px; }}
  input.txt-in, select.sel-in {{ width: 100%; box-sizing: border-box; padding: 7px 10px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 13px; }}
</style>
</head>
<body>
<div class="topbar">
  <h1>ניתוח שגיאות מרובד — 50 False Positives + 50 False Negatives</h1>
  <div class="progress-wrap">
    <span id="progText">0 / 100 הושלמו</span>
    <div class="bar"><div class="bar-fill" id="barFill"></div></div>
    <button class="btn btn-export" onclick="exportCSV()">הורד CSV מוכן</button>
    <button class="btn btn-reset" onclick="resetAll()">איפוס</button>
  </div>
</div>
<div class="container">
  <div class="guide">
    <strong>חוק פרטיות (L06):</strong> במאמר ובמצגת אסור לצטט טקסט מקורי — לכן כתבי בתיבת הסיכום רק <b>פרפרזה קצרה באנגלית/עברית</b> (ללא ציטוט מדויק). בסיום לחצי על <b>"הורד CSV מוכן"</b> ושמרי כ־<code>outputs/private_coding/error_analysis_100_coded.csv</code>.
  </div>
  <div class="tabs" id="tabs"></div>
  <div id="cards"></div>
</div>
<script>
const STORAGE_KEY = "nlp_seminar_err100_v2";
const RAW = {data_json};
const MECHS = [
  ["external_shock_angry_at_author", "אירוע חיצוני / כעס על הכותב"],
  ["supporter_rallying_dilution", "דילול על־ידי תומכים (לייקים/לבבות)"],
  ["empathetic_or_crisis_framing", "טון אמפתי / משבר לא־תוקפני"],
  ["unmodeled_sarcasm_quote_media", "סרקזם / ציטוט יריב / תמונה/וידאו"],
  ["boundary_near_threshold", "קרוב מאוד לסף (רעש חיתוך)"],
  ["small_denominator_noise", "מכנה קטן (<50 תגובות)"],
  ["unseen_lexical_signal", "מילה תוקפנית שלא בלקסיקון v2"]
];
let state = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");
let currentTab = "ALL";

function saveState() {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); updateProgress(); }}
function escapeHtml(s) {{ return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;"); }}

function setVal(id, field, val) {{
  if (!state[id]) state[id] = {{}};
  state[id][field] = val;
  saveState();
  renderCards();
}}

function updateProgress() {{
  let done = 0;
  for (const r of RAW) {{
    const s = state[r.error_id] || {{}};
    if (s.mechanism_code) done++;
  }}
  document.getElementById("progText").textContent = `${{done}} / ${{RAW.length}} הושלמו`;
  document.getElementById("barFill").style.width = `${{Math.round(100 * done / RAW.length)}}%`;
}}

function renderTabs() {{
  const tabsEl = document.getElementById("tabs");
  tabsEl.innerHTML = "";
  for (const [k, lbl] of [["ALL","הכל (100)"],["FP","False Positives (50)"],["FN","False Negatives (50)"]]) {{
    const b = document.createElement("button");
    b.className = "tab" + (currentTab === k ? " active" : "");
    b.textContent = lbl;
    b.onclick = () => {{ currentTab = k; renderTabs(); renderCards(); }};
    tabsEl.appendChild(b);
  }}
}}

function renderCards() {{
  const wrap = document.getElementById("cards");
  wrap.innerHTML = "";
  const list = currentTab === "ALL" ? RAW : RAW.filter(r => r.err_type === currentTab);
  for (const r of list) {{
    const s = state[r.error_id] || {{}};
    const mc = s.mechanism_code ?? r.mechanism_code ?? "";
    const fix = s.fixable_or_label_noise ?? r.fixable_or_label_noise ?? "";
    const para = s.paraphrased_summary ?? r.paraphrased_summary ?? "";
    const div = document.createElement("div");
    div.className = "card" + (mc ? " done" : "");
    const flags = [];
    if (r.low_denom_lt50 === "1") flags.push('<span class="badge b-flag">מכנה קטן &lt;50</span>');
    if (r.near_threshold_0_01 === "1") flags.push('<span class="badge b-flag">קרוב לסף</span>');
    const mechButtons = MECHS.map(([code, lbl]) =>
      `<button class="mech-btn ${{mc===code?'selected':''}}" onclick="setVal('${{r.error_id}}','mechanism_code','${{code}}')">${{lbl}}</button>`
    ).join("");
    div.innerHTML = `
      <div class="meta">
        <span class="badge ${{r.err_type==='FP'?'b-fp':'b-fn'}}">${{r.error_id}}</span>
        <strong>${{escapeHtml(r.PageName)}}</strong>
        <span>• ${{r.parsed_date.slice(0,10)}}</span>
        ${{flags.join(" ")}}
        ${{r.matched_lex_tokens ? `<span>• לקסיקון: <b>${{escapeHtml(r.matched_lex_tokens)}}</b></span>` : ""}}
      </div>
      <div class="stats">
        AngryRatio=${{(parseFloat(r.angry_ratio)*100).toFixed(2)}}% vs Cutoff=${{(parseFloat(r.threshold)*100).toFixed(2)}}% |
        Angry=${{r["Likes.Angry"]}} / Total=${{parseInt(r.total_reactions)}} |
        LR-L2 p=${{r.lr_l2_prob}} (pred=${{r.lr_l2_pred}}) | LR-L4 p=${{r.lr_l4_prob}} (pred=${{r.lr_l4_pred}})
      </div>
      <div class="post-text">${{escapeHtml(r.clean_text)}}</div>
      <div class="mech-grid">${{mechButtons}}</div>
      <div class="row-inputs">
        <input class="txt-in" type="text" value="${{escapeHtml(para)}}" placeholder="פרפרזה קצרה למאמר (בלי ציטוט מילה במילה!)"
               oninput="if(!state['${{r.error_id}}'])state['${{r.error_id}}']={{}}; state['${{r.error_id}}'].paraphrased_summary=this.value; saveState();" />
        <select class="sel-in" onchange="setVal('${{r.error_id}}','fixable_or_label_noise',this.value)">
          <option value="" ${{fix===''?'selected':''}}>בר־תיקון / רעש?</option>
          <option value="fixable_feature" ${{fix==='fixable_feature'?'selected':''}}>ניתן לתיקון בפיצ'רים</option>
          <option value="label_noise_or_shock" ${{fix==='label_noise_or_shock'?'selected':''}}>רעש תיוג / אירוע חיצוני</option>
          <option value="modality_gap" ${{fix==='modality_gap'?'selected':''}}>מגבלת מדיה (תמונה/וידאו)</option>
        </select>
      </div>
    `;
    wrap.appendChild(div);
  }}
}}

function csvEsc(v) {{
  const s = String(v ?? "");
  return (s.includes(",") || s.includes('"') || s.includes("\\n")) ? '"' + s.replace(/"/g,'""') + '"' : s;
}}

function exportCSV() {{
  const cols = Object.keys(RAW[0]);
  const lines = [cols.join(",")];
  for (const r of RAW) {{
    const s = state[r.error_id] || {{}};
    const row = Object.assign({{}}, r, s);
    lines.push(cols.map(c => csvEsc(row[c])).join(","));
  }}
  const blob = new Blob(["\\uFEFF" + lines.join("\\r\\n")], {{type: "text/csv;charset=utf-8;"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "error_analysis_100_coded.csv";
  a.click();
}}

function resetAll() {{
  if (confirm("לאפס את כל הקידודים השמורים בדפדפן?")) {{
    state = {{}};
    localStorage.removeItem(STORAGE_KEY);
    updateProgress();
    renderCards();
  }}
}}

renderTabs();
updateProgress();
renderCards();
</script>
</body>
</html>"""
    out_html.write_text(html, encoding="utf-8")


def build_all_coding_html() -> None:
    dev_csv = PRIVATE_DIR / "dev_semantic_audit_template.csv"
    err_csv = PRIVATE_DIR / "error_analysis_100.csv"
    if dev_csv.exists():
        out1 = PRIVATE_DIR / "dev_semantic_audit_coding.html"
        _build_dev_audit_html(dev_csv, out1)
        print(f"Built RTL coding app: {out1}")
    if err_csv.exists():
        out2 = PRIVATE_DIR / "error_analysis_100_coding.html"
        _build_error_100_html(err_csv, out2)
        print(f"Built RTL coding app: {out2}")


if __name__ == "__main__":
    build_all_coding_html()
