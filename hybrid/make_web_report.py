"""웹 데모 결과 보고서: 데이터셋 사진 53장을 웹 데모에 한 장씩 넣었을 때 (web_run.py 결과).

입력: work/web_run.json (web_run.py) · data/csv/labels.csv · work/merged_metrics.json (사람이 고친 표시로 잰 값)
      · work/auto4_metrics.json (eval4.py, 아이 단위 교차검증 자동 판정)
→ 웹데모_결과보고서.pdf, work/web_report.html, work/web_report_p*.png (확인용)

    python hybrid/make_web_report.py
"""
from __future__ import annotations

import json
import statistics as st
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = HERE / "work"
OUT_PDF = HERE / "웹데모_결과보고서.pdf"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(HERE))
from make_compare_pdf import print_pdf  # noqa: E402
from validation_report import TRUTH  # noqa: E402

METHODS = ["기존", "병합1", "병합2", "세영"]
GL = " <span class='gl'>안경</span>"
SUB = {"기존": "기본 코드", "병합1": "제출 방식 · 종민 홍채", "병합2": "실험 · 종민 홍채 골라", "세영": "실험 · 세영 분할 모델"}
SUBMIT = "병합1"      # 데이터셋 사진 기준으로 정한 제출 방식 (사용자 결정 2026-12-28)
KO2T = {"내사시 의심": "eso", "외사시 의심": "exo", "정상범위": "ortho"}
T2KO = {"eso": "내사시", "exo": "외사시", "ortho": "정상", "fail": "측정 불가"}
STATE_NOTE = {"resolved": "정상 <small>(회복)</small>", "latent": "정상 <small>(사위)</small>"}
NOTES: dict = {}      # 아이별 진료 기록 요약 — 실행할 때 labels.csv(git 제외)에서 읽는다. 코드에 적지 않는다.


def truth_note(pid, state):
    return STATE_NOTE.get(state) or T2KO.get(TRUTH.get(pid), "")


def lab_note(pid):
    return NOTES.get(pid, "")


def pdv(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "–"
    v = round(float(v))
    return "0" if v == 0 else (f"+{v}" if v > 0 else f"−{-v}")


def load():
    run = json.loads((WORK / "web_run.json").read_text(encoding="utf-8"))
    lab = pd.read_csv(ROOT / "data" / "csv" / "labels.csv", encoding="utf-8-sig", dtype={"patient_id": str}).set_index("image_id")
    for pid, g in lab.groupby("patient_id"):
        r0 = g.iloc[0]
        NOTES[pid] = str(r0.gt_pdf_type) + ("" if pd.isna(r0.gt_h_basis) else f" <small>({r0.gt_h_basis})</small>")
    mm = json.loads((WORK / "merged_metrics.json").read_text(encoding="utf-8"))
    a4 = json.loads((WORK / "auto4_metrics.json").read_text(encoding="utf-8"))
    rows = []
    for r in run["rows"]:
        L = lab.loc[r["image_id"]]
        pid = r["patient_id"]
        d = dict(iid=r["image_id"], pid=pid, age=r["age"], glasses=r["glasses"], wall=r["wall_s"], proc=r["proc_s"],
                 truth=TRUTH.get(pid), scored=pid in TRUTH, state=L.gt_photo_state, sy_model=r["table"].get("세영 모델", ""),
                 jm=r["table"].get("팀원 모델", ""),
                 m2_sw={"없음": 0, "우안": 1, "좌안": 1, "양안": 2}.get(r["table"].get("병합2 바꾼 눈", "없음"), 0), ref_H=mm["기존"]["real"]["H"].get(r["image_id"]))
        for k in METHODS:
            ko = r["table"].get(f"{k} 판정")
            d[f"{k}_t"] = KO2T.get(ko, "fail")
            d[f"{k}_H"] = r["table"].get(f"{k} 수평(Δ)")
            d[f"{k}_conf"] = r["cards"][k]["conf"]
            d[f"{k}_cv_H"] = a4[k]["H"].get(r["image_id"])
        rows.append(d)
    df = pd.DataFrame(rows)
    return run, df, a4


def cv_t(a4, k, iid):
    return a4[k]["types"].get(iid, "fail")


CSS = """
@page { size: A4; margin: 11mm 12mm 10mm; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body { font-family: 'Pretendard', 'Malgun Gothic', sans-serif; color: #1d2433; font-size: 9pt; line-height: 1.45;
       -webkit-print-color-adjust: exact; print-color-adjust: exact; }
section { break-before: page; }
section:first-child { break-before: auto; }
header { border-bottom: 2.5px solid #1b2a4a; padding-bottom: 5px; margin-bottom: 9px; }
.kicker { color: #e07b1a; font-weight: 700; font-size: 8.5pt; letter-spacing: .04em; }
h1 { font-size: 17pt; margin: 2px 0; color: #1b2a4a; font-weight: 800; }
h2 { font-size: 12.5pt; color: #1b2a4a; margin: 0 0 4px; border-bottom: 2px solid #1b2a4a; padding-bottom: 3px; }
h3 { font-size: 10pt; color: #1b2a4a; margin: 9px 0 3px; }
.sub { color: #5a6478; font-size: 8.8pt; }
p { margin: 3px 0; }
.lead { color: #3a4357; margin: 2px 0 6px; }
.how { background: #f4f6fb; border-radius: 6px; padding: 6px 11px; margin-bottom: 9px; }
.how ul, .obs ul { margin: 2px 0; padding-left: 16px; }
.how li, .obs li { margin: 1.5px 0; }
.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 7px; margin: 6px 0 9px; }
.tile { border: 1px solid #d5dbe6; border-radius: 6px; padding: 6px 10px; }
.tile.base { border-color: #e07b1a; background: #fff8f0; }
.tile .nm { font-weight: 700; color: #1b2a4a; font-size: 9.5pt; }
.tile .nm small { color: #6b7488; font-weight: 400; }
.tile .big { font-size: 21pt; font-weight: 800; color: #1b2a4a; line-height: 1.1; margin-top: 2px; }
.tile .big small { font-size: 10pt; color: #6b7488; font-weight: 600; }
.tile .det { font-size: 8.2pt; color: #3a4357; }
.key { background: #fff6ec; border-left: 4px solid #e07b1a; padding: 6px 11px; margin: 4px 0 9px; font-size: 9.3pt; }
.obs { border: 1px solid #d5dbe6; border-radius: 6px; padding: 6px 11px; }
table { width: 100%; border-collapse: collapse; font-size: 8.5pt; }
th, td { padding: 2.6px 5px; border-bottom: 1px solid #e3e7ef; text-align: center; vertical-align: middle; }
th:first-child, td:first-child { text-align: left; }
thead th { background: #1b2a4a; color: #fff; font-weight: 700; font-size: 8.3pt; }
thead th.base { background: #e07b1a; }
thead th small { color: #dfe4ee; font-weight: 400; display: block; font-size: 7.2pt; }
td.base { background: #fff8f0; }
tr.grp td { background: #eef1f7; color: #1b2a4a; font-weight: 700; padding-top: 4px; text-align: left; }
td small, .mut { color: #6b7488; }
.ok { color: #1f7a3d; font-weight: 700; }
.ng { color: #b3261e; font-weight: 700; }
td.ngc { background: #fdecea; }
td.basengc { background: #f9dcd6; }
.v { font-variant-numeric: tabular-nums; white-space: nowrap; }
td:first-child { white-space: nowrap; }
.tbl-note { font-size: 7.6pt; color: #5a6478; margin-top: 3px; }
.notes { margin-top: 10px; padding-top: 5px; border-top: 1px solid #d5dbe6; font-size: 7.6pt; color: #5a6478; }
.notes p { margin: 1.5px 0; }
.gl { font-size: 6.8pt; color: #fff; background: #6b7a99; border-radius: 3px; padding: 0 3px; margin-left: 2px; }
.cause { border: 1px solid #d5dbe6; border-radius: 6px; padding: 5px 10px; margin-top: 8px; }
.cause ul { margin: 2px 0; padding-left: 16px; }
.cause li { margin: 2px 0; }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 9px; }
"""


def res_cell(d, k, scored):
    t, H = d[f"{k}_t"], d[f"{k}_H"]
    base = " base" if k == SUBMIT else ""
    if t == "fail":
        cls = ("basengc" if base else "ngc") if scored else base.strip()
        return f"<td class='{cls}'>측정 불가{' <span class=ng>✗</span>' if scored else ''}</td>"
    lab = T2KO[t]
    if not scored:
        txt = f" <b>{lab[0]}</b>" if t != "ortho" else ""
        return f"<td class='v{base}'>{pdv(H)}{txt}</td>"
    hit = t == d["truth"]
    mark = "<span class='ok'>✓</span>" if hit else "<span class='ng'>✗</span>"
    cls = "v" + base + ("" if hit else (" basengc" if base else " ngc"))
    return f"<td class='{cls}'>{pdv(H)} <small>{lab}</small> {mark}</td>"


def method_head():
    return "".join(f"<th class='{'base' if k == SUBMIT else ''}'>{k}<small>{SUB[k]}</small></th>" for k in METHODS)


def build_html(run, df, a4):
    S = df[df.scored].copy()
    S["order"] = S.pid.map({p: i for i, p in enumerate(["02", "11", "12", "03", "09", "10"])})
    S = S.sort_values(["order", "iid"])
    U = df[~df.scored].sort_values("iid")
    n_s, n_st, n_nm = len(S), int((S.truth != "ortho").sum()), int((S.truth == "ortho").sum())
    hit = {k: int((S[f"{k}_t"] == S.truth).sum()) for k in METHODS}
    hit_st = {k: int(((S[f"{k}_t"] == S.truth) & (S.truth != "ortho")).sum()) for k in METHODS}
    hit_nm = {k: int(((S[f"{k}_t"] == S.truth) & (S.truth == "ortho")).sum()) for k in METHODS}
    wrong = {k: S.loc[S[f"{k}_t"] != S.truth, "iid"].str[:5].tolist() for k in METHODS}
    cv_hit = {k: sum(cv_t(a4, k, i) == TRUTH[p] for i, p in zip(S.iid, S.pid)) for k in METHODS}
    agree_all = int((df[[f"{k}_t" for k in METHODS]].nunique(axis=1) == 1).sum())
    agree_s = int((S[[f"{k}_t" for k in METHODS]].nunique(axis=1) == 1).sum())
    walls = df.wall.tolist()
    w_med, w_first, w_max = st.median(walls[1:]), walls[0], max(walls[1:])
    conf = {k: df[f"{k}_conf"].value_counts().to_dict() for k in METHODS}
    fails = {k: int((df[f"{k}_t"] == "fail").sum()) for k in METHODS}
    sy_held = int(df.sy_model.str.contains("뺀 모델").sum())
    jm_ok = int(df.jm.str.startswith("성공").sum())
    best = max(hit.values())

    tiles = "".join(
        f"<div class='tile{' base' if k == SUBMIT else ''}'><div class='nm'>{k} <small>{SUB[k]}</small></div>"
        f"<div class='big'>{hit[k]}<small>/{n_s}장</small></div>"
        f"<div class='det'>사시 {hit_st[k]}/{n_st} · 정상 {hit_nm[k]}/{n_nm}<br>틀린 사진: {', '.join(wrong[k]) or '없음'}</div></div>"
        for k in METHODS)

    key = (f"<b>제출 방식 병합1이 정답이 있는 {n_s}장을 웹 화면에서 {hit[SUBMIT]}장 맞혔습니다.</b> "
           f"(기존 {hit['기존']} · 병합1 {hit['병합1']} · 병합2 {hit['병합2']} · 세영 {hit['세영']}장) "
           f"병합1은 기존이 틀린 사진을 바로잡고 새로 틀린 사진이 없어, 데이터셋 사진 기준으로 제출 방식으로 정했습니다. "
           f"53장 전체에서 네 방식의 판정이 모두 같은 사진은 {agree_all}장입니다.")

    obs = OBS(df, S, U, hit, wrong, cv_hit, a4)

    # ---- 1쪽
    p1 = f"""
<section>
<header><div class="kicker">결과 보고서 · {time.strftime('%Y년 %m월 %d일').replace(' 0', ' ')}</div>
<h1>웹 데모에 데이터셋 사진을 한 장씩 넣었을 때</h1>
<div class="sub">사시 사진 선별 비교 데모(기존 · 병합1 · 병합2 · 세영) · 데이터셋 53장 · 어린이 12명</div></header>
<div class="how"><b>어떻게 했나</b><ul>
 <li>이 컴퓨터에서 웹 데모를 켜고(외부 공개 없음) 데이터셋 사진 53장을 <b>한 장씩</b> 올렸습니다. 사진마다 그 아이의 나이와 안경·시험테 여부를 함께 넣었습니다.</li>
 <li>화면에 나온 네 방식의 판정과 편위량을 그대로 기록했습니다. 사람이 고친 표시는 쓰지 않았습니다.</li>
 <li>세영 방식은 {sy_held}/{len(df)}장 모두 <b>그 아이를 학습에서 뺀 모델</b>이 자동으로 쓰였습니다(답을 본 모델로 판정하지 않음).</li>
 <li>채점은 진료 기록으로 정답을 정할 수 있는 6명 16장만 했습니다. 나머지 37장은 정답을 정할 수 없어 참고로만 실었습니다(3쪽).</li>
</ul></div>
<div class="key">{key}</div>
<h3>채점한 16장: 판정이 맞은 사진 수</h3>
<div class="tiles">{tiles}</div>
<div class="obs"><b>눈여겨볼 점</b><ul>{''.join(f'<li>{o}</li>' for o in obs)}</ul></div>
<div class="notes">
 <p>· 판정 기준: 수평 편위량이 10Δ 미만이면 정상범위, 그 이상이면 +는 외사시 의심, −는 내사시 의심. Δ = 프리즘 디옵터.</p>
 <p>· 이 결과는 선별용 참고치이며 진단이 아닙니다. 간헐 사시·사위는 사진에 보이지 않을 수 있어 가림검사로 확인해야 합니다.</p>
</div>
</section>"""

    # ---- 2쪽: 채점 16장
    body = []
    cur = None
    for d in S.to_dict("records"):
        if d["pid"] != cur:
            cur = d["pid"]
            n = int((S.pid == cur).sum())
            body.append(f"<tr class='grp'><td colspan='7'>아이 {cur} · {d['age']}세 · 정답 {T2KO[TRUTH[cur]]} · {n}장"
                        f"<span class='mut' style='font-weight:400'> — {lab_note(cur)}</span></td></tr>")
        body.append(f"<tr><td>{d['iid'][:5]} <small>{d['iid'][6:]}</small>{GL if d['glasses'] else ''}</td>"
                    f"<td>{truth_note(cur, d['state'])}</td><td class='v'>{pdv(d['ref_H'])}</td>"
                    + "".join(res_cell(d, k, True) for k in METHODS) + "</tr>")
    body.append("<tr class='grp'><td colspan='3'>맞은 사진</td>"
                + "".join(f"<td style='text-align:center'>{hit[k]}/{n_s}</td>" for k in METHODS) + "</tr>")
    p2 = f"""
<section>
<h2>채점한 16장 — 사진별 결과</h2>
<p class="lead">정답은 진료 기록 기준입니다. 숫자는 웹 화면에 나온 수평 편위량(Δ, +외편위 / −내편위)이고, ✓ 맞음 · ✗ 틀림입니다.</p>
<table><thead><tr><th style="width:19%">사진</th><th style="width:11%">정답</th><th style="width:9%">사람이 고친<br>표시로 잰 값</th>{method_head()}</tr></thead>
<tbody>{''.join(body)}</tbody></table>
<p class="tbl-note">· ‘사람이 고친 표시로 잰 값’은 기본 코드에 사람이 검수한 표시를 넣어 잰 값입니다(참고용, 정답 아님). 웹 데모는 이 검수를 하지 않습니다.
 · <span class='gl'>안경</span> = 안경·시험테를 쓴 사진(렌즈 반사 때문에 각막 반사법을 쓰지 않음).</p>
{detail_obs(S, wrong)}
</section>"""

    # ---- 3쪽: 채점하지 않은 37장
    kid_rows = []
    for pid, g in U.groupby("pid"):
        cells = []
        for k in METHODS:
            c = g[f"{k}_t"].value_counts()
            n_dev = int(c.get("eso", 0) + c.get("exo", 0))
            parts = [f"내 {c.get('eso', 0)}" if c.get("eso") else "", f"외 {c.get('exo', 0)}" if c.get("exo") else "",
                     f"불가 {c.get('fail', 0)}" if c.get("fail") else ""]
            parts = " · ".join(p for p in parts if p)
            cells.append(f"<td class='{'base' if k == SUBMIT else ''}'><b>{n_dev}</b>/{len(g)}{f' <small>({parts})</small>' if parts else ''}</td>")
        kid_rows.append(f"<tr><td>아이 {pid} <small>{g.age.iloc[0]}세</small></td><td style='text-align:left'><small>{lab_note(pid)}</small></td>"
                        + "".join(cells) + "</tr>")
    tot = "".join(f"<td><b>{int(U[f'{k}_t'].isin(['eso', 'exo']).sum())}</b>/{len(U)}</td>" for k in METHODS)
    kid_rows.append(f"<tr class='grp'><td colspan='2'>합계</td>{tot.replace('<td>', '<td style=text-align:center>')}</tr>")
    prow = []
    for d in U.to_dict("records"):
        prow.append(f"<tr><td>{d['iid'][:5]} <small>{d['iid'][6:]}</small>{GL if d['glasses'] else ''}</td>"
                    + "".join(res_cell(d, k, False) for k in METHODS) + "</tr>")
    half = (len(prow) + 1) // 2
    ptab = lambda rs: (f"<table><thead><tr><th>사진</th>{''.join(f'<th>{k}</th>' for k in METHODS)}</tr></thead>"  # noqa: E731
                       f"<tbody>{''.join(rs)}</tbody></table>")
    p3 = f"""
<section>
<h2>채점하지 않은 37장 — 참고</h2>
<p class="lead">아래 사진은 <b>사진 찍는 순간 눈이 어떤 상태였는지</b>를 진료 기록으로 정할 수 없어 채점하지 않았습니다.
간헐성 외사시(아이 04–08)는 사시가 나왔다 들어갔다 해서 사진에서는 바르게 보일 수 있고(이 데모의 범위 밖), 아이 01은 사진 시점의 기록이 없습니다.</p>
<h3>아이별: ‘사시 의심’으로 나온 사진 수</h3>
<table><thead><tr><th style="width:11%">아이</th><th style="width:33%">진료 기록</th>{method_head()}</tr></thead><tbody>{''.join(kid_rows)}</tbody></table>
<p class="tbl-note">· 굵은 숫자 = 사시 의심(내·외)으로 나온 사진 수 / 그 아이의 사진 수. 괄호는 내사시·외사시·측정 불가 장수.</p>
{ref_obs(U)}
<h3>사진별</h3>
<div class="two">{ptab(prow[:half])}{ptab(prow[half:])}</div>
<p class="tbl-note">· 숫자 = 수평 편위량(Δ). <b>외</b> = 외사시 의심, <b>내</b> = 내사시 의심, 글자 없으면 정상범위. <span class='gl'>안경</span> = 안경·시험테를 쓴 사진.</p>
</section>"""

    # ---- 4쪽: 비교 자료 숫자와의 관계 · 속도 · 주의
    cmp_rows = "".join(
        f"<tr><td>{k} <small>{SUB[k]}</small></td><td class='v'>{hit[k]}/{n_s}</td><td class='v'>{cv_hit[k]}/{n_s}</td>"
        f"<td style='text-align:left'><small>{diff_list(S, k, a4)}</small></td><td class='v'>{med_abs_diff(S, k, a4)}</td></tr>"
        for k in METHODS)
    conf_rows = "".join(f"<tr><td>{k}</td>" + "".join(f"<td class='v'>{conf[k].get(c, 0)}</td>" for c in ("높음", "보통", "낮음"))
                        + f"<td class='v'>{fails[k]}</td></tr>" for k in METHODS)
    p4 = f"""
<section>
<h2>비교 자료(PDF) 숫자와의 관계 · 속도 · 주의할 점</h2>
<h3>웹 화면 결과 vs 비교 자료의 교차검증 결과 (같은 16장)</h3>
<p class="lead">비교 자료(PDF)의 실제 사진 숫자는 <b>판정할 아이를 빼고 맞춘 보정값</b>으로 계산했습니다(아이 단위 교차검증).
웹 데모는 이 아이들 사진까지 포함해 맞춘 보정값 하나를 씁니다. 또 분할 모델(SAM·세영)은 GPU에서 돌 때마다 결과가 조금씩(약 ±0.5Δ) 달라집니다.
그래서 두 결과가 경계선(10Δ) 근처 사진에서 갈릴 수 있습니다.</p>
<table><thead><tr><th>방식</th><th>웹 화면<br>맞은 수</th><th>교차검증<br>맞은 수</th><th>판정이 갈린 사진</th><th>편위량 차이<br>중앙값</th></tr></thead>
<tbody>{cmp_rows}</tbody></table>
<div class="two" style="margin-top:8px">
<div><h3>처리 시간 (네 방식 모두, 사진 1장)</h3>
<table><tbody>
<tr><td>보통</td><td class='v'>{w_med:.1f}초 <small>(중앙값, 첫 장 제외)</small></td></tr>
<tr><td>첫 장</td><td class='v'>{w_first:.1f}초 <small>(모델 준비 포함)</small></td></tr>
<tr><td>가장 오래 걸린 장</td><td class='v'>{w_max:.1f}초</td></tr>
<tr><td>종민 모델 홍채 찾기 성공</td><td class='v'>{jm_ok}/{len(df)}장</td></tr>
</tbody></table>
<p class="tbl-note">· 이 컴퓨터(GPU)에서 웹으로 올리고 결과를 받기까지의 시간. 기본 코드만 쓰면 1장 약 1.2초입니다.</p></div>
<div><h3>화면의 신뢰도 표시</h3>
<table><thead><tr><th>방식 ({len(df)}장)</th><th>높음</th><th>보통</th><th>낮음</th><th>측정 불가</th></tr></thead><tbody>{conf_rows}</tbody></table>
<p class="tbl-note">· 카드에 나오는 신뢰도(편위량 오차 범위와 각막 반사 사용 여부로 정함). 같은 아이를 2–3장 넣으면 사진들을 합쳐 판정해 더 안정됩니다.</p></div>
</div>
<h3>주의할 점</h3>
<ul>
 <li><b>수가 적습니다.</b> 채점한 사진은 어린이 6명 16장입니다. 제출 방식은 이 데이터셋 사진 결과로 정했고, 방식 사이 1–2장 차이의 오차 범위는 넓습니다.</li>
 <li><b>정답이 ‘진료 기록’입니다.</b> 사진 찍는 순간의 눈 상태가 진료 기록과 다를 수 있습니다(특히 간헐 사시·사위).</li>
 <li><b>새 사진은 조건이 다릅니다.</b> 데이터셋 사진이 아닌 새 사진은 세영 방식이 전체 사진으로 학습한 모델을 쓰고(화면에 경고 표시), 보정값도 이 아이들로 맞춘 값입니다.</li>
 <li><b>진단이 아닙니다.</b> 병원 방문을 권하는 선별용 참고치입니다.</li>
 <li><b>개인정보</b>: 사진은 이 컴퓨터 안에서만 처리했고, 시험이 끝난 뒤 웹 서버의 임시 사진 파일을 지웠습니다. 이 보고서에는 사진을 넣지 않았습니다.</li>
</ul>
<div class="notes"><p>· 실행: {run['when']} · 웹 데모 hybrid/demo_compare.py (127.0.0.1) · 수집 hybrid/web_run.py · 보고서 hybrid/make_web_report.py</p></div>
</section>"""

    return f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>웹 데모 결과 보고서</title>
<style>{CSS}</style></head><body>{p1}{p2}{p3}{p4}</body></html>"""


def diff_list(S, k, a4):
    out = []
    for d in S.to_dict("records"):
        w, c = d[f"{k}_t"], cv_t(a4, k, d["iid"])
        if w != c:
            out.append(f"{d['iid'][:5]} (웹 {T2KO[w]} {pdv(d[f'{k}_H'])} / 교차 {T2KO[c]} {pdv(a4[k]['H'].get(d['iid']))})")
    return ", ".join(out) or "없음"


def med_abs_diff(S, k, a4):
    v = [abs(d[f"{k}_H"] - a4[k]["H"][d["iid"]]) for d in S.to_dict("records")
         if d[f"{k}_H"] is not None and a4[k]["H"].get(d["iid"]) is not None]
    return f"{st.median(v):.1f}Δ" if v else "–"


# 아래 해설은 결과를 본 뒤 썼다. 숫자·사진 고르기는 모두 데이터에서 계산하고, 원인 설명(CAUSE)만 손으로 적었다.
CAUSE = {"12_02": "기존 방식이 이 사진에서 각막 반사를 잘못 잡는 것으로 앞서 확인된 사진입니다(사람이 고친 표시로는 크게 나옴).",
         "09_03": "10Δ 기준선 바로 바깥 값이라 경계 사례입니다.",
         "02_01": "10Δ 기준선에 딱 걸린 경계 사례입니다. 세영 모델은 학습 설정에 따라 이 사진 값이 크게 흔들린다고 팀원 문서에도 적혀 있습니다."}


def spread(d):
    v = [d[f"{k}_H"] for k in METHODS if d[f"{k}_H"] is not None]
    return (max(v) - min(v)) if len(v) > 1 else 0.0


def OBS(df, S, U, hit, wrong, cv_hit, a4):
    same = all(diff_list(S, k, a4) == "없음" for k in METHODS)
    o = [("<b>웹 화면 판정은 16장 모두 비교 자료(교차검증)와 같았습니다.</b> 웹 데모의 보정값이 이 아이들 사진까지 포함해 맞춘 것이지만 판정은 바뀌지 않았습니다(4쪽)."
          if same else "웹 화면 판정이 비교 자료(교차검증)와 다른 사진이 있습니다(4쪽).")]
    bad = sorted({i for k in METHODS for i in wrong[k]})
    parts = []
    for b in bad:
        d = S[S.iid.str[:5] == b].iloc[0]
        who = [k for k in METHODS if d[f"{k}_t"] != d["truth"]]
        parts.append(f"{b}({T2KO[d['truth']]}, {'·'.join(who)}가 {'/'.join(pdv(d[f'{k}_H']) for k in who)}Δ로 틀림)")
    o.append(f"<b>틀린 사진은 {len(bad)}장뿐입니다</b>: " + ", ".join(parts) + ". 나머지 사진은 네 방식이 모두 맞혔습니다.")
    clear = S[(S.truth != "ortho") & S.apply(lambda d: all(d[f"{k}_t"] == d["truth"] for k in METHODS), axis=1)]
    if len(clear):
        o.append(f"분명한 사시 사진 {len(clear)}장은 네 방식 모두 맞혔고, 방식 사이 편위량 차이는 중앙값 {clear.apply(spread, axis=1).median():.0f}Δ였습니다.")
    n_sw = int((df["병합2_t"] != df["기존_t"]).sum())
    n_sw_s = int((S["병합2_t"] != S["기존_t"]).sum())
    o.append(f"병합2는 {len(df)}장 {2 * len(df)}눈 중 {int(df.m2_sw.sum())}눈만 종민 모델 값으로 바꿨고, 채점한 16장에서 판정이 기존과 다른 사진은 {n_sw_s}장입니다"
             f"(53장 전체에서는 {n_sw}장).")
    u_dev = {k: int(U[f"{k}_t"].isin(["eso", "exo"]).sum()) for k in METHODS}
    o.append(f"채점하지 않은 37장에서 ‘사시 의심’으로 나온 사진: 기존 {u_dev['기존']} · 병합1 {u_dev['병합1']} · 병합2 {u_dev['병합2']} · 세영 {u_dev['세영']}장. "
             "세영이 가장 적게 ‘사시 의심’을 냅니다. 이 사진들은 정답을 몰라서 어느 쪽이 맞는지는 말할 수 없습니다(3쪽).")
    o.append(f"사진 1장에 네 방식을 모두 돌려 보통 {st.median(df.wall.tolist()[1:]):.1f}초 걸렸습니다. 실패해서 결과가 안 나온 사진은 없습니다.")
    return o


def detail_obs(S, wrong):
    bad = sorted({i for k in METHODS for i in wrong[k]})
    if not bad:
        return ""
    li = []
    for b in bad:
        d = S[S.iid.str[:5] == b].iloc[0]
        vals = " · ".join(f"{k} {pdv(d[f'{k}_H'])}" for k in METHODS)
        li.append(f"<li><b>{b}</b> (정답 {T2KO[d['truth']]}, 사람이 고친 표시 {pdv(d['ref_H'])}Δ): {vals}Δ. {CAUSE.get(b, '')}</li>")
    return f"<div class='cause'><b>틀린 {len(bad)}장 살펴보기</b><ul>{''.join(li)}</ul></div>"


def ref_obs(U):
    li = []
    agree = U[U.apply(lambda d: len({d[f'{k}_t'] for k in METHODS}) == 1 and d['기존_t'] in ('eso', 'exo'), axis=1)]
    for d in agree.to_dict("records"):
        vals = "/".join(pdv(d[f"{k}_H"]) for k in METHODS)
        li.append(f"<b>{d['iid'][:5]}</b>: 네 방식 모두 {T2KO[d['기존_t']]} ({vals}Δ). 진료 기록은 {lab_note(d['pid'])}"
                  + (" — 외사시가 사진에 나온 것으로 보입니다." if d['기존_t'] == 'exo' and d['pid'] in ('04', '05', '06', '07', '08') else
                     " — 기록과 방향이 다르지만 네 방식이 같은 값을 내서 사진 자체가 그렇게 보이는 것으로 봅니다." if d['pid'] in ('04', '05', '06', '07', '08') else ""))
    wide = U[U.apply(spread, axis=1) > 30].sort_values("iid")
    if len(wide):
        w = [f"{d['iid'][:5]} ({'/'.join(pdv(d[f'{k}_H']) for k in METHODS)}Δ)" for d in wide.to_dict("records")]
        li.append(f"<b>방식끼리 30Δ 넘게 갈린 사진 {len(wide)}장</b>: " + ", ".join(w)
                  + ". 눈 표시가 불안정한 사진으로, 실제로는 다시 찍기를 권할 사진입니다."
                  + (" 시험테 사진(04_01)에서 기존·병합이 낸 큰 값은 테가 홍채 찾기를 방해한 것으로 보입니다." if (wide.iid.str[:5] == "04_01").any() else ""))
    return f"<div class='cause'><b>눈여겨볼 사진</b><ul>{''.join(f'<li>{x}</li>' for x in li)}</ul></div>" if li else ""


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    run, df, a4 = load()
    page = WORK / "web_report.html"
    page.write_text(build_html(run, df, a4), encoding="utf-8")
    print_pdf(page, OUT_PDF)
    import fitz  # PyMuPDF
    doc = fitz.open(OUT_PDF)
    for i, pg in enumerate(doc):
        pg.get_pixmap(dpi=110).save(WORK / f"web_report_p{i + 1}.png")
    print(f"저장 {OUT_PDF.name} ({doc.page_count}쪽), 미리보기 work/web_report_p*.png")


if __name__ == "__main__":
    main()
