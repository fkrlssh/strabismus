"""제출용 1쪽 비교 자료: 데이터셋 실제 사진 기준으로 기존 / 병합1 / 병합2 / 세영 비교 (제출 방식 = 병합1).

판단 기준은 데이터셋의 실제 사진이다(사용자 결정 2026-12-28, 합성 사진은 근거로 쓰지 않고 각주로만 적음).
숫자 출처: work/auto4_metrics.json (eval4.py, 자동 경로 LOPO) · work/web_run.json (web_run.py, 웹 데모 한 장씩)
· work/merged_metrics.json (검수 라벨 경로, 합성 사진 각주) · work/result.json · work/sylee_check.csv · outputs/hackathon/speed.csv.
HTML → Edge(또는 Chrome) 헤드리스 인쇄 → PDF 1쪽.
→ 업체용_비교자료.pdf, work/compare_page.html, work/compare_page.png (데모 '비교 자료' 탭과 확인용)

    python hybrid/make_compare_pdf.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = HERE / "work"
OUT_PDF = HERE / "업체용_비교자료.pdf"
BROWSERS = [Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")]
KEYS = ["기존", "병합1", "병합2", "세영"]
SUBMIT = "병합1"
MM_KEY = {"기존": "기존", "병합1": "병합1_전부교체", "병합2": "병합2_선택규칙"}   # merged_metrics.json 이름
RULE_MM = 0.8          # README 2차 '고른 규칙' (2026-12-27 01:51 고정)
KO2T = {"내사시 의심": "eso", "외사시 의심": "exo", "정상범위": "ortho"}


def short(iid):
    return iid[:5]


def data():
    sys.path.insert(0, str(ROOT / "scripts"))
    from validation_report import TRUTH
    real = json.loads((WORK / "auto4_metrics.json").read_text(encoding="utf-8"))
    m = json.loads((WORK / "merged_metrics.json").read_text(encoding="utf-8"))
    web = json.loads((WORK / "web_run.json").read_text(encoding="utf-8"))["rows"]
    res1 = json.loads((WORK / "result.json").read_text(encoding="utf-8"))
    speed = pd.read_csv(ROOT / "outputs" / "hackathon" / "speed.csv", encoding="utf-8-sig")
    syc = pd.read_csv(WORK / "sylee_check.csv", encoding="utf-8-sig")
    web_hit = {k: sum(KO2T.get(r["table"].get(f"{k} 판정")) == TRUTH[r["patient_id"]] for r in web if r["patient_id"] in TRUTH)
               for k in KEYS}
    n_web = sum(r["patient_id"] in TRUTH for r in web)
    rev = {k: m[v]["real"] for k, v in MM_KEY.items()}
    hits = {k: m[v]["test_hits"] for k, v in MM_KEY.items()}
    names = [n for n in hits["기존"] if "_rnd_" in n]
    sv = sum(1 for n in names if not hits["기존"][n] and hits[SUBMIT][n])
    ls = sum(1 for n in names if hits["기존"][n] and not hits[SUBMIT][n])
    ph = dict(base=m["기존"]["test"]["total"][0], sub=m[MM_KEY[SUBMIT]]["test"]["total"][0], n=m["기존"]["test"]["total"][1],
              p=binomtest(sv, sv + ls).pvalue if sv + ls else 1.0)
    jm = json.loads((WORK / "jm_iris4.json").read_text(encoding="utf-8"))
    return dict(R=real, rev=rev, web_hit=web_hit, n_web=n_web, ph=ph, t_base=float(speed["t_total_s"].median()),
                t_jm=float(res1["jm_t_median_s"]), t_sy=float(syc[syc.seg == "periseg"].t_s.iloc[1:].median()),
                n_photos=real["기존"]["dev_ok"][1], jm_fail=sum(v.get("status") != "ok" for v in jm.values()))


CSS = """
@page { size: A4; margin: 0; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body { font-family: 'Pretendard', 'Malgun Gothic', sans-serif; color: #1d2433; font-size: 9.2pt; line-height: 1.45;
       -webkit-print-color-adjust: exact; print-color-adjust: exact; }
.page { width: 210mm; height: 296mm; padding: 11mm 12mm 9mm; display: flex; flex-direction: column; overflow: hidden; }
header { border-bottom: 2.5px solid #1b2a4a; padding-bottom: 5px; margin-bottom: 9px; }
.kicker { color: #e07b1a; font-weight: 700; font-size: 8.5pt; letter-spacing: .04em; }
h1 { font-size: 17pt; margin: 2px 0 2px; color: #1b2a4a; font-weight: 800; letter-spacing: -.01em; }
.sub { color: #5a6478; font-size: 8.8pt; }
.key { background: #fff6ec; border-left: 4px solid #e07b1a; padding: 7px 11px; margin-bottom: 9px; font-size: 9.6pt; }
.key b { color: #1b2a4a; }
.cards { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin-bottom: 9px; }
.card { border: 1px solid #d5dbe6; border-radius: 6px; padding: 5px 8px; }
.card.pick { border: 1.5px solid #e07b1a; background: #fff8f0; }
.card h3 { margin: 0 0 2px; font-size: 9.8pt; color: #1b2a4a; }
.card .tag { display: inline-block; font-size: 7.3pt; font-weight: 700; color: #fff; background: #6b7a99;
             border-radius: 3px; padding: 0 5px; margin-right: 4px; vertical-align: 1px; }
.card .tag.base { background: #1b2a4a; }
.card.pick .tag { background: #e07b1a; }
.card p { margin: 0; font-size: 8.2pt; color: #3a4357; line-height: 1.38; }
table { width: 100%; border-collapse: collapse; font-size: 9pt; }
th, td { padding: 3.4px 6px; border-bottom: 1px solid #e3e7ef; text-align: center; vertical-align: middle; }
th:first-child, td:first-child { text-align: left; }
thead th { background: #1b2a4a; color: #fff; font-weight: 700; font-size: 8.8pt; }
thead th.pick { background: #e07b1a; }
td.pick { background: #fff8f0; font-weight: 600; }
tr.grp td { background: #eef1f7; color: #1b2a4a; font-weight: 700; font-size: 8.7pt; padding-top: 4px; }
td small { color: #6b7488; font-weight: 400; }
.col-note { font-size: 7.4pt; color: #dfe4ee; font-weight: 400; display: block; }
.concl { margin-top: 9px; display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.box { border: 1px solid #d5dbe6; border-radius: 6px; padding: 7px 10px; }
.box h4 { margin: 0 0 3px; font-size: 9.6pt; color: #1b2a4a; }
.box ul { margin: 0; padding-left: 15px; }
.box li { margin: 1.5px 0; font-size: 8.6pt; }
.box.go { border-color: #1b2a4a; background: #f4f6fb; }
.notes { margin-top: auto; padding-top: 6px; border-top: 1px solid #d5dbe6; font-size: 7.5pt; color: #5a6478; line-height: 1.42; }
.notes p { margin: 1px 0; }
"""


def build_html(d):
    R, rev = d["R"], d["rev"]
    eyes = 2 * d["n_photos"]
    n_st, n_nm = R["기존"]["type"][1], R["기존"]["spec"][1]
    n_all = n_st + n_nm
    ok = {k: R[k]["type"][0] + R[k]["spec"][0] for k in KEYS}

    def cls(k):
        return " class='pick'" if k == SUBMIT else ""

    def row(label, vals, trcls=""):
        return f"<tr class='{trcls}'><td>{label}</td>" + "".join(f"<td{cls(k)}>{v}</td>" for k, v in zip(KEYS, vals)) + "</tr>"

    def grp(label):
        return f"<tr class='grp'><td colspan='{len(KEYS) + 1}'>{label}</td></tr>"

    def wrong(k):
        w = R[k]["wrong"]
        return "없음" if not w else f"{len(w)}장 <small>({', '.join(short(i) for i in w)})</small>"

    def rev_ok(k):
        if k not in rev:
            return "<small>해당 없음</small>"
        return f"{rev[k]['type'][0] + rev[k]['spec'][0]}/{rev[k]['type'][1] + rev[k]['spec'][1]}"

    def rev_mae(k):
        if k not in rev:
            return "–"
        sup = "¹" if rev[k]["n_known"] != rev["기존"]["n_known"] else ""
        return f"{rev[k]['mae']:.1f}Δ <small>({rev[k]['n_known']}장)</small>{sup}"

    rows = [
        grp(f"데이터셋 실제 사진 · 정답이 있는 {n_all}장 (어린이 6명) · 사람 손 없이 자동 판정"),
        row("<b>맞게 판정한 사진</b>", [f"<b>{ok[k]}</b>/{n_all}" for k in KEYS]),
        row(f"&nbsp;· 사시 사진을 내·외사시로 맞게 ({n_st}장)", [f"{R[k]['type'][0]}/{R[k]['type'][1]}" for k in KEYS]),
        row(f"&nbsp;· 정상 사진을 정상으로 ({n_nm}장)", [f"{R[k]['spec'][0]}/{R[k]['spec'][1]}" for k in KEYS]),
        row("틀린 사진", [wrong(k) for k in KEYS]),
        row("편위량 평균 오차 <small>(각막 반사 기준값 대비)</small>", [f"{R[k]['mae']:.1f}Δ <small>({R[k]['n_known']}장)</small>" for k in KEYS]),
        row("편위량 오차 ±10Δ 안", [f"{R[k]['w10']}/{R[k]['n_known']}" for k in KEYS]),
        grp(f"같은 {d['n_web']}장을 웹 데모에 한 장씩 넣었을 때"),
        row("<b>맞게 판정한 사진</b>", [f"<b>{d['web_hit'][k]}</b>/{d['n_web']}" for k in KEYS]),
        grp("참고 · 사람이 눈 표시(홍채·눈구석)를 고친 뒤 판정"),
        row("맞게 판정한 사진", [rev_ok(k) for k in KEYS]),
        row("편위량 평균 오차", [rev_mae(k) for k in KEYS]),
        grp(f"데이터셋 {d['n_photos']}장 전체 (어린이 12명) · 실행"),
        row("측정하지 못한 사진", [f"{R[k]['dev_ok'][1] - R[k]['dev_ok'][0]}" for k in KEYS]),
        row(f"홍채를 종민 모델 값으로 바꾼 눈 <small>({eyes}눈)</small>",
            ["0"] + [f"{R[k]['sw_real']}/{eyes}" for k in ("병합1", "병합2")] + ["<small>분할 모델 자체를 바꿈</small>"]),
        row("사진 1장 처리 시간 <small>(GPU)</small>", [f"약 {d['t_base']:.1f}초"]
            + [f"+{d['t_jm']:.2f}초 <small>(종민 모델, CPU)</small>"] * 2 + [f"약 {d['t_sy']:.1f}초"]),
        row("필요한 실행 환경", ["PyTorch", "PyTorch + TensorFlow", "PyTorch + TensorFlow", "PyTorch <small>(모델 3개)</small>"]),
    ]

    bw = R["기존"]["wrong"]
    key = (f"<b>제출 방식: 병합1</b> (기존 계산 + 종민 모델 홍채). 데이터셋의 정답이 있는 실제 사진 {n_all}장을 사람 손 없이 판정했을 때 "
           f"<b>병합1만 {ok[SUBMIT]}장을 모두 맞혔고</b>, 웹 데모에 한 장씩 넣었을 때도 {d['web_hit'][SUBMIT]}/{d['n_web']}였습니다. "
           f"편위량 오차도 기존보다 작습니다({R['기존']['mae']:.1f} → {R[SUBMIT]['mae']:.1f}Δ).")

    def card(k, tag, title, text):
        tcls = "tag base" if tag == "기본 코드" else "tag"
        return f"<div class='card{' pick' if k == SUBMIT else ''}'><h3><span class='{tcls}'>{tag}</span>{title}</h3><p>{text}</p></div>"
    cards = "<div class='cards'>" + "".join([
        card("기존", "기본 코드", "기존", "범용 분할 모델(SAM)로 홍채를 찾고, 내안각 기준 위치와 각막 반사로 편위량을 계산합니다."),
        card("병합1", "제출", "병합1 · 홍채 교체", "기존 계산은 그대로 두고, 홍채 위치만 종민이 눈 사진으로 학습시킨 모델(U-Net) 값으로 바꿉니다."),
        card("병합2", "실험", "병합2 · 골라 쓰기", f"두 모델의 홍채 중심이 가로로 {RULE_MM}mm 넘게 어긋나는 눈만 종민 모델 값을 씁니다."),
        card("세영", "실험", "세영 · 눈 분할 모델", "SAM 대신 세영이 학습시킨 분할 모델(DeepLabV3, 3개 평균)로 홍채·눈 영역을 찾습니다."),
    ]) + "</div>"

    concl = f"""
<div class="concl">
 <div class="box"><h4>왜 병합1인가</h4><ul>
  <li><b>기존이 틀린 2장을 바로잡았습니다</b>: {short(bw[0])}(정상인 아이를 내사시 의심으로 봄), {short(bw[1])}(외사시를 놓침).</li>
  <li><b>새로 틀린 사진이 없습니다</b>: 기존이 맞힌 {ok['기존']}장은 그대로 맞혔습니다.</li>
  <li>사람이 눈 표시를 고쳐도 {rev_ok(SUBMIT)}로, 홍채를 찾는 모델을 바꿔도 판정이 흔들리지 않습니다.</li>
  <li>세영은 {ok['세영']}/{n_all}(경계선 사진 1장을 정상으로 봄), 병합2는 기존과 같은 판정입니다.</li>
 </ul></div>
 <div class="box go"><h4>쓸 때 알아 둘 것</h4><ul>
  <li>기존 방식 위에 종민 모델 홍채를 얹는 구조라, 문제가 생기면 바로 기존 방식으로 돌아갈 수 있습니다.</li>
  <li>종민 모델이 홍채 경계를 충분히 못 보는 사진({d['n_photos']}장 중 {d['jm_fail']}장)은 자동으로 기존 홍채를 씁니다.</li>
  <li>TensorFlow가 추가로 필요하고, 사진 1장에 약 {d['t_jm']:.2f}초가 더 걸립니다.</li>
  <li>정확도를 더 올리는 길: <b>같은 아이를 2–3장 찍기</b>, 카메라 정면 응시.</li>
 </ul></div>
</div>"""

    ph = d["ph"]
    notes = f"""
<div class="notes">
 <p>· 실제 사진은 판정할 아이를 빼고 맞춘 보정값으로 판정했습니다(아이 단위 교차검증). 세영 모델도 그 아이를 학습에서 뺀 모델을 썼습니다. 어린이 6명·16장으로 수가 적어, 방식 사이 1–2장 차이의 오차 범위는 넓습니다.</p>
 <p>· 편위량 오차의 기준값은 각막 반사로 잰 편위량이며, 정위가 확인된 사진(수술 후 회복·사위)은 0Δ로 둡니다. 프리즘 가림검사 값과 직접 비교한 것은 아닙니다.</p>
 <p>¹ 병합1은 사람이 고친 표시에서 1장의 각막 반사 정합이 실패해 23장으로 계산했습니다.</p>
 <p>· 판단은 데이터셋 실제 사진으로 했습니다. 정상 사진의 눈을 컴퓨터로 돌린 합성 사진 시험({ph['n']}장)에서는 병합1과 기존의 차이가 우연 범위였습니다({ph['sub']} vs {ph['base']}장, p={ph['p']:.2f}).</p>
 <p>· 이 결과는 선별용 참고치이며 진단이 아닙니다. 간헐 사시·사위는 사진에 보이지 않을 수 있어 가림검사로 확인해야 합니다.</p>
</div>"""

    head = "".join(f"<th{cls(k)}>{t}<span class='col-note'>{n}</span></th>" for k, t, n in
                   [("기존", "기존", "기본 코드"), ("병합1", "병합1", "제출 방식"), ("병합2", "병합2", "실험"), ("세영", "세영", "실험")])
    return f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>사시 사진 선별 비교 자료</title>
<style>{CSS}</style></head><body><div class="page">
<header><div class="kicker">제출용 비교 자료 · {time.strftime('%Y년 %m월 %d일').replace(' 0', ' ')}</div>
<h1>사시 사진 선별 — 데이터셋 사진 기준 방식 비교</h1>
<div class="sub">우리 데이터셋의 실제 사진으로 네 방식을 같은 정답 · 같은 판정 기준에서 나란히 측정했습니다. Δ = 프리즘 디옵터.</div></header>
<div class="key">{key}</div>
{cards}
<table><thead><tr><th style="width:34%">항목</th>{head}</tr></thead><tbody>
{''.join(rows)}
</tbody></table>
{concl}
{notes}
</div></body></html>"""


def print_pdf(src: Path, dst: Path):
    exe = next((b for b in BROWSERS if b.exists()), None)
    if exe is None:
        sys.exit("Edge/Chrome 을 찾지 못함")
    with tempfile.TemporaryDirectory() as prof:
        tmp = WORK / "compare_page.pdf"
        tmp.unlink(missing_ok=True)
        subprocess.run([str(exe), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={prof}",
                        "--no-first-run", "--disable-extensions", f"--print-to-pdf={tmp}", src.as_uri()],
                       check=True, timeout=120, capture_output=True)
        for _ in range(50):
            if tmp.exists() and tmp.stat().st_size > 0:
                break
            time.sleep(0.2)
        shutil.copyfile(tmp, dst)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d = data()
    page = WORK / "compare_page.html"
    page.write_text(build_html(d), encoding="utf-8")
    print_pdf(page, OUT_PDF)
    import fitz  # PyMuPDF
    doc = fitz.open(OUT_PDF)
    doc[0].get_pixmap(dpi=150).save(WORK / "compare_page.png")
    print(f"저장 {OUT_PDF.name} ({doc.page_count}쪽), 미리보기 work/compare_page.png")
    if doc.page_count != 1:
        print("⚠ 1쪽을 넘음: 글자 크기나 여백을 줄일 것")


if __name__ == "__main__":
    main()
