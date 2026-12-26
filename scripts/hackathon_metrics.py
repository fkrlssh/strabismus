"""발표용 정량 지표: 이미 계산된 검증 산출물을 한 표와 그림 4장으로 모은다 (README §15).

    python scripts/hackathon_metrics.py            # 지표 + 그림 (수십 초, 기대 성능 모의 포함)
    python scripts/hackathon_metrics.py --speed    # + 처리 속도 실측 (사진 53장 자동 라벨 → 측정, 약 2–3분, GPU)

입력 (먼저 만들어 둔다):
  data/csv/deviation_new_subject.csv, deviation_known_alignment.csv, deviation.csv   (deviation.py --calibrate)
  outputs/resolution_check/resolution.csv     (resolution_check.py: 운용 경로 = 빠른 자동 라벨)
  outputs/compare_learning/predictions.csv    (compare_learning.py: 학습 모델 비교)
  outputs/phantom_check/phantom.csv           (phantom_check.py: 합성 편위)
  outputs/validation/summary.md               (validation_report.py --sensitivity: 상수 민감도 표)
산출: outputs/hackathon/metrics.md, kpi.csv, expected.csv, speed.csv(--speed), fig1–fig4 PNG
"""
from __future__ import annotations

import argparse
import math
import re
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CSV_DIR, ROOT  # noqa: E402
import deviation as dv  # noqa: E402
import multi_photo as mp  # noqa: E402
from validation_report import EYE_TRUTH, TRUTH, ba_repeated, wilson  # noqa: E402

OUT = ROOT / "outputs" / "hackathon"
RD = lambda p: pd.read_csv(p, encoding="utf-8-sig", dtype={"patient_id": str})  # noqa: E731

# ---- 그림 서식 (dataviz 기본 팔레트, 밝은 화면: 범주 1 파랑·2 주황, 글자는 글자색만)
C1, C2 = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": "Pretendard", "font.size": 13, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.unicode_minus": False,
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
DPI = 100            # 그림 좌표 1px = 1/DPI in. 저장은 2배 해상도
PT = 72 / DPI        # px → pt


def frac(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.0f}%, 95% {100 * lo:.0f}–{100 * hi:.0f}%)" if n else "–"


def pct(k, n):
    return f"{100 * k / n:.0f}%" if n else "–"


# ============================================================ 지표 계산
def clinical_decision():
    """새 사람 조건(LOPO) 판정: 사진·환자 단위. 환자 단위는 검증 보고서 규칙(사진 H 중앙값)과 사진 관측값 결합 둘 다."""
    cal = dv.load_cal()
    ns = RD(CSV_DIR / "deviation_new_subject.csv")
    t = ns[(ns["in_scope"] == 1) & (ns["dev_ok"] == 1) & ns["patient_id"].isin(TRUTH)].copy()
    t["truth"] = t["patient_id"].map(TRUTH)
    t["dev_h_eye"] = t["dev_h_eye"].fillna("")
    st, nm = t[t.truth != "ortho"], t[t.truth == "ortho"]
    r = dict(n_photo=len(t), n_patient=t.patient_id.nunique(),
             sens=(int((st.dev_h_type != "ortho").sum()), len(st)), spec=(int((nm.dev_h_type == "ortho").sum()), len(nm)))
    typ = st[st.dev_h_type != "ortho"]
    r["type"] = (int((typ.dev_h_type == typ.truth).sum()), len(typ))
    eye = typ[typ.dev_h_type == typ.truth]
    r["eye"] = (int((eye.dev_h_eye == eye.patient_id.map(EYE_TRUTH)).sum()), len(eye))
    thr = cal["normal_h_pd"]
    rows = []
    for pid, g in t.groupby("patient_id"):
        med = float(g.dev_h_pd.median())
        comb = mp.combine(g.to_dict("records"), cal, dv._nn(g.age.iloc[0]))
        rows.append(dict(patient_id=pid, truth=TRUTH[pid], n=len(g), n_reflex=int(g.reg_ok.sum()),
                         H_median=med, call_median="ortho" if abs(med) < thr else ("exo" if med > 0 else "eso"),
                         H_pooled=comb["H"], sigma_pooled=comb["sigma"], call_pooled=comb["type"]))
    pt = pd.DataFrame(rows)
    for k in ("median", "pooled"):
        ps, pn = pt[pt.truth != "ortho"], pt[pt.truth == "ortho"]
        r[f"p_sens_{k}"] = (int((ps[f"call_{k}"] != "ortho").sum()), len(ps))
        r[f"p_spec_{k}"] = (int((pn[f"call_{k}"] == "ortho").sum()), len(pn))
        r[f"p_type_{k}"] = (int((ps[f"call_{k}"] == ps.truth).sum()), len(ps))
    r["patients"] = pt
    return r


def operating_path():
    """운용 경로(빠른 자동 라벨, 원해상도, 같은 보정·새 사람 조건): resolution_check 의 원해상도 줄."""
    r = RD(ROOT / "outputs" / "resolution_check" / "resolution.csv")
    r = r[(r.r_target == 0) & (r.gate == "on") & r.truth.notna()]
    st, nm = r[r.truth != "NORMAL"], r[r.truth == "NORMAL"]
    return dict(sens=(int((st.h_type != "NORMAL").sum()), len(st)), spec=(int((nm.h_type == "NORMAL").sum()), len(nm)),
                type=(int((st.h_type == st.truth).sum()), int((st.h_type != "NORMAL").sum())))


def magnitude():
    ka = RD(CSV_DIR / "deviation_known_alignment.csv")
    out = {}
    for col in ("S_only", "model"):
        e = ka[col] - ka["truth"]
        b = ba_repeated(e, ka["patient_id"])
        out[col] = dict(n=len(e), n_patient=b["n"], bias=float(e.mean()), mae=float(e.abs().mean()),
                        rmse=math.sqrt(float((e ** 2).mean())), w5=int((e.abs() <= 5).sum()),
                        w10=int((e.abs() <= 10).sum()), loa=(b["lo"], b["hi"]))
    return out, ka


def reflex_rate():
    d = RD(CSV_DIR / "deviation.csv")
    s = d[d.in_scope == 1]
    return dict(all=(int(d.reg_ok.sum()), len(d)), scope=(int(s.reg_ok.sum()), len(s)),
                glasses=(int(d[(d.glasses == 1) | (d.trial_frame == 1)].reg_ok.sum()),
                         int(((d.glasses == 1) | (d.trial_frame == 1)).sum())))


def expected(rate: float, n_sim: int):
    cal = dv.load_cal()
    rows = []
    for name, n, p in (("사진 1장, 반사 실패", 1, 0.0), ("사진 1장, 반사 성공", 1, 1.0),
                       (f"사진 1장 (반사 성공률 {100 * rate:.0f}%)", 1, rate),
                       (f"같은 사람 사진 2장 (각 {100 * rate:.0f}%)", 2, rate), (f"같은 사람 사진 3장 (각 {100 * rate:.0f}%)", 3, rate)):
        e = mp.simulate_expected(cal, n, p, n_sim=n_sim)
        rows.append(dict(condition=name, n_photos=n, reflex_rate=p, spec=e[0], sens15=e[15], sens20=e[20], sens30=e[30]))
    return pd.DataFrame(rows)


LEARN = [("geo_pred", "우리 방법 (규칙 기반)"), ("ft_pred", "ResNet-18 미세조정"),
         ("fta_pred", "ResNet-18 + AAF 정상 소아 추가"), ("probe_pred", "ResNet-50 고정 + 선형")]


def learning():
    q = RD(ROOT / "outputs" / "compare_learning" / "predictions.csv")
    rows = []
    for col, name in LEARN:
        c = q[q.dataset == "clinical"]
        st, nm = c[c.truth4 != "NORMAL"], c[c.truth4 == "NORMAL"]
        k = q[(q.dataset == "kaggle") & q[col].notna()]
        rows.append(dict(method=name, sens=(int((st[col] != "NORMAL").sum()), len(st)),
                         spec=(int((nm[col] == "NORMAL").sum()), len(nm)),
                         acc=(int((c[col] == c.truth4).sum()), len(c)),
                         kaggle_acc=(int((k[col] == k.truth4).sum()), len(k))))
    return rows


def phantom():
    p = RD(ROOT / "outputs" / "phantom_check" / "phantom.csv")
    f = p[(p["mode"] == "fixed") & (p.rule == "mixture") & (p.axis == "h")]
    f = f.assign(hit=f.h_type == f.true_h_type, mag=f.dpd.abs())
    b = p[(p["mode"] == "base") & (p.rule == "mixture")]
    out = {}
    for path in ("oracle", "synth"):
        g = f[f.path == path].groupby("mag").hit.agg(["sum", "size"])
        bb = b[b.path == path]
        out[path] = dict(sens={int(m): (int(r["sum"]), int(r["size"])) for m, r in g.iterrows()},
                         spec=(int((bb.h_type == "ortho").sum()), len(bb)))
    out["n_synth"] = int(len(f[f.path == "synth"]))
    out["n_base"] = int(b[b.path == "synth"].image_id.nunique())
    return out


def constants_robustness():
    """validation_report --sensitivity 의 §5 표 → {물리 상수 문헌 범위 안 / 문헌 밖 / 그 밖의 설정: [(조건, 'k/n')]}."""
    md = (ROOT / "outputs" / "validation" / "summary.md").read_text(encoding="utf-8")
    sec = md.split("### 5.", 1)[1] if "### 5." in md else ""
    rows = [ln.split("|")[1:3] for ln in sec.splitlines() if ln.startswith("| ") and re.search(r"\| \d+/\d+ \|", ln)]
    rows = [(a.strip(), b.strip()) for a, b in rows]
    phys = [r for r in rows if re.match(r"^(현행|이전 상수|HR \d|K \d)", r[0])]
    return dict(lit=[r for r in phys if "문헌 밖" not in r[0]], out=[r for r in phys if "문헌 밖" in r[0]],
                other=[r for r in rows if r not in phys])


# ============================================================ 속도
def speed_bench(n_max: int | None):
    from auto_label import MODEL_PATH, SAM_FAST_CKPT, FaceDetector, SamSegmenter, label_image
    from common import imread
    import torch
    cal = dv.load_cal()
    imgs = sorted((ROOT / "data" / "images").glob("*.jpg"))[:n_max]
    flags = RD(CSV_DIR / "deviation.csv").set_index("image_id")
    t0 = time.perf_counter()
    det, sam = FaceDetector(MODEL_PATH), SamSegmenter(SAM_FAST_CKPT)
    t_load = time.perf_counter() - t0
    rows = []
    for p in imgs:
        img = imread(p)
        gl = bool((flags.loc[p.stem, ["glasses", "trial_frame"]] == 1).any()) if p.stem in flags.index else False
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter()
        js, _ = label_image(img, det, sam, p.stem, {"glasses": gl}, verbose=False, fast_detect=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_label = time.perf_counter() - t
        t = time.perf_counter()
        o = dv.measure_labelme(js, img, cal)
        t_meas = time.perf_counter() - t
        rows.append(dict(image_id=p.stem, width=img.shape[1], height=img.shape[0], dev_ok=int(bool(o.get("dev_ok"))),
                         t_label_s=round(t_label, 3), t_measure_s=round(t_meas, 4), t_total_s=round(t_label + t_meas, 3)))
        print(f"  {p.stem}  라벨 {t_label:.2f}s  측정 {t_meas * 1000:.0f}ms")
    df = pd.DataFrame(rows)
    df.attrs["t_load"] = t_load
    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    (OUT / "speed_info.txt").write_text(f"device={dev}\nmodel_load_s={t_load:.2f}\nn={len(df)}\n", encoding="utf-8")
    df.to_csv(OUT / "speed.csv", index=False, encoding="utf-8-sig")
    return df


def speed_summary():
    p = OUT / "speed.csv"
    if not p.exists():
        return None
    df = RD(p)
    info = dict(ln.split("=", 1) for ln in (OUT / "speed_info.txt").read_text(encoding="utf-8").splitlines() if "=" in ln)
    w = df.iloc[1:] if len(df) > 1 else df            # 첫 장은 GPU 예열이라 뺀다
    q = lambda c, x: float(np.percentile(w[c], x))  # noqa: E731
    return dict(n=len(w), device=info.get("device", "?"), load=float(info.get("model_load_s", "nan")),
                label_med=q("t_label_s", 50), label_p90=q("t_label_s", 90), meas_med=q("t_measure_s", 50) * 1000,
                meas_p90=q("t_measure_s", 90) * 1000, total_med=q("t_total_s", 50), total_p90=q("t_total_s", 90),
                ok=(int(df.dev_ok.sum()), len(df)))


# ============================================================ 그림
def _style(ax, title, subtitle, fig):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, labelsize=13)
    fig.text(0.04, 0.95, title, fontsize=21, fontweight="semibold", color=INK, va="top")
    fig.text(0.04, 0.885, subtitle, fontsize=13, color=INK2, va="top")


def _px(ax):
    """데이터 단위 / 화면 px (x, y)."""
    ax.figure.canvas.draw()
    (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (1, 1)])
    return 1 / abs(x1 - x0), 1 / abs(y1 - y0)


def _hbar(ax, y, w, h, color, r_px=4):
    """끝만 둥근(4px) 가로 막대, 기준선 쪽은 직각."""
    if w <= 0:
        return
    ux, uy = _px(ax)
    rx = min(r_px * ux, w / 2)
    ax.add_patch(Rectangle((0, y - h / 2), max(0.0, w - rx * 2), h, facecolor=color, edgecolor="none", zorder=3))
    ax.add_patch(FancyBboxPatch((max(0.0, w - rx * 4), y - h / 2), min(w, rx * 4), h,
                                boxstyle=f"round,pad=0,rounding_size={rx}", mutation_aspect=uy / ux,
                                facecolor=color, edgecolor="none", zorder=3))


def fig_learning(rows, path):
    fig = plt.figure(figsize=(12, 6.75), dpi=DPI)
    ax = fig.add_axes([0.30, 0.13, 0.62, 0.64])
    n = len(rows)
    ax.set_xlim(0, 112)
    ax.set_ylim(-0.6, n - 0.4)
    ux, uy = _px(ax)
    h = min(22 * uy, 0.36)                       # 막대 두께 ≤ 24px
    gap = h + 2 * uy                             # 두 막대 사이 2px
    sens_n, spec_n = rows[0]["sens"][1], rows[0]["spec"][1]
    for i, r in enumerate(rows):
        y = n - 1 - i
        for dy, key, col in ((gap / 2, "sens", C1), (-gap / 2, "spec", C2)):
            k, m = r[key]
            v = 100 * k / m
            _hbar(ax, y + dy, v, h, col)
            ax.text(v + 1.2, y + dy, f"{v:.0f}%", va="center", ha="left", fontsize=13, color=INK, zorder=4)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r["method"] for r in rows][::-1], fontsize=14, color=INK)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", color=GRID, lw=1 * PT, zorder=0)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_visible(False)
    _style(ax, "같은 임상 사진 16장, 다른 결과",
           f"학습 모델은 공개 Kaggle 사진(주로 서양인)으로 학습 · 민감도 = 사시 사진 {sens_n}장 중, 특이도 = 정상 사진 {spec_n}장 중", fig)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=c, lw=10, solid_capstyle="butt") for c in (C1, C2)]
    fig.legend(hs, ["민감도 (사시를 사시로)", "특이도 (정상을 정상으로)"], loc="upper left", bbox_to_anchor=(0.30, 0.845),
               ncol=2, frameon=False, fontsize=13, labelcolor=INK2, handlelength=1.2)
    fig.text(0.04, 0.03, "출처: outputs/compare_learning/predictions.csv (README §11) · AAF = 주로 동양인 얼굴 공개 데이터 · 우리 방법은 처음 보는 환자 조건",
             fontsize=11, color=INK2)
    fig.savefig(path, dpi=DPI * 2)
    plt.close(fig)


def fig_expected(ex, path):
    fig = plt.figure(figsize=(12, 6.75), dpi=DPI)
    ax = fig.add_axes([0.08, 0.17, 0.84, 0.58])
    m = ex[ex.condition.str.contains("반사 성공률|같은 사람")].sort_values("n_photos")
    x = m.n_photos.to_numpy()
    for col, name, c, mk, up in (("spec", "특이도 (정상을 정상으로)", C2, "s", True),
                                 ("sens20", "20Δ 민감도 (20Δ 사시를 사시로)", C1, "o", False)):
        y = 100 * m[col].to_numpy()
        ax.plot(x, y, color=c, lw=2 * PT, marker=mk, ms=9 * PT * 1.4, mec="white", mew=2 * PT, zorder=3,
                solid_capstyle="round", solid_joinstyle="round", label=name)
        for xi, yi in zip(x, y):
            ax.text(xi, yi + (1.4 if up else -1.4), f"{yi:.0f}%", ha="center", va="bottom" if up else "top",
                    fontsize=13, color=INK, zorder=4)
    fig.legend(loc="upper left", bbox_to_anchor=(0.075, 0.845), ncol=2, frameon=False, fontsize=13, labelcolor=INK2)
    ax.set_xlim(0.7, 3.3)
    ax.set_ylim(60, 100)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["1장", "2장", "3장"], fontsize=14, color=INK)
    ax.set_yticks([60, 70, 80, 90, 100])
    ax.set_yticklabels([f"{v}%" for v in (60, 70, 80, 90, 100)])
    ax.grid(axis="y", color=GRID, lw=1 * PT, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.set_xlabel("같은 아이를 찍은 사진 수", fontsize=13)
    rate = float(m.reflex_rate.iloc[0])
    _style(ax, "사진을 2–3장 찍으면 더 정확해진다",
           f"모의 결과 (실측 아님): 보정된 잡음 모형으로 조건마다 가상 아동 20,000명 · 사진마다 반사 성공 {100 * rate:.0f}%", fig)
    fig.text(0.04, 0.025, "출처: scripts/multi_photo.py simulate_expected · 사진별 관측(기하 합·양안 차·반사)을 한 모형에 합침", fontsize=11, color=INK2)
    fig.savefig(path, dpi=DPI * 2)
    plt.close(fig)


def fig_magnitude(ka, mg, path):
    fig = plt.figure(figsize=(12, 6.75), dpi=DPI)
    ax = fig.add_axes([0.08, 0.16, 0.56, 0.62])
    v = np.concatenate([ka["truth"], ka["S_only"], ka["model"]])
    lim = (5 * math.floor((v.min() - 4) / 5), 5 * math.ceil((v.max() + 4) / 5))
    ax.fill_between(lim, [lim[0] - 10, lim[1] - 10], [lim[0] + 10, lim[1] + 10], color="#f3f3f3", zorder=0, lw=0,
                    label="±10Δ 안")
    ax.plot(lim, lim, color=INK2, lw=1.5 * PT, ls=(0, (6, 4)), zorder=1, label="완전 일치 (잰 값 = 참값)")
    for col, name, c, mk in (("S_only", "기하 합만", C2, "s"), ("model", "기하 합 + 양안 차 (가설 결합)", C1, "o")):
        ax.scatter(ka["truth"], ka[col], s=(9 * PT * 1.4) ** 2, color=c, marker=mk, edgecolor="white",
                   linewidth=2 * PT, zorder=3 if col == "model" else 2, label=name)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    ax.set_xlabel("참값 (반사법 또는 정렬 확인 환자 = 0), Δ", fontsize=13)
    ax.set_ylabel("반사 없이 기하로만 잰 값, Δ", fontsize=13)
    ax.grid(color=GRID, lw=1 * PT, zorder=0)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    s, m = mg["S_only"], mg["model"]
    _style(ax, f"반사 없이 잰 편위량, {m['n']}장 중 {m['w10']}장이 ±10Δ 안",
           f"정렬 상태를 아는 사진 {m['n']}장 ({m['n_patient']}명), 처음 보는 환자 조건 · +외편위 / −내편위", fig)
    fig.legend(loc="upper left", bbox_to_anchor=(0.66, 0.77), frameon=False, fontsize=13, labelcolor=INK2)
    tx = (f"기하 합 + 양안 차\n  평균 절대오차 {m['mae']:.1f}Δ\n  RMSE {m['rmse']:.1f}Δ\n  ±10Δ 안 {m['w10']}/{m['n']}장\n"
          f"  95% 일치 한계 {m['loa'][0]:+.0f} ~ {m['loa'][1]:+.0f}Δ\n\n기하 합만\n  RMSE {s['rmse']:.1f}Δ · ±10Δ 안 {s['w10']}/{s['n']}장")
    fig.text(0.665, 0.56, tx, fontsize=13, color=INK, va="top", linespacing=1.55)
    fig.text(0.04, 0.025, "출처: data/csv/deviation_known_alignment.csv (README §13.5) · 참값 대부분이 −10~+15Δ라 큰 편위의 크기는 팬텀으로 확인",
             fontsize=11, color=INK2)
    fig.savefig(path, dpi=DPI * 2)
    plt.close(fig)


def fig_phantom(ph, path):
    fig = plt.figure(figsize=(12, 6.75), dpi=DPI)
    ax = fig.add_axes([0.08, 0.16, 0.66, 0.61])
    for key, name, c, mk in (("oracle", "눈 윤곽이 정확할 때 (측정 모형만)", C1, "o"), ("synth", "자동 분할 그대로 (실제 운용)", C2, "s")):
        sens = ph[key]["sens"]
        x = sorted(sens)
        y = [100 * sens[k][0] / sens[k][1] for k in x]
        ax.plot(x, y, color=c, lw=2 * PT, marker=mk, ms=9 * PT * 1.4, mec="white", mew=2 * PT, zorder=3,
                solid_capstyle="round", solid_joinstyle="round")
        for xi, yi in zip(x, y):
            ax.text(xi, yi + 2.2, f"{yi:.0f}%", ha="center", va="bottom", fontsize=13, color=INK, zorder=4)
        ax.text(x[-1] + 0.8, y[-1], name, ha="left", va="center", fontsize=13, color=INK2)
    ax.set_xlim(9, 33)
    ax.set_ylim(0, 100)
    ax.set_xticks([12, 20, 30])
    ax.set_xticklabels(["12Δ", "20Δ", "30Δ"], fontsize=14, color=INK)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels([f"{v}%" for v in (0, 25, 50, 75, 100)])
    ax.grid(axis="y", color=GRID, lw=1 * PT, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.set_xlabel("합성으로 넣은 편위 크기 (내·외 합산)", fontsize=13)
    ax.set_ylabel("유형(내/외)을 맞힌 비율", fontsize=13)
    _style(ax, "남은 약점: 자동 분할이 큰 편위를 놓친다",
           f"디지털 팬텀 — 정렬된 아이 사진 {ph['n_base']}장에 한 눈을 돌린 합성 사진 {ph['n_synth']}장 · 다음 개선 대상(홍채 원 맞춤)", fig)
    fig.text(0.04, 0.025, "출처: outputs/phantom_check/phantom.csv (README §13.4)", fontsize=11, color=INK2)
    fig.savefig(path, dpi=DPI * 2)
    plt.close(fig)


# ============================================================ 보고서
def write_md(cd, op, mg, rf, ex, ln, ph, cons, sp):
    m, s = mg["model"], mg["S_only"]
    one = ex[ex.condition.str.contains("반사 성공률")].iloc[0]
    three = ex[ex.n_photos == 3].iloc[0]
    ours, rn = ln[0], ln[1]
    full = f"{cd['n_photo']}/{cd['n_photo']}"
    lit_ok = sum(b == full for _, b in cons["lit"])
    out_ok = sum(b == full for _, b in cons["out"])
    other_bad = [f"{a} → {b}" for a, b in cons["other"] if b != full]
    syn, ora = ph["synth"], ph["oracle"]
    sv = lambda d, k: pct(*d["sens"][k])  # noqa: E731
    L = ["# 사시 사진 선별 — 정량 지표 (발표용)", "",
         f"생성: `python scripts/hackathon_metrics.py` · 대상: 동아시아 소아 정면 사진, 수평 사시(내·외). "
         f"간헐 사시는 범위 밖. 데이터: 환자 12명 사진 53장 중 판정 정답이 있는 환자 {cd['n_patient']}명 {cd['n_photo']}장.", "",
         "## 1. 핵심 숫자", "",
         "| 지표 | 값 | 조건 |", "|---|---|---|",
         f"| 임상 사진 판정 (사진 단위) | 사시 {frac(*cd['sens'])} · 정상 {frac(*cd['spec'])} | 처음 보는 환자 조건 (그 환자를 뺀 보정) |",
         f"| 임상 사진 판정 (환자 단위) | 사시 {frac(*cd['p_sens_median'])} · 정상 {frac(*cd['p_spec_median'])} | 환자 {cd['n_patient']}명 — 구간이 넓은 이유는 표본이 작아서 |",
         f"| 내/외 유형 일치 | {frac(*cd['type'])} | 사시로 잡힌 사진 중 |",
         f"| 실제 운용 경로 (자동 분할) | 사시 {frac(*op['sens'])} · 정상 {frac(*op['spec'])} | 빠른 자동 라벨 → 측정, 사람 손 없음 |",
         f"| 편위량 오차 (반사 없이) | 평균 절대오차 {m['mae']:.1f}Δ · ±10Δ 안 {m['w10']}/{m['n']}장 · 95% 일치 한계 {m['loa'][0]:+.0f}~{m['loa'][1]:+.0f}Δ | "
         f"정렬 상태를 아는 사진 {m['n']}장 ({m['n_patient']}명). 기하로만 잰 값을 반사법 값(또는 정렬 확인 = 0)과 비교 |",
         f"| 사진 1장 기대 성능 (모의) | 특이도 {100 * one.spec:.0f}% · 20Δ 민감도 {100 * one.sens20:.0f}% | 실측 아님: 보정된 잡음 모형 |",
         f"| 사진 3장 기대 성능 (모의) | 특이도 {100 * three.spec:.0f}% · 20Δ 민감도 {100 * three.sens20:.0f}% | 같은 아이 3장의 관측을 합침 |",
         f"| 학습 모델과 비교 (같은 16장) | 우리 정상 특이도 {pct(*ours['spec'])} vs ResNet-18 {pct(*rn['spec'])} | ResNet-18 은 Kaggle 교차검증 정확도 {pct(*rn['kaggle_acc'])} |",
         f"| 물리 상수를 바꿔도 | 문헌 범위 {lit_ok}/{len(cons['lit'])}개 조건, 문헌 밖 {out_ok}/{len(cons['out'])}개 조건에서 판정 {full} 유지 | "
         f"Hirschberg 비 17–25, 각막윤부 환산 8.4–11.5 (보정을 그 상수로 다시) |",
         f"| 반사 정합 성공 | {frac(*rf['all'])} (안경·시험테 {rf['glasses'][0]}/{rf['glasses'][1]}) | 실내 조명 사진이라 반사가 흐림 |"]
    if sp:
        L.append(f"| 처리 속도 | 사진 1장 중앙값 {sp['total_med']:.2f}s (90% {sp['total_p90']:.2f}s), 그중 측정 {sp['meas_med']:.0f}ms | "
                 f"{sp['device']}, 자동 라벨 포함, {sp['n']}장 · 모델 적재 {sp['load']:.0f}s (시작 시 1번) |")
    L += ["", "## 2. 그림", "",
          "![학습 모델 비교](fig1_learning_vs_rule.png)", "",
          f"- 같은 16장에서 우리 방법은 정상 {pct(*ours['spec'])}·사시 {pct(*ours['sens'])}, ResNet-18 은 정상 {pct(*rn['spec'])}·사시 {pct(*rn['sens'])}.",
          "- 학습 모델은 Kaggle 사진(주로 서양인)에서는 잘 맞는다. 하지만 정상 눈의 홍채 위치가 동양인 소아와 달라서, 몽고주름 때문에 내사시처럼 보이는 아이(가성내사시)를 사시로 읽는다.",
          "- 우리 방법은 학습하지 않는다. 문헌의 물리 상수(일본 소아 Hirschberg 비 등)에 기준 위치만 같은 촬영 조건으로 보정한다.", "",
          "| 방법 | 사시 민감도 | 정상 특이도 | 4분류 정확도 (16장) | Kaggle 정확도 |", "|---|---|---|---|---|"]
    L += [f"| {r['method']} | {pct(*r['sens'])} | {pct(*r['spec'])} | {pct(*r['acc'])} | {pct(*r['kaggle_acc'])} (n={r['kaggle_acc'][1]}) |" for r in ln]
    L += ["", "Kaggle 열은 학습 모델의 교차검증 겹 밖 예측이다. 우리 방법은 Kaggle 사진(촬영·인종이 다름)에 맞지 않는다. 학습 모델과 같은 한계로, 보정한 집단에서만 쓸 수 있다.", "",
          "![사진 수별 기대 성능](fig2_expected_by_photos.png)", "",
          "| 조건 | 정상 특이도 | 15Δ 민감도 | 20Δ 민감도 | 30Δ 민감도 |", "|---|---|---|---|---|"]
    L += [f"| {r.condition} | {100 * r.spec:.0f}% | {100 * r.sens15:.0f}% | {100 * r.sens20:.0f}% | {100 * r.sens30:.0f}% |" for r in ex.itertuples()]
    L += ["", "모의 결과다(조건마다 가상 아동 20,000명). 잡음 크기는 환자 5명에서 보정했으므로 참고치다. README §12.2 표와 ±4%p 안에서 같다.", "",
          "![편위량 일치도](fig3_magnitude.png)", "",
          f"- 기하 합 + 양안 차(가설 결합): 평균 차 {m['bias']:+.1f}Δ, 평균 절대오차 {m['mae']:.1f}Δ, RMSE {m['rmse']:.1f}Δ, ±5Δ 안 {m['w5']}/{m['n']}, ±10Δ 안 {m['w10']}/{m['n']}.",
          f"- 기하 합만: RMSE {s['rmse']:.1f}Δ, ±10Δ 안 {s['w10']}/{s['n']}. 두 눈의 차이(어느 눈이 돌아갔는지 두 가설)를 합친 효과다.",
          "- 반사가 잡힌 사진은 반사값을 참값으로 썼으므로, 여기 오차는 반사가 없을 때의 기하 측정 오차다.",
          "- 참값 대부분이 −10~+15Δ다. 큰 편위의 크기는 이 그림으로 알 수 없고 팬텀으로 본다.", "",
          "![팬텀](fig4_phantom.png)", "",
          f"- 눈 윤곽이 정확하면 30Δ의 {sv(ora, 30)}를 잡는다. 자동 분할을 그대로 쓰면 {sv(syn, 30)}로 떨어진다(12Δ {sv(syn, 12)}, 20Δ {sv(syn, 20)}).",
          f"- 바탕 사진(편위 0) 특이도: 정확한 윤곽 {pct(*ora['spec'])}, 자동 분할 {pct(*syn['spec'])}.",
          "- 차이는 측정 모형이 아니라 홍채 분할(자동 라벨의 홍채 중심 오차)에서 온다. 다음 개선(가림을 고려한 홍채 원 맞춤)의 대상이다.", "",
          "## 3. 환자별 결과 (처음 보는 환자 조건)", "",
          "| 환자 | 정답 | 사진 | 반사 성공 | 사진 H 중앙값 | 판정 | 사진 관측 결합 H | 판정 |", "|---|---|---|---|---|---|---|---|"]
    ko = {"ortho": "정상", "eso": "내사시", "exo": "외사시"}
    for r in cd["patients"].itertuples():
        L.append(f"| {r.patient_id} | {ko[r.truth]} | {r.n} | {r.n_reflex} | {r.H_median:+.0f}Δ | {ko[r.call_median]} | "
                 f"{r.H_pooled:+.0f}±{r.sigma_pooled:.0f}Δ | {ko[r.call_pooled]} |")
    L += ["", "검증 보고서의 환자 단위 판정은 사진 H 중앙값이다. 데모의 여러 장 판정은 사진 관측 결합이다. "
          "결합 열의 σ는 전체 보정값을 써서 계산했다(그 환자를 뺀 보정의 σ와 조금 다르다).", "",
          "## 4. 발표에서 먼저 말할 한계", "",
          f"- **표본이 작다.** 판정 정답이 있는 환자는 {cd['n_patient']}명이다. 환자 단위 100%의 95% 구간은 {100 * wilson(3, 3)[0]:.0f}–100%다.",
          "- **수평만 검증했다.** 상·하사시 사례가 없다. 팬텀에서도 수직 판정은 대부분 보류된다.",
          "- **일부 설정은 결과를 보고 골랐다.** 나이 보정 계수와 σ 사전값은 검증 결과를 본 뒤 정했다(README §13.2). 그래서 16/16은 낙관적이다. "
          + (f"이 설정을 바꾸면 판정이 바뀐다: {'; '.join(other_bad)}." if other_bad else ""),
          f"- **반사 성공 {pct(*rf['all'])}.** 대부분 사진은 홍채 위치(기하)로만 판정해서 사진 1장 불확실성이 크다. 같은 아이 2–3장을 권장한다.",
          "- **성인 미보정.** 성인은 정상 홍채 위치가 소아보다 약 1.7mm(≈34Δ) 귀쪽이다. 성인 얼굴은 외사시로 잘못 나올 수 있다.",
          "- **진단이 아니다.** 병원 방문을 권하는 선별 도구다. 간헐 사시·사위는 사진에 안 보일 수 있다.", "",
          "## 5. 용어", "",
          "- **Δ (프리즘 디옵터):** 편위 크기 단위. 1Δ ≈ 0.57°. +는 외편위, −는 내편위.",
          "- **민감도:** 실제 사시를 사시로 판정한 비율. **특이도:** 실제 정상을 정상범위(|H| < 10Δ)로 판정한 비율.",
          "- **처음 보는 환자 조건:** 판정할 환자를 보정에서 빼고(LOPO) 그 환자 사진의 편향 보정도 쓰지 않는다. 새 아이 사진이 들어온 상황과 같다.",
          "- **95% 구간:** Wilson 구간. 표본이 작을수록 넓다.",
          "- **95% 일치 한계:** 측정값−참값 차이의 95%가 들어가는 범위(반복측정 Bland–Altman).", "",
          "## 6. 재현", "", "```", "python scripts/hackathon_metrics.py --speed", "```", ""]
    if sp:
        L.insert(L.index("## 2. 그림"), f"속도는 {sp['device']}에서 사진 {sp['ok'][1]}장(측정 성공 {sp['ok'][0]}장)을 잰 값이다. 첫 장(GPU 예열)은 뺐다. "
                 "다른 프로그램과 GPU를 나눠 쓰면 달라진다.\n")
    (OUT / "metrics.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speed", action="store_true", help="사진 53장으로 처리 속도 실측 (GPU, 2–3분)")
    ap.add_argument("--speed-n", type=int, default=None)
    ap.add_argument("--n-sim", type=int, default=20000)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.speed:
        print("속도 실측…")
        speed_bench(args.speed_n)
    cd, op = clinical_decision(), operating_path()
    mg, ka = magnitude()
    rf = reflex_rate()
    rate = rf["scope"][0] / rf["scope"][1]
    print(f"기대 성능 모의 (반사 성공률 {100 * rate:.0f}%, 조건당 {args.n_sim}명)…")
    ex = expected(rate, args.n_sim)
    ex.to_csv(OUT / "expected.csv", index=False, encoding="utf-8-sig")
    ln, ph, cons, sp = learning(), phantom(), constants_robustness(), speed_summary()
    fig_learning(ln, OUT / "fig1_learning_vs_rule.png")
    fig_expected(ex, OUT / "fig2_expected_by_photos.png")
    fig_magnitude(ka, mg, OUT / "fig3_magnitude.png")
    fig_phantom(ph, OUT / "fig4_phantom.png")
    write_md(cd, op, mg, rf, ex, ln, ph, cons, sp)
    kpi = [("photo_sens", *cd["sens"]), ("photo_spec", *cd["spec"]), ("patient_sens", *cd["p_sens_median"]),
           ("patient_spec", *cd["p_spec_median"]), ("fast_sens", *op["sens"]), ("fast_spec", *op["spec"]),
           ("reflex_ok", *rf["all"])]
    pd.DataFrame([dict(metric=k, k=a, n=b, rate=a / b, ci_lo=wilson(a, b)[0], ci_hi=wilson(a, b)[1]) for k, a, b in kpi]
                 + [dict(metric="magnitude_mae_pd", rate=mg["model"]["mae"]), dict(metric="magnitude_rmse_pd", rate=mg["model"]["rmse"])]
                 ).to_csv(OUT / "kpi.csv", index=False, encoding="utf-8-sig")
    print(f"저장: {OUT}")


if __name__ == "__main__":
    main()
