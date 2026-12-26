"""해커톤 데모: 같은 아이 정면 사진 1–3장 → 사시 선별 결과 (이 컴퓨터 안에서만 도는 웹 화면, gradio).

    python scripts/demo_app.py                          # http://127.0.0.1:7860 (빠른 경로: SAM ViT-B)
    python scripts/demo_app.py --accurate               # ViT-H (데이터셋 라벨과 같음, 사진당 수 초)
    python scripts/demo_app.py --examples 폴더           # 시연용 예시 (폴더 안 사진 1장 = 예시 1개, 하위 폴더 1개 = 여러 장 예시 1개)

- 사진마다 자동 라벨 → 측정(deviation.measure_labelme)을 하고, 사진마다의 관측(기하 합·양안 차·반사)을 합쳐
  판정 1개를 낸다(multi_photo.combine). 사진 1장이면 detect_strabismus.py 결과와 같다.
- 외부 공개 링크(share)는 만들지 않는다. 127.0.0.1 에서만 열린다. gradio 사용 통계 전송도 끈다.
- gradio 는 올린 사진과 결과 그림을 임시 폴더에 둔다. delete_cache 로 1시간마다 지운다.
- 시연은 소아 사진으로 한다. 성인은 정상 홍채 위치가 달라(약 +34Δ) 정상인도 외사시로 나올 수 있다.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import cv2  # noqa: E402
import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, imread  # noqa: E402
import deviation as dv  # noqa: E402
import multi_photo as mp  # noqa: E402

METRICS_DIR = ROOT / "outputs" / "hackathon"
MAX_PHOTOS = 5
AGE_RANGE = (3, 15)
TYPE_KO = {"ortho": "정상범위", "eso": "내사시 의심", "exo": "외사시 의심"}
CONF_KO = {"high": "높음", "medium": "보통", "low": "낮음", "none": "-"}
LEGEND = ("**그림 읽는 법:** 노란 + = 정상 눈이면 홍채 중심이 있을 자리 · 초록 원 = 찾은 홍채 · "
          "빨간 화살표 = 실제 홍채 중심까지 · 파란 점 = 내안각(눈 안쪽 끝) · 하늘색/분홍 = 각막 반사")
DISCLAIMER = ("※ 사진 측정은 **선별용 참고치이며 진단이 아닙니다.** 간헐 사시·사위는 사진에 안 보일 수 있어 "
              "가림검사·프리즘 교대가림검사로 확인해야 합니다.")


class Engine:
    def __init__(self, accurate: bool):
        from auto_label import MODEL_PATH, SAM_CKPT, SAM_FAST_CKPT, FaceDetector, SamSegmenter
        t = time.perf_counter()
        self.cal = dv.load_cal()
        self.det = FaceDetector(MODEL_PATH)
        ck = SAM_CKPT if accurate or not SAM_FAST_CKPT.exists() else SAM_FAST_CKPT
        self.sam = SamSegmenter(ck) if ck.exists() else None
        self.accurate = accurate
        self.load_s = time.perf_counter() - t
        self.sam_name = ck.name if self.sam else "없음(GrabCut, 품질 낮음)"

    def photo(self, path: str, age, glasses: bool):
        from auto_label import label_image
        img = imread(path)
        t = time.perf_counter()
        js, found = label_image(img, self.det, self.sam, Path(path).stem, {"glasses": glasses}, verbose=False,
                                fast_detect=not self.accurate)
        t_label = time.perf_counter() - t
        t = time.perf_counter()
        o = dv.measure_labelme(js, img, self.cal, age=age)
        t_meas = time.perf_counter() - t
        vis = dv.draw_deviation(img, js, o, self.cal) if o.get("dev_ok") else img
        return o, cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), t_label, t_meas


def _age(v):
    v = dv._nn(v)
    return None if v is None or v <= 0 else v


def card(c: dict, cal: dict) -> str:
    if c is None:
        return "## 판정할 수 없음\n\n모든 사진에서 얼굴·눈을 찾지 못했습니다. 정면을 보고 두 눈이 모두 보이는 사진을 올려 주세요."
    H, s = c["H"], c["sigma"]
    eye = {"OD": "우안", "OS": "좌안", "": ""}[c["eye"]]
    if c["type"] == "ortho":
        head = f"## 수평: 정상범위 ({H:+.0f}Δ ± {s:.0f}Δ)"
        sub = f"정상범위 기준은 |H| < {cal['normal_h_pd']:.0f}Δ입니다."
    else:
        grade = dv.GRADE_KO[c["grade"]]
        head = f"## 수평: {TYPE_KO[c['type']]}{' (' + eye + ')' if eye else ''} — {abs(H):.0f}Δ ± {s:.0f}Δ (약 {abs(c['deg']):.0f}°, {grade})"
        p = c["p_od"] if c["eye"] == "OD" else 1 - c["p_od"]
        sub = f"돌아간 눈: {eye} (확률 {100 * p:.0f}%)" if eye else "돌아간 눈: 정하지 못함 (두 가설이 비슷함)"
    lines = [head, "",
             f"- **신뢰도 {CONF_KO[c['conf']]}** · 사진 {c['n']}장 사용, 그중 각막 반사로도 잰 사진 {c['n_reflex']}장",
             f"- {sub}",
             f"- 가설별 추정: 우안이 돌아갔다면 {c['est_if_od']:+.0f}Δ, 좌안이 돌아갔다면 {c['est_if_os']:+.0f}Δ (+외편위 / −내편위)"]
    if c["consistency_p"] < 0.01:
        lines.append("- ⚠ 관측끼리 서로 맞지 않습니다(일치도 p < 0.01). 다시 찍어 주세요.")
    return "\n".join(lines)


def run(engine: Engine, files, age_in, glasses, progress=gr.Progress()):
    if not files:
        return "사진을 올려 주세요.", [], pd.DataFrame(), ""
    files = list(files)[:MAX_PHOTOS]
    age = _age(age_in)
    outs, gallery, rows, warn = [], [], [], []
    t_all = time.perf_counter()
    for i, f in enumerate(files):
        name = Path(f).name
        progress((i, len(files)), desc=f"{name} 측정 중")
        try:
            o, vis, tl, tm = engine.photo(f, age, bool(glasses))
        except Exception as ex:  # noqa: BLE001
            warn.append(f"- {name}: 처리 실패 ({ex})")
            continue
        outs.append(o)
        if not o.get("dev_ok"):
            warn.append(f"- {name}: 측정 불가 — {o.get('dev_reason')}")
            rows.append({"사진": name, "수평(Δ)": None, "±σ(Δ)": None, "판정": "측정 불가", "신뢰도": "-",
                         "반사법": "-", "수직(Δ)": None, "라벨(s)": round(tl, 2), "측정(ms)": round(tm * 1000)})
            gallery.append((vis, f"{name}: 측정 불가"))
            continue
        if o.get("qc_warn"):
            warn.append(f"- {name}: {o['qc_warn']}")
        reflex = "사용" if o.get("reg_ok") else f"안 씀 ({o.get('reg_reason') or '-'})"
        rows.append({"사진": name, "수평(Δ)": o["dev_h_pd"], "±σ(Δ)": o["dev_h_sigma_pd"],
                     "판정": TYPE_KO.get(o["dev_h_type"], o["dev_h_type"]), "신뢰도": CONF_KO[o["dev_h_conf"]],
                     "반사법": reflex, "수직(Δ)": o["dev_v_pd"] if o["dev_v_type"] != "undetermined" else None,
                     "라벨(s)": round(tl, 2), "측정(ms)": round(tm * 1000)})
        gallery.append((vis, f"{name}: H {o['dev_h_pd']:+.0f}Δ ±{o['dev_h_sigma_pd']:.0f}"))
    c = mp.combine(outs, engine.cal, age)
    total = time.perf_counter() - t_all
    cal = engine.cal
    if age is None:
        warn.insert(0, f"- 나이를 모릅니다. 나이별 정상 위치를 쓰지 못해 불확실성이 커집니다(사람 간 σ +{dv.sigma_age_unknown_pd(cal):.0f}Δ).")
    elif not AGE_RANGE[0] <= age <= AGE_RANGE[1]:
        warn.insert(0, f"- ⚠ 나이 {age:g}세는 보정 범위({AGE_RANGE[0]}–{AGE_RANGE[1]}세) 밖입니다. "
                       + ("성인은 정상인도 외사시로 나올 수 있어 **결과를 믿을 수 없습니다.**" if age >= 18 else "결과의 불확실성이 큽니다."))
    if glasses:
        warn.append("- 안경·시험테 사진은 렌즈 반사 때문에 각막 반사법을 쓰지 않습니다. 가능하면 안경을 벗은 사진도 올려 주세요.")
    if len(outs) == 1:
        warn.append("- 사진이 1장입니다. 같은 아이를 2–3장 찍으면 더 정확합니다(모의: 20Δ 민감도 79% → 3장 92%).")
    foot = [f"처리 시간 {total:.1f}s (사진 {len(files)}장) · 모델: SAM {engine.sam_name} · 모델 적재 {engine.load_s:.0f}s(시작 시 1번)"]
    if warn:
        foot = ["**주의**", *warn, "", *foot]
    foot += ["", LEGEND, "", DISCLAIMER]
    return card(c, cal), gallery, pd.DataFrame(rows), "\n".join(foot)


def metrics_tab():
    md = METRICS_DIR / "metrics.md"
    if not md.exists():
        gr.Markdown("지표가 아직 없습니다. `python scripts/hackathon_metrics.py` 를 먼저 실행하세요.")
        return
    buf = []
    for ln in md.read_text(encoding="utf-8").splitlines():
        m = re.match(r"!\[(.*?)\]\((.*?)\)", ln)
        if m and (METRICS_DIR / m.group(2)).exists():
            if buf:
                gr.Markdown("\n".join(buf))
                buf = []
            gr.Image(str(METRICS_DIR / m.group(2)), label=m.group(1), show_label=False, interactive=False,
                     buttons=["download", "fullscreen"])
        else:
            buf.append(ln)
    if buf:
        gr.Markdown("\n".join(buf))


def example_sets(folder: Path | None):
    if not folder:
        return []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    sets = [[str(p)] for p in sorted(folder.iterdir()) if p.suffix.lower() in exts]
    sets += [[str(q) for q in sorted(d.iterdir()) if q.suffix.lower() in exts][:MAX_PHOTOS]
             for d in sorted(folder.iterdir()) if d.is_dir()]
    return [[s, None, False] for s in sets if s]


def build(engine: Engine, examples: list):
    with gr.Blocks(title="사시 사진 선별 데모", delete_cache=(3600, 3600)) as demo:
        gr.Markdown("# 사시 사진 선별 데모\n정면 얼굴 사진에서 두 눈의 홍채 위치와 각막 반사를 재서 내사시·외사시 여부와 편위량(Δ)을 추정합니다. "
                    "학습 모델이 아니라 물리 측정 모형입니다. 대상: 동아시아 소아, 수평 사시.")
        with gr.Tab("사진 판정"):
            with gr.Row():
                with gr.Column(scale=2):
                    files = gr.File(file_count="multiple", file_types=["image"],
                                    label=f"같은 아이 정면 사진 (1–3장 권장, 최대 {MAX_PHOTOS}장)")
                    age = gr.Number(label="나이 (세)", info=f"모르면 비워 두세요. 보정 범위 {AGE_RANGE[0]}–{AGE_RANGE[1]}세",
                                    minimum=0, maximum=99, precision=1)
                    glasses = gr.Checkbox(label="안경 또는 시험테를 쓴 사진")
                    btn = gr.Button("판정하기", variant="primary")
                    if examples:
                        gr.Examples(examples=examples, inputs=[files, age, glasses], label="시연 예시")
                with gr.Column(scale=3):
                    result = gr.Markdown("사진을 올리고 **판정하기**를 누르세요.")
                    gallery = gr.Gallery(label="측정 그림", columns=2, height=420, object_fit="contain")
                    table = gr.Dataframe(label="사진별 결과", interactive=False, wrap=True)
                    foot = gr.Markdown()
            btn.click(lambda f, a, g, progress=gr.Progress(): run(engine, f, a, g, progress),
                      inputs=[files, age, glasses], outputs=[result, gallery, table, foot])
        with gr.Tab("성능 지표"):
            metrics_tab()
        with gr.Tab("한계·사용법"):
            gr.Markdown("\n".join([
                "### 잘 찍는 법", "- 아이가 정면 카메라를 보게 하고, 두 눈이 모두 크게 나오게 찍습니다(홍채 반지름 20px 이상).",
                "- 같은 아이를 2–3장 찍어 함께 올립니다. 사진마다 각막 반사가 잡힐 확률이 약 45%라 여러 장이 유리합니다.",
                "- 안경은 벗고 찍습니다. 렌즈 반사 때문에 각막 반사법을 쓸 수 없습니다.", "",
                "### 이 데모가 하지 않는 것",
                "- **진단이 아닙니다.** 병원 방문을 권하는 선별 도구입니다.",
                "- **간헐 사시·사위**는 사진에 안 보일 수 있어 범위 밖입니다.",
                "- **상·하사시(수직)**는 검증 사례가 없어 참고값만 냅니다.",
                "- **성인**은 보정하지 않았습니다. 정상 성인도 외사시로 나올 수 있습니다.", "",
                "### 개인정보", "- 사진은 이 컴퓨터 안에서만 처리합니다. 외부 공개 링크를 만들지 않습니다.",
                "- 올린 사진과 결과 그림은 gradio 임시 폴더에 1시간 동안 남았다가 지워집니다.",
                "- 발표·시연에 다른 사람의 얼굴 사진을 쓰려면 보호자 동의가 필요합니다."]))
    return demo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--accurate", action="store_true", help="SAM ViT-H (느림, 데이터셋 라벨과 같음)")
    ap.add_argument("--examples", type=Path, default=None, help="시연 예시 사진 폴더 (보호자 동의를 받은 사진만)")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    print("모델 적재 중…")
    engine = Engine(args.accurate)
    print(f"모델 준비 {engine.load_s:.1f}s (SAM: {engine.sam_name})")
    demo = build(engine, example_sets(args.examples))
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=not args.no_browser,
                theme=gr.themes.Soft(primary_hue="blue", font=["Pretendard", "Malgun Gothic", "sans-serif"]))


if __name__ == "__main__":
    main()
