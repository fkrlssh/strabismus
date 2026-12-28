"""비교 데모: 같은 아이 정면 사진 1–3장 → 기존 · 병합1 · 병합2 · 세영 판정을 한 화면에 나란히 (이 컴퓨터 안에서만, gradio).

    python hybrid/demo_compare.py                    # http://127.0.0.1:7861 (빠른 경로: SAM ViT-B)
    python hybrid/demo_compare.py --examples 폴더     # 시연용 예시 (scripts/demo_app.py 와 같은 규칙)

- 기존: scripts/demo_app.py 와 같은 경로 (자동 라벨 → SAM 홍채 → deviation.measure_labelme → multi_photo.combine).
- 병합1: 팀원 U-Net 홍채 원(중심·반지름)으로 두 눈 모두 교체 (evaluate.replace_iris, 1차 실험과 같음).
- 병합2: 두 홍채 중심이 가로로 0.8mm 넘게 어긋나는 눈만 중심을 팀원 값으로 (select_rule, 2차 실험에서 고정한 규칙).
- 팀원 모델은 TensorFlow 환경(tf_compare)에서 따로 돈다. tf_iris.py --serve 를 시작할 때 한 번 띄워 두고
  사진마다 한 줄씩 묻는다(모델 적재 약 7초, 사진당 약 0.25초). 팀원 측정이 실패하면 병합1·2 는 기존 홍채를 그대로 쓴다.
- 세영: 세영 코드(teammates/seyoung, origin/sylee 6cca44b)의 학습한 눈 분할 모델로 자동 라벨 (hybrid 3차의 C1).
  데이터셋 53장 중 하나면(파일 내용 해시로 확인) 그 환자를 뺀 fold 모델(평가와 같은 조건), 새 사진이면 53장 전부로 학습한
  foldall 모델. 시드 3개 앙상블. 3차 사전 기준은 1장 차이로 통과하지 못했다(실험으로만 보여 줌).
- '비교 자료' 탭: 업체용_비교자료.pdf (make_compare_pdf.py 로 만든 것)를 보여 주고 내려받게 한다.
- scripts/demo_app.py 처럼 외부 공개 링크를 만들지 않고 127.0.0.1 에서만 연다. 올린 사진은 gradio 임시 폴더에서 1시간마다 지운다.
"""
from __future__ import annotations

import argparse
import atexit
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import cv2  # noqa: E402
import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(HERE))
import demo_app as da  # noqa: E402
import deviation as dv  # noqa: E402
import multi_photo as mp  # noqa: E402
import select_rule as sr  # noqa: E402
from common import SIDES, imread  # noqa: E402
from evaluate import replace_iris  # noqa: E402
from prepare import canthi  # noqa: E402

WORK = HERE / "work"
PDF = HERE / "업체용_비교자료.pdf"
SY = HERE.parent / "teammates" / "seyoung"          # 세영 코드 사본 (git 제외)
FOLD_MAP = WORK / "seyoung_fold_map.json"            # 데이터셋 사진 해시 → fold (환자 사진 파생, git 제외)
TF_PYTHON = Path(os.environ.get("TF_PYTHON", r"D:\conda\envs\tf_compare\python.exe"))   # 다른 PC: 환경 변수 TF_PYTHON
RULE = ("A", 0.8)        # README 2차 '고른 규칙' (2026-12-27 01:51 고정): 가로 어긋남 > 0.8mm 인 눈만
EYE_KO = {"OD": "우안", "OS": "좌안"}
METHODS = {
    "기존": ("기본 코드", "SAM으로 찾은 홍채 그대로"),
    "병합1": ("제출 방식", "팀원 모델 홍채로 두 눈 모두 교체"),
    "병합2": ("실험", f"두 홍채 중심이 가로로 {RULE[1]}mm 넘게 어긋난 눈만 팀원 값"),
    "세영": ("실험", "세영이 학습한 눈 분할 모델로 홍채·눈 영역을 찾음"),
}
TM_KO = {"ok": "성공", "little_limbus": "홍채 경계가 적게 보임", "outside_eye": "홍채가 눈 밖으로 잡힘",
         "no_canthi": "눈구석을 못 찾음", "unavailable": "팀원 모델을 불러오지 못함", "error": "오류", "unreadable": "사진을 못 읽음"}
CONF_TM = {"good": "좋음", "low": "낮음", "retake": "다시 찍기"}


class TeammateIris:
    """tf_compare 환경의 tf_iris.py --serve 를 띄워 두고 한 줄씩 묻는다. 실패하면 unavailable 을 돌려준다."""

    def __init__(self, py: Path):
        self.proc, self.err, self.load_s = None, None, 0.0
        self.lock = threading.Lock()
        if not py.exists():
            self.err = f"{py} 없음"
            return
        if not (HERE.parent / "teammates" / "jongmin" / "COMMIT").exists():
            self.err = "teammates/jongmin 없음 (hybrid/README 의 git archive 명령으로 복원)"
            return
        t = time.perf_counter()
        WORK.mkdir(exist_ok=True)
        self.log = open(WORK / "tf_worker.log", "w", encoding="utf-8", errors="replace")
        try:
            self.proc = subprocess.Popen(
                [str(py), "-I", "-X", "utf8", str(HERE / "tf_iris.py"), "--serve"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, encoding="utf-8",
                errors="replace", env={**os.environ, "TF_CPP_MIN_LOG_LEVEL": "2"}, cwd=str(HERE),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if not self._read().get("ready"):
                raise RuntimeError("준비 신호 없음")
            self.load_s = time.perf_counter() - t
        except Exception as ex:  # noqa: BLE001
            self.err = f"{ex} (work/tf_worker.log 참고)"
            self.close()
        atexit.register(self.close)

    def _read(self) -> dict:
        for line in self.proc.stdout:
            if line.startswith("@@"):
                return json.loads(line[2:])
        raise RuntimeError("팀원 모델 프로세스가 끝남")

    def measure(self, image: str, c) -> dict:
        if self.proc is None:
            return dict(status="unavailable", error=self.err)
        with self.lock:
            try:
                self.proc.stdin.write(json.dumps(dict(image=str(image), canthi=c)) + "\n")   # ASCII 만 (경로 한글도 \u 이스케이프)
                self.proc.stdin.flush()
                return self._read()
            except Exception as ex:  # noqa: BLE001
                self.err = str(ex)
                self.close()
                return dict(status="unavailable", error=self.err)

    def close(self):
        p, self.proc = self.proc, None
        if p is not None:
            try:
                p.stdin.write("\n")
                p.stdin.flush()
                p.wait(timeout=5)
            except Exception:  # noqa: BLE001
                p.kill()


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fold_map() -> dict:
    """데이터셋 53장 파일 내용 해시 → fold. 저장소에서는 labels.csv·data/images 로 만들고 work/ 에 저장, 발표 폴더는 그 파일을 쓴다."""
    if FOLD_MAP.exists():
        return {k: int(v) for k, v in json.loads(FOLD_MAP.read_text(encoding="utf-8")).items()}
    from common import CSV_DIR, ROOT
    lab = pd.read_csv(CSV_DIR / "labels.csv", dtype={"patient_id": str})
    m = {_sha(ROOT / r.image_path): int(r.fold) for r in lab.itertuples() if (ROOT / r.image_path).exists()}
    if m:
        WORK.mkdir(exist_ok=True)
        FOLD_MAP.write_text(json.dumps(m), encoding="utf-8")
    return m


def _load_vendor(name, alias):
    spec = importlib.util.spec_from_file_location(alias, SY / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


class SeyoungSeg:
    """세영 눈 분할 모델. 데이터셋 사진 → 그 환자를 뺀 fold 모델, 새 사진 → foldall. 모델마다 시드 3개 앙상블.
    세영 auto_label 은 scripts/auto_label 을 덮지 않도록 다른 이름(auto_label_sylee)으로 불러온다."""

    SEEDS = (0, 1, 2)

    def __init__(self):
        self.err, self.cache, self.load_s, self.fold_of = None, {}, 0.0, {}
        try:
            t = time.perf_counter()
            self.ps = _load_vendor("periseg", "periseg")
            self.al = _load_vendor("auto_label", "auto_label_sylee")
            self.fold_of = _fold_map()
            self.seg("all")
            self.load_s = time.perf_counter() - t
        except Exception as ex:  # noqa: BLE001
            self.err = f"{type(ex).__name__}: {ex}"

    def seg(self, k):
        if k not in self.cache:
            ck = [SY / "models" / f"periseg_synth_fold{k}_s{s}.pth" for s in self.SEEDS]
            missing = [c.name for c in ck if not c.exists()]
            if missing:
                raise FileNotFoundError(f"세영 가중치 없음: {', '.join(missing)}")
            self.cache[k] = self.ps.PeriSegmenter(ck)
        return self.cache[k]

    def label(self, path, img, det, flags, fast):
        """→ (LabelMe dict, 쓴 모델 'all' 또는 fold 번호)."""
        k = self.fold_of.get(_sha(path), "all")
        js, _ = self.al.label_image(img, det, self.seg(k), Path(path).stem, flags, verbose=False, fast_detect=fast)
        return js, k


def sy_model_text(k) -> str:
    return "전체 학습 모델 (새 사진)" if k == "all" else f"fold {k} 모델 (이 환자를 뺀 모델)"


class CompareEngine(da.Engine):
    def __init__(self, accurate: bool, tf_python: Path):
        super().__init__(accurate)
        self.tm = TeammateIris(tf_python)
        self.sy = SeyoungSeg()

    def photo3(self, path: str, age, glasses: bool):
        """사진 1장 → ({방식: (측정, 그림)}, 정보)."""
        from auto_label import label_image
        img = imread(path)
        t = time.perf_counter()
        js, _ = label_image(img, self.det, self.sam, Path(path).stem, {"glasses": glasses}, verbose=False,
                            fast_detect=not self.accurate)
        t_label = time.perf_counter() - t
        c = canthi(js)
        r = self.tm.measure(path, c) if c else dict(status="no_canthi")
        feat = sr.features(js, r)
        use = sr.use_mask(feat, r, RULE)
        variants = {"기존": js, "병합1": replace_iris(js, r)[0], "병합2": sr.apply(js, r, use)}
        out = {}
        for k, j in variants.items():
            o = dv.measure_labelme(j, img, self.cal, age=age)
            vis = dv.draw_deviation(img, j, o, self.cal) if o.get("dev_ok") else img
            out[k] = (o, cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        sy_k, sy_err = None, self.sy.err
        if sy_err is None:
            try:
                js_s, sy_k = self.sy.label(path, img, self.det, {"glasses": glasses}, fast=not self.accurate)
                o = dv.measure_labelme(js_s, img, self.cal, age=age)
                vis = dv.draw_deviation(img, js_s, o, self.cal) if o.get("dev_ok") else img
                out["세영"] = (o, cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            except Exception as ex:  # noqa: BLE001
                sy_err = f"{type(ex).__name__}: {ex}"
        if "세영" not in out:
            out["세영"] = (dict(dev_ok=0, dev_reason=f"세영 모델 사용 불가 ({sy_err})"), cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        info = dict(r=r, use=use, gap={s: feat[s]["A"] for s in SIDES} if feat and sr._ok(r) else None,
                    t_label=t_label, t_tm=r.get("t_s"), sy_k=sy_k, sy_err=sy_err)
        return out, info


def tm_text(r: dict) -> str:
    st = r.get("status", "?")
    if st == "ok":
        return f"성공 (신뢰도 {CONF_TM.get(r.get('confidence'), r.get('confidence'))})"
    return f"{TM_KO.get(st, st)} → 기존 홍채 사용"


def method_card(name: str, c: dict | None, cal: dict, note: str = "") -> str:
    tag, desc = METHODS[name]
    head = f"### {name} <small>({tag})</small>\n{desc}{note}"
    body = da.card(c, cal).replace("## ", "#### ", 1)
    return head + "\n\n" + body


def pd_(v) -> str:
    """부호 있는 정수 Δ (−0 대신 +0)."""
    return f"{int(round(v)) or 0:+d}Δ"


def type_line(c):
    if c is None:
        return "판정 불가"
    return f"{da.TYPE_KO[c['type']]} ({pd_(c['H'])})"


def run(engine: CompareEngine, files, age_in, glasses, progress=gr.Progress()):
    if not files:
        return ("사진을 올려 주세요.", *[""] * len(METHODS), [], pd.DataFrame(), "")
    files = list(files)[:da.MAX_PHOTOS]
    age = da._age(age_in)
    outs = {k: [] for k in METHODS}
    n_sw = {k: 0 for k in METHODS}
    sy_models = []
    gallery, rows, warn = [], [], []
    t_all = time.perf_counter()
    for i, f in enumerate(files):
        name = Path(f).name
        progress((i, len(files)), desc=f"{name} 측정 중")
        try:
            res, info = engine.photo3(f, age, bool(glasses))
        except Exception as ex:  # noqa: BLE001
            warn.append(f"- {name}: 처리 실패 ({ex})")
            continue
        r, use = info["r"], info["use"]
        n_sw["병합1"] += 2 if sr._ok(r) else 0
        n_sw["병합2"] += sum(use)
        row = {"사진": name}
        for k, (o, vis) in res.items():
            outs[k].append(o)
            if o.get("dev_ok"):
                row[f"{k} 수평(Δ)"] = round(o["dev_h_pd"], 1)
                row[f"{k} 판정"] = da.TYPE_KO.get(o["dev_h_type"], o["dev_h_type"])
                cap = f"{name} · {k}: {pd_(o['dev_h_pd'])} ({da.TYPE_KO.get(o['dev_h_type'], '')})"
            else:
                row[f"{k} 수평(Δ)"], row[f"{k} 판정"] = None, "측정 불가"
                cap = f"{name} · {k}: 측정 불가"
            gallery.append((vis, cap))
        row["팀원 모델"] = tm_text(r)
        sw = [EYE_KO[s] for s, u in zip(SIDES, use) if u]
        gap = info["gap"]
        row["병합2 바꾼 눈"] = ", ".join(sw) if sw else "없음"
        row["두 홍채 가로 어긋남(mm)"] = " / ".join(f"{EYE_KO[s]} {gap[s]:.2f}" for s in SIDES) if gap else "-"
        row["세영 모델"] = sy_model_text(info["sy_k"]) if info["sy_k"] is not None else f"사용 불가 ({info['sy_err']})"
        if info["sy_k"] is not None:
            sy_models.append(info["sy_k"])
        rows.append(row)
        o0 = res["기존"][0]
        if not o0.get("dev_ok"):
            warn.append(f"- {name}: 측정 불가 — {o0.get('dev_reason')}")
        elif o0.get("qc_warn"):
            warn.append(f"- {name}: {o0['qc_warn']}")
    cal = engine.cal
    combined = {k: mp.combine(v, cal, age) for k, v in outs.items()}
    n = len(rows)
    sw_note = lambda k: f" · 이번에 바꾼 눈 **{n_sw[k]}**/{2 * n}"  # noqa: E731
    sy_note = (" · " + ", ".join(sorted({sy_model_text(k) for k in sy_models}, key=str))) if sy_models else ""
    notes = {"기존": "", "병합1": sw_note("병합1"), "병합2": sw_note("병합2"), "세영": sy_note}
    cards = [method_card(k, combined[k], cal, notes[k]) for k in METHODS]
    types = {k: (c["type"] if c else None) for k, c in combined.items()}
    detail = " · ".join(f"**{k}** {type_line(c)}" for k, c in combined.items())
    if len(set(types.values())) == 1 and types["기존"] is not None:
        mags = " · ".join(f"**{k}** {pd_(c['H'])}" for k, c in combined.items())
        banner = f"## ✅ 네 방식 판정이 같습니다: {da.TYPE_KO[types['기존']]}\n수평 편위량 {mags} (+외편위 / −내편위)"
    else:
        banner = "## ⚠ 네 방식 판정이 다릅니다\n" + detail
    if age is None:
        warn.insert(0, f"- 나이를 모릅니다. 나이별 정상 위치를 쓰지 못해 불확실성이 커집니다(사람 간 σ +{dv.sigma_age_unknown_pd(cal):.0f}Δ).")
    elif not da.AGE_RANGE[0] <= age <= da.AGE_RANGE[1]:
        warn.insert(0, f"- ⚠ 나이 {age:g}세는 보정 범위({da.AGE_RANGE[0]}–{da.AGE_RANGE[1]}세) 밖입니다. "
                       + ("성인은 정상인도 외사시로 나올 수 있어 **결과를 믿을 수 없습니다.**" if age >= 18 else "결과의 불확실성이 큽니다."))
    if glasses:
        warn.append("- 안경·시험테 사진은 렌즈 반사 때문에 각막 반사법을 쓰지 않습니다.")
    if engine.tm.proc is None:
        warn.append(f"- 팀원 모델을 쓸 수 없어 병합1·2 는 기존과 같습니다: {engine.tm.err}")
    if engine.sy.err:
        warn.append(f"- 세영 모델을 쓸 수 없습니다: {engine.sy.err}")
    if "all" in sy_models:
        warn.append("- 세영 모델: 데이터셋에 없는 새 사진이라 53장 전부로 학습한 모델을 썼습니다.")
    total = time.perf_counter() - t_all
    foot = [f"처리 시간 {total:.1f}s (사진 {len(files)}장, 네 방식 모두 포함) · SAM {engine.sam_name}"
            f" · 종민 모델 적재 {engine.tm.load_s:.0f}s · 세영 모델 적재 {engine.sy.load_s:.0f}s (시작 시 1번)"]
    if warn:
        foot = ["**주의**", *warn, "", *foot]
    foot += ["", da.LEGEND + " · 병합·세영 그림의 초록 원 = 그 방식이 쓴 홍채", "", da.DISCLAIMER]
    return (banner, *cards, gallery, pd.DataFrame(rows), "\n".join(foot))


def compare_tab():
    if not PDF.exists():
        gr.Markdown("비교 자료가 아직 없습니다. `python hybrid/make_compare_pdf.py` 를 먼저 실행하세요.")
        return
    png = WORK / "compare_page.png"
    if not png.exists() or png.stat().st_mtime < PDF.stat().st_mtime:
        import fitz  # PyMuPDF
        fitz.open(PDF)[0].get_pixmap(dpi=150).save(png)
    gr.DownloadButton("비교 자료 PDF 내려받기", value=str(PDF), variant="primary")
    gr.Image(str(png), show_label=False, interactive=False, buttons=["download", "fullscreen"])


def build(engine: CompareEngine, examples: list):
    with gr.Blocks(title="사시 사진 선별 · 방식 비교 데모", delete_cache=(3600, 3600)) as demo:
        gr.Markdown("# 사시 사진 선별 · 방식 비교 데모\n같은 사진을 **기존 방식**, 종민 모델을 합친 **병합1 · 병합2**, 세영이 학습한 분할 모델 **세영**으로 함께 판정해 나란히 보여 줍니다. "
                    "데이터셋 사진 기준으로 **병합1을 제출 방식**으로 정했습니다(기존 방식 = 기본 코드 위에 종민 모델 홍채를 얹음). 병합2·세영은 실험입니다. 대상: 동아시아 소아, 수평 사시.")
        with gr.Tab("사진 비교"):
            with gr.Row():
                with gr.Column(scale=1, min_width=260):
                    files = gr.File(file_count="multiple", file_types=["image"],
                                    label=f"같은 아이 정면 사진 (1–3장 권장, 최대 {da.MAX_PHOTOS}장)")
                    age = gr.Number(label="나이 (세)", info=f"모르면 비워 두세요. 보정 범위 {da.AGE_RANGE[0]}–{da.AGE_RANGE[1]}세",
                                    value=None, minimum=0, maximum=99, precision=1)
                    glasses = gr.Checkbox(label="안경 또는 시험테를 쓴 사진")
                    btn = gr.Button("네 방식으로 판정하기", variant="primary")
                    if examples:
                        gr.Examples(examples=examples, inputs=[files, age, glasses], label="시연 예시")
                with gr.Column(scale=3):
                    banner = gr.Markdown("사진을 올리고 **네 방식으로 판정하기**를 누르세요.")
                    with gr.Row(equal_height=True):
                        cards = [gr.Markdown(f"### {k} <small>({t})</small>\n{d}", container=True) for k, (t, d) in METHODS.items()]
            gallery = gr.Gallery(label="측정 그림 (사진마다 기존 · 병합1 · 병합2 · 세영)", columns=4, height=460, object_fit="contain")
            table = gr.Dataframe(label="사진별 결과", interactive=False, wrap=True)
            foot = gr.Markdown()
            btn.click(lambda f, a, g, progress=gr.Progress(): run(engine, f, a, g, progress),
                      inputs=[files, age, glasses], outputs=[banner, *cards, gallery, table, foot])
        with gr.Tab("비교 자료"):
            compare_tab()
        with gr.Tab("방식 설명·한계"):
            gr.Markdown("\n".join([
                "### 네 방식", "- **기존 (기본 코드)**: 범용 분할 모델(SAM)로 홍채를 찾고, 내안각 기준 위치와 각막 반사로 편위량을 계산합니다.",
                "- **병합1 · 전부 교체**: 홍채 위치를 팀원이 눈 사진으로 학습시킨 모델(U-Net)의 값으로 모두 바꿉니다. 나머지 계산은 같습니다.",
                f"- **병합2 · 골라 쓰기**: 두 모델이 찾은 홍채 중심이 가로로 {RULE[1]}mm 넘게 어긋나는 눈만 팀원 값을 씁니다.",
                "- 팀원 모델이 홍채를 못 찾으면(다시 찍기 권고 등) 병합1·2 도 기존 홍채를 씁니다.",
                "- **세영**: 세영이 눈 사진으로 학습시킨 분할 모델(DeepLabV3, 합성 사시 사진 포함, 시드 3개 앙상블)로 홍채·눈 영역을 찾습니다. 나머지 계산은 같습니다.",
                "  - 데이터셋 사진이면 **그 아이를 학습에서 뺀 모델**로 판정합니다(답을 본 모델로 시연하지 않기 위해). 새 사진은 전체 학습 모델을 씁니다.", "",
                "### 결과 요약",
                "- **판단 기준은 데이터셋의 실제 사진입니다** (합성 사진은 근거로 쓰지 않음).",
                "- 정답이 있는 16장(어린이 6명)을 이 데모처럼 자동 표시로 판정 ('비교 자료' 탭): 기존 14 · **병합1 16** · 병합2 14 · 세영 15장.",
                "  웹 데모에 한 장씩 넣었을 때도 같습니다. 편위량 평균 오차는 기존 5.7Δ → 병합1 5.3Δ.",
                "- 병합1은 기존이 틀린 2장(09_03, 12_02)을 바로잡고 새로 틀린 사진이 없습니다. 사람이 고친 표시로 판정해도 16/16입니다.",
                "- 그래서 **병합1을 제출 방식**으로 정했습니다. 6명 16장이라 2장 차이의 오차 범위는 넓습니다.",
                "- 세영은 15/16(경계선 1장 02_01), 병합2는 기존과 같은 판정입니다.", "",
                "### 이 데모가 하지 않는 것",
                "- **진단이 아닙니다.** 병원 방문을 권하는 선별 도구입니다.",
                "- **간헐 사시·사위**는 사진에 안 보일 수 있어 범위 밖입니다.",
                "- **성인**은 보정하지 않았습니다. 정상 성인도 외사시로 나올 수 있습니다.", "",
                "### 개인정보", "- 사진은 이 컴퓨터 안에서만 처리합니다(팀원 모델도 같은 컴퓨터의 별도 프로그램). 외부 공개 링크를 만들지 않습니다.",
                "- 올린 사진과 결과 그림은 gradio 임시 폴더에 1시간 동안 남았다가 지워집니다.",
                "- 시연에 다른 사람의 얼굴 사진을 쓰려면 보호자 동의가 필요합니다."]))
    return demo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--accurate", action="store_true", help="SAM ViT-H (느림, 데이터셋 라벨과 같음)")
    ap.add_argument("--examples", type=Path, default=None, help="시연 예시 사진 폴더 (보호자 동의를 받은 사진만)")
    ap.add_argument("--tf-python", type=Path, default=TF_PYTHON, help="팀원 모델을 돌릴 TensorFlow 환경의 python.exe")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    print("모델 적재 중… (SAM + 팀원 모델)")
    engine = CompareEngine(args.accurate, args.tf_python)
    print(f"준비 {engine.load_s:.1f}s (SAM: {engine.sam_name}) · 팀원 모델 "
          + (f"{engine.tm.load_s:.1f}s" if engine.tm.proc else f"사용 불가: {engine.tm.err}")
          + " · 세영 모델 " + (f"{engine.sy.load_s:.1f}s" if not engine.sy.err else f"사용 불가: {engine.sy.err}"))
    demo = build(engine, da.example_sets(args.examples))
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=not args.no_browser,
                theme=gr.themes.Soft(primary_hue="blue", font=["Pretendard", "Malgun Gothic", "sans-serif"]))


if __name__ == "__main__":
    main()
