"""웹 데모(demo_compare.py)에 데이터셋 사진 53장을 한 장씩 넣고, 화면에 나온 결과를 그대로 모은다.

사람이 웹 화면에서 하는 것과 같게: 사진 1장 + 그 아이의 나이 + 안경·시험테 여부(labels.csv)를 넣고 '측정'을 누른다.
서버는 이 스크립트가 127.0.0.1 에만 띄우고 끝나면 끈다. 서버 임시 폴더는 끝나면 지운다(사진이 남지 않게).
결과 그림은 내려받지 않는다(download_files=False).
→ work/web_run.json

    python hybrid/web_run.py [--port 7871]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = HERE / "work"
METHODS = ["기존", "병합1", "병합2", "세영"]


def wait_up(url, proc, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"서버가 꺼짐 (코드 {proc.returncode})")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:  # noqa: BLE001
            time.sleep(1.5)
    raise TimeoutError("서버 응답 없음")


def card_info(md: str) -> dict:
    """카드 글에서 신뢰도·돌아간 눈·반사 사용 장수를 뽑는다."""
    conf = re.search(r"신뢰도 (낮음|보통|높음)", md)
    eye = re.search(r"돌아간 눈: (우안|좌안) \(확률 (\d+)%\)", md)
    refl = re.search(r"각막 반사로도 잰 사진 (\d+)장", md)
    sigma = re.search(r"± ?(\d+)Δ", md)
    return dict(conf=conf.group(1) if conf else None, eye=eye.group(1) if eye else None,
                eye_p=int(eye.group(2)) if eye else None, reflex=int(refl.group(1)) if refl else None,
                sigma=int(sigma.group(1)) if sigma else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=7871)
    ap.add_argument("--limit", type=int, default=0, help="앞에서 n장만 (점검용)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    from gradio_client import Client, handle_file

    lab = pd.read_csv(ROOT / "data" / "csv" / "labels.csv", encoding="utf-8-sig", dtype={"patient_id": str})
    lab = lab.sort_values("image_id")
    if args.limit:
        lab = lab.head(args.limit)
    tmp = Path(tempfile.mkdtemp(prefix="webrun_"))
    env = {**os.environ, "GRADIO_TEMP_DIR": str(tmp), "PYTHONIOENCODING": "utf-8", "GRADIO_ANALYTICS_ENABLED": "False"}
    log = open(WORK / "web_run_server.log", "w", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "-X", "utf8", str(HERE / "demo_compare.py"), "--port", str(args.port), "--no-browser"],
                            cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    url = f"http://127.0.0.1:{args.port}/"
    rows = []
    try:
        t_up = wait_up(url, proc)
        print(f"서버 준비 {t_up:.0f}s", flush=True)
        c = Client(url, verbose=False, download_files=False)
        ep = next(e for e, v in c.view_api(return_format="dict", print_info=False)["named_endpoints"].items()
                  if len(v["parameters"]) == 3)
        for i, r in enumerate(lab.itertuples()):
            glasses = bool(r.glasses) or bool(r.trial_frame)
            t0 = time.perf_counter()
            out = c.predict([handle_file(str(ROOT / r.image_path))], int(r.age), glasses, api_name=ep)
            wall = time.perf_counter() - t0
            banner, cards, table, foot = out[0], dict(zip(METHODS, out[1:5])), out[6], out[7]
            tr = dict(zip(table["headers"], table["data"][0])) if table and table.get("data") else {}
            proc_s = re.search(r"처리 시간 ([\d.]+)s", foot or "")
            row = dict(image_id=r.image_id, patient_id=r.patient_id, age=int(r.age), glasses=glasses, wall_s=round(wall, 2),
                       proc_s=float(proc_s.group(1)) if proc_s else None, banner=banner, table=tr,
                       cards={k: card_info(v) for k, v in cards.items()}, card_md=cards, foot=foot)
            rows.append(row)
            got = " · ".join(f"{k} {tr.get(f'{k} 수평(Δ)')} {tr.get(f'{k} 판정')}" for k in METHODS)
            print(f"{i + 1:2d}/{len(lab)} {r.image_id} {wall:.1f}s | {got}", flush=True)
    finally:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        log.close()
        shutil.rmtree(tmp, ignore_errors=True)
        (WORK / "web_run.json").write_text(json.dumps(dict(when=time.strftime("%Y-%m-%d %H:%M"), port=args.port, rows=rows),
                                                      ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"저장 work/web_run.json ({len(rows)}장) · 서버 종료 · 임시 폴더 삭제 {not tmp.exists()}")


if __name__ == "__main__":
    main()
