"""strabismus_pipeline.ipynb를 노트북 화면 없이 처음부터 끝까지 실행한다.

    python run_pipeline.py train    AI Hub 준비 → Stage 1~3 학습 → 환자 사진 측정
    python run_pipeline.py judge    마지막으로 학습한 모델로 측정과 판정만 다시 실행
    python run_pipeline.py check    편위를 아는 생성 이미지로 측정과 판정을 검증

화면에 나오는 내용은 runs/pipeline_log_*.txt에도 저장한다.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))


class Tee:
    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def free_memory():
    """Windows에서 지금 더 쓸 수 있는 메모리(GB). (실제 메모리, 가상 메모리 포함)"""
    if os.name != 'nt':
        return None
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)]+[
            (k, ctypes.c_ulonglong) for k in ('total', 'free', 'total_page', 'free_page', 'total_virtual',
                                              'free_virtual', 'extended')]
    s = Status(length=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return round(s.free/2**30, 1), round(s.free_page/2**30, 1)


def prepare_adult():
    """MediaPipe가 있는 webcam_env에서 AI Hub 자료를 만든다. 이미 끝났으면 건너뛴다."""
    if (ROOT/'runs/adult_rgb/manifest.json').is_file():
        return print('AI Hub 성인 자료가 이미 있어 건너뜁니다')
    training = next((Path.home()/'Downloads').glob('026*/3*/1*/Training'), None)
    if training is None:
        raise FileNotFoundError('Downloads에서 AI Hub 026 폴더를 찾지 못했습니다')
    ts, tl = next(training.glob('01*/TS.zip')), next(training.glob('02*/TL.zip'))
    python = Path(sys.prefix).parent/'webcam_env/python.exe'
    print('AI Hub 성인 눈 자료를 만듭니다')
    # tf_native의 DLL이 webcam_env에 섞이지 않게 한다
    clean = os.pathsep.join(p for p in os.environ['PATH'].split(os.pathsep) if 'tf_native' not in p)
    process = subprocess.Popen([str(python), '-u', str(HERE/'prepare_adult_rgb.py'), '--ts', str(ts), '--tl', str(tl)],
                               cwd=HERE, env=dict(os.environ, PATH=clean), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding='utf-8', errors='replace')
    for line in process.stdout:
        print(line, end='')
    if process.wait():
        raise RuntimeError('AI Hub 자료 준비가 실패했습니다')


def trained_model():
    done = [p for p in sorted((ROOT/'runs').glob('pipeline_2*'))
            if (p/'stage2.h5').is_file() and (p/'metrics.json').is_file()]
    if not done:
        raise FileNotFoundError('끝까지 학습한 모델이 없습니다. 먼저 train을 실행하세요')
    return done[-1]


def run_notebook(settings):
    cells = json.loads((HERE/'strabismus_pipeline.ipynb').read_text(encoding='utf-8'))['cells']
    space = {'__name__': '__main__'}
    sources = [''.join(c['source']) for c in cells if c['cell_type'] == 'code']
    for i, source in enumerate(sources):
        print(f'--- 셀 {i+1}/{len(sources)} {time.strftime("%H:%M:%S")} 여유 메모리(GB) {free_memory()}')
        exec(compile(source, f'cell_{i+1}', 'exec'), space)
        if i == 0:   # 첫 셀은 설정이다
            unknown = set(settings)-set(space)
            if unknown:
                raise KeyError(unknown)
            space.update(settings)
    return space['OUT']


def main(mode):
    os.chdir(HERE)
    settings = dict(MEASURE=ROOT/'dataset/images', MAKE_DRAFTS=True)
    if mode == 'train':
        prepare_adult()
    else:
        model = trained_model()
        print('사용할 모델', model.name)
        settings.update(STAGE1_WEIGHTS=model/'stage1.h5', STAGE2_WEIGHTS=model/'stage2.h5')
    if mode == 'check':
        settings.update(MEASURE=None, CONTROLS=None, MAKE_DRAFTS=False, SYNTHETIC=60)
    print('완료:', run_notebook(settings))


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in ('train', 'judge', 'check'):
        raise SystemExit(__doc__)
    log = (ROOT/'runs'/time.strftime('pipeline_log_%Y%m%d_%H%M%S.txt')).open('x', encoding='utf-8')
    sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
    try:
        main(sys.argv[1])
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.exit(1)
