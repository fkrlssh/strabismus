@echo off
REM 자동 라벨(data\labelme\*.json)을 LabelMe 로 열어 검수/수정한다.
REM 수정 후: python scripts\build_dataset.py  (마스크/CSV/COCO/YOLO 재생성)
cd /d "%~dp0.."
call conda activate strabismus
labelme data\images --output data\labelme --labels data\labelme_config\labels.txt --flags data\labelme_config\flags.txt --validate-label exact --no-sort-labels
