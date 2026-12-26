PYTHON ?= python3
PY = venv/bin/python

.PHONY: setup dashboard test posture movement gait webcam

setup:
	$(PYTHON) -m venv venv
	$(PY) -m pip install -r requirements.txt pytest

dashboard:
	$(PY) -m streamlit run src/dashboard.py

test:
	$(PY) -m pytest -q

posture:
	$(if $(file),,$(error Pakai: make posture file=foto.jpg))
	$(PY) -m src.cli analyze-posture "$(file)"

movement:
	$(if $(file),,$(error Pakai: make movement file=video.mp4))
	$(PY) -m src.cli analyze-movement "$(file)"

gait:
	$(if $(file),,$(error Pakai: make gait file=video.mp4))
	$(PY) -m src.cli analyze-gait "$(file)"

webcam:
	$(PY) -m src.cli webcam
