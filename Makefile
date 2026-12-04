VENV = source venv/bin/activate

.PHONY: dashboard test analyze ai run jupyter drive-list drive-analyze drive-all drive-ai bridge-list bridge-analyze bridge-all bridge-ai

dashboard:
	$(VENV) && streamlit run src/dashboard.py

test:
	$(VENV) && python -m unittest discover -s tests -v

analyze:
	@echo "Usage: make analyze video=~/physio-ai/data/raw/patient1.mp4"
	$(VENV) && python -c "import analyzer; r=analyzer.analyze_video('$(video)'); print(r['ok'])"

ai:
	@echo "Usage: make ai video=~/physio-ai/data/raw/patient1.mp4"
	$(VENV) && python ai_report.py $(video)

run:
	$(VENV) && python app.py

jupyter:
	$(VENV) && jupyter notebook --ip=0.0.0.0 --port=8888

drive-list:
	@source venv/bin/activate && python gdrive_pipeline.py --list

drive-analyze:
	@echo "Usage: make drive-analyze video=pasien1.mp4"
	@source venv/bin/activate && python gdrive_pipeline.py --video $(video)

drive-all:
	@source venv/bin/activate && python gdrive_pipeline.py --all

drive-ai:
	@echo "Usage: make drive-ai video=pasien1.mp4 age=45 side=kiri condition=stroke"
	@source venv/bin/activate && python gdrive_pipeline.py --video $(video) --ai --age $(age) --side $(side) --condition "$(condition)"

bridge-list:
	@source venv/bin/activate && python drive_bridge.py --list

bridge-analyze:
	@echo "Usage: make bridge-analyze video=VID_xxx.mp4"
	@source venv/bin/activate && python drive_bridge.py --video $$(video)

bridge-all:
	@source venv/bin/activate && python drive_bridge.py --all

bridge-ai:
	@echo "Usage: make bridge-ai video=VID_xxx.mp4 age=45 side=kiri condition=stroke"
	@source venv/bin/activate && python drive_bridge.py --video $$(video) --ai --age $$(age) --side $$(side) --condition "$$(condition)"
