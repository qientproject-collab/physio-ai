#!/bin/bash
# Launch AI'm Physio Dashboard
cd /Users/fahminurqolbi/physio-ai
echo "Starting AI'm Physio Dashboard..."
echo "Buka browser: http://localhost:8501"
echo "Tekan Ctrl+C untuk berhenti"
echo ""
exec ./venv/bin/python -m streamlit run src/dashboard.py --server.port 8501 --server.headless false
