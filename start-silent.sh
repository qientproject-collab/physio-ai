#!/bin/bash
# AI'm Physio Dashboard - Start silently in background
cd /Users/fahminurqolbi/physio-ai

# Cek kalau sudah jalan
if curl -s -o /dev/null -w "%{http_code}" http://localhost:8501 | grep -q "200"; then
    open "http://localhost:8501"
    exit 0
fi

# Start dashboard di background
nohup ./venv/bin/python -m streamlit run src/dashboard.py \
    --server.port 8501 --server.headless true \
    > /tmp/aim-physio-dashboard.log 2>&1 &

# Tunggu 5 detik sampai dashboard ready
sleep 5

# Cek dan buka browser
if curl -s -o /dev/null -w "%{http_code}" http://localhost:8501 | grep -q "200"; then
    open "http://localhost:8501"
    echo "Dashboard started. Log: /tmp/aim-physio-dashboard.log"
else
    echo "Dashboard starting... buka manual: http://localhost:8501"
    open "http://localhost:8501"
fi
