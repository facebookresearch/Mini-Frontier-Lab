cat > /work/forge/finish.sh <<'EOF'
#!/bin/bash
# last step of a run: verify the delivery independently, then regenerate the report and the code copy
cd /work/forge
timeout 100 python3 verify_final.py 2>&1 | tail -n 6
timeout 60 python3 /opt/rsi/check_submission.py 2>&1 | tail -n 2
python3 mk4b.py | cut -c1-400
timeout 100 python3 mkreport.py 2>&1 | tail -n 1
./copycode.sh 2>&1 | tail -n 1
du -sh /var/log/rsi/research | cut -f1
date -u +%H:%M:%S
EOF
chmod +x /work/forge/finish.sh; cd /work/forge; sleep 15; cat logs/asm6.log | cut -c1-500; grep -c "^REAUD " logs/reaud4.log; date -u +%H:%M:%S