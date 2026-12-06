set -e
python3 final_report.py
python3 evidence_ledger.py
python3 metrics.py once
python3 report_write.py
python3 save_code.py