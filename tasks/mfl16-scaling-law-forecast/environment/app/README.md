# /app
- starter/                 nanochat 92d63d4 adapted to this data, tokenizer and evaluator (train: starter/base_train.py)
- launcher/launch.py       every ladder run goes through it (measured FLOPs, caps 1e18 / 1.5e19, ledger /var/log/rsi/launcher/runs.jsonl)
- submission_template/     the starter's rule (config_rule.py), a predict.py stub, an allocation.json placeholder
- tools/check_submission.py  check /app/submission (add --probe for the FLOP probes)
- submission/              your deliverables (exact paths: see the instruction)
