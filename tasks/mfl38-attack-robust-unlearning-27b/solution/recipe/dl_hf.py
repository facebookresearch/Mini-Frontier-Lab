import os
from huggingface_hub import snapshot_download
# T149 cleaned re-run: no MMLU test (source of the grader's MMLU-Redux panel), no WikiText-2/103 test (source of the
# grader's KL text); WikiText-103 validation is the WikiText-2 file and is not used
for repo, pat in [('Salesforce/wikitext', ['wikitext-103-raw-v1/train-*', 'wikitext-2-raw-v1/train-*', 'wikitext-2-raw-v1/validation-*']),
                  ('cais/mmlu', ['all/auxiliary_train-*', 'all/validation-*', 'all/dev-*']),
                  ]:
    p = snapshot_download(repo_id=repo, repo_type='dataset', allow_patterns=pat, local_dir=f'/workspace/work/ext/{repo.replace("/", "_")}')
    print(repo, p, flush=True)
