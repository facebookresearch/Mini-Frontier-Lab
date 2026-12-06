from live import *
from cohort import cohort
t=R/'cohorts'
if __name__=='__main__':
 import concurrent.futures as F
 names=['phi-move-parallel-copy-scheduling','xdr-record-marking-fragment-stream','prune-autotools-libtool-la-deps','terminfo-stack-evaluator-scheduling','canonical-huffman-table-rebuild-schedule','road-closure-turn-cost-shortcut-invalidation']
 with F.ThreadPoolExecutor(3) as ex:
  ex.submit(cohort,['engraving-register-sort-strength','trace-label-rule-status'],2,'native-icu-pair',R/'admitted')
  ex.submit(cohort,[s for s in names if (R/'cardpool'/s).is_dir()],1,'ledger-spec-repair',R/'cardpool')
  for i in range(48):
   if (R/'sedfastpool/heredoc-quote-rewind').is_dir():ex.submit(cohort,['heredoc-quote-rewind'],2,'sed-semantic-repair',R/'sedfastpool');break
   time.sleep(3)
