#!/bin/bash
# Train all Werewolf corrector variants x seeds on dev600 (1 thread each).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p ../logs
export OMP_NUM_THREADS=1
for v in full_retrained v1_no_language v2_ungated v3_shared_gate v4_early_fusion_30ep v4_early_fusion_21ep; do
  for s in 42 43 44; do echo "$v $s"; done
done | xargs -P 9 -n 2 sh -c "${PYTHON:-python} variants.py train --variant \$0 --seed \$1 > ../logs/train_\$0_\$1.log 2>&1"
echo ALL_DONE
