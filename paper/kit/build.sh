#!/bin/zsh
# Build the paper's code release, the Kaggle dataset jarski/gemma-4-agent-measurement-kit (README.md here), and its
# companion notebook jarski/gemma-4-agent-measurement-kit-reproduce (make_notebook.py), outside Dropbox:
#   zsh paper/kit/build.sh            # writes ~/gemma4-work/kaggle/g4agent-paper-kit and ...-reproduce
#   kaggle datasets create -p ~/gemma4-work/kaggle/g4agent-paper-kit        # private; later: datasets version
#   kaggle kernels push -p ~/gemma4-work/kaggle/gemma-4-agent-measurement-kit-reproduce
# Contents: tools/*.py, env/ without the files about the competition's public tasks (pins.json left empty), the
# dev-set selection and valid list, vLLM 0.19.1's gemma4 tool parser (from the wheel), and seven GPU dev runs
# (timing, traces, model-call logs). Scan the staged runs for personal data before uploading.
set -e
REPO=${0:A:h:h:h}
R=~/gemma4-work/results
K=~/gemma4-work/kaggle/g4agent-paper-kit
NB=~/gemma4-work/kaggle/gemma-4-agent-measurement-kit-reproduce
ST=$(mktemp -d)/kitstage
WHL=~/gemma4-work/tmp/vllm_whl/vllm-0.19.1-cp38-abi3-manylinux_2_31_x86_64.whl
[ -e $K ] && { echo "$K exists; move it away first"; exit 1; }
mkdir -p $K $ST/env $ST/runs
cp $REPO/tools/*.py $K/
cp $REPO/paper/kit/README.md $REPO/paper/kit/dataset-metadata.json $K/
cp ~/gemma4-work/venv/lib/python3.12/site-packages/google_adk-1.36.1.dist-info/licenses/LICENSE $K/LICENSE   # Apache-2.0 text
unzip -p $WHL vllm/tool_parsers/gemma4_tool_parser.py > $K/vllm_0.19.1_gemma4_tool_parser.py
cp ~/gemma4-work/kaggle/g4agent-devset-src/rebench_selected.jsonl $K/devset_rebench_selected.jsonl
cp $REPO/env/devset_valid.txt $K/devset_valid.txt
for f in $REPO/env/*; do case ${f:t} in pins.json|excluded.txt|panel12.txt|ab60_public.txt) ;; *) cp $f $ST/env/ ;; esac; done
echo '{}' > $ST/env/pins.json
for p in tb7r:tb7r/tb7r tb1024:tb1024/tb1024 v6dev:v6dev/v6 v4dev:v4dev/v4 tb512:tb512/tb512 v5dev:v5dev/v5 v6efdev:v6efdev/v6ef; do
  n=${p%%:*}; src=$R/${p#*:}
  for sh in $src/shard_*; do d=$ST/runs/$n/${sh:t}; mkdir -p $d; cp $sh/timing.jsonl $d/; cp -R $sh/traces $sh/llm $d/; done
done
(cd $ST && COPYFILE_DISABLE=1 tar --no-mac-metadata --exclude .DS_Store -czf $K/env.tgz.bin env \
        && COPYFILE_DISABLE=1 tar --no-mac-metadata --exclude .DS_Store -czf $K/runs.tgz.bin runs)
python3 $REPO/paper/kit/make_notebook.py $NB
echo "staged runs in $ST/runs (scan them); wrote $K and $NB"
