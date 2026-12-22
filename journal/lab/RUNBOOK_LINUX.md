# Lab runbook for a remote LINUX GPU server (ssh), 6 Oct

## 1. Connect (from the lab PC: PowerShell or cmd; Windows has ssh built in)
```
ssh USERNAME@SERVER_IP
```
On the server, check and send Claude the output:
```
nvidia-smi; df -h ~; python3 --version; curl -sI https://huggingface.co | head -1; which tmux conda
```

## 2. Upload the kit (from the lab PC, in the folder where aria_lab_kit_small.zip is)
```
scp aria_lab_kit_small.zip USERNAME@SERVER_IP:~/
```
On the server:
```
mkdir -p ~/aria_lab && cd ~/aria_lab && unzip -o ~/aria_lab_kit_small.zip && cd aria_journal
```
(No `unzip`? `python3 -c "import zipfile; zipfile.ZipFile('$HOME/aria_lab_kit_small.zip').extractall('.')"` inside ~/aria_lab.)

## 3. Work inside tmux (jobs keep running if ssh drops or you go home)
```
tmux new -s aria          # later: tmux attach -t aria ; new window: Ctrl+b c ; switch: Ctrl+b n ; detach: Ctrl+b d
bash lab/setup_lab.sh
. .venv_lab/bin/activate
```

## 4. Downloads (two tmux windows, start both now)
```
python lab/get_models.py --models-dir ~/aria_lab/models
python lab/get_slurp_audio.py --datasets-dir ~/aria_lab/datasets
```

## 5. Benchmark, fine-tune, inference, ASR (same as RUNBOOK.md steps 4-6, with Linux paths)
```
python scripts/lab_bench.py --models-dir ~/aria_lab/models --skip-asr
python scripts/ft_train.py --model ~/aria_lab/models/Qwen2.5-7B-Instruct --name qwen2.5-7b-ft --batch 16 --grad-accum 2 --max-minutes 90
python scripts/ft_infer.py --base ~/aria_lab/models/Qwen2.5-7B-Instruct --adapter models_ft/qwen2.5-7b-ft/adapter --tag qwen2.5-7b-ft
python scripts/run_asr_gpu.py --model ~/aria_lab/models/faster-whisper-large-v3 --workers 2 --limit 60 --audio-to ~/aria_lab/datasets
python scripts/run_asr_gpu.py --model ~/aria_lab/models/faster-whisper-large-v3 --workers 2 --audio-to ~/aria_lab/datasets
```
(With the 3B: its model path and tag `qwen2.5-3b-ft`. If the server allows jobs to run after you leave, drop
`--max-minutes` and let it train fully in tmux.)

## 6. Bring results home
```
python lab/pack_results.py
```
then from the lab PC: `scp USERNAME@SERVER_IP:~/aria_lab/aria_lab_return_*.zip .` and upload/WhatsApp it.
