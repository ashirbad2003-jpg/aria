"""Kaggle (CPU session, internet on): merge the fine-tuned LoRA into Qwen2.5-7B-Instruct and make a Q4_K_M GGUF
for Ollama on the laptop (journal demo step 2; laptop CPU timing of the fine-tuned Tier B).

Input: the private dataset aria-tierb-kit (adapter, data/ft/ft_meta.json, lab/model_checksums.json).
Steps:
 1. pip pins of the 1 Dec run (transformers 5.18.0, peft 0.21.2, accelerate 1.15.0); torchao removed (peft refuses
    Kaggle's 0.10.0).
 2. download Qwen/Qwen2.5-7B-Instruct, SHA-256 of the 4 shards vs the laptop copy (stop on mismatch).
 3. merge on CPU in bf16 (the base's dtype): PeftModel(...).merge_and_unload(), save safetensors + the adapter's tokenizer.
    Also save the chat-template rendering of 3 prompts (system prompt from ft_meta.json) so the laptop can check that
    its Ollama raw prompt is byte-identical.
 4. llama.cpp (git clone --depth 1, commit logged): convert_hf_to_gguf.py --outtype bf16, then llama-quantize Q4_K_M
    (Paper 3's Ollama qwen2.5:7b-instruct is Q4_K_M).
Output in /kaggle/working: qwen2.5-7b-ft-Q4_K_M.gguf, chat_template_check.json, gguf_summary.json (versions, commit,
sizes, SHA-256, seconds per step).
"""
import glob
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
WORK = Path("/kaggle/working")
TMP = Path("/tmp/gguf")
PIP = ["transformers==5.18.0", "peft==0.21.2", "accelerate==1.15.0"]
OUT_NAME = "qwen2.5-7b-ft-Q4_K_M.gguf"
summary = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "steps_s": {}}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:.0f}s] {m}", flush=True)


def sh(cmd, check=True, cwd=None):
    log("$ " + " ".join(map(str, cmd)))
    r = subprocess.run([str(c) for c in cmd], cwd=cwd)
    if check and r.returncode:
        raise SystemExit(f"FAILED ({r.returncode}): {cmd}")
    return r.returncode


def out(cmd, cwd=None):
    return subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True).stdout.strip()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def resources(tag):
    mem = {l.split(":")[0]: l.split()[1] for l in open("/proc/meminfo") if l.startswith(("MemTotal", "MemAvailable"))}
    d = {p: round(shutil.disk_usage(p).free / 1e9, 1) for p in ("/tmp", "/kaggle/working")}
    log(f"{tag}: RAM total {int(mem['MemTotal']) / 1e6:.1f} GB, available {int(mem['MemAvailable']) / 1e6:.1f} GB; "
        f"disk free GB {d}")


def step(name, t):
    summary["steps_s"][name] = round(time.time() - t, 1)
    log(f"{name} done in {summary['steps_s'][name]} s")


def main():
    adapter = Path(glob.glob("/kaggle/input/**/aria_journal/models_ft/qwen2.5-7b-ft/adapter", recursive=True)[0])
    kit = adapter.parents[2]
    log(f"kit {kit}")
    TMP.mkdir(parents=True, exist_ok=True)
    base, merged = TMP / "base", TMP / "merged"
    resources("start")

    t = time.time()
    sh([sys.executable, "-m", "pip", "install", "-q", *PIP])
    sh([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    import accelerate, peft, torch, transformers  # noqa: E401
    summary["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__,
                           "peft": peft.__version__, "accelerate": accelerate.__version__,
                           "python": sys.version.split()[0]}
    log(f"versions {summary['versions']}")
    step("pip", t)

    t = time.time()
    want = json.loads((kit / "lab" / "model_checksums.json").read_text())["Qwen2.5-7B-Instruct"]
    from huggingface_hub import snapshot_download
    snapshot_download("Qwen/Qwen2.5-7B-Instruct", local_dir=str(base),
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json"])
    bad = {f: h for f, h in want.items() if sha256(base / f) != h}
    if bad:
        raise SystemExit(f"base model differs from the laptop copy: {sorted(bad)}")
    log(f"base model OK: {len(want)} shards match the laptop SHA-256")
    step("download_and_check_base", t)
    resources("after download")

    t = time.time()
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(adapter)
    system = json.loads((kit / "data" / "ft" / "ft_meta.json").read_text(encoding="utf-8"))["system_prompt"]
    samples = ["wake me up at seven am", "what's the weather like in london tomorrow", "play some jazz"]
    (WORK / "chat_template_check.json").write_text(json.dumps({
        "system_prompt_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(),
        "rendered": [{"text": s, "prompt": tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": s}],
            add_generation_prompt=True, tokenize=False)} for s in samples],
        "eos_token": tok.eos_token, "pad_token": tok.pad_token}, indent=1, ensure_ascii=False))
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(merged, safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(merged)
    del model
    shutil.rmtree(base)
    step("merge", t)
    resources("after merge")

    t = time.time()
    lc = TMP / "llama.cpp"
    sh(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", lc])
    summary["llama_cpp_commit"] = out(["git", "rev-parse", "HEAD"], cwd=lc)
    log(f"llama.cpp commit {summary['llama_cpp_commit']}")
    sh([sys.executable, "-m", "pip", "install", "-q", "-e", lc / "gguf-py", "sentencepiece", "protobuf"])
    bf16 = TMP / "ft-bf16.gguf"
    sh([sys.executable, lc / "convert_hf_to_gguf.py", merged, "--outtype", "bf16", "--outfile", bf16])
    shutil.rmtree(merged)
    step("convert_bf16", t)

    t = time.time()
    sh(["cmake", "-S", lc, "-B", lc / "build", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_SERVER=OFF"])
    sh(["cmake", "--build", lc / "build", "--target", "llama-quantize", "-j", "4"])
    step("build_quantize", t)

    t = time.time()
    q = WORK / OUT_NAME
    sh([lc / "build" / "bin" / "llama-quantize", bf16, q, "Q4_K_M"])
    summary["gguf"] = {"file": OUT_NAME, "bytes": q.stat().st_size, "sha256": sha256(q), "quant": "Q4_K_M",
                       "bf16_bytes": bf16.stat().st_size}
    step("quantize", t)

    summary["total_s"] = round(time.time() - T0, 1)
    (WORK / "gguf_summary.json").write_text(json.dumps(summary, indent=1))
    log(f"ALL DONE {json.dumps(summary)}")


if __name__ == "__main__":
    main()
