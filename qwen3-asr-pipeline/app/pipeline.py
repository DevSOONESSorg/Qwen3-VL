import gc
import os
import sys

import torch
from qwen_asr import Qwen3ASRModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# 入力音声：引数で指定（省略時は data/sample.wav）。URL も可。
audio_path = sys.argv[1] if len(sys.argv) > 1 else "data/sample.wav"
if not audio_path.startswith(("http://", "https://")) and not os.path.isfile(audio_path):
    sys.exit(f"音声ファイルが見つかりません: {audio_path}（data/ に置いてください）")

# --- ステップ1：Qwen3-ASR で文字起こし ---
asr_model = Qwen3ASRModel.from_pretrained(
    "Qwen/Qwen3-ASR-1.7B",
    dtype=torch.bfloat16,
    device_map="cpu",
    max_new_tokens=2048,  # 既定 512 では約3分を超える日本語音声の文字起こしが途中で切れるため
)
asr_results = asr_model.transcribe(audio=audio_path, language="Japanese")
transcribed_text = asr_results[0].text
print(f"【文字起こし】\n{transcribed_text}\n")

# （メモリ節約のため、不要になったASRモデルを解放する場合）
del asr_model
gc.collect()  # RAM を確実に解放してから Qwen3-8B（bf16 で約16GB）を読み込む

# --- ステップ2：Qwen3-8B で推論・要約 ---
model_id = "Qwen/Qwen3-8B"

# CPU では bitsandbytes の 4bit 量子化が bf16 より約10倍遅い（実測）ため、量子化せず bf16 で読み込む。
# dtype を省略すると float32（約33GB）になり RAM に収まらないので必ず指定する。
tokenizer = AutoTokenizer.from_pretrained(model_id)
llm_model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    device_map="cpu",
)

messages = [
    {"role": "system", "content": "入力されたテキストを要約してください。"},
    {"role": "user", "content": transcribed_text},
]

# Qwen3のチャットテンプレートを適用（思考プロセスを省く場合は enable_thinking=False）
prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)

inputs = tokenizer([prompt], return_tensors="pt").to(llm_model.device)
outputs = llm_model.generate(**inputs, max_new_tokens=512)
response_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

print(f"【Qwen3-8B 回答】\n{response_text}")
