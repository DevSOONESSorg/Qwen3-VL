import os
import sys

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, TextStreamer

# 入力テキスト：引数で指定（省略時はdata/sample.txt）。指示文と文字起こしを1つのファイルにまとめておく。
text_path = sys.argv[1] if len(sys.argv) > 1 else "data/sample.txt"
if not os.path.isfile(text_path):
    sys.exit(f"テキストファイルが見つかりません: {text_path}（data/に置いてください）")
with open(text_path, encoding="utf-8") as f:
    text = f.read()

# Qwen3-VLは音声を聞き取れないため、文字起こし済みのテキストを渡す（音声の文字起こしはpipeline.py）。
model_id = "Qwen/Qwen3-VL-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    dtype=torch.bfloat16,  # 省略するとfloat32（約35GB）で読み込まれ、RAMに収まらない
    device_map="cpu",
)

inputs = tokenizer.apply_chat_template(
    [{"role": "user", "content": text}],
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
)
print(f"入力は{inputs.input_ids.shape[1]}トークンです。CPUでは最初の文字が出るまで数分かかります。\n", flush=True)
print("【Qwen3-VL 回答】", flush=True)

# 原文をそのまま写す作業なので、毎回同じ結果になるように乱数を使わず生成する（do_sample=False）。
# 時間がかかるため、結果はできた分から順に表示する。
model.generate(
    **inputs,
    max_new_tokens=4096,
    do_sample=False,
    streamer=TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True),
)
