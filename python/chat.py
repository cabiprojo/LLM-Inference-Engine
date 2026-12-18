"""
Demo for the C++ engine: tokenizes a text prompt with GPT-2's tokenizer,
runs the C++ generate binary, and decodes the result back to text.

Tokenizing happens here in Python. The C++ side only sees token ids.

Usage:
    python3 chat.py "Once upon a time" --num-new 20
    python3 chat.py "Once upon a time" --num-new 20 --temperature 0.8   # varies each run (default)
    python3 chat.py "Once upon a time" --num-new 20 --temperature 0     # deterministic
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

# the tokenizer files are already cached from dump_reference.py, so skip the
# network check (it slowed startup)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# this venv has no torch, since only the tokenizer is used, so hide transformers' notice about it
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from transformers import GPT2Tokenizer

BUILD_DIR = Path(__file__).resolve().parent.parent / "build"
GENERATE_BIN = BUILD_DIR / "generate"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", help="text prompt to continue")
    parser.add_argument("--num-new", type=int, default=20, help="number of new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8,
                         help="0 = deterministic greedy (matches PyTorch exactly every time); "
                              "> 0 = random sampling, varies each run, higher = more random")
    args = parser.parse_args()

    if not GENERATE_BIN.exists():
        print(f"'generate' binary not found at {GENERATE_BIN} -- build the project first", file=sys.stderr)
        sys.exit(1)

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    prompt_ids = tokenizer.encode(args.prompt)

    cmd = [str(GENERATE_BIN), str(args.num_new), str(args.temperature)] + [str(i) for i in prompt_ids]
    result = subprocess.run(cmd, cwd=BUILD_DIR, capture_output=True, text=True)
    if result.returncode != 0:
        print("generate binary failed:", result.stderr, file=sys.stderr)
        sys.exit(1)

    output_ids = [int(x) for x in result.stdout.split()]
    text = tokenizer.decode(output_ids)
    print(text)


if __name__ == "__main__":
    main()
