import argparse
import sys

from echomind.generate import load_model_for_generation, sample


BANNER = """
============================================================
 EchoMind interactive generator
 Trained on WikiText-2 (10MB English) for 10 minutes.
 This is a next-token language model, NOT a chatbot.
 Give it an English sentence-start; it will continue.
 Type /quit to exit, /help for tips.
============================================================
"""

HELP = """
Tips:
  - Use English. The tokenizer was trained on English Wikipedia only.
  - Start with a Wikipedia-style fragment, e.g.
        The Roman Empire was founded in
        Albert Einstein developed the theory of
        Mount Everest is located in
  - Commands:
        /temp 0.7        set temperature (default 0.9)
        /len 80          set tokens to generate (default 100)
        /topk 40         set top-k (default 40)
        /topp 0.95       set top-p (default 0.95)
        /params          show current sampling params
        /quit            exit
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="./runs/full/best_model.pt")
    args = p.parse_args()

    print(BANNER)
    print(f"loading checkpoint from {args.ckpt} ...")
    model, tokenizer, cfg, device = load_model_for_generation(args.ckpt)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"loaded: {n_params/1e6:.2f}M params on {device}")

    params = {"temperature": 0.9, "max_new_tokens": 100, "top_k": 40, "top_p": 0.95}

    while True:
        try:
            prompt = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt:
            continue
        if prompt.startswith("/"):
            cmd = prompt[1:].split()
            if not cmd:
                continue
            head = cmd[0].lower()
            if head in ("quit", "exit"):
                break
            if head == "help":
                print(HELP)
                continue
            if head == "params":
                print(params)
                continue
            if head in ("temp", "temperature") and len(cmd) > 1:
                params["temperature"] = float(cmd[1])
                print(params)
                continue
            if head == "len" and len(cmd) > 1:
                params["max_new_tokens"] = int(cmd[1])
                print(params)
                continue
            if head == "topk" and len(cmd) > 1:
                params["top_k"] = int(cmd[1])
                print(params)
                continue
            if head == "topp" and len(cmd) > 1:
                params["top_p"] = float(cmd[1])
                print(params)
                continue
            print(f"unknown command: {prompt}")
            continue

        completion = sample(model, tokenizer, prompt, device=device, **params)
        print(prompt + completion)


if __name__ == "__main__":
    main()
