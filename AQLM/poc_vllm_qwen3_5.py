import argparse


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/data/yuhui/soft/AQLM/hf_poc_output")
    parser.add_argument("--prompt", default="Hello, explain quantization briefly.")
    parser.add_argument("--max-tokens", type=int, default=4)
    parser.add_argument("--max-model-len", type=int, default=128)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--multimodal", action="store_true")
    return parser.parse_args()


def main():
    from vllm import LLM, SamplingParams

    args = parse_args()
    llm = LLM(
        model=args.model,
        dtype="float16",
        enforce_eager=True,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        language_model_only=not args.multimodal,
        trust_remote_code=True,
    )
    outputs = llm.generate([args.prompt], SamplingParams(max_tokens=args.max_tokens, temperature=0))
    text = outputs[0].outputs[0].text
    print(f"Generated text: {text!r}")
    assert text is not None
    print("vLLM AQLM generation passed")


if __name__ == "__main__":
    main()
