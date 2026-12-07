from vllm import LLM, SamplingParams

MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
}


def load_model(name, dtype="float16", max_model_len=2048, tensor_parallel_size=1):
    return LLM(
        model=MODELS.get(name, name),
        dtype=dtype,
        max_model_len=max_model_len,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=0.9,
        limit_mm_per_prompt={"image": 0},
        seed=0,
    )


def generate(llm, conversations, temperature=0.0, max_tokens=1024, n=1):
    params = SamplingParams(temperature=temperature, max_tokens=max_tokens, n=n, seed=0)
    outputs = llm.chat(conversations, params, use_tqdm=True)
    return [[choice.text for choice in output.outputs] for output in outputs]
