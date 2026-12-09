from vllm import LLM, SamplingParams

MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
}


def load_model(name, dtype="float32", max_model_len=2048, tensor_parallel_size=2):
    # Gemma 3 has 256-wide heads, so in float32 the default attention tiles need more
    # than the 64 KB of shared memory a T4 has; FlexAttention with 16x16 tiles fits
    attention = {}
    if dtype == "float32":
        attention = {"backend": "FLEX_ATTENTION", "flex_attn_block_m": 16, "flex_attn_block_n": 16}
    return LLM(
        model=MODELS.get(name, name),
        dtype=dtype,
        max_model_len=max_model_len,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=0.95,
        # float32 activations are large: smaller prefill chunks and batches leave room for the KV cache
        max_num_batched_tokens=2048,
        max_num_seqs=64,
        limit_mm_per_prompt={"image": 0},
        attention_config=attention,
        seed=0,
    )


def generate(llm, conversations, temperature=0.0, max_tokens=1024, n=1):
    params = SamplingParams(temperature=temperature, max_tokens=max_tokens, n=n, seed=0)
    outputs = llm.chat(conversations, params, use_tqdm=True)
    return [[choice.text for choice in output.outputs] for output in outputs]
