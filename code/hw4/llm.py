from vllm import LLM, SamplingParams
from vllm.v1.attention.backends import flex_attention

MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
}

_kernel_options = flex_attention.get_kernel_options


def _single_stage_kernel_options(*args, **kwargs):
    # Gemma 3 has 256-wide heads: in float32 a pipelined attention kernel needs
    # more than the 64 KB of shared memory a T4 has, a single stage fits
    options = _kernel_options(*args, **kwargs)
    options["num_stages"] = 1
    return options


def load_model(name, dtype="float32", max_model_len=2048, tensor_parallel_size=2):
    backend = None
    if dtype == "float32":
        flex_attention.get_kernel_options = _single_stage_kernel_options
        backend = "FLEX_ATTENTION"
    return LLM(
        model=MODELS.get(name, name),
        dtype=dtype,
        max_model_len=max_model_len,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=0.9,
        limit_mm_per_prompt={"image": 0},
        attention_config={"backend": backend},
        seed=0,
    )


def generate(llm, conversations, temperature=0.0, max_tokens=1024, n=1):
    params = SamplingParams(temperature=temperature, max_tokens=max_tokens, n=n, seed=0)
    outputs = llm.chat(conversations, params, use_tqdm=True)
    return [[choice.text for choice in output.outputs] for output in outputs]
