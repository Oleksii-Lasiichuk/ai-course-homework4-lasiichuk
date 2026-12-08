from huggingface_hub import login


def hf_login(secret_name="HF_TOKEN"):
    from kaggle_secrets import UserSecretsClient

    try:
        token = UserSecretsClient().get_secret(secret_name)
    except Exception:
        print(f"Kaggle secret {secret_name} is not attached, gated models (Gemma) will not load")
        return
    login(token)
