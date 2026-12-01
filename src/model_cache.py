from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError


def cached_model_file(repo: str, filename: str, revision: str) -> str:
    try:
        return hf_hub_download(repo, filename, revision=revision, token=False, local_files_only=True)
    except LocalEntryNotFoundError:
        return hf_hub_download(repo, filename, revision=revision, token=False)
