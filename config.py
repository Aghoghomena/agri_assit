import os
import yaml
from lms import get_model

_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")


def load_config(path: str = _CONFIG_PATH) -> dict:
    # Reads config.yaml and returns a plain dict.
    # All other modules import `cfg` from here rather than parsing YAML themselves.
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Module-level singleton — imported as: from config import cfg
cfg = load_config()


# llm = get_model("qwen-32b")
llm = get_model("deepseek")
