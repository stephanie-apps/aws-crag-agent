from functools import lru_cache
from typing import Any

import yaml
from jinja2 import Template

from app.core.config import settings
from app.features.agent.v1.prompts.schemas import PromptTemplateSchema


@lru_cache(maxsize=16)
def _get_compiled_prompt_config(
    prompt_name: str, version: str = "v1_0_0"
) -> tuple[PromptTemplateSchema, Template, Template]:
    """Loads and caches prompt Jinja2 template."""
    file_path = settings.prompts_dir / f"{prompt_name}.yaml"
    with open(file_path, "r", encoding="utf-8") as f:
        raw_data = yaml.safe_load(f)

    # Validate YAML contents with Pydantic
    validated_config = PromptTemplateSchema(**raw_data)

    # Compile text blocks using Jinja2 text rendering
    system_tmpl = Template(validated_config.system_prompt)
    user_tmpl = Template(validated_config.user_prompt)

    return validated_config, system_tmpl, user_tmpl


def get_prompt_content(
    prompt_name: str, variables: dict[str, Any], version: str = "v1_0_0"
) -> PromptTemplateSchema:
    validated_config, system_tmpl, user_tmpl = _get_compiled_prompt_config(
        prompt_name, version
    )
    return validated_config.model_copy(
        update={
            "system_prompt": system_tmpl.render(**variables),
            "user_prompt": user_tmpl.render(**variables),
        }
    )
