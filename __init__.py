from .qwen21_nodes import Qwen21UtilitiesExtension


async def comfy_entrypoint() -> Qwen21UtilitiesExtension:
    return Qwen21UtilitiesExtension()
