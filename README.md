# ComfyUI-Qwen-Image-2.1-Utilities

Utility nodes for Qwen-Image 2.1 in ComfyUI.

## Text Encode Qwen Image 2.1 (Fast Negative)

`TextEncodeQwenImage21Fast` is a drop-in replacement for the core `TextEncodeQwenImage21` node.

The core node encodes the negative prompt **together with all reference images** through the
vision-language text encoder, so every run pays for the VL encode twice. With turbo / distilled
setups that sample at `cfg = 1`, the negative is never used, so that second encode is wasted time
(roughly half of the text-encode time).

`negative_mode` controls how the negative is built:

| mode | cost | use when |
|---|---|---|
| `zero` (default) | none | `cfg = 1` — the negative is ignored by the sampler anyway |
| `text_only` | small | `cfg > 1` and you want a real negative prompt without re-encoding the images |
| `with_images` | same as core node | identical behavior to the core node |

All modes attach the reference latents to both outputs, and the reference resizing / `latent`
output are the same as the core node.

## Install

```
cd ComfyUI/custom_nodes
git clone https://github.com/sters/ComfyUI-Qwen-Image-2.1-Utilities
```

Requires a ComfyUI version that ships `TextEncodeQwenImage21`.

## License

GPL-3.0 (contains logic adapted from ComfyUI's `comfy_extras/nodes_qwen.py`).
