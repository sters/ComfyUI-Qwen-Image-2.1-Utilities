import math

import torch
from typing_extensions import override

import comfy.model_management
import comfy.utils
import node_helpers
from comfy_api.latest import ComfyExtension, io

NEGATIVE_MODES = ["zero", "text_only", "with_images"]


def _resize_references(images, resolution):
    # Mirrors core TextEncodeQwenImage21 so outputs stay interchangeable with it.
    refs = []
    for name in sorted(images, key=lambda n: int(n.rsplit("_", 1)[-1])):
        image = images[name]
        if image is None:
            continue
        samples = image[:1].movedim(-1, 1)
        if resolution > 0:
            ratio = samples.shape[3] / samples.shape[2]
            width = round(math.sqrt(resolution * resolution * ratio) / 32) * 32
            height = round(math.sqrt(resolution * resolution / ratio) / 32) * 32
        else:
            width, height = round(samples.shape[3] / 32) * 32, round(samples.shape[2] / 32) * 32
        width, height = max(32, width), max(32, height)
        if (width, height) == (samples.shape[3], samples.shape[2]):
            s = image[:1]
        else:
            s = comfy.utils.common_upscale(samples, width, height, "lanczos", "disabled").movedim(1, -1)
        refs.append((s, width, height))
    return refs


def _zero_out(conditioning):
    out = []
    for t in conditioning:
        d = t[1].copy()
        for key in ("pooled_output", "conditioning_lyrics"):
            if d.get(key, None) is not None:
                d[key] = torch.zeros_like(d[key])
        out.append([torch.zeros_like(t[0]), d])
    return out


class TextEncodeQwenImage21Fast(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TextEncodeQwenImage21Fast",
            display_name="Text Encode Qwen Image 2.1 (Fast Negative)",
            category="model/conditioning/qwen image",
            description=(
                "Same as Text Encode Qwen Image 2.1, but the negative does not have to run the reference images "
                "through the vision-language encoder again. With cfg 1 the negative is never used, so 'zero' "
                "skips its encode entirely."
            ),
            inputs=[
                io.Clip.Input("clip"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.String.Input("negative_prompt", multiline=True, dynamic_prompts=True, default=""),
                io.Combo.Input("negative_mode", options=NEGATIVE_MODES, default="zero",
                               tooltip="zero: no encode, zeroed positive (use with cfg 1). "
                                       "text_only: encode the negative prompt without the reference images (cheap). "
                                       "with_images: same as the core node (encodes the images twice)."),
                io.Vae.Input("vae", optional=True),
                io.Int.Input("resolution", default=1024, min=0, max=4096, step=32,
                             tooltip="Reference images are resized to about resolution x resolution pixels, at multiples of 32, preserving aspect ratio. 0 keeps each reference at its own size, rounded to a multiple of 32."),
                io.Autogrow.Input(
                    "images",
                    template=io.Autogrow.TemplateNames(
                        io.Image.Input("image"),
                        names=[f"image_{i}" for i in range(1, 17)],
                        min=0,
                    ),
                    tooltip="Reference images, seen by the text encoder and spliced into the sequence as VAE latents.",
                ),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Conditioning.Output(display_name="negative"),
                io.Latent.Output(display_name="latent",
                                 tooltip="Empty latent on the first reference image's size."),
            ],
        )

    @classmethod
    def execute(cls, clip, prompt, negative_prompt, negative_mode="zero", vae=None, resolution=1024,
                images: io.Autogrow.Type = None) -> io.NodeOutput:
        refs = _resize_references(images or {}, resolution)
        latent_w = latent_h = resolution or 1024
        if refs:
            latent_w, latent_h = refs[0][1], refs[0][2]

        images_vl = []
        ref_latents = []
        for s, _, _ in refs:
            rgb = s[:, :, :, :3]
            if s.shape[-1] > 3:
                rgb = rgb * s[:, :, :, 3:] + (1.0 - s[:, :, :, 3:])
            images_vl.append(rgb)
            if vae is not None:
                ref_latents.append(vae.encode(s))

        keep_vision = len(ref_latents) == 0
        positive = clip.encode_from_tokens_scheduled(
            clip.tokenize(prompt, images=images_vl, keep_vision=keep_vision, prevent_empty_text=True))

        if negative_mode == "zero":
            negative = _zero_out(positive)
        else:
            neg_images = images_vl if negative_mode == "with_images" else []
            negative = clip.encode_from_tokens_scheduled(
                clip.tokenize(negative_prompt, images=neg_images, keep_vision=keep_vision, prevent_empty_text=True))

        if ref_latents:
            negative = node_helpers.conditioning_set_values(negative, {"reference_latents": ref_latents}, append=True)
            positive = node_helpers.conditioning_set_values(positive, {"reference_latents": ref_latents}, append=True)

        latent = torch.zeros([1, 64, latent_h // 16, latent_w // 16], device=comfy.model_management.intermediate_device())
        return io.NodeOutput(positive, negative, {"samples": latent})


class Qwen21UtilitiesExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [TextEncodeQwenImage21Fast]
