# Author: nandapermana
"""The AI models: where they come from, where ComfyUI expects them, and how big they are."""
import os
import urllib.error
import urllib.request

from .config import COMFY

HF = "https://huggingface.co/"
QWEN, PIXAL, D3D, TEX = "Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/", "Comfy-Org/Pixal3D/resolve/main/", "Comfy-Org/Direct3D-v3/resolve/main/", "Comfy-Org/UltraTex/resolve/main/"
MODELS = [   # (place inside ComfyUI/models, address, bytes)
    ("unet/Qwen-Image-Edit-2509-Q4_K_M.gguf", "QuantStack/Qwen-Image-Edit-2509-GGUF/resolve/main/Qwen-Image-Edit-2509-Q4_K_M.gguf", 13065746976),
    ("loras/Qwen-Image-Edit-2509-Lightning-8steps-V1.0-bf16.safetensors", "lightx2v/Qwen-Image-Lightning/resolve/main/Qwen-Image-Edit-2509/Qwen-Image-Edit-2509-Lightning-8steps-V1.0-bf16.safetensors", 849608296),
    ("text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", QWEN + "text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", 9384670680),
    ("vae/qwen_image_vae.safetensors", QWEN + "vae/qwen_image_vae.safetensors", 253806246),
    ("text_encoders/qwen3vl_8b_nvfp4.safetensors", "Comfy-Org/Qwen3-VL/resolve/main/text_encoders/qwen3vl_8b_nvfp4.safetensors", 6305221764),
    ("checkpoints/sam3.1_multiplex_fp16.safetensors", "Comfy-Org/sam3.1/resolve/main/checkpoints/sam3.1_multiplex_fp16.safetensors", 1745546848),
    ("background_removal/birefnet.safetensors", "Comfy-Org/BiRefNet/resolve/main/background_removal/birefnet.safetensors", 444473596),
    ("geometry_estimation/moge_2_vitl_normal_fp16.safetensors", "Comfy-Org/MoGe/resolve/main/geometry_estimation/moge_2_vitl_normal_fp16.safetensors", 661859924),
    ("diffusion_models/pixal3d_int8_convrot.safetensors", PIXAL + "diffusion_models/pixal3d_int8_convrot.safetensors", 5584555824),
    ("clip_vision/dino_v3_L_naf_fp32.safetensors", PIXAL + "clip_vision/dino_v3_L_naf_fp32.safetensors", 1215214176),
    ("vae/trellis_2_shape_vae_bf16.safetensors", PIXAL + "vae/trellis_2_shape_vae_bf16.safetensors", 1095844024),
    ("vae/trellis_2_texture_vae_bf16.safetensors", PIXAL + "vae/trellis_2_texture_vae_bf16.safetensors", 948461364),
    ("diffusion_models/direct3d_v3_1.1_512_int8_convrot.safetensors", D3D + "diffusion_models/direct3d_v3_1.1_512_int8_convrot.safetensors", 1581910690),
    ("diffusion_models/direct3d_v3_1.1_1024_int8_convrot.safetensors", D3D + "diffusion_models/direct3d_v3_1.1_1024_int8_convrot.safetensors", 1581910690),
    ("clip_vision/dino_v3_vit_h_bf16.safetensors", D3D + "clip_vision/dino_v3_vit_h_bf16.safetensors", 1681247696),
    ("diffusion_models/flux-2-klein-base-9b_int8_convrot.safetensors", TEX + "diffusion_models/flux-2-klein-base-9b_int8_convrot.safetensors", 9439884541),
    ("embeddings/flux-2-klein-9b_empty_prompt.safetensors", TEX + "embeddings/flux-2-klein-9b_empty_prompt.safetensors", 25170136),
    ("loras/flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors", TEX + "loras/flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors", 1955413970),
    ("loras/ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors", TEX + "loras/ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors", 478172752),
    ("vae/ultratex_flux2_vae_fp32.safetensors", TEX + "vae/ultratex_flux2_vae_fp32.safetensors", 336211292),
]


def missing():
    """The models that are absent or incomplete."""
    return [m for m in MODELS if not (f := COMFY / "models" / m[0]).exists() or f.stat().st_size != m[2]]


def download(place, address, size, tell=print):
    """Downloads one model. An interrupted download goes on where it stopped."""
    file = COMFY / "models" / place; part = file.with_name(file.name + ".part"); file.parent.mkdir(parents=True, exist_ok=True)
    if file.exists(): raise RuntimeError(f"{file} exists but has another size than expected. Move it away to download it again.")
    have = part.stat().st_size if part.exists() else 0
    if have > size: part.unlink(); have = 0
    if have < size:
        head = {"User-Agent": "unflat3d"} | ({"Range": f"bytes={have}-"} if have else {})
        try: answer = urllib.request.urlopen(urllib.request.Request(HF + address, headers=head), timeout=60)
        except urllib.error.HTTPError as e: raise RuntimeError(f"{HF + address}: HTTP {e.code}") from None
        with answer, open(part, "ab" if answer.status == 206 else "wb") as f:
            have, last = f.tell(), -1
            while block := answer.read(2 ** 22):
                f.write(block); have += len(block); now = have * 100 // size
                if now // 5 != last // 5: tell(f"  {now:3d}%  {file.name}"); last = now
    if part.stat().st_size != size: raise RuntimeError(f"{file.name} is incomplete. Run the same command again to continue.")
    os.replace(part, file)
