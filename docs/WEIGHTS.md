# Weights: where each file comes from

Everything `models.json` loads besides the LLM GGUFs / packs, with its source, size, licence and the reason for the
choice. Paths are under `~/lcpp/models/`. Download with
`curl -L -o FILE https://huggingface.co/<repo>/resolve/main/<path>` (gated repos: add
`-H "Authorization: Bearer $(cat ~/lcpp/hf.token)"`).

## Vision towers (picture input, `--vision`)

| File | Source | Size | Notes |
| --- | --- | --- | --- |
| `Inkling-2-Mini/Inkling-2-Mini-Vision.strata` | `strata-engine/Inkling-2-Mini-Strata` | 0.64 GB | Lossless BF16 (422 tensors). Pairs with the SQ packs (`-v2` pairs with SQv2). SHA-256 `6589eff4...` matches the repo's SHA256SUMS. |
| `Qwen3.8-27B/mmproj-Qwen3.8-27B-BF16.gguf` | `unsloth/Qwen3.8-27B-GGUF` `mmproj-BF16.gguf` | 0.93 GB | Used by both Qwen files: Huihui's `mmproj-model-bf16.gguf` has identical tensors (all 334 compared), only metadata differs. |
| `Muse-Glimmer-1.5-30B/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` | `unsloth/Muse-Glimmer-1.5-30B-GGUF` | 2.37 GB | 44-layer MetaClip2 / Pixtral-style ViT (`patch=16`, `2x2` merge -> 6656, up to 1024 tokens). Streamed layer-by-layer from mmapped GGUF (~12 MB permanent host RAM, 0 VRAM idle). Pairs with `Muse-Glimmer-1.5-30B-NVFP4.gguf` (16.5 GiB) and `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` (2.54 GiB) from the same repo. |
| `Qwen3.5-9B/Qwen3.5-9B-UD-Q4_K_XL.gguf` + `mmproj-Qwen3.5-9B-F16.gguf` | `unsloth/Qwen3.5-9B-GGUF` (`Qwen3.5-9B-UD-Q4_K_XL.gguf`, `mmproj-F16.gguf`) | 5.97 + 0.92 GB | Co-resident ComfyUI VLM reviewer (`qwen3.5-9b-vlm` / `qwen3.5-9b-vlm-fast`) on `CUDA1` via `llama-server` (`-c 8192 -ctk q8_0 -ctv q8_0 --image-max-tokens 1024 --reasoning-budget 384`, 6.6–7.4 GiB VRAM, ~60 t/s). FP16 mmproj chosen over BF16 for native Pascal `sm_60` `half2` math. |

## Images (`sd-server`, stable-diffusion.cpp `f93d45b`)

| Model | Files (source) | Size | Measured (1024x1024) |
| --- | --- | --- | --- |
| `minimax-h3-image` (default) | `minimax_h3_image_pruned-UD-Q4_K_XL.gguf` (`unsloth/MiniMax-H3-Image-GGUF`), `minimax_h3_image_vae_fp16.safetensors` (`Comfy-Org/MiniMax-H3-Image` `vae/`), text encoder shared with `minimax-h3` below | 13.6 + 1.2 GB | 42 s, 6 steps, preset sigmas |
| `krea-2-turbo` | `TURBO/Krea-2-Turbo-Q8_0.gguf` (`realrebelai/KREA-2_GGUFs`), `Qwen3VL-4B-Instruct-Q8_0.gguf` (`Qwen/Qwen3-VL-4B-Instruct-GGUF`), `wan_2.1_vae.safetensors` (`Comfy-Org/Wan_2.1_ComfyUI_repackaged` `split_files/vae/`) | 18.2 GB | 113 s, 8 steps |
| `z-image-turbo` | `z_image_turbo-Q8_0.gguf` (`leejet/Z-Image-Turbo-GGUF`), `Qwen3-4B-Instruct-2507-Q8_0.gguf` (`unsloth/Qwen3-4B-Instruct-2507-GGUF`), `ae.safetensors` (`Comfy-Org/z_image_turbo` `split_files/vae/`) | 11.2 GB | 57 s, 8 steps |
| `qwen-image-2.1-turbo` | `qwen-image-2.1-turbo-Q8_0.gguf` (`unsloth/Qwen-Image-2.1-Turbo-GGUF`), `Qwen3VL-8B-Instruct-Q8_0.gguf` (`Qwen/Qwen3-VL-8B-Instruct-GGUF`), `qwen_image_2.1_vae_bf16.safetensors` (`Comfy-Org/Qwen-Image-2.1` `vae/`) | 17.0 GB | 70 s, 8 steps (Qwen Research License) |

MiniMax-H3-Image's int8 / w4a8 safetensors need int8 dot products the P100 (sm_60) lacks; the GGUF is the way in.
Splitting one denoiser over both GPUs (`diffusion=cuda0&cuda1`) is a layer pipeline, not faster (Z-Image 52 s vs 53 s).

## Video (`sd-server`)

| Model | Files (source) | Size | Measured (864x480, with soundtrack) |
| --- | --- | --- | --- |
| `ltx-2.5` (default) | `distilled/ltx-2.5-22b-distilled-transformer-Q4_K_M.gguf` (`vantagewithai/LTX-2.5-GGUF`, ungated mirror); from the **gated** `Lightricks/LTX-2.5` (licence accepted on Hugging Face, read token in `~/lcpp/hf.token`): `vae/ltx-2.5-video-vae-conv-bf16.safetensors` (the conv VAE; the default one is a diffusion decoder sd.cpp lacks), `vae/ltx-2.5-audio-vae-bf16.safetensors`, `text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` | 15.7 + 1.8 + 26.3 GB | 49 frames (2 s) in 175 s |
| `minimax-h3` | `fl2va_gguf/minimax_h3_fl2va_hyperflow_flash_14b-Q6_K.gguf` (11.5 GB, standalone) & `minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf` (9.05 GB, co-resident `minimax-h3-comfy` 2× P100 TP) (`VideoRebirthAI/hyperflow-h3-flash`), `qwen3vl_32b_minimax_h3-Q2_K_M.gguf` (`leejet/MiniMax-H3-GGUF`), `vae/minimax_h3_video_vae_fp16.safetensors` and `vae/minimax_h3_audio_vae_fp32.safetensors` (`Comfy-Org/MiniMax-H3`) | 39.6 GB (incl. both DiT quants) | 22 f warm in 48.1 s (`Q6_K` standalone, resident TE); 73 f (3 s) in 214.1 s (`Q4_K_M` TP co-resident w/ VLM) |
| `wan2.2-ti2v-5b` | `Wan2.2-TI2V-5B-Q8_0.gguf` (`QuantStack/Wan2.2-TI2V-5B-GGUF`), `umt5-xxl-encoder-Q8_0.gguf` (`city96/umt5-xxl-encoder-gguf`), `wan2.2_vae.safetensors` (`Comfy-Org/Wan_2.2_ComfyUI_Repackaged` `split_files/vae/`) | 12.9 GB | 33 frames (2 s, silent) in 290 s |

The LTX-2.5 text encoder is converted once, on the CPU (90 s):

```sh
cd ~/lcpp/models/media/ltx25
~/lcpp/sd.cpp/build/bin/sd-cli -M convert -m gemma4-12b-with-proj-ltx-2.5-bf16.safetensors --type q8_0 \
  -o gemma4-12b-with-proj-ltx-2.5-Q8_0.gguf
```

It must be Q8_0. A Q4_K conversion (9.1 GB) loads without a warning but loses the prompt: every clip became a
generic person talking to the camera, with the encoder on the GPU or on the CPU in fp32 alike. LTX-2.5 distilled
uses Lightricks' fixed schedule `DISTILLED_SIGMA_VALUES = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725,
0.421875, 0.0]` (from `ltx_pipelines`), 8 steps, CFG 1, frames 8k + 1.

MiniMax-H3 notes: the HyperFlow Flash checkpoint is a 6-step distillation (`--sigmas hyperflow-h3-flash-6`). Above
about 512x288 it overflows fp16 (black frames, full-scale noise for audio) unless started with
`--linear-scale 0.0078125 --attn-scale 0.0078125`. The undistilled pruned FL2VA model (`leejet/MiniMax-H3-GGUF`
`minimax_h3_fl2va_pruned-Q4_K_M.gguf`) overflowed too and needs 20 steps (19 min a clip); it was deleted. Frames are
5 + 17k at 24 fps.

Video output is MP4 (H.264 + AAC) through the system `ffmpeg` (Debian package; sd-server finds it on `PATH`); the
daemon remuxes it to `+faststart`. MJPEG AVI showed black in QuickTime, browsers and phones; WebM from sd.cpp's own
encoder is silent.

## Speech

| Model | Files (source) | Engine | Measured |
| --- | --- | --- | --- |
| `qwen3-asr-0.6b` (CPU, resident) | `Qwen3-ASR-0.6B-Q8_0.gguf` + `mmproj-Qwen3-ASR-0.6B-Q8_0.gguf` (`ggml-org/Qwen3-ASR-0.6B-GGUF`) | llama.cpp-p100 `llama-server` (`bbad6fcfb`), `CUDA_VISIBLE_DEVICES=` | 4 s voice note < 1 s; a 140 KB MP3 in 5.7 s |
| `qwen3-asr-1.7b` (GPU) | `ggml-org/Qwen3-ASR-1.7B-GGUF` (Q8_0 + mmproj Q8_0) | same, `-ngl 99` | |
| `pocket-tts` (CPU, resident) | `pocket-tts-english_2026-09-Q8_0.gguf` + `-voices.gguf` (`Serveurperso/pocket-tts-GGUF`) | pockettts.cpp `tts-server` (`b68620a`, CPU build) | ~4x real time, 27 voices |
| `qwen3-tts` (GPU) | `qwen-talker-1.7b-customvoice-Q8_0.gguf` + `qwen-tokenizer-12hz-Q8_0.gguf` (`Serveurperso/Qwen3-TTS-GGUF`) | qwentts.cpp `tts-server` (`2edb35f`, CUDA sm_60) | ~2x real time; speakers serena, vivian, uncle_fu, ryan, aiden, ono_anna, sohee, eric, dylan |
| `qwen3-tts-clone` (GPU) | `qwen-talker-1.7b-base-Q8_0.gguf` + the same tokenizer | same | voices registered with `POST /v1/audio/voices` |

The ggml-org TTS GGUFs (for llama.cpp's own `llama-tts`) are a different format from the Serveurperso ones (for
pockettts.cpp / qwentts.cpp, which bring OpenAI-compatible servers). Kokoro is not supported by llama.cpp-p100.
`llama-server` transcription answers JSON only; the daemon makes `text` / `verbose_json` / `srt` / `vtt`.

## Embeddings

| Model | Files (source) | Engine | Measured |
| --- | --- | --- | --- |
| `qwen3-vl-embedding-2b` (CPU, resident) | `media/embed/Qwen3-VL-Embedding-2B-Q8_0.gguf` (1.8 GB) + `mmproj-Qwen3-VL-Embedding-2B-F16.gguf` (0.8 GB), converted here from `Qwen/Qwen3-VL-Embedding-2B` at `9f2f7e7` (Apache-2.0; `model.safetensors` SHA-256 `c73fa9ca...` matches the repo's LFS id) with llama.cpp-p100's `convert_hf_to_gguf.py` (`bbad6fcfb`, `--outtype q8_0`; `--mmproj --outtype f16`) | llama.cpp-p100 `llama-server --embeddings --pooling last`, `CUDA_VISIBLE_DEVICES=` | ~100 tokens/s (6 cores), 0.25 s a short text, 4 s an image (512x384); vs. the transformers reference (bf16): cosine 0.997-0.999 on text, 0.996 on images |

Qwen3-VL-Embedding (January 2026) is the newest open-weight Qwen embedder; the newer `qwen3.7-text-embedding` is
API-only. Its tokenizer appends `<|endoftext|>` and the model pools that last token; the converter keeps this as
`add_eos_token`, which llama-server honours for text and image prompts alike.

## Disk

About 160 GB under `media/` (2026-12-03), including the 26 GB LTX-2.5 BF16 encoder kept for re-conversion.
