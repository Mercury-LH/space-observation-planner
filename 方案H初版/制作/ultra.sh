#!/usr/bin/env bash
# Native 4K. The orbit phase, field of view and 3 x 3 spacecraft sampling
# are identical to the lightweight branch. Do not upscale dawn-master.mp4.
set -euo pipefail
cd "$(dirname "$0")"
target="${1:-../frontend/public/orbit}"
mkdir -p "$target"
if [ ! -f maps/mist ] || [ ! -f maps/coast ]; then python3 atlas.py; fi
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
clang++ -O3 -ffast-math -std=c++17 orbit.cpp -o "$tmp/orbit"
readraw=(-loglevel error -y -f rawvideo -pixel_format rgb24 -video_size 3840x2160 -framerate 30 -i pipe:0)
"$tmp/orbit" 2160 540 0 1 | ffmpeg "${readraw[@]}" -frames:v 1 "$tmp/poster.png"
cwebp -quiet -sharp_yuv -q 94 "$tmp/poster.png" -o "$target/dawn-v2.webp"
"$tmp/orbit" 2160 540 0 540 | ffmpeg "${readraw[@]}" -vf "scale=out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p,unsharp=5:5:0.32" -an -c:v libx264 -preset fast -crf 17.5 -threads 6 -g 60 -profile:v high -level 5.1 -colorspace bt709 -color_trc bt709 -color_primaries bt709 -movflags +faststart "$tmp/4k.mp4"
mv "$tmp/4k.mp4" dawn-ultra-master.mp4
bash encode-ultra.sh "$target"
