#!/usr/bin/env bash
# Generate a master, web encodes and the matching first frame.
set -euo pipefail
cd "$(dirname "$0")"
target="${1:-../frontend/public/orbit}"
mkdir -p "$target"
if [ ! -f maps/mist ] || [ ! -f maps/coast ]; then python3 atlas.py; fi
clang++ -O3 -ffast-math -std=c++17 orbit.cpp -o orbit
./orbit 1440 540 0 540 | ffmpeg -y -loglevel warning -f rawvideo -pixel_format rgb24 -video_size 2560x1440 -framerate 30 -i pipe:0 \
  -vf "scale=out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p" -an -c:v libx264 -preset fast -crf 15 -threads 6 -g 90 -colorspace bt709 -color_trc bt709 -color_primaries bt709 -movflags +faststart dawn-master.mp4
ffmpeg -loglevel error -y -i dawn-master.mp4 -frames:v 1 -q:v 2 -pix_fmt yuvj444p "poster.jpg"
cwebp -quiet -q 91 poster.jpg -o "$target/dawn-v1.webp"
for spec in 1152:648:23;do
  IFS=: read -r w h q <<< "$spec"
  ffmpeg -y -loglevel warning -i dawn-master.mp4 -vf "scale=${w}:${h}:flags=lanczos" -an -c:v libx264 -threads 7 -preset slow -crf "$q" -g 90 -pix_fmt yuv420p -colorspace bt709 -color_trc bt709 -color_primaries bt709 -movflags +faststart "$target/dawn-v1-${h}.mp4"
done
ls -lh "$target"
