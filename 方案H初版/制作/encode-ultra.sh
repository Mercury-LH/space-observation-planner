#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
target="${1:-../frontend/public/orbit}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
for size in 2160 1080; do
  if [ "$size" = 2160 ]; then
    render=(-vf null -crf 21 -level:v 5.1)
  else
    render=(-vf "scale=1920:1080:flags=lanczos,unsharp=5:5:0.35" -crf 19 -level:v 4.1)
  fi
  ffmpeg -y -loglevel error -i dawn-ultra-master.mp4 -an -c:v libx264 -preset slow -threads 6 "${render[@]}" -g 90 -pix_fmt yuv420p -colorspace bt709 -color_trc bt709 -color_primaries bt709 -movflags +faststart "$tmp/web.mp4"
  mv "$tmp/web.mp4" "$target/dawn-v2-$size.mp4"
done
ls -lh "$target/dawn-v2"*
