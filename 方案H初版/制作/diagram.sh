#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -f maps/mist ] || [ ! -f maps/coast ]; then python3 atlas.py; fi
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
clang++ -O3 -ffast-math -std=c++17 orbit.cpp -o "$out/orbit"
"$out/orbit" diagram | ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1600x1600 -i pipe:0 -frames:v 1 "$out/earth.png"
cwebp -quiet -q 92 "$out/earth.png" -o "${1:-../frontend/public/orbit}/terminator.webp"
