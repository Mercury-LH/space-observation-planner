#!/bin/bash
set -eo pipefail
clang++ -O3 -ffast-math -std=c++17 orbit.cpp -o orbit
./orbit 900 540 "${1:-0}" 1 | ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1600x900 -i pipe:0 -frames:v 1 preview.png
