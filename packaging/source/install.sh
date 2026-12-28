#!/usr/bin/env bash
set -e
export PATH="$PWD/usr/bin:$PWD/nasm-2.16.03:$PATH:/usr/bin"
cd ffmpeg-9.1
make -j8 prefix="$PWD/../sdk" install
