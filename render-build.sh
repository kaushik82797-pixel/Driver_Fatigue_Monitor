#!/usr/bin/env bash
set -o errexit

apt-get update
apt-get install -y \
    libgles2 \
    libegl1 \
    libgl1 \
    libglib2.0-0

pip install -r backend/requirements.txt
