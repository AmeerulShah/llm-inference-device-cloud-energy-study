#!/bin/bash
source ${PROJ:?export PROJ=<repository root>}/env.sh
cd "$PROJ"; mkdir -p data
caffeinate -ims python bench/campaign.py "$@" >> data/campaign.log 2>&1
echo "EXIT $? $(date)" >> data/campaign.log
