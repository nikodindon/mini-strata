#!/usr/bin/env bash

source "$(dirname "${BASH_SOURCE[0]}")/hybrid-sm75.sh"

export STRATA_Q36_AUTO_EXPERT_SLOTS=1
export STRATA_Q36_EXPERT_MARGIN_MIB=96
export STRATA_Q36_KV_MAX_RESIDENT_PAGES=128

echo "Mini-Strata: adaptive SM75 hybrid profile loaded"
