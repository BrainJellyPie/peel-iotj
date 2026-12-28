#!/bin/bash
# Downloads the code of the compared methods in the versions used in the article and compiles the C code of catch22.
# Licenses: THIRD_PARTY.md. The weights of Mantis-8M (paris-noah/Mantis-8M) are downloaded from Hugging Face by experiments/embed_mantis.py.
set -eu; cd "$(dirname "$0")/.."; [ -f .env ] && { set -a; . ./.env; set +a; }
D="${EXIF_EXT:-external}"; mkdir -p "$D"
get(){ # folder owner/repository commit
  local p="$D/$1/${2##*/}-main"; [ -d "$p" ] && return; local t; t="$(mktemp -d)"
  curl -fsSL -o "$t/a.zip" "https://codeload.github.com/$2/zip/$3"; python -m zipfile -e "$t/a.zip" "$t"
  mkdir -p "$D/$1"; mv "$t/${2##*/}-$3" "$p"; rm -rf "$t"; echo "$1  $2  $3"; }
get minirocket  angus924/minirocket                0b1c245d9c9dbc50886f28bc7b32d5d45b5663d6
get MultiRocket ChangWeiTan/MultiRocket            3ccaa4f8ed11769b904af885e17018c39c89a2ac
get hydra       angus924/hydra                     144bb7aa3186654042f00f36b078370c620acb06
get quant       angus924/quant                     f3907f7e531b6a304e3c54310869a0023a9e0fd6
get catch22     DynamicsAndNeuralSystems/catch22   08b4b3b40b167807a863047887e3385d517cb8a5
get ConvTran    Navidfoumani/ConvTran              148afb6ca549915b7e78b05e2ec3b4ba6e052341
get mantis      vfeofanov/mantis                   23ecfe493830db177546ef159947de7d79a573bd
C="$D/catch22/catch22-main"
[ -f "$C/libcatch22.so" ] || "${CC:-cc}" -O2 -fPIC -shared -o "$C/libcatch22.so" $(ls "$C"/C/*.c | grep -v main.c) -lm
echo "external code is ready in $D"
