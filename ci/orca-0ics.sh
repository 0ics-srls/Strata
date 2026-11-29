#!/usr/bin/env bash
# 0ics: the orca-mac branch's build and checks on the Mac Studio, called by ubuntu-ai's esegui (component strata-orca-mac)
# from the tree it unpacks in ~/.prove/strata-orca-mac/albero, with $PROVE (the component's folder) and $USCITA (its
# output folder) set.  The pins are the release build's (ci/costruisci-mac.sh), metal-cpp and llama.cpp come from the
# cache that build keeps in ~/.prove/strata-mac/cache.
#   ci/orca-0ics.sh rapido [ninja args]   configure (once) and build the engine
#   ci/orca-0ics.sh cancello              build every target; fails on a build error or on any "warning:" line
#   ci/orca-0ics.sh parita <test> [args]  build one test program and run it with its exit code
#   ci/orca-0ics.sh prove                 the parity tests that pass, in order; stops at the first that fails
#   ci/orca-0ics.sh qualita <name> [VAR=value ...]   the quality yardstick of the test engine (tools/quant_quality.py);
#                                         <name> other than "rif" is compared with rif.tsv
set -euo pipefail
: "${PROVE:?set by esegui}" "${USCITA:?set by esegui}"
cd "$(dirname "$0")/.."
B="$USCITA/lavoro"
cache="$PROVE/../strata-mac/cache"
llama=$(sed -n 's/^LLAMA_CPP_COMMIT = "\([0-9a-f]*\)"$/\1/p' setup.py)
sha=$(sed -n 's/^METAL_CPP_SHA256 = "\([0-9a-f]*\)"$/\1/p' metal/setup_mac.py)
[ -n "$llama" ] && [ -n "$sha" ] || { echo "orca-0ics: a pin is missing" >&2; exit 1; }
[ -d "$cache/metal-cpp-$sha/metal-cpp" ] && [ -d "$cache/llama.cpp-$llama" ] \
  || { echo "orca-0ics: $cache lacks metal-cpp or llama.cpp at the pins: run esegui strata-mac motore once" >&2; exit 1; }
mkdir -p "$USCITA"
cmake -S metal -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DMETAL_CPP_DIR="$cache/metal-cpp-$sha/metal-cpp" \
  -DSTRATA_GGML_DIR="$cache/llama.cpp-$llama" > "$USCITA/cmake.log" 2>&1 || { tail -20 "$USCITA/cmake.log" >&2; exit 1; }

# the parity tests, green on the M5 Ultra (fuse_parity since feature 34 block 08; graph_modes_test, hc2_parity and
# il_gemv_parity, gdn_layer_parity are feature 34's own; gridbar_bench --check runs after them)
PROVE_VERDI=(runtime_hello gr_parity gr2_parity hc_il_parity gdn_parity gemv_parity route_parity qsa_parity sample_parity
             pair_parity mma_parity expert_parity dense_mm_parity gdn_prompt_parity qsa_prompt_parity moe_mm_parity prompt_parity
             fuse_parity graph_modes_test hc2_parity il_gemv_parity gdn_layer_parity expert_requant_test qsa_sel_parity)

azione=${1:-}; shift || true
case "$azione" in
  rapido)
    cmake --build "$B" --target strata "$@" 2>&1 | tail -15
    ls -la "$B/strata" ;;
  cancello)
    rc=0
    cmake --build "$B" > "$USCITA/cancello.log" 2>&1 || rc=$?
    if [ "$rc" -ne 0 ]; then tail -30 "$USCITA/cancello.log"; echo "cancello: build failed ($rc)"; exit 1; fi
    if grep -n "warning:" "$USCITA/cancello.log"; then echo "cancello: warnings in the build"; exit 1; fi
    echo "cancello: build ok, 0 warnings" ;;
  parita)
    t=${1:?the test program}; shift
    cmake --build "$B" --target "$t" > "$USCITA/parita-$t.log" 2>&1 || { tail -30 "$USCITA/parita-$t.log"; exit 1; }
    cd "$B" && exec "./$t" "$@" ;;
  prove)
    cmake --build "$B" --target "${PROVE_VERDI[@]}" gridbar_bench > "$USCITA/prove.log" 2>&1 \
      || { tail -30 "$USCITA/prove.log"; exit 1; }
    cd "$B"
    for t in "${PROVE_VERDI[@]}"; do
      if "./$t" > "$USCITA/prova-$t.log" 2>&1; then echo "$t: ok"
      else rc=$?; tail -15 "$USCITA/prova-$t.log"; echo "$t: FAILED ($rc)"; exit 1; fi
    done
    if ./gridbar_bench --check > "$USCITA/prova-gridbar_bench.log" 2>&1; then echo "gridbar_bench --check: ok"
    else rc=$?; tail -15 "$USCITA/prova-gridbar_bench.log"; echo "gridbar_bench --check: FAILED ($rc)"; exit 1; fi ;;
  qualita)
    n=${1:?the run name}; shift
    PY="$HOME/.mac/in-servizio/motori/strata/terminal/python/bin/python3"
    Q="$PROVE/qualita"; mkdir -p "$Q"
    if [ ! -f "$Q/config.json" ]; then
      "$PY" - "$HOME/.mac/in-servizio/strata/strata-orca512k-q8_0.json" "$Q/config.json" "$B/strata" <<'PY'
import json, os, sys
c = json.load(open(sys.argv[1])); a = c["args"]
c["exe"] = sys.argv[3]; c["cwd"] = os.path.dirname(sys.argv[3]); c["parallel"] = 1
for flag in ("--vision", "--batch-mtp"):
    if flag in a: a.remove(flag)
for flag in ("--conversation-disk", "--conversation-disk-gib"):
    if flag in a: i = a.index(flag); del a[i:i + 2]
c.pop("vision", None)
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
    fi
    envs=(--env "STRATA_METAL_LOGPOS=$Q/$n.tsv")
    for kv in "$@"; do envs+=(--env "$kv"); done
    "$PY" tools/quant_quality.py run --config "$Q/config.json" --out "$Q/$n.tsv" \
      --ids data/quant_quality/v1/set.ids.json "${envs[@]}"
    echo "$n: $(wc -l < "$Q/$n.tsv") positions"
    if [ "$n" != rif ]; then "$PY" tools/quant_quality.py compare "$Q/rif.tsv" "$Q/$n.tsv"; fi ;;
  *) echo "usage: ci/orca-0ics.sh rapido|cancello|parita|prove|qualita ..." >&2; exit 2 ;;
esac
