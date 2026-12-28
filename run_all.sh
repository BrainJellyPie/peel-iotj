#!/bin/bash
# Runs all experiments of the article in order, then writes the tables and figures.
# Finished steps are skipped (<work>/logs/<step>.ok). Delete such a file to repeat its step.
# EXIF_QUICK=1 bash run_all.sh checks with small sizes that everything runs. Its numbers are not those of the article.
set -u; cd "$(dirname "$0")"; [ -f .env ] && { set -a; . ./.env; set +a; }
export EXIF_THREADS="${EXIF_THREADS:-2}"; export OMP_NUM_THREADS="$EXIF_THREADS" OMP_WAIT_POLICY=PASSIVE PYTHONUNBUFFERED=1
[ "${EXIF_QUICK:-0}" = 1 ] && W=quick/work || W=work; LOG="${EXIF_WORK:-$W}/logs"; mkdir -p "$LOG"; A=0,1,2,3; E=experiments; failed=0
step(){ local n=$1; shift; [ -e "$LOG/$n.ok" ] && return; echo "$(date +%H:%M:%S) $n"; if python "$@" > "$LOG/$n.log" 2>&1; then touch "$LOG/$n.ok"; else echo "  failed, see $LOG/$n.log"; failed=1; fi; }

# main comparison: Tables III and S-III to S-IX, Figs. 3 and 4(a) and (f)
step peel        $E/run_main.py peel 0,1,2 $A
step left_out    $E/run_main.py "peel:no undoing,no repeats or lines,no lattice,no extremes,no spectral nulls,no decay ratio,no filter inversion,no masking,no step tolerance,no storage step" 0 $A
step features    $E/run_main.py "feat:Catch22,MiniRocket,MultiRocket" 0,1,2 $A
step features1   $E/run_main.py "feat:QUANT,Hydra" 0 $A
step mantis_emb  $E/embed_mantis.py
step mantis      $E/run_main.py "feat:Mantis" 0,1,2 $A
step networks    $E/run_main.py "net:ResNet-1D,InceptionTime,PatchTST,TSLANet,ConvTran,Constrained CNN" 0 $A
step sequence    $E/run_seqnet.py $A 8
step collect     $E/collect_main.py
step parameters  $E/run_parameters.py
step joint       $E/run_joint_decoding.py
step uncover     $E/run_uncover.py
step cost        $E/run_cost.py
step longer      $E/run_longer_training.py
step sequence20  $E/run_seqnet.py 0 20
step tolerances  $E/run_tolerance_variant.py
step search_main $E/run_error_search.py main
# theory: Fig. 2, Table S-I
step theory      $E/run_theory.py
# operating range: Fig. 4(b) to (e), Table S-X
step range       $E/run_range.py $A
# larger training sets: Table S-XVI
for k in peel single sequence single16; do step size_$k $E/run_training_size.py $k; done
# public collections: Fig. 5, Tables S-XI to S-XIII, Sections S-V and S-VIII
step collections $E/run_collections.py
step search_coll $E/run_error_search.py collections
step native      $E/run_native_resolution.py
step resampling  $E/run_resampling.py
step unlisted    $E/run_unlisted.py
step columns     $E/run_published.py columns
step outdoor     $E/run_published.py outdoor
step further_op  $E/run_published.py further_operation
# uses: Fig. 6, Tables S-XIV and S-XV
step forecast    $E/run_forecast.py errors
step known_ratio $E/run_forecast.py known
step devices     $E/run_devices.py devices
step align       $E/run_devices.py align
step further_win $E/run_devices.py further
# tables and figures
step tables      $E/make_tables.py
step figure_data figures/make_figure_data.py
step figures     figures/draw_figures.py
exit $failed
