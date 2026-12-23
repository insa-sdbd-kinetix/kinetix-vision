#!/usr/bin/env bash
# Mesure du ballon (SCRUM-186) sur un serveur GPU de l'INSA, 4 cartes en parallèle.
# Méthode soccana (détecteur dédié + trajectoire) sur V1, V2, V4, V5 et les clips entiers
# C1 (128057) et C2 (132831) ; baseline COCO sur C1 et C2 pour comparer.
#
#   tmux new -s ballon
#   bash eval/essais_ballon_gpu.sh
#
# Les essais tournent en parallèle : temps et énergie indicatifs seulement.
set -u
cd "$(dirname "$0")/.."

M1=donnees/soccertrack_v2/mot/clips/128057.mp4
M2=donnees/soccertrack_v2/mot/clips/132831.mp4

carte() {
  # carte <numéro du GPU> <essai> [<essai> ...], un essai = "nom|clip|arguments de run.py"
  local gpu=$1
  shift
  for essai in "$@"; do
    IFS='|' read -r nom clip arguments <<<"$essai"
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$gpu CLIP=$clip bash eval/essai.sh "$nom" $arguments
  done
}

carte 0 "c1_soccana|$M1|--video-id c1 --ballon soccana --etiquette gpu" &
carte 1 "c2_soccana|$M2|--video-id c2 --match 132831 --ballon soccana --etiquette gpu" &
carte 2 \
  "c1_coco|$M1|--video-id c1 --ballon coco --etiquette gpu" \
  "v1_soccana|$M1|--video-id v1 --debut 400 --fin 1150 --ballon soccana --etiquette gpu" \
  "v2_soccana|$M1|--video-id v2 --debut 3450 --fin 4200 --ballon soccana --etiquette gpu" &
carte 3 \
  "c2_coco|$M2|--video-id c2 --match 132831 --ballon coco --etiquette gpu" \
  "v4_soccana|$M2|--video-id v4 --match 132831 --debut 1750 --fin 2500 --ballon soccana --etiquette gpu" \
  "v5_soccana|$M2|--video-id v5 --match 132831 --debut 125 --fin 875 --ballon soccana --etiquette gpu" &
wait
echo "=== $(date +%T) terminé"
