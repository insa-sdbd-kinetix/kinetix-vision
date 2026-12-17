#!/usr/bin/env bash
# Ballon soccana sur tuiles agrandies (idée du 16/12) : tuiles de 640 px (x2) ou 427 px (x3)
# passées au modèle en 1280, pour que le ballon (~10 px) paraisse plus gros. Clips entiers
# C1 (128057) et C2 (132831), une carte par essai.
#
#   tmux new -s agrandi
#   bash eval/essais_ballon_agrandi.sh
set -u
cd "$(dirname "$0")/.."

M1=donnees/soccertrack_v2/mot/clips/128057.mp4
M2=donnees/soccertrack_v2/mot/clips/132831.mp4

lancer() {
  # lancer <GPU> <nom> <clip> <arguments de run.py>
  local gpu=$1 nom=$2 clip=$3
  shift 3
  CUDA_VISIBLE_DEVICES=$gpu CLIP=$clip bash eval/essai.sh "$nom" "$@"
}

lancer 2 c1_soccana_x2 "$M1" --video-id c1 --ballon soccana --ballon-tuile 640 --etiquette gpu-x2 &
lancer 3 c2_soccana_x2 "$M2" --video-id c2 --match 132831 --ballon soccana --ballon-tuile 640 \
  --etiquette gpu-x2 &
lancer 0 c1_soccana_x3 "$M1" --video-id c1 --ballon soccana --ballon-tuile 427 --etiquette gpu-x3 &
lancer 1 c2_soccana_x3 "$M2" --video-id c2 --match 132831 --ballon soccana --ballon-tuile 427 \
  --etiquette gpu-x3 &
wait
echo "=== $(date +%T) terminé"
