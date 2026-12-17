#!/usr/bin/env bash
# Ballon avec le détecteur de l'équipe (SCRUM-203) sur les clips entiers C1 et C2, une carte
# par clip. Les détections sont gardées en cache : les essais suivants (trajectoire, repli
# sur le joueur) ne relancent pas YOLO.
#
#   POIDS=donnees/modeles/essais/v1_n.pt ETIQ=gpu-v1n bash eval/essais_ballon_kinetix.sh [args]
set -u
cd "$(dirname "$0")/.."

POIDS=${POIDS:-donnees/modeles/ballon_kinetix/best.pt}
ETIQ=${ETIQ:-gpu}
M1=donnees/soccertrack_v2/mot/clips/128057.mp4
M2=donnees/soccertrack_v2/mot/clips/132831.mp4

CUDA_VISIBLE_DEVICES=${GPU1:-0} CLIP=$M1 bash eval/essai.sh "c1_kinetix_$ETIQ" --video-id c1 \
  --ballon kinetix --ballon-poids "$POIDS" --cache-detections --etiquette "$ETIQ" "$@" &
CUDA_VISIBLE_DEVICES=${GPU2:-3} CLIP=$M2 bash eval/essai.sh "c2_kinetix_$ETIQ" --video-id c2 \
  --match 132831 --ballon kinetix --ballon-poids "$POIDS" --cache-detections --etiquette "$ETIQ" \
  "$@" &
wait
echo "=== $(date +%T) terminé"
