#!/usr/bin/env bash
# Essais de réglage du suivi (SCRUM-123), sur les détections en cache : YOLO ne tourne pas.
# Le cache se remplit au premier essai d'un extrait avec --cache-detections.
#
#   bash eval/essais_suivi.sh v2    -> essais sur V2 (phase groupée)
#   bash eval/essais_suivi.sh v1    -> mêmes essais sur V1, pour vérifier qu'il ne baisse pas
set -u
cd "$(dirname "$0")/.."

case "$1" in
  v1) extrait="--video-id v1 --debut 400 --fin 1150" ;;
  v2) extrait="--video-id v2 --debut 3450 --fin 4200" ;;
  *) echo "usage : bash eval/essais_suivi.sh v1|v2"; exit 1 ;;
esac
commun="$extrait --cache-detections"

# ByteTrack : un réglage à la fois, à partir des valeurs par défaut d'Ultralytics
bash eval/essai.sh "$1_byte_buffer90" $commun --etiquette buffer90 \
  --reglage-suivi track_buffer=90
bash eval/essai.sh "$1_byte_match09" $commun --etiquette match09 \
  --reglage-suivi match_thresh=0.9
bash eval/essai.sh "$1_byte_new05" $commun --etiquette new05 \
  --reglage-suivi new_track_thresh=0.5

# BoT-SORT sans puis avec ré-identification (empreinte d'apparence calculée par yolo11n)
bash eval/essai.sh "$1_bot" $commun --tracker botsort --etiquette defaut
bash eval/essai.sh "$1_bot_reid" $commun --tracker botsort --etiquette reid \
  --reglage-suivi with_reid=True --reglage-suivi model=donnees/modeles/yolo11n.pt
