#!/usr/bin/env bash
# Balayage des réglages de la trajectoire du ballon sur C1 et C2, depuis le cache des
# détections (pas de YOLO : ~4 min par essai). POIDS = poids déjà passés une fois sur les clips.
#
#   POIDS=donnees/modeles/essais/v1_n.pt bash eval/reglages_ballon.sh
set -u
cd "$(dirname "$0")/.."

POIDS=${POIDS:-donnees/modeles/ballon_kinetix/best.pt}
M1=donnees/soccertrack_v2/mot/clips/128057.mp4
M2=donnees/soccertrack_v2/mot/clips/132831.mp4

essai() {
  # essai <étiquette> <réglages ballon...>
  local etiq=$1
  shift
  local args=()
  for r in "$@"; do args+=(--reglage-ballon "$r"); done
  CLIP=$M1 bash eval/essai.sh "c1_kinetix_$etiq" --video-id c1 --ballon kinetix \
    --ballon-poids "$POIDS" --cache-detections --etiquette "$etiq" "${args[@]}" &
  CLIP=$M2 bash eval/essai.sh "c2_kinetix_$etiq" --video-id c2 --match 132831 --ballon kinetix \
    --ballon-poids "$POIDS" --cache-detections --etiquette "$etiq" "${args[@]}" &
}

essai r-rayon80 repli_joueur.rayon_px=80
essai r-trou100 repli_joueur.trou_max=100
wait
essai r-trou100-rayon80 repli_joueur.trou_max=100 repli_joueur.rayon_px=80
essai r-vmax40 trajectoire.v_max_px=40
wait
essai r-score06 trajectoire.score_min=0.6
essai r-haute05 filtre_joueur.part_haute=0.5
wait
essai r-chaines40 trajectoire.chaines_max=40
essai r-trou12 trajectoire.trou_max=12
wait
echo "=== $(date +%T) terminé"
