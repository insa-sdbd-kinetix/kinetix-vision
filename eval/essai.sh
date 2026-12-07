#!/usr/bin/env bash
# Lance un essai complet : run.py (temps, énergie, RAM) puis eval/evaluer.py (synthese.csv).
#
# Exemple :
#   bash eval/essai.sh v1_n_bytetrack --video-id v1 --debut 400 --fin 1150 --repetitions 3
#
# Le 1er argument donne le nom du log (eval/resultats/log_<nom>.txt), les suivants vont à run.py.
# À lancer seul sur la machine : les temps sont faussés si autre chose tourne en parallèle.
set -u
cd "$(dirname "$0")/.."

# Clip du match : 128057 par défaut, autre match avec CLIP=... bash eval/essai.sh ... --match <id>
CLIP=${CLIP:-donnees/soccertrack_v2/mot/clips/128057.mp4}
nom=$1
shift
log=eval/resultats/log_$nom.txt

echo "=== $(date +%T) $*"
if python run.py "$CLIP" "$@" >"$log" 2>&1; then
  # run.py finit par une ligne "-> <chemin du result.json>"
  resultat=$(grep -- '^-> ' "$log" | tail -1 | cut -c4-)
  python eval/evaluer.py "$resultat" >>"$log" 2>&1
  tail -1 "$log"
else
  echo "ÉCHEC, voir $log"
fi
