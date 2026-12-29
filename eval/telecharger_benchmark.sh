#!/usr/bin/env bash
# Télécharge et prépare les vidéos jamais vues du benchmark (SCRUM-198), dans donnees/ (hors Git).
#
#   bash eval/telecharger_benchmark.sh            # tout, extraits de 10 min
#   MINUTES=5 bash eval/telecharger_benchmark.sh soccertrack alfheim
#
# Sources (licences : eval/README.md, « Benchmark ») :
#   soccertrack : 2es mi-temps de 128057 et 132831 (SoccerTrack v2, CC BY 4.0, jeton Hugging Face :
#                 `hf auth login` avant, une fois) ;
#   alfheim     : Tromsø – Strømsgodset et Tromsø – Anzhi, positions ZXY (recherche non commerciale) ;
#   issia       : ISSIA-CNR, 6 caméras, ballon et calibration d'ISSIA-3D (recherche non commerciale).
# Ensuite : python eval/benchmark.py donnees/benchmark_videos
set -euo pipefail
cd "$(dirname "$0")/.."

MINUTES=${MINUTES:-10}
VIDEOS=donnees/benchmark_videos
SOURCES=${*:-soccertrack alfheim issia}
mkdir -p "$VIDEOS" donnees/cache

FFMPEG=$(command -v ffmpeg || python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())" \
  2>/dev/null || true)
if [ -z "$FFMPEG" ]; then
  echo "ffmpeg introuvable : installer ffmpeg, ou pip install imageio-ffmpeg" >&2
  exit 1
fi

for source in $SOURCES; do
  case $source in
  soccertrack)
    for m in 128057 132831; do
      echo "== SoccerTrack v2 $m, 2e mi-temps"
      fichiers="videos/$m/${m}_panorama_2nd_half.mp4 gsr/$m/${m}_2nd.json ball/${m}_2nd_ball.npz
        bas/$m/${m}_12_class_events.json"
      manque=0
      for f in $fichiers; do [ -s "donnees/soccertrack_v2/$f" ] || manque=1; done
      if [ "$manque" = 1 ]; then
        # Jeu protégé : demander l'accès sur huggingface.co/datasets/atomscott/soccertrack-v2, ou
        # déposer ces fichiers sous donnees/soccertrack_v2/ (miroir Google Drive, voir eval/README.md)
        # shellcheck disable=SC2086
        hf download atomscott/soccertrack-v2 $fichiers --repo-type dataset \
          --local-dir donnees/soccertrack_v2
      fi
      "$FFMPEG" -nostdin -y -loglevel error -i "donnees/soccertrack_v2/videos/$m/${m}_panorama_2nd_half.mp4" \
        -t $((MINUTES * 60)) -c copy "$VIDEOS/${m}_2.mp4"
      if [ ! -f "donnees/cache/gsr_${m}_2nd.npy" ]; then
        python eval/compacter_gsr.py "donnees/soccertrack_v2/gsr/$m/${m}_2nd.json" "donnees/cache/gsr_${m}_2nd.npy"
      fi
    done
    ;;
  alfheim)
    echo "== Alfheim"
    python eval/preparer_benchmark.py alfheim 2013-11-03 --nom alfheim_stromsgodset_1 \
      --sortie "$VIDEOS" --minutes "$MINUTES"
    python eval/preparer_benchmark.py alfheim 2013-11-07 --nom alfheim_anzhi_1 \
      --sortie "$VIDEOS" --minutes "$MINUTES"
    ;;
  issia)
    echo "== ISSIA-CNR"
    I=donnees/externes/issia
    mkdir -p "$I"
    [ -f "$I/Sequences.zip" ] || curl -sSfL -o "$I/Sequences.zip" \
      "https://www.dropbox.com/s/3zhms9iv4gy3k81/Sequences.zip?dl=1"
    R=https://github.com/mguti97/SoccerNet-v3D/releases/download/v1.0.0
    [ -f "$I/ISSIA-3D.csv" ] || curl -sSfL -o "$I/ISSIA-3D.csv" "$R/ISSIA-3D.csv"
    [ -f "$I/issia_calibration.json" ] || curl -sSfL -o "$I/issia_calibration.json" "$R/issia_calibration.json"
    python eval/preparer_benchmark.py issia "$I" --sortie "$VIDEOS"
    ;;
  *)
    echo "source inconnue : $source (soccertrack, alfheim ou issia)" >&2
    exit 1
    ;;
  esac
done
ls -lh "$VIDEOS"
