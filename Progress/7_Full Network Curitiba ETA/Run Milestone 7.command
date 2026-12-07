#!/bin/zsh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
PYTHON="$PROJECT_ROOT/.venv/bin/python"
PIPELINE="$SCRIPT_DIR/network_eta.py"

if [[ ! -x "$PYTHON" ]]; then
  echo "Could not find the project Python environment at: $PYTHON"
  echo "Create it and install requirements.txt first."
  printf "Press Return to close... "
  read -r REPLY
  exit 1
fi

if (( $# > 0 )); then
  MODE="$1"
  shift
else
  echo
  echo "DTUMOS — Milestone 7"
  echo "1) Train/evaluate using saved prepared data (recommended; skips the full scan)"
  echo "2) Rebuild prepared data from the full dataset, then train/evaluate (about 16 minutes)"
  echo "3) Open the journey ETA GUI"
  echo "4) Predict a route ETA in this terminal"
  echo "5) Exit"
  echo
  printf "Choose 1–5: "
  read -r CHOICE
  case "$CHOICE" in
    1) MODE="run" ;;
    2) MODE="rebuild" ;;
    3)
      if [[ ! -f "$SCRIPT_DIR/models/network_lightgbm.joblib" ]]; then
        echo "The trained model is missing. Choose option 1 first."
        printf "Press Return to close... "
        read -r REPLY
        exit 1
      fi
      "$PYTHON" -m streamlit run "$SCRIPT_DIR/gui.py"
      exit 0
      ;;
    4)
      MODE="predict-route"
      printf "Bus line code (example 020): "
      read -r LINE
      printf "Itinerary ID (example 2702): "
      read -r ITINERARY
      printf "Boarding stop sequence (example 1): "
      read -r START_SEQ
      printf "Destination stop sequence (example 7): "
      read -r END_SEQ
      printf "Departure date and time (YYYY-MM-DD HH:MM): "
      read -r DEPARTURE
      printf "Previous hop seconds (press Return if starting here): "
      read -r PREVIOUS
      PREVIOUS="${PREVIOUS:-0}"
      set -- --line "$LINE" --itinerary "$ITINERARY" --start-seq "$START_SEQ" \
        --end-seq "$END_SEQ" --departure "$DEPARTURE" --previous-hop-sec "$PREVIOUS"
      ;;
    5) exit 0 ;;
    *)
      echo "Please choose 1, 2, 3, 4, or 5."
      printf "Press Return to close... "
      read -r REPLY
      exit 2
      ;;
  esac
fi

case "$MODE" in
  run)
    if [[ ! -f "$SCRIPT_DIR/data/train.parquet" || ! -f "$SCRIPT_DIR/data/validation.parquet" || ! -f "$SCRIPT_DIR/data/test.parquet" ]]; then
      echo "Prepared samples are missing. Scanning the full dataset once..."
      "$PYTHON" "$PIPELINE" prepare
    else
      echo "Using existing prepared samples; skipping the full dataset scan."
    fi
    "$PYTHON" "$PIPELINE" evaluate
    ;;
  rebuild)
    "$PYTHON" "$PIPELINE" prepare
    "$PYTHON" "$PIPELINE" evaluate
    ;;
  prepare)
    "$PYTHON" "$PIPELINE" prepare
    ;;
  predict-route)
    "$PYTHON" "$PIPELINE" predict-route "$@"
    ;;
  *)
    echo "Usage: $0 [run|rebuild|prepare|predict-route <options>]"
    echo "  run           Evaluate saved samples; prepares them only if missing."
    echo "  rebuild       Rescan the full 15 GB source, then train and evaluate."
    echo "  prepare       Only rebuild the prepared samples."
    echo "  predict-route Pass route options through to the ETA predictor."
    printf "Press Return to close... "
    read -r REPLY
    exit 2
    ;;
esac

echo
echo "Milestone 7 finished. Results are in: $SCRIPT_DIR/results"
printf "Press Return to close... "
read -r REPLY
