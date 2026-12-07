#!/bin/zsh
set -e

SCRIPT_DIR="${0:A:h}"
PROJECT_ROOT="${SCRIPT_DIR:h:h}"

if [[ ! -x "$PROJECT_ROOT/.venv/bin/streamlit" ]]; then
  print "Streamlit is missing from the project virtual environment."
  print "Run: $PROJECT_ROOT/.venv/bin/python -m pip install -r $PROJECT_ROOT/requirements.txt"
  read "REPLY?Press Return to close this window. "
  exit 1
fi

cd "$PROJECT_ROOT"
"$PROJECT_ROOT/.venv/bin/streamlit" run "$SCRIPT_DIR/gui.py"

# /bin/zsh "/Users/vishalsingh/Desktop/Projects 2026/Digital Twin for Urban Mobility Systems/Progress/6_Line 020 Journey ETA Prototype/Start ETA GUI.command"
