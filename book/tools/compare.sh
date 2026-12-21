#!/bin/zsh
# compare.sh 'YYYY-MM-DD HH:MM'...: app.js positions vs Swiss Ephemeris, largest gap per date (degrees)
# ๙ (Thai Ketu) is skipped: it is a 679-day cycle with no point in the sky to compare (LC_ALL=C: macOS awk compares Thai wrongly in UTF-8)
for w in "$@"; do
  paste <(node book/tools/run-app.mjs positions "$w" | tail -n +2 | LC_ALL=C awk '$1 != "๙" {print $1, $3+0}') \
        <(uv run --quiet --with pyswisseph python -I book/tools/swiss-check.py "$w" | awk '{print $2+0}') |
  awk -v w="$w" '{d=$2-$3; if(d<0)d=-d; if(d>180)d=360-d; if(d>m){m=d;g=$1}} END{printf "%s  largest gap %.4f° (%s)\n", w, m, g}'
done
