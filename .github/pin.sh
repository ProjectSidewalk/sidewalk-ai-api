#!/bin/bash
# Prints the line of requirements.txt that pins a package, e.g. `bash .github/pin.sh torch` -> torch==2.15.0
# Fails, naming the package, unless exactly one line does. Assign the output to a variable before using it: bash -e
# stops on a failed `x=$(...)`, but not on a failed `pip install "$(...)"`.
if ! lines=$(grep -iE "^$1==[^[:space:]]+$" requirements.txt) || [ "$(wc -l <<< "$lines")" -ne 1 ]; then
  echo "requirements.txt needs exactly one line '$1==<version>'; found: ${lines:-none}" >&2
  exit 1
fi
echo "$lines"
