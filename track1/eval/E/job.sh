set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec "${PYTHON:-python}" "$here/run.py" "$1" --conditions "$2" --courses "$3"
