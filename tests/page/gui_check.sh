#!/usr/bin/env bash
# Checks the page's script (src/gui.html) without a browser, with the ES5 engine of Java 11 (jjs, Nashorn; JJS=its path if not on PATH):
#   tests/page/gui_check.sh                      the whole script parses as ES5 and runs against a stand-in document
#                                           (tests/page/gui_dom*.js); the pure functions pass their tests
#   tests/page/gui_check.sh tsv RESULTS.ndjson   the table COPY / SAVE .TSV would give for a /predict answer
#   tests/page/gui_check.sh count FILE.fasta     what the status line would say for a text
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
HERE=$ROOT/tests/page
JJS=${JJS:-jjs}
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
page=$ROOT/src/gui.html
awk '/^<script>$/{on=1; next} /^<\/script>$/{on=0} on' "$page" > "$work/script.js"
awk '/pure:begin/{on=1} on; /pure:end/{on=0}' "$page" > "$work/pure.js"
[[ -s $work/script.js && -s $work/pure.js ]] || { echo "script not found in $page" >&2; exit 1; }
# parse only: wrapped in a function that is never called
{ echo 'var parsed = function () {'; cat "$work/script.js"; echo '};'; echo 'print("script parses as ES5: " + (typeof parsed));'; } > "$work/parse.js"
if [[ $# -eq 0 ]]; then
  "$JJS" --language=es5 "$work/parse.js" 2>&1 | grep -v 'jjs tool is planned'
  [[ ${PIPESTATUS[0]} -eq 0 ]] || exit 1
fi
if [[ $# -eq 0 ]]; then
  # the whole script against a stand-in document
  cat "$HERE/gui_dom.js" "$work/script.js" "$HERE/gui_dom_remote_only.js" > "$work/dom.js"
  "$JJS" --language=es5 "$work/dom.js" 2> >(grep -v 'jjs tool is planned' >&2) || exit 1
  # again, started otherwise: three remotes, no weights here, a page reloaded while finch is connected to remote b
  { echo "var STANDIN_INFO = '{\"models\":[{\"name\":\"650M\",\"file\":null},{\"name\":\"3B\",\"file\":null}],\"gpu\":false,\"model\":\"650M\",\"device\":\"auto\",\"cards\":[],\"gpus\":\"auto\",\"threads\":8,\"cpus\":8,\"max_bytes\":209715200,\"remotes\":[\"a\",\"b\",\"c\"],\"version\":\"0.10.0\",\"error\":\"no weights file found\",\"connected\":[\"b\"]}';"
    echo "var STANDIN_NEXT = [['{\"wait\":\"connecting to b\"}\\n{\"model\":\"finch-650m\",\"device\":\"b: H100\"}\\n{\"done\":true}\\n']];"
    cat "$HERE/gui_dom.js"; echo "document.cookie = 'finch_where=b';"; cat "$work/script.js" "$HERE/gui_dom_remotes_test.js"; } > "$work/dom2.js"
  "$JJS" --language=es5 "$work/dom2.js" 2> >(grep -v 'jjs tool is planned' >&2) || exit 1
  # and with two remotes whose names do not fit beside "local" as switches: the list
  { echo "var STANDIN_INFO = '{\"models\":[{\"name\":\"650M\",\"file\":\"x\"},{\"name\":\"3B\",\"file\":null}],\"gpu\":false,\"model\":\"650M\",\"device\":\"auto\",\"cards\":[],\"gpus\":\"auto\",\"threads\":8,\"cpus\":8,\"max_bytes\":209715200,\"remotes\":[\"workstation\",\"cluster\"]}';"
    cat "$HERE/gui_dom.js" "$work/script.js"
    echo "flush(); eq([ids['where-list'].style.display, ids.where.style.display, ids['where-list'].children.map(function (o) { return o.value; }).join()], ['block', 'none', 'workstation,cluster'], 'two long remote names: a list');"
    echo "print('page script with two long remote names: ' + passed + ' passed, ' + failed + ' failed'); if (failed) exit(1);"; } > "$work/dom3.js"
  "$JJS" --language=es5 "$work/dom3.js" 2> >(grep -v 'jjs tool is planned' >&2) || exit 1
fi
cat "$work/pure.js" "$HERE/gui_check.js" > "$work/run.js"
"$JJS" --language=es5 "$work/run.js" -- "$@" 2> >(grep -v 'jjs tool is planned' >&2)
