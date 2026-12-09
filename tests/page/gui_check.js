// Tests of the page's pure functions (appended to them by tests/page/gui_check.sh; Nashorn, ES5).
function read(path) {
  return new java.lang.String(java.nio.file.Files.readAllBytes(java.nio.file.Paths.get(path)), 'UTF-8') + '';
}
function eq(got, want, what) {
  var g = JSON.stringify(got), w = JSON.stringify(want);
  if (g !== w) { print('FAIL ' + what + ': got ' + g + ', want ' + w); failed++; } else passed++;
}
var failed = 0, passed = 0, args = typeof arguments !== 'undefined' ? arguments : [];
if (args.length === 0) {
  eq(previewCount(''), '', 'empty');
  eq(previewCount('  \n\t'), '', 'blank');
  eq(previewCount('mkta'), '1 sequence, 4 residues', 'bare sequence');
  eq(previewCount('mk ta\nyy*\n'), '1 sequence, 6 residues', 'bare, lines, stop');
  eq(previewCount('>a desc\nmk ta*\n>empty\n\n>b\nGG\n'), '3 sequences, 6 residues', 'fasta (a header without residues still counts here; finch decides on RUN)');
  eq(previewCount('>a\r\nMK**\r\n'), '1 sequence, 2 residues', 'CRLF');
  eq(previewCount('>a x\rMK\rTA\r>b\rGG\r'), '2 sequences, 6 residues', 'lone CR line ends (old Mac files)');
  eq(previewCount('ID   HBA_HUMAN   Reviewed;\nSQ   SEQUENCE   12 AA;\n'), 'flat-file entry ready', 'UniProt text entry');
  eq(previewCount('LOCUS       NP_1   12 aa\n'), 'flat-file entry ready', 'GenBank entry');
  eq(previewCount('123 456'), 'no protein sequences', 'no letters');
  eq([etaText(0.2), etaText(12.1), etaText(89), etaText(95), etaText(3000), etaText(7200), etaText(NaN), etaText(Infinity)],
     ['1 s left', '13 s left', '89 s left', '2 min left', '50 min left', '2.0 h left', '', ''], 'etaText');
  eq([commandOf('bench'), commandOf(' Benchmark\n'), commandOf('INFO'), commandOf('test'), commandOf('tests'), commandOf('bench x'), commandOf('MKTA')],
     ['bench', 'bench', 'info', 'test', '', '', ''], 'typed commands: the whole box, any case');
  eq([suggestedName('proteins.fasta'), suggestedName('x.fa.gz'), suggestedName('set.txt'), suggestedName(''), suggestedName('a.b.faa')],
     ['proteins.tsv', 'x.tsv', 'set.tsv', 'finch-results.tsv', 'a.b.tsv'], 'SAVE: the name offered');
  var pr = [{ id: 'a,b', terms: [['GO:1', 'x "y", z', '0.500', '0.5000', '0.4000']] }];
  eq(buildTable(pr, true), 'protein_id,go_id,go_name,score,raw_score\n"a,b",GO:1,"x ""y"", z",0.5000,0.4000\n', 'csv: quoted as the command line quotes');
  eq(buildTable(pr, false), 'protein_id\tgo_id\tgo_name\tscore\traw_score\na,b\tGO:1\tx "y", z\t0.5000\t0.4000\n', 'tsv: as -o out.tsv');
  eq(buildJsonl([{ id: 'a,b', length: 2, terms: pr[0].terms, seq: 'MK', attention: '1.2500 nan' }, { id: 'c', length: 3, terms: [], seq: 'MKT' }, { id: 'd', length: 1, terms: [] }]),
     '{"protein_id":"a,b","length":2,"terms":[{"go_id":"GO:1","go_name":"x \\"y\\", z","score":0.5000,"raw_score":0.4000}],"sequence":"MK","attention":[1.2500,null]}\n' +
     '{"protein_id":"c","length":3,"terms":[]}\n{"protein_id":"d","length":1,"terms":[]}\n', 'jsonl: as --format jsonl, with --attention where the weights came');
  eq(outputText({ title: 'test', subtitle: '650M on CPU', rows: [['result', 'pass'], ['a longer label', 'x']] }),
     'test\n  result          pass\n  a longer label  x\n', 'tool output as text');
  eq([cardsValue([], 'auto'), cardsValue(['0', '2'], 'auto'), cardsValue([], 'all')], ['auto', '0,2', 'all'], 'cards value');
  eq([threadsValue('4', 8), threadsValue(' 8 ', 8), threadsValue('9', 8), threadsValue('0', 8), threadsValue('2.5', 8), threadsValue('', 8)], [4, 8, null, null, null, null], 'threads value');
  // the line beside RUN: a message that fits is whole; a longer one shows its head (the rest goes above the results)
  eq(lineOf('or drop, paste or open a .fasta file'), 'or drop, paste or open a .fasta file', 'line: fits');
  eq(lineOf('no usable GPU (CUDA: CUDA device 0: cuCtxCreate: out of GPU memory; Vulkan: none)'), 'no usable GPU', 'line: the head');
  eq(lineOf('the input is 250.0 MB; finch takes at most 200 MB at a time (split the FASTA file)'), 'the input is 250.0 MB', 'line: before the advice');
  eq(lineOf(new Array(60).join('x')), 'finch says (below):', 'line: no head that fits');
  eq(timeText(0.4, 'CPU'), '0.40 s on CPU', 'footer');
  eq(timeText(12.345, 'NVIDIA H100 (CUDA)'), '12.3 s on NVIDIA H100 (CUDA)', 'footer, long run');
  eq([barWidth('0.993'), barWidth('0.094'), barWidth('1.000'), barWidth('0.000')], ['99%', '9%', '100%', '0%'], 'bar');
  eq(megabytes(250 * 1048576), '250.0 MB', 'megabytes');
  // a response cut into two pieces at every position gives the same lines
  var text = '{"total":2}\n{"id":"a\\"b","length":3,"terms":[]}\n{"done":true}\n', k, s, all, ok = true;
  for (k = 0; k <= text.length; k++) {
    s = splitLines('', text.substring(0, k));
    all = s.lines;
    s = splitLines(s.rest, text.substring(k));
    all = all.concat(s.lines);
    if (s.rest !== '' || all.join('|') !== '{"total":2}|{"id":"a\\"b","length":3,"terms":[]}|{"done":true}') ok = false;
  }
  eq(ok, true, 'lines at every cut');
  var proteins = [{ id: 'sp|P1|A', length: 3, terms: [['GO:0005344', 'oxygen carrier activity', '0.993', '0.9930', '0.9500']] },
                  { id: 'b', length: 2, terms: [] }];
  eq(buildTable(proteins, false), 'protein_id\tgo_id\tgo_name\tscore\traw_score\nsp|P1|A\tGO:0005344\toxygen carrier activity\t0.9930\t0.9500\n', 'tsv');
  eq(buildTable([], false), 'protein_id\tgo_id\tgo_name\tscore\traw_score\n', 'tsv, nothing');
  print(passed + ' passed, ' + failed + ' failed');
  if (failed) exit(1);
} else if (args[0] === 'tsv') {
  var lines = read(args[1]).split('\n'), out = [], i, o;
  for (i = 0; i < lines.length; i++) {
    if (lines[i] === '') continue;
    o = JSON.parse(lines[i]);
    if (o.id !== undefined) out.push(o);
  }
  java.lang.System.out.print(buildTable(out, false));
} else if (args[0] === 'count') {
  print(previewCount(read(args[1])));
}
