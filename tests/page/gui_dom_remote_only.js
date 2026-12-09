// The scenarios (after tools/gui_dom.js and the page's script).
var st = function () { return ids.status.textContent; };
var T = '0123456789abcdef0123456789abcdef';
flush();
eq(requests[0].url.replace(/&p=[a-z0-9]+$/, '&p=ID'), '/info?t=' + T + '&p=ID', 'start: /info with the token and the page\'s id');
eq([select1('input[name="model"][value="3B"]')[0].disabled, select1('input[name="device"][value="gpu"]')[0].disabled,
    select1('input[name="model"][value="650M"]')[0].disabled], [true, true, false], 'start: missing model and GPU greyed out');
eq(st(), 'or drop, paste or open a .fasta file', 'start: status');

ids.seq.value = '>sp|P69905|HBA_HUMAN Hemoglobin "alpha"\nMVLS\n>b\nmkta*\n';
ids.seq.fire('input'); flush();
eq(st(), '2 sequences, 8 residues', 'typing: count');

var lines = ['{"total":2,"residues":8,"model":"finch-650m","device":"CPU"}',
  '{"id":"sp|P69905|HBA_HUMAN","header":"sp|P69905|HBA_HUMAN Hemoglobin \\"alpha\\"","length":4,"terms":[["GO:0005344","oxygen carrier activity","0.993","0.9930","0.9500"],["GO:0019825","oxygen binding","0.094","0.0940","0.1000"]]}',
  '{"id":"b","header":"b","length":4,"terms":[]}',
  '{"done":true,"proteins":2,"residues":8,"seconds":0.4}'];
// remotes (finch remote add): the computer row; on a remote its own models, GPU, cards and threads
eq([ids['where-cell'].style.display, ids['l-where'].style.display, ids['where-list'].style.display, select1('input[name="where"][value="cluster"]').length, /remotes/.test(document.body.className)],
   ['block', 'block', 'none', 1, true], 'remote: the computer row, a switch per remote, the taller settings');
answers.push(answer(200, ['{}'])); check('device', 'cpu'); flush();
var threadsHere = ids.threads.value;
var waitSeen = [], wlook = function () { flush(); waitSeen.push(st() + ' | ' + ids.said.textContent); };
answers.push(answer(200, [wlook, '{"wait":"connecting to cluster"}\n', wlook, '{"wait":"waiting for cluster (srun: job 7 queued and waiting for resources)"}\n', wlook,
  '{"remote":{"cpus":16,"threads":16,"gpu":true}}\n{"model":"finch-650m","device":"cluster: NVIDIA H100"}\n{"done":true}\n']));
check('where', 'cluster'); flush(); wlook();
var rl = requests[requests.length - 1];
eq(rl.url, '/load?t=' + T + '&model=650M&device=cpu&on=cluster', 'remote: chosen, its model loads there (device, no cards or threads)');
eq(waitSeen, ['loading 650M on cluster (cpu) | ', 'connecting to cluster | ', 'waiting for cluster | waiting for cluster (srun: job 7 queued and waiting for resources)',
              '2 sequences, 8 residues | '], 'remote: what it says while it starts, beside RUN (the whole below), then the count');
eq([select1('input[name="model"][value="3B"]')[0].disabled, select1('input[name="device"][value="gpu"]')[0].disabled], [false, false],
   'remote: its models and GPU, not this computer\'s');
eq([ids['l-threads'].style.display, ids['threads-row'].style.display, ids.threads.value, ids.cpus.textContent, ids.cards.style.display, ids['l-cards'].style.display],
   ['', 'flex', '16', 'of 16', 'none', 'none'], 'remote: its CPU threads (on its CPU, once it said what it has); no cards');
check('tool', 'test'); flush();
eq(st(), 'test: 650M on cluster (cpu)', 'remote: a tool says where it runs');
check('tool', 'info'); flush();
eq(st(), 'info: cluster', 'remote: info is the remote\'s');
check('tool', 'predict'); flush();
var pseen = [], plook = function () { flush(); pseen.push(st()); };
answers.push(answer(200, [plook, '{"wait":"waiting for cluster (srun: job 8 queued)"}\n', plook, lines[0] + '\n', plook, lines.slice(1).join('\n') + '\n']));
ids.predict.click(); flush();
eq(requests[requests.length - 1].url, '/predict?t=' + T + '&model=650M&device=cpu&on=cluster&threads=16&specific=on&focus=on&attention=on&min=0.01&top=20', 'remote: predict there');
eq(pseen, ['starting', 'waiting for cluster (srun: job 8 queued)', 'predicting 2 sequences'], 'remote: a run waiting for the remote says so');
answers.push(answer(200, ['{"model":"finch-650m","device":"cluster: H100"}\n{"done":true}\n'])); check('device', 'gpu'); flush();
answers.push(answer(200, ['{"model":"finch-650m","device":"CPU"}']));
check('where', ''); flush();
eq([requests[requests.length - 1].url.replace(/&threads=\d+/, ''), radioChecked('device'), select1('input[name="model"][value="3B"]')[0].disabled, select1('input[name="device"][value="gpu"]')[0].disabled],
   ['/load?t=' + T + '&model=650M&device=auto&cards=auto', 'auto', true, true], 'remote: back here, this computer\'s switches (no GPU here: auto)');
eq(ids.cards.style.display, 'flex', 'remote: back here, the cards switch again');
eq(ids.threads.value, threadsHere, 'remote: back here, this computer\'s threads again');
answers.push(answer(502, ['{"error":"cluster: finch serve did not start (bash: finch: command not found; is finch on the command\'s PATH? give its full path in the command)"}']));
check('where', 'cluster'); flush();
eq([st(), ids.said.textContent.indexOf('command not found') > 0], ['cluster: finch serve did not start', true], 'remote: a remote that cannot start says why');
answers.push(answer(200, ['{"model":"finch-650m","device":"CPU"}'])); check('where', ''); flush();
var qseen = [], qlook = function () { flush(); qseen.push(st()); };
var started = later(); // the remote answers the run once it has started
answers.push(answer(200, ['{"wait":"connecting to cluster"}\n', function () { ids.predict.click(); }, qlook, '{"wait":"waiting for cluster (srun: job 9 queued)"}\n', qlook,
  '{"model":"finch-650m","device":"cluster: H100"}\n{"done":true}\n', function () { started.resolve(); }]));
answers.push(answer(200, [lines[0] + '\n', qlook, lines.slice(1).join('\n') + '\n'], started));
check('where', 'cluster'); flush();
eq(qseen, ['starting', 'waiting for cluster (srun: job 9 queued)', 'predicting 2 sequences'], 'remote: RUN pressed while it starts: says what the remote says, then runs');
eq(ids.list.children.length > 0, true, 'remote: and the run\'s results come');
answers.push(answer(200, ['{"model":"finch-650m","device":"CPU"}']));
check('where', ''); flush();

// a large run: a page of proteins drawn, more on request; the find box picks by name; COPY still has them all
var big = ['{"total":250,"residues":1000,"model":"finch-650m","device":"CPU"}'];
for (var bi = 0; bi < 250; bi++) big.push('{"id":"p' + bi + '","header":"p' + bi + (bi === 42 ? ' kinase' : '') + '","length":4,"terms":[["GO:0005344","oxygen carrier activity","0.993","0.9930","0.9500"]]}');
big.push('{"done":true,"proteins":250,"residues":1000,"seconds":1.0}');
ids.seq.value = '>a\nMKTA\n>b\nMKTB\n'; ids.seq.fire('input'); flush();
answers.push(answer(200, [big.join('\n') + '\n']));
ids.predict.click(); flush();
var pageState = function () { return [ids.list.children.length, ids.shown.textContent, ids.more1.style.display, ids.more2.style.display, ids.findrow.style.display]; };
eq(pageState(), [100, 'showing 100 of 250 proteins', '', '', 'flex'], 'large run: a page of 100 drawn, the buttons and the find box');
ids.more1.click(); flush();
eq(pageState(), [200, 'showing 200 of 250 proteins', '', 'none', 'flex'], 'large run: 100 more (fewer than 1,000 left: one button)');
ids.more1.click(); flush();
eq(pageState(), [250, 'showing 250 of 250 proteins', 'none', 'none', 'flex'], 'large run: all drawn, no buttons');
ids.find.value = 'P17'; ids.find.fire('input'); flush();
eq(pageState(), [11, 'showing 11 of 11 matching proteins', 'none', 'none', 'flex'], 'large run: find (any case) p17, p170-p179');
ids.find.value = 'kinase'; ids.find.fire('input'); flush();
eq([ids.list.children.length, ids.shown.textContent], [1, 'showing 1 of 1 matching proteins'], 'large run: find by description');
ids.find.value = 'zzz'; ids.find.fire('input'); flush();
eq([ids.list.children.length, ids.shown.textContent, ids.more1.style.display], [0, 'no protein matches', 'none'], 'large run: nothing matches');
ids.find.value = ''; ids.find.fire('input'); flush();
eq(pageState()[0], 100, 'large run: find cleared, the first page again');

// a remote still ending the run before (settings changed again at once) says so first: the rewrite stays quiet
var bw = [], blook = function () { bw.push(ids.predict.textContent + ' ' + ids.progress.style.display + ' ' + ids.list.children.length); };
ids.min.value = '0.3';
answers.push(answer(200, ['{"wait":"waiting for cluster (an earlier request there is still ending)"}\n', blook, big[0].replace('{', '{"kept":true,') + '\n', blook, big.slice(1).join('\n') + '\n']));
ids.predict.click(); flush();
eq([bw, ids.list.children.length], [['RUN none 100', 'RUN none 100'], 100], 'kept scores behind a short wait: quiet, the results stay until the new ones');

// a new input behind an earlier request there: says so beside RUN (the whole below)
var ew = [], elook = function () { flush(); ew.push(st() + ' | ' + ids.said.textContent); };
ids.seq.value = '>c\nMKTC\n'; ids.seq.fire('input'); flush();
answers.push(answer(200, ['{"wait":"waiting for cluster (an earlier request there is still ending)"}\n', elook, lines.join('\n') + '\n']));
ids.predict.click(); flush();
eq(ew, ['waiting for cluster | waiting for cluster (an earlier request there is still ending)'], 'behind an earlier request: said');

print('page script, run against a stand-in document: ' + passed + ' passed, ' + failed + ' failed');
if (failed) exit(1);
