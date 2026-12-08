// A second start of the page (after tools/gui_dom.js and the page's script), with three remotes, reloaded while finch
// is connected to b (finch gui --on b starts the page the same way): the computer row is a list, the page is on b.
var T = '0123456789abcdef0123456789abcdef';
flush();
eq([ids['where-list'].style.display, ids.where.style.display, ids['where-list'].children.map(function (o) { return o.value; }).join(), ids['where-list'].value], ['block', 'none', 'a,b,c', 'b'],
   'three remotes: a list (local and each); reloaded: back on b, which finch is still connected to');
eq(requests[1].url, '/load?t=' + T + '&model=650M&device=auto&on=b', 'started on a remote: its model loads at once');
eq(ids.status.textContent, 'or drop, paste or open a .fasta file', 'started on a remote: no error about weights here');
answers.push(answer(200, ['{"model":"finch-650m","device":"CPU"}']));
ids['where-list'].value = ''; ids['where-list'].fire('change'); flush();
eq(requests[requests.length - 1].url.indexOf('&on='), -1, 'the list back to local: this computer');
// what a remote has, filed under that remote: a reply from a that comes once the page is on c is a's, not c's
var pick = function (v) { ids['where-list'].value = v; ids['where-list'].fire('change'); };
answers.push(answer(200, ['{"wait":"connecting to a"}\n', function () {
  answers.push(answer(200, ['{"remote":{"cpus":32,"threads":32,"gpu":false,"version":"0.10.0"}}\n{"model":"finch-650m","device":"c: CPU"}\n{"done":true}\n']));
  pick('c');
}, '{"remote":{"cpus":4,"threads":4,"gpu":false,"version":"0.10.0"}}\n{"model":"finch-650m","device":"a: CPU"}\n{"done":true}\n']));
pick('a'); flush();
eq([ids['where-list'].value, ids.cpus.textContent, ids.threads.value], ['c', 'of 32', '32'], 'switched from a to c while a connected: c\'s threads, not a\'s');
answers.push(answer(200, ['{"remote":{"cpus":4,"threads":4,"gpu":false,"version":"0.10.0"}}\n{"done":true}\n'])); pick('a'); flush();
eq([ids.cpus.textContent, ids.threads.value], ['of 4', '4'], 'and a\'s own on a');
// a remote with another finch: said beside RUN (once), with what to do
answers.push(answer(200, ['{"remote":{"cpus":4,"threads":4,"gpu":false,"version":"0.9.0"}}\n{"model":"finch-650m","device":"b: CPU"}\n{"done":true}\n']));
pick('b'); flush();
eq([ids.status.textContent, ids.said.textContent.indexOf('finch remote setup b') > 0], ['b runs finch 0.9.0', true], 'an older finch on b: said');
answers.push(answer(200, ['{"model":"finch-650m","device":"CPU"}'])); pick(''); flush();
answers.push(answer(200, ['{"remote":{"cpus":4,"threads":4,"gpu":false,"version":"0.9.0"}}\n{"done":true}\n'])); pick('b'); flush();
eq(ids.status.textContent, 'or drop, paste or open a .fasta file', 'an older finch on b: said once');
// a load still waiting in the remote's queue goes on saying what the remote says after the page went to this
// computer and back (the second load waits behind it there), and so does a run pressed then
answers.push(answer(200, ['{"model":"finch-650m","device":"CPU"}'])); pick(''); flush();
var gate1 = later(), gate2 = later(), seenQ = [];
answers.push(answer(200, ['{"wait":"connecting to c"}\n', function () { flush(); seenQ.push(ids.status.textContent); },
  '{"wait":"waiting for c (srun: job 5 queued)"}\n', function () { flush(); seenQ.push(ids.status.textContent); },
  '{"remote":{"cpus":32,"threads":32,"gpu":false}}\n{"done":true}\n'], gate1));
pick('c'); flush();
answers.push(answer(200, ['{"model":"finch-650m","device":"CPU"}'])); pick(''); flush();
answers.push(answer(200, ['{"remote":{"cpus":32,"threads":32,"gpu":false}}\n{"done":true}\n'], gate2));
pick('c'); flush();
eq(ids.status.textContent, 'loading 650M on c', 'back on c: loading');
gate1.resolve(); flush();
eq(seenQ, ['connecting to c', 'waiting for c (srun: job 5 queued)'], 'back on c: the first load\'s news from the queue still shows');
gate2.resolve(); flush();
eq(ids.status.textContent, 'or drop, paste or open a .fasta file', 'back on c: loaded');
print('page script with three remotes: ' + passed + ' passed, ' + failed + ' failed');
if (failed) exit(1);
