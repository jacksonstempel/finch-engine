// Runs the page's whole script against a stand-in document (no browser on the cluster): the start, typing, RUN
// with a streamed answer, errors, clear, Ctrl+Enter, a dropped file, COPY. Prepended to the script by
// tools/gui_check.sh; Nashorn, ES5. Promises are stood in for by synchronous "thenables", so a whole run happens
// inside the click.
var failed = 0, passed = 0;
function eq(got, want, what) {
  var g = JSON.stringify(got), w = JSON.stringify(want);
  if (g !== w) { print('FAIL dom: ' + what + ': got ' + g + ', want ' + w); failed++; } else passed++;
}

// --- synchronous thenables
function settle(f, v) {
  if (!f) return null;
  try {
    var r = f(v);
    return r && typeof r.then === 'function' ? r : resolved(r);
  } catch (e) {
    return rejected(e);
  }
}
function resolved(v) { return { then: function (ok) { return ok ? settle(ok, v) : resolved(v); }, 'catch': function () { return resolved(v); } }; }
function rejected(e) { return { then: function (ok, bad) { return bad ? settle(bad, e) : rejected(e); }, 'catch': function (bad) { return settle(bad, e); } }; }
// one that settles later, when the test says (resolve / reject): a request that waits behind another
function later() {
  var waiting = [], state = null;
  function run(w) {
    var r = state.ok ? (w.ok ? settle(w.ok, state.v) : resolved(state.v)) : (w.bad ? settle(w.bad, state.v) : rejected(state.v));
    r.then(function (x) { w.next.resolve(x); }, function (e) { w.next.reject(e); });
  }
  return {
    then: function (ok, bad) { var w = { ok: ok, bad: bad, next: later() }; if (state) run(w); else waiting.push(w); return w.next; },
    'catch': function (bad) { return this.then(null, bad); },
    resolve: function (v) { if (!state) { state = { ok: true, v: v }; waiting.splice(0).forEach(run); } },
    reject: function (e) { if (!state) { state = { ok: false, v: e }; waiting.splice(0).forEach(run); } }
  };
}

// --- elements
function El(tag) {
  this.tagName = tag; this.children = []; this.style = {}; this.attrs = {}; this.listeners = {};
  this._text = ''; this.value = ''; this.className = ''; this.disabled = false; this.checked = false; this.parent = null;
}
Object.defineProperty(El.prototype, 'textContent', {
  get: function () { return this.children.length ? this.children.map(function (c) { return c.textContent; }).join('') : this._text; },
  set: function (t) { this._text = String(t); this.children = []; }
});
El.prototype.appendChild = function (c) {
  var i;
  if (c.tagName === 'input' && c.name) radios.push(c); // a switch made by the page (the cards)
  if (c.tagName === '#fragment') { for (i = 0; i < c.children.length; i++) this.appendChild(c.children[i]); c.children = []; }
  else { c.parent = this; this.children.push(c); }
  return c;
};
El.prototype.removeChild = function (c) { this.children.splice(this.children.indexOf(c), 1); return c; };
El.prototype.addEventListener = function (t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); };
El.prototype.fire = function (t, ev) {
  ev = ev || {};
  ev.preventDefault = function () { ev.prevented = true; };
  var self = this;
  (this.listeners[t] || []).forEach(function (f) { f.call(self, ev); });
  return ev;
};
El.prototype.setAttribute = function (k, v) { this.attrs[k] = v; };
El.prototype.getAttribute = function (k) { return this.attrs.hasOwnProperty(k) ? this.attrs[k] : null; };
Object.defineProperty(El.prototype, 'firstChild', { get: function () { return this.children[0] || null; } });
El.prototype.focus = function () { document.activeElement = this; };
El.prototype.select = function () {};
El.prototype.click = function () { this.fire('click'); if (this.download) downloads.push(this); };

var ids = {}, radios = [];
['seq', 'predict', 'status', 'clear', 'results', 'list', 'version', 'eta', 'l-threads', 'threads-row', 'rhead', 'rtitle', 'ractions', 'said', 'time', 'copy', 'save', 'min', 'top', 'theme', 'progress', 'fill', 'pct', 'note', 'copied', 'file',
 'advanced', 'adv', 'cards', 'l-cards', 'threads', 'cpus', 'live', 'thr-up', 'thr-down', 'where', 'l-where', 'where-cell', 'where-list', 'find', 'findrow', 'more', 'shown', 'more1', 'more2'].forEach(function (k) {
  ids[k] = new El(k === 'seq' ? 'textarea' : 'div');
});
ids.min.value = '0.01';
ids.adv.style.display = 'none';
ids.cards.style.display = 'none';
ids['l-cards'].style.display = 'none';
ids['where-cell'].style.display = 'none';
ids['where-list'].style.display = 'none';
ids['l-where'].style.display = 'none';
ids.top.value = '20';
ids.results.style.display = 'none';
ids.rhead.style.display = 'none';
ids.status.textContent = 'or drop, paste or open a .fasta file';
[['where', '', true], ['model', '650M', true], ['model', '3B', false], ['device', 'auto', true], ['device', 'cpu', false], ['device', 'gpu', false],
 ['spec', 'on', true], ['spec', 'off', false], ['focus', 'on', true], ['focus', 'off', false], ['tool', 'predict', true], ['tool', 'info', false], ['tool', 'test', false], ['tool', 'bench', false],
 ['cards', 'auto', true], ['cards', 'all', false]].forEach(function (r) {
  var e = new El('input'); e.name = r[0]; e.value = r[1]; e.checked = r[2]; radios.push(e);
});
function select1(sel) {
  var m = /^input\[name="(\w+)"\](?:\[value="([^"]*)"\])?(:checked)?$/.exec(sel), out = [];
  if (!m) throw new Error('selector not stood in for: ' + sel);
  radios.forEach(function (r) {
    if (r.name === m[1] && (m[2] === undefined || r.value === m[2]) && (!m[3] || r.checked)) out.push(r);
  });
  return out;
}
function radioChecked(name) { var r = radios.filter(function (x) { return x.name === name && x.checked; })[0]; return r ? r.value : ''; }
function check(name, value) { // a click on a switch
  radios.forEach(function (r) { if (r.name === name) r.checked = r.value === value; });
  select1('input[name="' + name + '"][value="' + value + '"]')[0].fire('change');
}

var docListeners = new El('document');
var document = {
  activeElement: null,
  body: new El('body'),
  getElementById: function (k) { return ids[k] || null; },
  createElement: function (t) { return new El(t); },
  createDocumentFragment: function () { return new El('#fragment'); },
  querySelector: function (s) { return select1(s)[0] || null; },
  querySelectorAll: function (s) { return s.split(', ').reduce(function (a, x) { return a.concat(select1(x)); }, []); },
  addEventListener: function (t, f) { docListeners.addEventListener(t, f); },
  documentElement: new El('html'),
  cookie: '',
  execCommand: function () { return true; }
};
var location = { search: '?t=0123456789abcdef0123456789abcdef' };
function URLSearchParams(s) {
  this.get = function (k) { var m = new RegExp('[?&]' + k + '=([^&]*)').exec(s); return m ? decodeURIComponent(m[1]) : null; };
}
var timers = [], timerId = 0;   // {f, at, id}: run by wait once the clock reaches at
function setTimeout(f, ms) { timers.push({ f: f, at: clock + (ms || 0), id: ++timerId }); return timerId; }
function clearTimeout(id) { timers = timers.filter(function (t) { return t.id !== id; }); }
var intervals = [];   // run by wait every round (the progress bar's 50 ms tick)
function setInterval(f) { intervals.push(f); return intervals.length; }
function clearInterval(id) { intervals[id - 1] = null; }
function requestAnimationFrame(f) { return setTimeout(f, 0); }
var clock = 1000;   // Date.now: 40 ms more per round of wait
Date.now = function () { return clock; };
function due() { // the timers whose time has come, in order, including ones they start
  var t;
  for (;;) {
    t = null;
    timers.forEach(function (x) { if (x.at <= clock && (!t || x.at < t.at || (x.at === t.at && x.id < t.id))) t = x; });
    if (!t) return;
    clearTimeout(t.id);
    t.f();
  }
}
function wait(ms) { // the page left alone for ms
  var end = clock + ms;
  due();
  while (clock < end) {
    clock += 40;
    due();
    intervals.forEach(function (f) { if (f) f(); });
  }
}
function flush() { wait(3000); }   // long enough for every timer the page sets (the 2 s note the longest)
function TextDecoder(label) {
  this.decode = function (v) {
    if (v === undefined) return '';
    if (typeof v === 'string') return v;
    var s = '', i;
    for (i = 0; i < v.length; i++) s += String.fromCharCode(v[i]);
    return s;
  };
}
function AbortController() { var c = this; this.signal = { aborted: false }; this.abort = function () { c.signal.aborted = true; }; }
function Blob(parts) { this.size = parts.join('').length; this.parts = parts; }
var URL = { createObjectURL: function (b) { lastBlob = b; return 'blob:x'; }, revokeObjectURL: function () {} };
var lastBlob = null, downloads = [], copied = null;
var navigator = { clipboard: { writeText: function (t) { copied = t; return resolved(); } } };
var window = { isSecureContext: true, addEventListener: function () {}, removeEventListener: function () {}, matchMedia: function () { return { matches: false, addEventListener: function () {}, addListener: function () {} }; }, innerWidth: 1200, devicePixelRatio: 1 };

// --- the server, as a queue of answers
var requests = [], answers = [];
function answer(status, chunks, gate) { // gate (later()): the body's first piece waits for it
  return { ok: status === 200, status: status,
    json: function () { return resolved(JSON.parse(chunks.join(''))); },
    text: function () { return resolved(chunks.join('')); },
    body: { getReader: function () { var q = chunks.slice(); return { cancel: function () { return resolved(); }, read: function () {
      var piece = function () {
        while (typeof q[0] === 'function') q.shift()(); // a look at the page between two pieces
        return q.length ? { done: false, value: q.shift() } : { done: true };
      };
      if (gate) { var g = gate; gate = null; return g.then(piece); }
      return resolved(piece());
    } }; } } };
}
function fetch(url, opts) {
  requests.push({ url: url, opts: opts || {} });
  var a = answers.shift();
  if (!a) return rejected(new TypeError('Failed to fetch'));
  return resolved(a);
}
// what /info says at the start (a scenario file may say otherwise: STANDIN_INFO, set before this file)
answers.push(answer(200, [typeof STANDIN_INFO === 'string' ? STANDIN_INFO : '{"models":[{"name":"650M","file":"finch-650m.safetensors"},{"name":"3B","file":null}],"gpu":false,"model":"650M","device":"auto",' +
  '"cards":[{"index":0,"name":"H100"},{"index":1,"name":"H100"}],"gpus":"auto","threads":8,"cpus":8,"max_bytes":209715200,"remotes":["cluster"]}']));
// and the answers after it, as the page starts (STANDIN_NEXT: lists of pieces)
if (typeof STANDIN_NEXT === 'object') STANDIN_NEXT.forEach(function (chunks) { answers.push(answer(200, chunks)); });
