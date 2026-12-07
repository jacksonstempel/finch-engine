#!/usr/bin/env python3
"""Answers a program's questions at a terminal, for tests (tests/e2e.rs): runs the command after `--` in a terminal of its
own and, for each PROMPT=ANSWER argument in turn, waits for PROMPT in what it writes, then types ANSWER and Enter
(ANSWER ^D: the end of the input instead). Everything the program wrote goes to our standard output; we exit with its
exit status. Linux and macOS (Python's pty)."""
import os, pty, select, sys, time

i = sys.argv.index('--')
pairs, command = [a.split('=', 1) for a in sys.argv[1:i]], sys.argv[i + 1:]
pid, fd = pty.fork()
if pid == 0:
    os.execvp(command[0], command)
seen, at, deadline = b'', 0, time.time() + 120
while True:
    if at < len(pairs) and pairs[at][0].encode() in seen:
        answer = pairs[at][1]
        os.write(fd, b'\x04' if answer == '^D' else answer.encode() + b'\r')
        seen, at = b'', at + 1
    r, _, _ = select.select([fd], [], [], 1)
    if time.time() > deadline:
        sys.exit('pty_answers: timed out waiting for %r' % (pairs[at][0] if at < len(pairs) else 'the end'))
    if r:
        try:
            data = os.read(fd, 65536)
        except OSError:
            data = b''
        if not data:
            break
        seen += data
        sys.stdout.buffer.write(data.replace(b'\r\n', b'\n'))
        sys.stdout.flush()
_, status = os.waitpid(pid, 0)
if at < len(pairs):
    sys.exit('pty_answers: never asked %r' % pairs[at][0])
sys.exit(os.waitstatus_to_exitcode(status))
