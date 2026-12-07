#!/usr/bin/env python3
"""Stands in for ssh in tests (FINCH_SSH=tests/fake_ssh_tty.py; tests/e2e.rs): runs the command on this computer in a terminal of its
own, as `ssh -tt DEST COMMAND` runs it on DEST, and copies bytes both ways. When this program ends (killed, as finch
kills ssh), the terminal hangs up and the command gets SIGHUP, as with sshd. Linux and macOS (Python's pty)."""
import errno, os, pty, select, signal, sys

args, i = sys.argv[1:], 0
while i < len(args) and args[i].startswith('-'):
    i += 2 if args[i] in ('-e', '-o', '-p', '-i', '-l', '-J', '-F') else 1
if i + 1 >= len(args):
    sys.exit('fake_ssh: DEST COMMAND expected')
command = ' '.join(args[i + 1:])
pid, fd = pty.fork()
if pid == 0:
    os.execvp('sh', ['sh', '-c', command])
signal.signal(signal.SIGTERM, lambda *_: os._exit(1))  # the terminal closes with us
stdin, stdout = sys.stdin.fileno(), sys.stdout.fileno()
os.set_blocking(fd, False)
to_child, reading = b'', True
while True:
    rd = [fd] + ([stdin] if reading and len(to_child) < 1 << 20 else [])
    wr = [fd] if to_child else []
    r, w, _ = select.select(rd, wr, [])
    if fd in w:
        try:
            to_child = to_child[os.write(fd, to_child[:65536]):]
        except BlockingIOError:
            pass
    if stdin in r:
        data = os.read(stdin, 65536)
        if data:
            to_child += data
        else:
            reading = False  # as ssh -tt: the end of our input does not end the command
    if fd in r:
        try:
            data = os.read(fd, 65536)
        except OSError as e:
            if e.errno != errno.EIO:
                raise
            data = b''
        if not data:
            break
        os.write(stdout, data)
_, status = os.waitpid(pid, 0)
sys.exit(os.waitstatus_to_exitcode(status) if hasattr(os, 'waitstatus_to_exitcode') else 0)
