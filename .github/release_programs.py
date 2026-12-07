"""The finch programs out of the tested wheels, for the GitHub release (finch remote setup downloads them by name).

python3 .github/release_programs.py DIST OUT KIND...   KIND: linux, windows, macos (each one or more wheels)
Writes OUT/<name> for each and appends their lines to OUT/SHA256SUMS (made if missing).
"""
import hashlib, pathlib, sys, zipfile

KINDS = {  # kind -> (wheel platform tag, architecture in the tag, the program's name in the release)
    'linux': [('manylinux', 'x86_64', 'finch-linux-x86_64')],
    'windows': [('win_amd64', '', 'finch-windows-x86_64.exe')],
    'macos': [('macosx', 'arm64', 'finch-macos-arm64'), ('macosx', 'x86_64', 'finch-macos-x86_64')],
}

dist, out, kinds = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3:]
out.mkdir(parents=True, exist_ok=True)
wheels = sorted(dist.glob('*.whl'))
sums = []
for kind in kinds:
    for tag, arch, name in KINDS[kind]:
        found = [w for w in wheels if tag in w.name and arch in w.name.split('-')[-1]]
        if len(found) != 1:
            sys.exit(f'{name}: expected one wheel, found {[w.name for w in found]}')
        with zipfile.ZipFile(found[0]) as z:
            inside = [m for m in z.namelist() if m.endswith(('.data/scripts/finch', '.data/scripts/finch.exe'))]
            if len(inside) != 1:
                sys.exit(f'{found[0].name}: expected one finch program, found {inside}')
            data = z.read(inside[0])
        (out / name).write_bytes(data)
        (out / name).chmod(0o755)
        sums.append(f'{hashlib.sha256(data).hexdigest()}  {name}\n')
        print(found[0].name, inside[0], '->', out / name, len(data))
with open(out / 'SHA256SUMS', 'a') as f:
    f.writelines(sums)
print((out / 'SHA256SUMS').read_text(), end='')
