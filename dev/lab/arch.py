#!/usr/bin/env python3
"""Pinned Arch Linux x86_64 package fetcher, sysroot, and chroot builder.

Provides hermetic, SHA-256-verified Arch packages for:
1. lab_sysroot: glibc 2.43 static/dynamic libs + headers and Linux API headers
   used to compile bench, arch_exec, libstr.so, and record.so.
2. lab_arch: self-contained Arch Linux chroot rootfs with real dynamically
   linked applications (sqlite3, coreutils sort/join, xmllint, xmlwf, bash,
   zstd, brotli, find) and their shared library closure for LD_PRELOAD testing
   and real-call trace recording.
"""
import argparse
import hashlib
import io
import os
import shutil
import ssl
import subprocess
import sys
import tarfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BUILD = ROOT / '.build' / 'lab'

# (repository, filename, sha256)
PACKAGES = {
    'filesystem': (
        'core',
        'filesystem-2025.10.12-1-any.pkg.tar.zst',
        '6b6c3fee7432204840d3b6afc9bc1a68c28f591a47fb220071715c40cca956df',
    ),
    'glibc': (
        'core',
        'glibc-2.43+r22+g8362e8ce10b2-2-x86_64.pkg.tar.zst',
        '2c20828b3a571b272697671c90b1e3a8c426d6a7e7fb99a242099373f2710fe1',
    ),
    'linux-api-headers': (
        'core',
        'linux-api-headers-7.1-1-x86_64.pkg.tar.zst',
        'a6edb1e19a58c43abb93b38e70eb327b2e8b0c15aa74abf31a187c0ee6a5d732',
    ),
    'bash': (
        'core',
        'bash-5.3.15-1-x86_64.pkg.tar.zst',
        '2c14ce3c72790ec6b344267b39f04f921bbb34f0c1399460e71492547f6b6c65',
    ),
    'brotli': (
        'core',
        'brotli-1.2.0-1-x86_64.pkg.tar.zst',
        '4a0c95d5967476d0efdaf76d344b61e3eee02cd7920a315e457f3fd96311b7ec',
    ),
    'coreutils': (
        'core',
        'coreutils-9.11-2-x86_64.pkg.tar.zst',
        '8d6668fba51085e680b1510f16ff43d32fbfdd068e78b2000783a4dab1c15513',
    ),
    'expat': (
        'core',
        'expat-2.8.3-1-x86_64.pkg.tar.zst',
        '04785503de1fb932eec7c8a7d50a815c4706df293bf7acf92953be02882c6cad',
    ),
    'findutils': (
        'core',
        'findutils-4.11.0-1-x86_64.pkg.tar.zst',
        '76ac56a7f03039d163306701e5c02777b9b7170ad5388e66e46c363dd2792edf',
    ),
    'icu': (
        'core',
        'icu-78.3-1-x86_64.pkg.tar.zst',
        '118fe41efa6c550f3fe67893946dcea2c6cbb5272299a6ddf4160fb17f3e4bb0',
    ),
    'libgcc': (
        'core',
        'libgcc-16.2.1+r23+gd564253eb6c8-1-x86_64.pkg.tar.zst',
        '7367dad49fc3229bde804816d412ab77306d433b1f92e4126b8b3ba3502c67d6',
    ),
    'libstdc++': (
        'core',
        'libstdc++-16.2.1+r23+gd564253eb6c8-1-x86_64.pkg.tar.zst',
        '15dc6bd2f3a2ee17fcd79a14325e9e0037722a592b2bdc55e1665d92112eaa51',
    ),
    'libxml2': (
        'core',
        'libxml2-2.15.3-1-x86_64.pkg.tar.zst',
        '51807c20a300bf85db48ae7f2f8967bec291439764b29279e3297dff3247ed4f',
    ),
    'lz4': (
        'core',
        'lz4-1:1.10.0-2-x86_64.pkg.tar.zst',
        'c6200c776440678fe8c26adae6c104194b425d9393a9e3fc09f934363f0c39a6',
    ),
    'ncurses': (
        'core',
        'ncurses-6.6-2-x86_64.pkg.tar.zst',
        '9b80390fd681121443a45a51b74e2e2ade245ce22af8769915d63165b727e27c',
    ),
    'readline': (
        'core',
        'readline-8.3.003-1-x86_64.pkg.tar.zst',
        'a4e861378069dcb15c6fbd52a1f5d9ed01b4bce5fb208268c7c182341f5f3960',
    ),
    'sqlite': (
        'core',
        'sqlite-3.53.4-1-x86_64.pkg.tar.zst',
        '910e7e59acc3a51c7e3468bb45c7ca20d5e987eaf2c26e4e8ad9f0624bef76d2',
    ),
    'xz': (
        'core',
        'xz-5.8.3-1-x86_64.pkg.tar.zst',
        '03b9eefeb02c27c4f30fce4481cb5bd2922c0391f628665911c156970285d5d9',
    ),
    'zlib': (
        'core',
        'zlib-1:1.3.2-3-x86_64.pkg.tar.zst',
        '41cf0bb5df14e18f7fb868a97da3feb7c4127fba99bb332ad54b14322faac1b1',
    ),
    'zstd': (
        'core',
        'zstd-1.5.7-3-x86_64.pkg.tar.zst',
        'd4cf0049137124c8a025eedfad267a3e8a02310c9efb9d1ae4a61aa1d02789fc',
    ),
    'z3': (
        'extra',
        'z3-4.16.0-1-x86_64.pkg.tar.zst',
        'c0d7cca33ba0e94426679d8d26361c53e589f6b80b36ae6d0722d30e45a44221',
    ),
}

SYSROOT_ORDER = ['glibc', 'linux-api-headers']
CHROOT_ORDER = [
    'filesystem', 'glibc', 'libgcc', 'libstdc++', 'zlib', 'xz', 'lz4', 'zstd',
    'brotli', 'ncurses', 'readline', 'expat', 'icu', 'libxml2', 'bash',
    'coreutils', 'findutils', 'sqlite', 'z3',
]

SYSROOT_WANTS = (
    'usr/include',
    'usr/lib/libc.a',
    'usr/lib/libm-2.43.a',
    'usr/lib/libmvec.a',
    'usr/lib/crt1.o',
    'usr/lib/crti.o',
    'usr/lib/crtn.o',
    'usr/lib/ld-linux-x86-64.so.2',
    'usr/lib/libc.so',
    'usr/lib/libc.so.6',
    'usr/lib/libm.so',
    'usr/lib/libm.so.6',
    'usr/lib/libmvec.so',
    'usr/lib/libmvec.so.1',
    'usr/lib/libdl.so.2',
    'usr/lib/libpthread.so.0',
    'usr/lib/librt.so.1',
)

CHROOT_SKIP_PREFIXES = (
    '.BUILDINFO',
    '.INSTALL',
    '.MTREE',
    '.PKGINFO',
    'etc/crypttab',
    'etc/gshadow',
    'etc/shadow',
    'usr/include/',
    'usr/share/doc/',
    'usr/share/i18n/',
    'usr/share/info/',
    'usr/share/locale/',
    'usr/share/man/',
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def local_candidates(name, filename):
    cands = []
    if name == 'glibc' and os.environ.get('STR_GLIBC_PKG'):
        cands.append(Path(os.environ['STR_GLIBC_PKG']))
    if os.environ.get('STR_ARCH_CACHE'):
        cands.append(Path(os.environ['STR_ARCH_CACHE']) / filename)
    sibling = ROOT.parent / 'arch' / 'pkgs' / filename
    if sibling.exists():
        cands.append(sibling)
    ix_store = Path('/ix/store')
    if ix_store.is_dir():
        cands.extend(sorted(ix_store.glob('*/' + filename)))
    return cands


def package_urls(name, repo, filename):
    fn_enc = urllib.parse.quote(filename)
    name_enc = urllib.parse.quote(name)
    return [
        f'https://archive.archlinux.org/packages/{name[0]}/{name_enc}/{fn_enc}',
        f'https://geo.mirror.pkgbuild.com/{repo}/os/x86_64/{fn_enc}',
    ]


def fetch_package(name, out_path):
    if name not in PACKAGES:
        raise SystemExit(f'unknown Arch package {name!r}')
    repo, filename, want_sha = PACKAGES[name]
    out_path = Path(out_path)
    if out_path.is_file() and sha256_file(out_path) == want_sha:
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f'.{out_path.name}.{os.getpid()}.tmp')

    for cand in local_candidates(name, filename):
        if cand.is_file() and sha256_file(cand) == want_sha:
            shutil.copyfile(cand, tmp)
            os.replace(tmp, out_path)
            return out_path

    ctx = ssl._create_unverified_context()
    urls = package_urls(name, repo, filename)
    errors = []
    for attempt in range(3):
        for url in urls:
            try:
                req = urllib.request.Request(url, headers={'User-Agent': 'str-lab/1.0'})
                with urllib.request.urlopen(req, timeout=60, context=ctx) as resp:
                    data = resp.read()
                got_sha = hashlib.sha256(data).hexdigest()
                if got_sha != want_sha:
                    errors.append(f'{url}: sha256 {got_sha} != {want_sha}')
                    continue
                tmp.write_bytes(data)
                os.replace(tmp, out_path)
                return out_path
            except OSError as exc:
                errors.append(f'{url}: {exc}')
        time.sleep(2 * (attempt + 1))
    tmp.unlink(missing_ok=True)
    raise SystemExit(f'cannot fetch {filename} ({want_sha}):\n  ' + '\n  '.join(errors))


def safe_parent(root, rel):
    cur = root
    parts = [p for p in rel.split('/') if p and p != '.']
    for part in parts[:-1]:
        nxt = cur / part
        if nxt.is_symlink():
            target = os.readlink(nxt)
            if os.path.isabs(target):
                nxt = root / target.lstrip('/')
            else:
                nxt = (cur / target)
        if not nxt.exists():
            nxt.mkdir(parents=True, exist_ok=True)
            os.chmod(nxt, 0o755)
        cur = nxt
    return cur / parts[-1] if parts else root


def norm_tar_path(name):
    p = name
    while p.startswith('./'):
        p = p[2:]
    p = p.lstrip('/')
    return '' if p == '.' else p


def open_package_tar(pkg_path):
    try:
        return tarfile.open(pkg_path)
    except tarfile.ReadError:
        if not str(pkg_path).endswith('.zst'):
            raise
        raw = subprocess.run(['zstd', '-dc', str(pkg_path)], capture_output=True, check=True).stdout
        return tarfile.open(fileobj=io.BytesIO(raw), mode='r:')


def extract_package(pkg_path, root, keep_fn):
    with open_package_tar(pkg_path) as tar:
        hardlinks = []
        for m in tar.getmembers():
            rel = norm_tar_path(m.name)
            if not rel or not keep_fn(rel, m):
                continue
            if m.ischr() or m.isblk() or m.isfifo():
                continue
            dst = safe_parent(root, rel)
            if m.isdir():
                if not dst.is_symlink():
                    dst.mkdir(parents=True, exist_ok=True)
                    os.chmod(dst, 0o755)
            elif m.issym():
                if dst.is_symlink() or dst.is_file():
                    dst.unlink()
                elif dst.is_dir():
                    shutil.rmtree(dst)
                os.symlink(m.linkname, dst)
            elif m.islnk():
                hardlinks.append((dst, norm_tar_path(m.linkname)))
            elif m.isfile():
                if dst.is_symlink() or dst.is_file():
                    dst.unlink()
                src = tar.extractfile(m)
                if src is not None:
                    with src, open(dst, 'wb') as out:
                        shutil.copyfileobj(src, out)
                    os.chmod(dst, 0o755 if (m.mode & 0o111) else 0o644)
        for dst, target_rel in hardlinks:
            src_path = safe_parent(root, target_rel)
            if not src_path.exists():
                continue
            if dst.is_symlink() or dst.is_file():
                dst.unlink()
            shutil.copy2(src_path, dst)


def build_sysroot(out_dir, pkg_paths):
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    def keep(rel, _m):
        return any(rel == w or rel.startswith(w + '/') for w in SYSROOT_WANTS)

    for p in pkg_paths:
        extract_package(p, out, keep)
    return out


def build_chroot(out_dir, pkg_paths):
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    def keep(rel, m):
        if rel.startswith('.') or any(rel == s or rel.startswith(s) for s in CHROOT_SKIP_PREFIXES):
            return False
        if m.isfile() and rel.startswith('usr/lib/') and rel.endswith('.a'):
            return False
        return True

    for p in pkg_paths:
        extract_package(p, out, keep)

    for link, target in (('bin', 'usr/bin'), ('sbin', 'usr/bin'), ('lib', 'usr/lib'), ('lib64', 'usr/lib')):
        lp = out / link
        if not lp.exists() and not lp.is_symlink():
            os.symlink(target, lp)
    sh = out / 'usr' / 'bin' / 'sh'
    if not sh.exists() and not sh.is_symlink():
        os.symlink('bash', sh)

    # Materialize non-empty mountpoint placeholders so content-addressed build
    # caches preserve /dev/{null,zero,urandom}, /tmp, /work, /proc, and top-level
    # mountpoints used to expose .build/cas symlinks inside the chroot.
    for dev_file in (
        'dev/null', 'dev/zero', 'dev/urandom',
        'tmp/.keep', 'work/.keep', 'proc/.keep',
        'home/.keep', 'root/.keep', 'opt/.keep', 'srv/.keep', 'mnt/.keep',
    ):
        fp = out / dev_file
        fp.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(fp.parent, 0o755)
        fp.write_bytes(b'')
        os.chmod(fp, 0o644)

    etc = out / 'etc'
    etc.mkdir(parents=True, exist_ok=True)
    os.chmod(etc, 0o755)
    (etc / 'passwd').write_text('root:x:0:0:root:/root:/usr/bin/bash\n')
    (etc / 'group').write_text('root:x:0:\n')
    os.chmod(etc / 'passwd', 0o644)
    os.chmod(etc / 'group', 0o644)

    # Ensure every materialized directory and regular file is readable by owner
    # so CAS hashing never encounters 0o000/0o555 permission issues.
    for dirpath, dirnames, filenames in os.walk(out):
        dp = Path(dirpath)
        if not dp.is_symlink():
            os.chmod(dp, 0o755)
        for fn in filenames:
            fp = dp / fn
            if not fp.is_symlink():
                mode = fp.stat().st_mode
                os.chmod(fp, 0o755 if (mode & 0o111) else 0o644)
    return out


def ensure_sysroot(sysroot_dir=None, pkgs_dir=None):
    sysroot_dir = Path(sysroot_dir) if sysroot_dir else (BUILD / 'sysroot')
    if (sysroot_dir / 'usr/lib/libc.a').is_file() and (sysroot_dir / 'usr/include/linux/errno.h').is_file():
        return sysroot_dir
    pkgs_dir = Path(pkgs_dir) if pkgs_dir else (BUILD / 'pkgs')
    pkg_paths = [fetch_package(name, pkgs_dir / PACKAGES[name][1]) for name in SYSROOT_ORDER]
    return build_sysroot(sysroot_dir, pkg_paths)


def compile_arch_exec(out_bin, sysroot_dir, src_c=None):
    import lab
    sysroot_dir = Path(sysroot_dir)
    src_c = Path(src_c) if src_c else (HERE / 'arch_exec.c')
    out_bin = Path(out_bin)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        lab.clang(), '-O2', '-std=gnu11', '-march=x86-64',
        '-fno-builtin', '-fno-stack-protector', '-Wall', '-Wextra',
        '-nostdinc',
        '-isystem', str(lab.clang_includes()),
        '-isystem', str(sysroot_dir / 'usr' / 'include'),
        '-static', '-nostdlib', '-fuse-ld=lld',
        str(sysroot_dir / 'usr' / 'lib' / 'crt1.o'),
        str(sysroot_dir / 'usr' / 'lib' / 'crti.o'),
        str(src_c),
        str(HERE / 'stubs.c'),
        str(sysroot_dir / 'usr' / 'lib' / 'libc.a'),
        str(sysroot_dir / 'usr' / 'lib' / 'crtn.o'),
        '-o', str(out_bin),
    ]
    subprocess.run(cmd, check=True)
    return out_bin


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    f = sub.add_parser('fetch')
    f.add_argument('name', choices=sorted(PACKAGES))
    f.add_argument('out')

    s = sub.add_parser('sysroot')
    s.add_argument('--out', required=True)
    s.add_argument('pkgs', nargs='+')

    c = sub.add_parser('chroot')
    c.add_argument('--out', required=True)
    c.add_argument('pkgs', nargs='+')

    e = sub.add_parser('build-exec')
    e.add_argument('--sysroot', required=True)
    e.add_argument('--out', required=True)

    args = ap.parse_args()
    if args.cmd == 'fetch':
        fetch_package(args.name, args.out)
    elif args.cmd == 'sysroot':
        build_sysroot(args.out, args.pkgs)
    elif args.cmd == 'chroot':
        build_chroot(args.out, args.pkgs)
    elif args.cmd == 'build-exec':
        compile_arch_exec(args.out, args.sysroot)
    return 0


if __name__ == '__main__':
    sys.exit(main())
