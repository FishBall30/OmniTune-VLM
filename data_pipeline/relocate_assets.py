"""Manifest-verified image path relocation, without resplitting or overwriting data.

Create the private manifest on the source host. On the destination host, verify
copied assets against it before writing new JSONL files. Windows source paths
can be interpreted on Linux without pretending they are native POSIX paths.
"""
import argparse
import hashlib
import json
import shutil
from copy import deepcopy
from pathlib import Path, PurePosixPath, PureWindowsPath

from .common import read_jsonl, sha256


def portable_root(value):
    root = PureWindowsPath(value) if PureWindowsPath(value).drive or '\\' in value else PurePosixPath(value)
    if not root.is_absolute() or '..' in root.parts:
        raise ValueError('old root must be an absolute path without traversal')
    return root


def relative_asset(value, old_root):
    if not isinstance(value, str) or '\0' in value:
        raise ValueError('image path must be a valid string')
    path = type(old_root)(value)
    if not path.is_absolute() or '..' in path.parts:
        raise ValueError('image path must be absolute without traversal')
    try:
        relative = path.relative_to(old_root)
    except ValueError as exc:
        raise ValueError('image path escapes the declared old root') from exc
    if not relative.parts:
        raise ValueError('image must be a file below old root')
    return PurePosixPath(*relative.parts).as_posix()


def inside_file(root, relative):
    portable = PurePosixPath(relative)
    if portable.is_absolute() or '..' in portable.parts or '\\' in relative or ':' in relative:
        raise ValueError('unsafe relative asset path')
    file = root.joinpath(*portable.parts).resolve()
    if not file.is_relative_to(root.resolve()) or not file.is_file():
        raise ValueError('missing asset or symlink escapes the mapped root')
    return file


def identity_digest(rows):
    # Every field and row order except image path spelling remains invariant.
    stable = [{key: value for key, value in row.items() if key != 'images'} for row in rows]
    return hashlib.sha256(json.dumps(stable, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def write_exclusive(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8', newline='\n') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write('\n')


def build_manifest(input_dir, old_root, output, names=('train.jsonl', 'validation.jsonl', 'test.jsonl')):
    source, output = Path(input_dir).resolve(), Path(output).resolve()
    old = portable_root(str(old_root))
    native = Path(old_root).resolve(strict=True)
    if not native.is_dir() or output.exists():
        raise ValueError('source asset directory required and manifest must not exist')
    manifest = {'schema_version': 1, 'old_root': str(old), 'files': {}, 'assets': {},
                'scope': 'Private transfer manifest; includes local paths, not for public Git'}
    folded = {}
    for name in names:
        if Path(name).name != name or not name.endswith('.jsonl') or name in manifest['files']:
            raise ValueError('input names must be unique JSONL basenames')
        file = source / name
        rows = read_jsonl(file)
        for row in rows:
            images = row.get('images', [])
            if not isinstance(images, list):
                raise ValueError('images must be a list')
            for image in images:
                relative = relative_asset(image, old)
                key = relative.casefold() if isinstance(old, PureWindowsPath) else relative
                if key in folded and folded[key] != relative:
                    raise ValueError('case-colliding asset names are not portable')
                folded[key] = relative
                asset = inside_file(native, relative)
                if relative not in manifest['assets']:
                    manifest['assets'][relative] = {'sha256': sha256(asset), 'bytes': asset.stat().st_size}
                if len(images) == 1 and isinstance(row.get('asset_sha256'), str):
                    if row['asset_sha256'] != manifest['assets'][relative]['sha256']:
                        raise ValueError('asset hash differs from frozen record')
        manifest['files'][name] = {'sha256': sha256(file), 'records': len(rows),
                                   'identity_sha256': identity_digest(rows)}
    write_exclusive(output, manifest)
    return manifest


def relocate(input_dir, manifest_path, new_root, output_dir, *, copy_assets=False):
    source = Path(input_dir).resolve(strict=True)
    target, output = Path(new_root).resolve(), Path(output_dir).resolve()
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf8'))
    if manifest.get('schema_version') != 1:
        raise ValueError('unsupported relocation manifest')
    old = portable_root(manifest['old_root'])
    if output.exists() or output.is_relative_to(source):
        raise ValueError('output must be a new directory outside the input directory')
    if target == output or output.is_relative_to(target) or target.is_relative_to(output):
        raise ValueError('asset and JSONL output directories must not overlap')
    if copy_assets:
        native_old = Path(str(old)).resolve(strict=True)
        if target.exists() or target.is_relative_to(native_old) or native_old.is_relative_to(target):
            raise ValueError('copy destination must be new and outside the source asset root')
        checking_root = native_old
    else:
        checking_root = target.resolve(strict=True)
        if not checking_root.is_dir():
            raise ValueError('target asset root must be a directory')
    checked_assets = {}
    for relative, expected in manifest['assets'].items():
        asset = inside_file(checking_root, relative)
        if sha256(asset) != expected['sha256'] or asset.stat().st_size != expected['bytes']:
            raise ValueError('asset checksum or size mismatch')
        checked_assets[relative] = asset
    rewritten, references = {}, set()
    for name, expected in manifest['files'].items():
        if Path(name).name != name or not name.endswith('.jsonl'):
            raise ValueError('unsafe input filename in manifest')
        original = source / name
        if sha256(original) != expected['sha256']:
            raise ValueError('source JSONL changed since manifest creation')
        rows = read_jsonl(original)
        replacement = deepcopy(rows)
        for row in replacement:
            if 'images' in row:
                images = []
                for image in row['images']:
                    relative = relative_asset(image, old)
                    if relative not in checked_assets:
                        raise ValueError('referenced asset is absent from manifest')
                    references.add(relative)
                    images.append(str(target.joinpath(*PurePosixPath(relative).parts)))
                row['images'] = images
        if identity_digest(replacement) != expected['identity_sha256'] or len(rows) != expected['records']:
            raise ValueError('record identity or order mismatch')
        rewritten[name] = replacement
    if references != set(checked_assets):
        raise ValueError('manifest contains unreferenced assets')
    # No outputs have been created until all source/target checks above pass.
    if copy_assets:
        target.mkdir(parents=True, exist_ok=False)
        for relative, asset in checked_assets.items():
            destination = target.joinpath(*PurePosixPath(relative).parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with asset.open('rb') as reader, destination.open('xb') as writer:
                shutil.copyfileobj(reader, writer)
            if sha256(destination) != manifest['assets'][relative]['sha256']:
                raise ValueError('copied asset checksum mismatch; preserve failed attempt directory')
    output.mkdir(parents=True, exist_ok=False)
    report = {'schema_version': 1, 'status': 'verified', 'asset_count': len(checked_assets),
              'asset_bytes': sum(a['bytes'] for a in manifest['assets'].values()),
              'assets_copied': copy_assets, 'source_manifest_sha256': sha256(manifest_path), 'files': {},
              'invariants': ['all non-image-path fields and row order preserved',
                             'image order preserved', 'all mapped assets verified against SHA256',
                             'source JSONL files unchanged', 'no repartitioning or training performed']}
    for name, rows in rewritten.items():
        destination = output / name
        with destination.open('x', encoding='utf8', newline='\n') as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        if sha256(source / name) != manifest['files'][name]['sha256']:
            raise ValueError('source changed during relocation; preserve failed attempt directory')
        report['files'][name] = {'records': len(rows), 'source_sha256': manifest['files'][name]['sha256'],
                                 'output_sha256': sha256(destination), 'identity_sha256': identity_digest(rows)}
    write_exclusive(output / 'relocation_report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('manifest')
    prepare.add_argument('input_dir')
    prepare.add_argument('--old-root', required=True)
    prepare.add_argument('--output', required=True)
    prepare.add_argument('--file', action='append')
    move = commands.add_parser('relocate')
    move.add_argument('input_dir')
    move.add_argument('--manifest', required=True)
    move.add_argument('--new-root', required=True)
    move.add_argument('--output-dir', required=True)
    move.add_argument('--copy-assets', action='store_true')
    args = parser.parse_args()
    if args.command == 'manifest':
        result = build_manifest(args.input_dir, args.old_root, args.output,
                                args.file or ('train.jsonl', 'validation.jsonl', 'test.jsonl'))
        print(json.dumps({'manifest_created': True, 'assets': len(result['assets']),
                          'records': sum(f['records'] for f in result['files'].values())}))
    else:
        result = relocate(args.input_dir, args.manifest, args.new_root, args.output_dir, copy_assets=args.copy_assets)
        print(json.dumps(result))


if __name__ == '__main__':
    main()
