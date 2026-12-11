import json
from pathlib import PureWindowsPath

import pytest

from data_pipeline.common import read_jsonl, sha256, write_jsonl
from data_pipeline.relocate_assets import build_manifest, relative_asset, relocate


def fixture(tmp_path):
    assets = tmp_path / 'source pictures 中文'
    assets.mkdir()
    first, second = assets / 'first frame.dat', assets / '末帧.dat'
    first.write_bytes(b'first-original-bytes')
    second.write_bytes(b'second-original-bytes')
    source = tmp_path / 'source splits'
    source.mkdir()
    rows = [{'id': 'video-1', 'group_id': 'same-video', 'source': 'domain',
             'prompt': 't=0 <image> t=2 <image> what changed?', 'response': 'label',
             'images': [str(first), str(second)], 'timestamps': [0, 2]},
            {'id': 'text-2', 'group_id': 'text-2', 'source': 'text', 'prompt': 'text?', 'response': 'answer'}]
    write_jsonl(source / 'train.jsonl', rows)
    write_jsonl(source / 'validation.jsonl', [])
    write_jsonl(source / 'test.jsonl', [])
    manifest = tmp_path / 'private_manifest.json'
    build_manifest(source, str(assets), manifest)
    return source, assets, manifest


def test_copy_keeps_input_bytes_and_all_non_path_fields(tmp_path):
    source, assets, manifest = fixture(tmp_path)
    originals = {file.name: file.read_bytes() for file in source.iterdir()}
    before = read_jsonl(source / 'train.jsonl')
    target, output = tmp_path / 'target pictures 新', tmp_path / 'new splits'
    result = relocate(source, manifest, target, output, copy_assets=True)
    after = read_jsonl(output / 'train.jsonl')
    assert {file.name: file.read_bytes() for file in source.iterdir()} == originals
    assert [{k: v for k, v in r.items() if k != 'images'} for r in before] == [
        {k: v for k, v in r.items() if k != 'images'} for r in after]
    assert after[0]['images'] == [str(target / 'first frame.dat'), str(target / '末帧.dat')]
    assert sha256(target / 'first frame.dat') == sha256(assets / 'first frame.dat')
    assert result['asset_count'] == 2 and result['files']['train.jsonl']['records'] == 2
    with pytest.raises(ValueError, match='new directory'):
        relocate(source, manifest, target, output)
    with pytest.raises(ValueError, match='must not exist'):
        build_manifest(source, str(assets), manifest)


def test_windows_source_strings_are_portable_without_native_windows(tmp_path):
    source, assets, manifest = fixture(tmp_path)
    rows = read_jsonl(source / 'train.jsonl')
    rows[0]['images'] = [r'C:\old root\子目录\a.png', r'C:\old root\子目录\b.png']
    write_jsonl(source / 'train.jsonl', rows)
    data = json.loads(manifest.read_text(encoding='utf8'))
    data['old_root'] = r'C:\old root'
    data['files']['train.jsonl']['sha256'] = sha256(source / 'train.jsonl')
    data['assets'] = {'子目录/a.png': data['assets']['first frame.dat'],
                      '子目录/b.png': data['assets']['末帧.dat']}
    manifest.write_text(json.dumps(data), encoding='utf8')
    target = tmp_path / 'linux mounted data'
    (target / '子目录').mkdir(parents=True)
    (target / '子目录/a.png').write_bytes((assets / 'first frame.dat').read_bytes())
    (target / '子目录/b.png').write_bytes((assets / '末帧.dat').read_bytes())
    output = tmp_path / 'relocated'
    relocate(source, manifest, target, output)
    assert read_jsonl(output / 'train.jsonl')[0]['images'] == [str(target / '子目录/a.png'), str(target / '子目录/b.png')]


@pytest.mark.parametrize('image', [r'C:\old root\..\outside.png', r'C:\old root suffix\x.png',
                                  r'D:\old root\x.png', r'\old root\x.png', 'relative.png'])
def test_rejects_lexical_escape_and_ambiguous_windows_paths(image):
    with pytest.raises(ValueError):
        relative_asset(image, PureWindowsPath(r'C:\old root'))


@pytest.mark.parametrize('failure', ['missing', 'corrupt', 'input_changed'])
def test_fails_before_writing_when_input_or_asset_is_wrong(tmp_path, failure):
    source, assets, manifest = fixture(tmp_path)
    if failure == 'missing':
        (assets / 'first frame.dat').unlink()
    elif failure == 'corrupt':
        (assets / 'first frame.dat').write_bytes(b'wrong')
    else:
        with (source / 'train.jsonl').open('a') as handle:
            handle.write('\n')
    output, target = tmp_path / 'output', tmp_path / 'target'
    with pytest.raises(ValueError):
        relocate(source, manifest, target, output, copy_assets=True)
    assert not output.exists() and not target.exists()


def test_rejects_existing_copy_destination_and_nested_output(tmp_path):
    source, assets, manifest = fixture(tmp_path)
    target = tmp_path / 'existing'
    target.mkdir()
    (target / 'sentinel').write_text('do not alter')
    with pytest.raises(ValueError, match='destination must be new'):
        relocate(source, manifest, target, tmp_path / 'output', copy_assets=True)
    assert (target / 'sentinel').read_text() == 'do not alter'
    with pytest.raises(ValueError, match='outside the input'):
        relocate(source, manifest, assets, source / 'nested')


def test_rejects_symlink_asset_escape(tmp_path):
    source, assets, manifest = fixture(tmp_path)
    external = tmp_path / 'external.dat'
    external.write_bytes((assets / 'first frame.dat').read_bytes())
    (assets / 'first frame.dat').unlink()
    try:
        (assets / 'first frame.dat').symlink_to(external)
    except OSError:
        pytest.skip('symlink creation unavailable on this host')
    with pytest.raises(ValueError, match='symlink escapes'):
        relocate(source, manifest, tmp_path / 'target', tmp_path / 'output', copy_assets=True)


def test_manifest_checks_frozen_single_image_hash(tmp_path):
    source, assets, manifest = fixture(tmp_path)
    rows = read_jsonl(source / 'train.jsonl')
    rows[0]['images'] = rows[0]['images'][:1]
    rows[0]['asset_sha256'] = '0' * 64
    write_jsonl(source / 'train.jsonl', rows)
    with pytest.raises(ValueError, match='frozen record'):
        build_manifest(source, str(assets), tmp_path / 'new-manifest.json')
    assert not (tmp_path / 'new-manifest.json').exists()
