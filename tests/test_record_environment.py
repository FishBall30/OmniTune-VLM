from types import SimpleNamespace

from scripts import record_run


def distribution(name, version):
    return SimpleNamespace(metadata={"Name": name}, version=version)


def test_environment_uses_resolver_not_last_visible_distribution(monkeypatch):
    virtual_numpy = distribution("numpy", "1.26.4")
    virtual_pillow = distribution("Pillow", "11.2.1")
    virtual_extra = distribution("Fake.Pkg", "2.0")
    system_numpy = distribution("numpy", "2.5.4")
    system_pillow = distribution("pillow", "13.0.0")
    system_extra = distribution("fake_pkg", "3.0")
    visible = [virtual_numpy, virtual_pillow, virtual_extra,
               system_numpy, system_pillow, system_extra, distribution(None, "ignored")]
    selected = {"numpy": virtual_numpy, "pillow": virtual_pillow, "fake-pkg": virtual_extra}
    resolutions = []

    def resolve(name):
        resolutions.append(name)
        return selected[name]

    monkeypatch.setattr(record_run.importlib.metadata, "distributions", lambda: iter(visible))
    monkeypatch.setattr(record_run.importlib.metadata, "distribution", resolve)
    report = record_run.environment_packages()
    assert report["packages"] == {"numpy": "1.26.4", "Pillow": "11.2.1", "Fake.Pkg": "2.0"}
    assert resolutions == ["fake-pkg", "numpy", "pillow"]
    assert report["duplicate_distributions"]["numpy"] == [
        {"name": "numpy", "version": "1.26.4"}, {"name": "numpy", "version": "2.5.4"}]
    assert report["duplicate_distributions"]["fake-pkg"] == [
        {"name": "Fake.Pkg", "version": "2.0"}, {"name": "fake_pkg", "version": "3.0"}]
    # Every candidate contains only package metadata, never filesystem paths.
    assert all(set(row) == {"name", "version"}
               for rows in report["duplicate_distributions"].values() for row in rows)
    assert report["package_resolution_errors"] == {}


def test_environment_records_unresolvable_metadata_without_guessing(monkeypatch):
    single = distribution("single", "1.0")
    same_copy = distribution("single", "1.0")
    missing = distribution("removed", "9.0")
    monkeypatch.setattr(record_run.importlib.metadata, "distributions",
                        lambda: iter([single, same_copy, missing]))

    def resolve(name):
        if name == "removed":
            raise record_run.importlib.metadata.PackageNotFoundError(name)
        return single

    monkeypatch.setattr(record_run.importlib.metadata, "distribution", resolve)
    report = record_run.environment_packages()
    assert report["packages"] == {"single": "1.0"}
    assert len(report["duplicate_distributions"]["single"]) == 2
    assert report["package_resolution_errors"] == {"removed": "PackageNotFoundError"}
