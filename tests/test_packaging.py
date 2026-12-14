"""The supported Python versions and dependency floors are declared in
several places. These tests keep them consistent with each other."""
import re
import tomllib
from pathlib import Path
from unittest import TestCase

from hamcrest import (
    assert_that,
    contains_exactly,
    contains_string,
    equal_to,
    has_item,
    is_not,
)

ROOT = Path(__file__).resolve().parent.parent
MIN_PYTHON = (3, 11)


def _read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def _project():
    return tomllib.loads(_read("pyproject.toml"))["project"]


def _versions(text):
    """('3.11', '3.12', ...) in order of appearance, as tuples of ints."""
    return [tuple(int(x) for x in v.split("."))
            for v in re.findall(r"\b3\.\d+\b", text)]


def _ci_matrix():
    match = re.search(r"python-version:\s*\[([^\]]*)\]", _read(
        ".github/workflows/build-test.yml"))
    return _versions(match.group(1))


def _classifier_versions():
    prefix = "Programming Language :: Python :: "
    return [tuple(int(x) for x in c[len(prefix):].split("."))
            for c in _project()["classifiers"]
            if re.fullmatch(re.escape(prefix) + r"3\.\d+", c)]


def _floor(requirement_list, name):
    for req in requirement_list:
        match = re.match(rf"{name}>=([\d.]+)", req)
        if match:
            return tuple(int(x) for x in match.group(1).split("."))
    raise AssertionError(f"no floor for {name}")


class PackagingMetadataTest(TestCase):
    def test_requires_python_matches_oldest_supported(self):
        assert_that(_project()["requires-python"],
                    equal_to(">=%d.%d" % MIN_PYTHON))

    def test_classifiers_match_ci_matrix(self):
        assert_that(_classifier_versions(), equal_to(_ci_matrix()))

    def test_ci_matrix_covers_3_11_to_3_15(self):
        assert_that(_ci_matrix(),
                    contains_exactly(*[(3, m) for m in range(11, 16)]))

    def test_tox_envlist_matches_ci_matrix(self):
        envlist = re.search(r"envlist\s*=\s*(.*)", _read("tox.ini")).group(1)
        assert_that(re.findall(r"py(\d)(\d+)", envlist),
                    equal_to([(str(a), str(b)) for a, b in _ci_matrix()]))
        assert_that(envlist, is_not(contains_string("py27")))

    def test_readme_does_not_list_versions_that_can_drift(self):
        line = next(x for x in _read("README.md").splitlines()
                    if x.startswith("Requires Python"))
        assert_that(_versions(line), equal_to([MIN_PYTHON]))


class DependencyFloorTest(TestCase):
    def test_floors_are_modern(self):
        deps = _project()["dependencies"]
        assert_that(_floor(deps, "numpy"), equal_to((1, 26)))
        assert_that(_floor(deps, "pandas"), equal_to((2, 1)))

    def test_requirements_txt_matches_pyproject(self):
        reqs = _read("requirements.txt").split()
        deps = _project()["dependencies"]
        for name in ("numpy", "pandas"):
            assert_that(_floor(reqs, name), equal_to(_floor(deps, name)))

    def test_ci_tests_the_floor(self):
        workflow = _read(".github/workflows/build-test.yml")
        assert_that(workflow, contains_string("numpy==1.26.*"))
        assert_that(workflow, contains_string("pandas==2.1.*"))
        assert_that(re.findall(r"^  ([\w-]+):\s*$", workflow, re.M),
                    has_item("min-versions"))
