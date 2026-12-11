"""The release settings: the PyPI name, the version, the install line in the README, the publish
workflow that PyPI's Trusted Publishing expects (file name, trigger, environment, permissions) and
the workflow that runs the tests on every push and pull request."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

import simdex
from simdex import cli

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "publish.yml"
TESTS_WORKFLOW = ROOT / ".github" / "workflows" / "test.yml"


def test_the_package_is_pysimdex_and_its_version_comes_from_the_module(capsys):
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert re.search(r'^name = "pysimdex"$', pyproject, re.M)
    assert re.search(r'^dynamic = \["version"\]$', pyproject, re.M)
    assert 'version = { attr = "simdex.__version__" }' in pyproject
    assert re.search(r'^simdex = "simdex\.cli:main"$', pyproject, re.M)      # the command keeps its name
    assert re.fullmatch(r"\d+\.\d+\.\d+", simdex.__version__)
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"simdex {simdex.__version__} (pysimdex)"


def test_the_readme_and_the_notebook_install_pysimdex():
    readme = (ROOT / "README.md").read_text()
    assert "pip install pysimdex" in readme
    assert "pip install git+" not in readme and "pip install simdex" not in readme
    for notebook in sorted((ROOT / "notebooks").glob("*.ipynb")):
        text = notebook.read_text()
        assert "pip install -q pysimdex" in text and "git+" not in text, notebook.name


def test_the_readme_opens_a_notebook_of_this_repository_in_colab():
    readme = (ROOT / "README.md").read_text()
    links = re.findall(r"https://colab\.research\.google\.com/github/lin-nie/SiMDex/blob/main/(notebooks/[\w.-]+\.ipynb)",
                       readme)
    assert links and all((ROOT / link).exists() for link in links), links


@pytest.mark.skipif(not WORKFLOW.exists(), reason="the workflow is in the repository, not in the source distribution")
def test_the_publish_workflow_is_the_one_pypi_trusts():
    wf = yaml.safe_load(WORKFLOW.read_text())
    on = wf[True] if True in wf else wf["on"]                    # YAML 1.1 reads the key `on` as True
    assert on == {"push": {"tags": ["v*"]}}                      # only version tags publish
    assert wf["permissions"] == {}
    build, publish = wf["jobs"]["build"], wf["jobs"]["publish"]
    assert build["permissions"] == {"contents": "read"}
    assert publish["needs"] == "build"
    assert publish["environment"]["name"] == "pypi"
    assert publish["permissions"] == {"id-token": "write"}
    uses = [s["uses"] for job in (build, publish) for s in job["steps"] if "uses" in s]
    assert all(re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", u) for u in uses), uses   # pinned to commits
    assert uses[-1].startswith("pypa/gh-action-pypi-publish@")
    withs = [s.get("with") or {} for job in (build, publish) for s in job["steps"]]
    assert not any("password" in w or "token" in w for w in withs)   # Trusted Publishing: no token
    assert "secrets." not in WORKFLOW.read_text()
    checks = "\n".join(s.get("run", "") for s in build["steps"])
    assert 'pysimdex-${version}-py3-none-any.whl' in checks and "twine check --strict" in checks


@pytest.mark.skipif(not TESTS_WORKFLOW.exists(), reason="the workflow is in the repository, not in the source distribution")
def test_the_tests_run_on_every_push_and_pull_request_with_three_pythons():
    wf = yaml.safe_load(TESTS_WORKFLOW.read_text())
    on = wf[True] if True in wf else wf["on"]
    # every branch (tags only publish) and every pull request, with `pull_request` (no pull_request_target)
    assert on == {"push": {"branches": ["**"]}, "pull_request": None}
    assert wf["permissions"] == {}
    assert set(wf["jobs"]) == {"test", "sdist"}
    for job in wf["jobs"].values():
        assert job["runs-on"] == "ubuntu-latest" and job["permissions"] == {"contents": "read"}
        uses = [s["uses"] for s in job["steps"] if "uses" in s]
        assert all(re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", u) for u in uses), uses   # pinned to commits
        assert (job["steps"][0].get("with") or {}).get("persist-credentials") is False
        runs = "\n".join(s.get("run", "") for s in job["steps"])
        assert '".[test]"' in runs and "python -m pytest -q -rs tests" in runs
    job = wf["jobs"]["test"]
    assert job["strategy"]["matrix"]["python"] == ["3.10", "3.11", "3.12"]
    assert job["strategy"]["fail-fast"] is False
    sdist = wf["jobs"]["sdist"]["steps"]                         # the tests again, from the source distribution
    assert "python -m build --sdist" in sdist[2]["run"]
    assert all(s.get("working-directory") == "${{ runner.temp }}/sdist" for s in sdist[3:])
    assert "secrets." not in TESTS_WORKFLOW.read_text()
