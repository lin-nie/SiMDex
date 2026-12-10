"""The files that scripts/build_space.py writes for the Hugging Face Space (no data needed)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _builder():
    spec = importlib.util.spec_from_file_location("build_space", ROOT / "scripts" / "build_space.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_space_app_imports_spaces_first_and_has_a_gpu_function():
    b = _builder()
    src = b.APP.format(data_repo="owner/data", data_revision="v2", featured="task / episode 0", repo_url=None,
                       credits=b.CREDITS)
    compile(src, "app.py", "exec")
    imports = [line for line in src.splitlines() if line.startswith(("import ", "from "))]
    assert imports[0].startswith("import spaces")        # ZeroGPU: before anything imports torch
    assert "\n@spaces.GPU\ndef " in src                   # ZeroGPU stops at startup without one
    assert 'language.encode(["warm up"], device="cpu")' in src
    # plain files at a fixed revision: the hub cache's symbolic links are refused by Gradio's file checks
    assert src.count("local_dir=DATA_DIR") == 2 and src.count("revision=DATA_REVISION") == 2
    assert "DATA_REVISION = os.environ.get(\"SIMDEX_DATA_REVISION\", 'v2')" in src


def test_space_requirements_pin_a_zerogpu_torch(monkeypatch):
    b = _builder()
    monkeypatch.setattr(b.metadata, "version", lambda name: "1.0")
    req = b.requirements().splitlines()
    assert f"torch=={b.ZEROGPU_TORCH}" in req
    assert [line.split()[0] for line in req if line.startswith("spaces")] == ["spaces"]   # ZeroGPU pins it
    assert not any("+cpu" in line or "index-url" in line for line in req)


def test_credits_name_the_egodex_licence_as_apple_does():
    b = _builder()
    assert "CC BY-NC-ND](https://github.com/apple-aiml-research/ml-egodex#license) terms" in b.CREDITS
    assert "BY-NC-ND 4.0" not in b.CREDITS
