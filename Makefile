# `make check` must pass before every commit: unit tests of the descriptor maths and
# the pool builder, the format checker on its good/bad samples and on every converted
# file under SIMDEX_WORK, and an end-to-end smoke test on a small EgoDex pool compared
# with the archive in tests/data/ (the last two are skipped when the data is absent).
.PHONY: check demo
check:
	python -m pytest -q tests

# the demo page on http://127.0.0.1:7860 (this machine only), after downloading a small example
demo:
	python -m simdex.demo
