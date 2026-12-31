PY ?= python3

.PHONY: install test doctor gates-pilot gates-ptbxl gates-mimic pilot clean

install:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest

doctor:
	$(PY) -m site_signature.cli doctor --root $${DATA_ROOT:-/media/kioxia}

gates-pilot: 
	$(PY) -m site_signature.cli gates --dataset synthetic --out reports

gates-ptbxl:
	$(PY) -m site_signature.cli gates --dataset ptbxl --data-root $${PTBXL_ROOT} --out reports

gates-mimic:
	$(PY) -m site_signature.cli gates --dataset mimic --data-root $${MIMIC_ECG_ROOT} --out reports

pilot:
	$(PY) -m site_signature.cli pilot --out reports

clean:
	rm -rf .pytest_cache src/*.egg-info reports/*.json reports/*.md
