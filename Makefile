# Thin wrapper over tasks.py so the same targets work with or without GNU make.
PY ?= python
.PHONY: help install test lint fmt smoke search serve data validate-data index eval-dev
help install test lint fmt smoke search serve data validate-data index eval-dev:
	$(PY) tasks.py $@
