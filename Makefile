PYTHON ?= python3
RECEIPTS ?= runs/verification
BENCH_REPORT ?= runs/benchmark.json
# Normalize wheel member dates to the release day, overridable by the builder.
SOURCE_DATE_EPOCH ?= 1798329600
BLOOD_ROOT := $(CURDIR)/.tools/blood-0.0.25
BLOOD ?= $(if $(wildcard $(BLOOD_ROOT)/blood),$(BLOOD_ROOT)/blood,blood)
export BLOOD_CPU ?= generic
export HEMATRAIN_PYTHON := $(shell command -v $(PYTHON))

.PHONY: build toolchain check test smoke demo recover bench parity package verify
.NOTPARALLEL: verify

build:
	@"$(BLOOD)" --version | grep -E '^blood 0\.0\.25 '
	mkdir -p bin
	cd conductor && "$(BLOOD)" build --release -o ../bin/hematrain

toolchain:
	$(PYTHON) tools/blood_toolchain.py

check:
	cd conductor && "$(BLOOD)" lint && "$(BLOOD)" check && "$(BLOOD)" test
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

test: build check
	$(PYTHON) -m pytest -q

smoke: build
	bin/hematrain plan examples/local.json
	bin/hematrain probe examples/local.json

demo: smoke
	bin/hematrain run examples/local.json
	bin/hematrain run examples/grpo.json

recover: build
	mkdir -p "$(RECEIPTS)"
	$(PYTHON) -m tools.recovery --report "$(RECEIPTS)/replay-ddp.json"
	$(PYTHON) -m tools.recovery --fp16 --async-checkpoint --report "$(RECEIPTS)/replay-fp16.json"
	$(PYTHON) -m tools.recovery --strategy fsdp --async-checkpoint --report "$(RECEIPTS)/replay-fsdp.json"
	$(PYTHON) -m tools.recovery --strategy hsdp --async-checkpoint --report "$(RECEIPTS)/replay-hsdp.json"
	$(PYTHON) -m tools.recovery --strategy diloco --report "$(RECEIPTS)/replay-diloco.json"
	$(PYTHON) -m tools.recovery --prefix-sharing --compression int12 --async-checkpoint --report "$(RECEIPTS)/replay-int12.json"

bench: build
	mkdir -p "$(dir $(BENCH_REPORT))"
	$(PYTHON) -m benchmarks.compare --report "$(BENCH_REPORT)"

parity: build
	mkdir -p "$(RECEIPTS)"
	$(PYTHON) -m tools.parity --report "$(RECEIPTS)/parity.json"
	$(PYTHON) -m tools.parity --resize --report "$(RECEIPTS)/resize.json"
	$(PYTHON) -m tools.diloco_parity --report "$(RECEIPTS)/diloco-parity.json"

verify: test demo parity recover
	$(PYTHON) -m tools.recovery --job examples/grpo.json --strategy ddp --report "$(RECEIPTS)/replay-grpo.json"
	$(PYTHON) -m tools.recovery --job examples/grpo.json --fp16 --async-checkpoint --report "$(RECEIPTS)/replay-fp16-grpo.json"
	$(PYTHON) -m tools.diloco_parity --grpo --report "$(RECEIPTS)/grpo-diloco-parity.json"
	$(PYTHON) -m tools.recovery --job examples/grpo.json --strategy diloco --async-checkpoint --report "$(RECEIPTS)/replay-diloco-grpo.json"
	$(PYTHON) -m tools.recovery --job examples/grpo.json --compression int8 --prefix-sharing --async-checkpoint --report "$(RECEIPTS)/replay-int8-grpo.json"
	$(PYTHON) -m tools.recovery --job examples/grpo.json --strategy fsdp --prefix-sharing --retain-rollout-weights --async-checkpoint --report "$(RECEIPTS)/replay-fsdp-grpo.json"

package:
	SOURCE_DATE_EPOCH="$(SOURCE_DATE_EPOCH)" uv build --sdist --wheel
	$(PYTHON) -m tools.release $(LAUNCHERS)
