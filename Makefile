# Leaffliction
# The programs of the subject are at the root; the code is in leaffliction/.
# On 42 computers .school.env (written by `make school`) is loaded here: caches in sgoinfre, DOCKER_HOST.
-include .school.env

PYTHON    ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
SHA1      := $(shell command -v shasum >/dev/null 2>&1 && echo shasum || echo sha1sum)
L         ?=
D         ?=
E         ?= 15
FORCE     ?=
DATASET   ?= images
LEARNINGS ?= learnings.zip
IMAGE     ?= leaffliction
PORT      ?= 8042

.PHONY: help install lint test check distribution augment transform train sign \
	predict check-signature visual docker-build docker-visual docker-test clean \
	school school-docker purge free-home train-school train-log share

help:
	@echo "make install          pip install -r requirements.txt"
	@echo "make lint             flake8 on the whole project (as at the defense)"
	@echo "make test             unit tests of every layer"
	@echo "make distribution     ./Distribution.py $(DATASET)"
	@echo "make augment          balance $(DATASET) into augmented_directory/"
	@echo "make transform        transformations of one image"
	@echo "make train            train on $(DATASET) -> learnings/ + learnings.zip (no signature)"
	@echo "make sign             train and write signature.txt (the learnings you turn in)"
	@echo "make predict          accuracy on learnings/validation"
	@echo "make check-signature  sha1 of $(LEARNINGS) vs signature.txt"
	@echo "make visual           3D tour on http://127.0.0.1:$(PORT)"
	@echo "make docker-visual    the same in Docker ($(LEARNINGS) is mounted read-only)"
	@echo "make docker-test      lint + tests in Docker"
	@echo "make check            signature + lint + tests"
	@echo
	@echo " 42 school computers (heavy data in sgoinfre, see scripts/school_setup.sh --help)"
	@echo "make school L=learnings.zip [D=leaves.zip]   venv + data into sgoinfre, links here"
	@echo "make school-docker L=...  the same + Docker image (store moved out of home)"
	@echo "make purge            after the defense: remove what make school created"
	@echo "make free-home        home full? pip cache + CUDA torch out of ~/.local (asks first)"
	@echo "make train-school     before the defense: train on CPU, sign, zip to sgoinfre, push signature"
	@echo "                      (E=epochs, FORCE=1 to replace a learnings.zip; scripts/school_train.sh --help)"
	@echo "make train-log        follow the training again (and finish it if the terminal was closed)"
	@echo "make share            put the signed zip where the evaluator's computer can read it"

# CPU torch first: a plain `pip install torch` on Linux pulls the CUDA build (~3 GB).
# Outside a virtualenv on Linux it refuses: on a 42 computer that fills home; use `make school`.
install:
	@[ -n "$$VIRTUAL_ENV" ] || [ -x .venv/bin/python ] || [ "$$(uname -s)" != Linux ] || \
		{ echo "no virtualenv: on a 42 computer run  make school  (a plain install fills home)"; exit 1; }
	$(PYTHON) -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
	$(PYTHON) -m pip install --no-cache-dir -r requirements.txt

lint:
	$(PYTHON) -m flake8 .

test:
	$(PYTHON) tests/test_layers.py

distribution:
	$(PYTHON) Distribution.py $(DATASET)

augment:
	$(PYTHON) Augmentation.py $(DATASET)

transform:
	$(PYTHON) Transformation.py "$(DATASET)/Apple_rust/image (1).JPG"

train:
	$(PYTHON) train.py $(DATASET)

sign:
	$(PYTHON) train.py $(DATASET) --sign

predict:
	@[ -f $(LEARNINGS) ] || { echo "$(LEARNINGS) not found: it is not in git (copy the signed one here,"; echo "  on a 42 computer: make school L=/sgoinfre/goinfre/Perso/$$USER/learnings.zip). Do not retrain: the hash would change."; exit 1; }
	$(PYTHON) predict.py learnings/validation -m $(LEARNINGS)

check-signature:
	@[ -f $(LEARNINGS) ] || { echo "$(LEARNINGS) not found: it is not in git (copy the signed one here,"; echo "  on a 42 computer: make school L=/sgoinfre/goinfre/Perso/$$USER/learnings.zip). Do not retrain: the hash would change."; exit 1; }
	$(SHA1) $(LEARNINGS) | diff - signature.txt && echo "signature OK"

check: check-signature lint test

visual:
	@[ -f $(LEARNINGS) ] || { echo "$(LEARNINGS) not found: it is not in git (copy the signed one here,"; echo "  on a 42 computer: make school L=/sgoinfre/goinfre/Perso/$$USER/learnings.zip). Do not retrain: the hash would change."; exit 1; }
	$(PYTHON) visualizer/server.py --port $(PORT) --learnings $(LEARNINGS)

docker-build:
	docker build -t $(IMAGE) .

docker-visual: docker-build
	@echo "3D tour: http://127.0.0.1:$(PORT)/tour3d.html"
	docker run --rm -it -e PUBLIC_PORT=$(PORT) -p $(PORT):8000 \
		-v "$(or $(realpath $(LEARNINGS)),$(abspath $(LEARNINGS)))":/data/learnings.zip:ro $(IMAGE)

docker-test: docker-build
	docker run --rm $(IMAGE) sh -c "python -m flake8 . && python tests/test_layers.py"

clean:
	rm -rf __pycache__ */__pycache__ */*/__pycache__ augmented_directory

SCHOOL = ./scripts/school_setup.sh $(if $(L),--learnings "$(L)",) $(if $(D),--leaves "$(D)",)

school:
	$(SCHOOL)

school-docker:
	$(SCHOOL) --docker

purge:
	./scripts/school_setup.sh --uninstall

free-home:
	./scripts/school_setup.sh --free-home

train-school:
	./scripts/school_train.sh --epochs $(E) $(if $(FORCE),--force,)

train-log:
	./scripts/school_train.sh --log

share:
	./scripts/school_train.sh --share
