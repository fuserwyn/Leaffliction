# Leaffliction
# The programs of the subject are at the root; the code is in leaffliction/.

PYTHON    ?= python3
DATASET   ?= images
LEARNINGS ?= learnings.zip
IMAGE     ?= leaffliction
PORT      ?= 8042

.PHONY: help install lint test distribution augment transform train sign \
	predict check-signature visual docker-build docker-visual docker-test clean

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

install:
	$(PYTHON) -m pip install -r requirements.txt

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
	$(PYTHON) predict.py learnings/validation -m $(LEARNINGS)

check-signature:
	shasum $(LEARNINGS) | diff - signature.txt && echo "signature OK"

visual:
	$(PYTHON) visualizer/server.py --port $(PORT) --learnings $(LEARNINGS)

docker-build:
	docker build -t $(IMAGE) .

docker-visual: docker-build
	@echo "3D tour: http://127.0.0.1:$(PORT)/tour3d.html"
	docker run --rm -it -e PUBLIC_PORT=$(PORT) -p $(PORT):8000 \
		-v "$(abspath $(LEARNINGS))":/data/learnings.zip:ro $(IMAGE)

docker-test: docker-build
	docker run --rm $(IMAGE) sh -c "python -m flake8 . && python tests/test_layers.py"

clean:
	rm -rf __pycache__ */__pycache__ */*/__pycache__ augmented_directory
