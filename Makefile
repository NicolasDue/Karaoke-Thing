# Short commands for everyday use. `make` alone prepares new songs, then opens the karaoke.

PROFILE := $(if $(wildcard voice.json),--profile voice.json,)
CONFIG := $(if $(wildcard singfit.toml),--config singfit.toml,)

.PHONY: all sing prepare test

all: prepare sing

# Process every song in songs/source that is new or changed (unchanged ones are skipped).
prepare:
	uv run singfit prepare songs $(CONFIG)

# Open the karaoke with every prepared song.
sing:
	uv run singfit karaoke songs/generated $(PROFILE) $(CONFIG)

test:
	uv run ruff check . && uv run pytest -q
