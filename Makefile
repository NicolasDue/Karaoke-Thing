# Short commands for everyday use. `make` alone prepares new songs, then opens the karaoke.

PROFILE := $(if $(wildcard voice.json),--profile voice.json,)
CONFIG := $(if $(wildcard singfit.toml),--config singfit.toml,)

.PHONY: all sing prepare themes test

all: prepare sing

# Process every song in songs/source that is new or changed (unchanged ones are skipped).
prepare:
	uv run singfit prepare songs $(CONFIG)

# Give each prepared song without one its own colours and emoji, chosen by Mistral. The API key
# is read from the macOS Keychain (service MISTRAL_API_KEY) for this command only.
themes:
	MISTRAL_API_KEY="$$(security find-generic-password -a "$$USER" -s MISTRAL_API_KEY -w)" \
		uv run singfit prepare songs --theme $(CONFIG)

# Open the karaoke with every prepared song.
sing:
	uv run singfit karaoke songs/generated $(PROFILE) $(CONFIG)

test:
	uv run ruff check . && uv run pytest -q
