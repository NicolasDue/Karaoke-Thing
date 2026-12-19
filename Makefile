# Short commands for everyday use. `make` alone prepares new songs, then opens the karaoke.

PROFILE := $(if $(wildcard voice.json),--profile voice.json,)
CONFIG := $(if $(wildcard singfit.toml),--config singfit.toml,)

.PHONY: all sing prepare themes retheme test

all: prepare sing

# Process every song in songs/source that is new or changed (unchanged ones are skipped).
prepare:
	uv run singfit prepare songs $(CONFIG)

# Give each prepared song without one its own colours, emoji and visualizer mood, chosen by
# Mistral (or Claude Haiku, with theme_provider = "anthropic" in singfit.toml). API keys are
# read from the macOS Keychain (services MISTRAL_API_KEY, ANTHROPIC_API_KEY) for this command
# only; for Claude with no key there, an `ant auth login` sign-in is used.
themes:
	k=$$(security find-generic-password -a "$$USER" -s ANTHROPIC_API_KEY -w 2>/dev/null); \
	if [ -n "$$k" ]; then export ANTHROPIC_API_KEY="$$k"; fi; \
	m=$$(security find-generic-password -a "$$USER" -s MISTRAL_API_KEY -w 2>/dev/null); \
	if [ -n "$$m" ]; then export MISTRAL_API_KEY="$$m"; fi; \
	uv run --extra theme singfit prepare songs --theme $(RETHEME) $(CONFIG)

# The same, asking again for songs that already have a theme (one song: make retheme ONLY="Amerika").
retheme:
	$(MAKE) themes RETHEME="--retheme $(if $(ONLY),--only \"$(ONLY)\",)"

# Open the karaoke with every prepared song.
sing:
	uv run singfit karaoke songs/generated $(PROFILE) $(CONFIG)

test:
	uv run ruff check . && uv run pytest -q
