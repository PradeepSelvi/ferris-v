.PHONY: build demo demo-cli linux-demo test lint package

build:
	cargo build --release --features jit

demo: build
	cargo run --release --features jit -- --demo --ui 127.0.0.1:8080 --stats

demo-cli: build
	cargo run --release --features jit -- --demo --stats

linux-demo:
	@if [ ! -f fw_jump.bin ] || [ ! -f Image-sv32 ] || [ ! -f rootfs-sv32.ext2 ]; then \
		if [ -n "$$FERRIS_DEMO_BASE_URL" ]; then \
			echo "Fetching OpenSBI + Linux Sv32 demo bundle from $$FERRIS_DEMO_BASE_URL..."; \
			curl -fL "$$FERRIS_DEMO_BASE_URL/fw_jump.bin" -o fw_jump.bin && \
			curl -fL "$$FERRIS_DEMO_BASE_URL/Image-sv32" -o Image-sv32 && \
			curl -fL "$$FERRIS_DEMO_BASE_URL/rootfs-sv32.ext2" -o rootfs-sv32.ext2; \
		else \
			echo "OpenSBI/Linux images not present locally; launching built-in interactive demo shell..."; \
			exec $(MAKE) demo; \
		fi; \
	fi
	cargo run --release --features jit -- fw_jump.bin --machine virt --ext-c --ext-d \
		--kernel Image-sv32 --disk rootfs-sv32.ext2 --disk-rw --ui 127.0.0.1:8080 --stats

test:
	cargo test --features jit

lint:
	cargo fmt --all -- --check
	cargo clippy --all-targets -- -D warnings
	cargo clippy --features jit --all-targets -- -D warnings

package:
	cargo publish --dry-run
