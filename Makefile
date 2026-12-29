.PHONY: all build debug check clean profile bench rsession rclone \
	rsetup rprofile rcheck rshowcommit info rinfo

CMAKE := cmake

BUILD_DIR := build
BENCHMARK_DIR := benchmark_results

SESSION := sgemm
# keep ssh connection alive for the fast reconnects
GPU := T4
SSH := ssh -o ProxyCommand='colab ssh --proxy-mode -s $(SESSION) --gpu $(GPU)' \
	   -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
	   -o ControlMaster=auto -o ControlPath=/tmp/ssh-colab-$(SESSION) \
	   -o ControlPersist=10m \
	   root@colab
RDIR := /content/sgemm
REPO_URL := https://github.com/dmalt/cuda-sgemm-ladder.git
SIZE ?= 4096

all: build

build:
	@mkdir -p $(BUILD_DIR)
	@cd $(BUILD_DIR) && \
		$(CMAKE) -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_FLAGS="-lineinfo" ..
	@$(MAKE) -C $(BUILD_DIR)

debug:
	@mkdir -p $(BUILD_DIR)
	@cd $(BUILD_DIR) && $(CMAKE) -DCMAKE_BUILD_TYPE=Debug ..
	@$(MAKE) -C $(BUILD_DIR)

check: build
	@$(BUILD_DIR)/sgemm $(KERNEL) --check --size $(SIZE)
info: build
	@$(BUILD_DIR)/sgemm --info

clean:
	@rm -rf $(BUILD_DIR)


# Usage: make profile KERNEL=<id> PREFIX=<optional string>
profile: build
	@ncu --set full \
		--export $(BENCHMARK_DIR)/$(PREFIX)kernel_$(KERNEL) \
		--force-overwrite $(BUILD_DIR)/sgemm \
		$(KERNEL) --size $(SIZE)

bench: build
	@$(BUILD_DIR)/sgemm $(KERNEL) --bench --size $(SIZE)

# REMOTE COMMANDS FOR RUNNING ON GOOGLE COLAB. REQUIRE THE COLAB CLI
rsession:
	@$(SSH) true 2>/dev/null || { \
		  echo "No live session, starting a new one"; \
		  $(SSH) -O exit 2>/dev/null; \
		  colab stop -s $(SESSION) 2>/dev/null; \
		  colab new -s $(SESSION) --gpu $(GPU); \
	}
	@$(SSH) "grep -q cuda/bin ~/.bashrc || sed -i '2i export PATH=/usr/local/cuda/bin:\$$PATH' ~/.bashrc"
rclone:
	@$(SSH) "rm -rf $(RDIR) && git clone $(REPO_URL) $(RDIR)"
rsetup: rsession rclone
rprofile: rshowcommit
	@$(SSH) 'cd $(RDIR) && make profile KERNEL=$(KERNEL) SIZE=$(SIZE) PREFIX=$(PREFIX)'
	@colab download -s $(SESSION) \
		"$(RDIR)/benchmark_results/$(PREFIX)kernel_$(KERNEL).ncu-rep" \
		"benchmark_results/$(PREFIX)kernel_$(KERNEL).ncu-rep"
rcheck: rshowcommit
	@$(SSH) 'cd $(RDIR) && make check KERNEL=$(KERNEL) SIZE=$(SIZE)'
rshowcommit:
	@$(SSH) 'cd $(RDIR) && echo Current commit: `git log -1 --oneline`'
rinfo:
	@$(SSH) 'cd $(RDIR) && make info'
rstop:
	@$(SSH) -O exit 2>/dev/null || true
	@colab stop -s $(SESSION)
rstatus:
	@colab sessions | grep '$(SESSION)' || echo "No live session"
