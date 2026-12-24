.PHONY: all build debug check clean profile bench rsession rclone rsetup rprofile rcheck rshowcommit info rinfo

CMAKE := cmake

BUILD_DIR := build
BENCHMARK_DIR := benchmark_results

SESSION := sgemm
# keep ssh connection alive for the fast reconnects
SSH := ssh -o ProxyCommand='colab ssh --proxy-mode -s $(SESSION)' \
	   -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
	   -o ControlMaster=auto -o ControlPath=/tmp/ssh-colab-$(SESSION) \
	   -o ControlPersist=10m \
	   root@colab
GPU := T4
RDIR := /content/sgemm
REPO_URL := https://github.com/dmalt/cuda-sgemm-ladder.git
HAS_GPU := colab sessions | grep -q '^\[$(SESSION)\].*Hardware: $(GPU)'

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
	@$(BUILD_DIR)/sgemm $(KERNEL) --check
info: build
	@$(BUILD_DIR)/sgemm --info

clean:
	@rm -rf $(BUILD_DIR)


# Usage: make profile KERNEL=<integer> PREFIX=<optional string>
profile: build
	@ncu --set full \
		--export $(BENCHMARK_DIR)/$(PREFIX)kernel_$(KERNEL) \
		--force-overwrite $(BUILD_DIR)/sgemm \
		$(KERNEL)

bench: build
	@$(BUILD_DIR)/sgemm $(KERNEL) --bench

# REMOTE COMMANDS FOR RUNNING ON GOOGLE COLAB. REQUIRE THE COLAB CLI
rsession:
	@$(SSH) true 2>/dev/null || { \
		  echo "No live session, starting a new one"; \
		  $(SSH) -O exit 2>/dev/null; \
		  colab stop -s $(SESSION) 2>/dev/null; \
		  colab new -s $(SESSION) --gpu $(GPU); \
	}
	@$(HAS_GPU) || { \
		  echo "Colab didn't give us a $(GPU). Try again later."; \
		  colab stop -s $(SESSION); \
		  exit 1; \
	}
	@$(SSH) "grep -q cuda/bin ~/.bashrc || sed -i '2i export PATH=/usr/local/cuda/bin:\$$PATH' ~/.bashrc"
rclone:
	@$(SSH) "rm -rf $(RDIR) && git clone $(REPO_URL) $(RDIR)"
rsetup: rsession rclone
rprofile: rshowcommit
	@$(SSH) 'cd $(RDIR) && make profile KERNEL=$(KERNEL) PREFIX=$(PREFIX)'
	@colab download -s $(SESSION) \
		"$(RDIR)/benchmark_results/$(PREFIX)kernel_$(KERNEL).ncu-rep" \
		"benchmark_results/$(PREFIX)kernel_$(KERNEL).ncu-rep"
rcheck: rshowcommit
	@$(SSH) 'cd $(RDIR) && make check KERNEL=$(KERNEL)'
rshowcommit:
	@$(SSH) 'cd $(RDIR) && echo Current commit: `git log -1 --oneline`'
rinfo:
	@$(SSH) 'cd $(RDIR) && make info'
rstop:
	@colab stop -s $(SESSION)
rstatus:
	@colab sessions | grep '$(SESSION)' || echo "No live session"
