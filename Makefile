SHELL := /bin/bash

HOST ?=
UP_TIMEOUT ?= 1800
PYTHON ?= python3
STACK_DIR := $(CURDIR)

# 部署模式从 hosts/<host>/.env 的 STACK_MODE 读取；命令行 MODE=... 可覆盖。
#   pd     : Prefill / Decode 分离（默认）
#   single : 单实例聚合，经 router 统一暴露 OpenAI API
MODE ?= $(shell sed -n 's/^STACK_MODE=\([^ #]*\).*/\1/p' hosts/$(HOST)/.env 2>/dev/null | tail -n1)
MODE := $(if $(strip $(MODE)),$(strip $(MODE)),pd)

PROJECT := vllm-$(subst .,-,$(HOST))

COMPOSE_BASE := STACK_DIR=$(STACK_DIR) docker compose -p $(PROJECT) \
             --env-file versions.env \
             --env-file hosts/$(HOST)/.env \
             -f compose.yaml -f hosts/$(HOST)/host.yaml
COMPOSE := $(COMPOSE_BASE) --profile $(MODE)
# down 需要覆盖两种 profile：切换 STACK_MODE 后旧模式的容器不属于当前 profile，
# 只按 MODE down 会留下旧服务的容器/卷占用。
COMPOSE_DOWN := $(COMPOSE_BASE) --profile pd --profile single

.PHONY: guard init check up down clean-hugepages logs ps install-unit args up-service restart-service router perf test

guard:
	@test -n "$(HOST)" || { echo "缺少 HOST，例如: make up HOST=1.2"; exit 1; }

init: guard
	@scripts/init.sh $(HOST) $(MODE)

check: guard
	@scripts/check.py $(HOST)
	@$(COMPOSE) config -q

# up 前先清理上次异常停机可能留下的 /dev/hugepages/memfabric_hybrid_* 残留
# （若仍有容器挂载 /dev/hugepages 则脚本自动跳过），再执行完整 check 和启动。
up: guard
	@scripts/cleanup-hugepages.sh "$(HOST)"
	@scripts/check.py "$(HOST)"
	@$(COMPOSE) config -q
	@$(COMPOSE) up -d --wait --wait-timeout $(UP_TIMEOUT)

# -v 会删掉 mmc-shm 这个 tmpfs 卷；/dev/hugepages 不是 Docker volume，
# down 后由 cleanup-hugepages.sh 用 root 容器清理 memfabric_hybrid_* 残留，
# 文件删除后 HugePages_Free 才会恢复。单服务重启不调用该清理，避免误删
# 另一个仍在运行实例的大页文件。
down: guard
	@$(COMPOSE_DOWN) down --volumes
	@scripts/cleanup-hugepages.sh "$(HOST)"

clean-hugepages: guard
	@scripts/cleanup-hugepages.sh "$(HOST)"

logs: guard
	@$(COMPOSE) logs -f --tail=100

ps: guard
	@$(COMPOSE) ps

SERVICE ?= $(if $(filter single,$(MODE)),single,prefill)
args: guard
	@$(COMPOSE) run --rm --no-deps -e DRY_RUN=1 $(SERVICE)

# 只重建单个服务，不碰 depends_on 里的其他服务
up-service: check
	@test -n "$(SERVICE)" || { echo "缺少 SERVICE，例如: make up-service HOST=1.8 SERVICE=router"; exit 1; }
	@$(COMPOSE) up -d --no-deps --force-recreate $(SERVICE)

# 只重启单个服务（不重新读取配置）
restart-service: guard
	@test -n "$(SERVICE)" || { echo "缺少 SERVICE"; exit 1; }
	@$(COMPOSE) restart $(SERVICE)

# 性能诊断：ARGS="bench|profile|collect|logstats ..."（见 README「性能诊断」）
ARGS ?=
perf: guard
	@scripts/perf.sh $(HOST) $(ARGS)

# router 常用快捷方式
router: guard
	@$(COMPOSE) up -d --no-deps --force-recreate router

test:
	@$(PYTHON) -m pytest -q tests

install-unit:
	sed "s#__STACK_DIR__#$(CURDIR)#g" systemd/vllm-stack@.service \
	  | sudo tee /etc/systemd/system/vllm-stack@.service >/dev/null
	sudo systemctl daemon-reload
	@echo "启用: sudo systemctl enable --now vllm-stack@<host>"
