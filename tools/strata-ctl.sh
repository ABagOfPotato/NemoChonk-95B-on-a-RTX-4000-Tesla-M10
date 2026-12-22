#!/bin/bash
# strata-ctl.sh start <b|c|solo|helper|nc-m10|nc-peer|nc-rtx> | stop <preset|all> | status <preset>
# Qwen (solo/helper) serves on 5300, NemoChonk (nc-*) on 5301, so a Qwen solo server
# (RTX 4000 only) and a NemoChonk 4 x M10 server can run together.  Which presets must
# be stopped before a start is the monitor's call (GPU conflicts); this script only
# starts one preset and stops the presets it is asked to.
P=/mnt/nvme/tesla-m10-llm
cd $P || exit 1

cfg_of() {
    case "$1" in
        solo) echo serve-qwen4-solo.json ;;
        helper) echo serve-qwen4.json ;;
        b) echo serve-qwen4.json ;;
        c) echo serve-qwen4-c.json ;;
        nc-m10) echo serve-nemochonk.json ;;
        nc-peer) echo serve-nemochonk-peer.json ;;
        nc-rtx) echo serve-nemochonk-rtx.json ;;
        nc-ep4-128k) echo serve-nemochonk-ep4.json ;;
        nc-ep4-256k) echo serve-nemochonk-ep4-256k.json ;;
        nc-ep5) echo serve-nemochonk-ep5.json ;;
        nc-ep5-256k) echo serve-nemochonk-ep5-256k.json ;;
        b1m) echo serve-qwen4-1m.json ;;
        nc-ep4-512k) echo serve-nemochonk-ep4-512k.json ;;
        *) return 1 ;;
    esac
}

stop_one() {
    local preset=$1 cfg
    cfg=$(cfg_of "$preset") || return 0
    for p in $(pgrep -f "$cfg"); do
        pkill -TERM -P "$p" 2>/dev/null
        kill -TERM "$p" 2>/dev/null
    done
    case "$preset" in helper|b|c|b1m)
        for p in $(pgrep -f helper_planar.sh); do kill -TERM "$p" 2>/dev/null; done
    esac
    for i in $(seq 1 30); do
        pgrep -f "$cfg" >/dev/null || break
        sleep 1
    done
}

case "$1" in
    start)
        preset=${2:-helper}
        py=/mnt/nvme/engines/strata-upstream/terminal
        port=5300
        case "$preset" in
            helper|b|c|b1m)
                nohup bash logs/helper_planar.sh > logs/helper-serve.log 2>&1 &
                sleep 6
                cfg=$(cfg_of "$preset")
                ;;
            solo)
                cfg=serve-qwen4-solo.json
                ;;
            nc-*)
                port=5301
                py=/mnt/nvme/engines/strata-nc/terminal
                cfg=$(cfg_of "$preset")
                ;;
            *)
                echo "unknown preset: $preset"
                exit 1
                ;;
        esac
        PYTHONPATH=$py nohup /home/owner/maxwell-stack/venv/bin/python -m serve.server \
            --engine strata --config $P/$cfg --host 0.0.0.0 --port $port --no-api-key > logs/serve-server-$preset.log 2>&1 &
        ;;
    stop-all)
        # Used by strata-stop.service (the monitor's Stop button): stop the
        # managed units if they are active, then kill servers started outside
        # them (manual runs) as a fallback, and wait for the ports to free.
        for u in b c solo helper; do
            systemctl is-active --quiet "strata-control@$u.service" &&
                systemctl stop "strata-control@$u.service" 2>/dev/null
        done
        # Never kill ourselves, our parents, or the GPU monitor.
        exclude=" "
        p=$$
        while [ -n "$p" ] && [ "$p" -gt 1 ]; do
            exclude="$exclude$p "
            p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
        done
        for p in $(pgrep -f 'gpu-monitor\.py' 2>/dev/null); do exclude="$exclude$p "; done
        procs_left() {
            local p
            for p in $(pgrep -f 'serve\.server' 2>/dev/null) $(pgrep -f 'build/b50/strata' 2>/dev/null); do
                case " $exclude " in *" $p "*) continue ;; esac
                [ "$(ps -o stat= -p "$p" 2>/dev/null | cut -c1)" = Z ] && continue
                return 0
            done
            return 1
        }
        port_busy() { ss -ltn 2>/dev/null | grep -qE ':(5300|5301)[[:space:]]'; }
        kill_servers() {
            local sig=$1 p
            for p in $(pgrep -f 'serve\.server' 2>/dev/null) $(pgrep -f 'build/b50/strata' 2>/dev/null); do
                case " $exclude " in *" $p "*) continue ;; esac
                kill -"$sig" "$p" 2>/dev/null
            done
        }
        kill_servers TERM
        for i in $(seq 1 30); do
            if ! procs_left && ! port_busy; then break; fi
            sleep 1
        done
        if procs_left || port_busy; then
            kill_servers KILL
            for i in $(seq 1 10); do
                if ! procs_left && ! port_busy; then break; fi
                sleep 1
            done
        fi
        exit 0
        ;;
    stop)
        if [ "${2:-all}" = "all" ]; then
            for pr in solo helper b c nc-m10 nc-peer nc-rtx nc-ep4-128k nc-ep4-256k; do stop_one $pr; done
        else
            stop_one "$2"
        fi
        ;;
    status)
        cfg=$(cfg_of "${2:-helper}") || { echo offline; exit 0; }
        pgrep -f "$cfg" >/dev/null && echo running || echo offline
        ;;
    *)
        echo "usage: $0 start <b|c|solo|helper|nc-m10|nc-peer|nc-rtx> | stop <preset|all> | status <preset>"
        exit 1
        ;;
esac

