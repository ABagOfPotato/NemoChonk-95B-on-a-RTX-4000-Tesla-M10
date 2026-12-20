#!/bin/bash
# strata-ctl.sh start <solo|helper|nc-m10|nc-peer|nc-rtx> | stop <preset|all> | status <preset>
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
        nc-m10) echo serve-nemochonk.json ;;
        nc-peer) echo serve-nemochonk-peer.json ;;
        nc-rtx) echo serve-nemochonk-rtx.json ;;
        nc-ep4-128k) echo serve-nemochonk-ep4.json ;;
        nc-ep4-256k) echo serve-nemochonk-ep4-256k.json ;;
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
    if [ "$preset" = "helper" ]; then
        for p in $(pgrep -f helper_planar.sh); do kill -TERM "$p" 2>/dev/null; done
    fi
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
            helper)
                nohup bash logs/helper_planar.sh > logs/helper-serve.log 2>&1 &
                sleep 6
                cfg=serve-qwen4.json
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
    stop)
        if [ "${2:-all}" = "all" ]; then
            for pr in solo helper nc-m10 nc-peer nc-rtx nc-ep4-128k nc-ep4-256k; do stop_one $pr; done
        else
            stop_one "$2"
        fi
        ;;
    status)
        cfg=$(cfg_of "${2:-helper}") || { echo offline; exit 0; }
        pgrep -f "$cfg" >/dev/null && echo running || echo offline
        ;;
    *)
        echo "usage: $0 start <solo|helper|nc-m10|nc-peer|nc-rtx> | stop <preset|all> | status <preset>"
        exit 1
        ;;
esac
