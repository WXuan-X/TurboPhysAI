# Source before starting torchrun. Keep explicit overrides and other DTK builds intact.
_lingbot_enable_blas() {
    [[ "${LINGBOT_DTK_GEMM:-1}" == 1 && "${CONFIG_NAME:-libero_train}" == libero_train ]] || return 0
    [[ -z "${HIPBLASLT_TUNING_OVERRIDE_FILE+x}" && -z "${HIPBLASLT_TUNING_FILE+x}" ]] || return 0
    local data arch lib=/opt/dtk/lib
    [[ -x /opt/dtk/bin/rocminfo ]] || return 0
    local dir
    dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || return 0
    data="$dir/gfx936-54b2dd1c.csv"
    arch="$(/opt/dtk/bin/rocminfo 2>/dev/null | awk '$1=="Name:" && $2 ~ /^gfx/{print $2}' | sort -u)" || arch=unknown
    if [[ "$arch" == gfx936 ]] && sha256sum --check --status - <<EOF
678aa236b3406c7f2ab809bdebf7d9d1d85da21dfee8271c93e5a15562247b34  $lib/libhipblaslt.so
1a40db37913ac8b57f7e3b17d9d15638185d6a1567b33774c958c077b3c55ec4  $lib/hipblaslt/library_gfx936/TensileLibrary_gfx936.dat
5a711ff4bde37af60d102e65a3740aa4af76fd4a90a5697998f1a4bf1a05302b  $data
EOF
    then
        export HIPBLASLT_TUNING_OVERRIDE_FILE="$data"
        # The solution overrides do not require a custom shared object.
        if [[ "${LINGBOT_FFN_LT:-0}" == 1 && -r "$dir/ffn/libgelu_lt.so" ]]; then
            export LINGBOT_FFN_LT_LIBRARY="$dir/ffn/libgelu_lt.so"
            export LINGBOT_FFN_LT=1
        else
            export LINGBOT_FFN_LT=0
        fi
        export LINGBOT_GEMM_PROFILE=gfx936-54b2dd1c
        echo "[LingBot] hipBLASLt gfx936 overrides: $data" >&2
    else
        echo "[LingBot] GPU, DTK or tuning file mismatch; keeping hipBLASLt defaults" >&2
    fi
}
_lingbot_enable_blas
unset -f _lingbot_enable_blas
