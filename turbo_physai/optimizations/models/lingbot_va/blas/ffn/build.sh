set -eu
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

g++ -std=c++17 -O3 -D__HIP_PLATFORM_AMD__ -fPIC -shared -I/opt/dtk/include gelu_lt.cpp -o libgelu_lt.so -L/opt/dtk/lib -lhipblaslt -lamdhip64
