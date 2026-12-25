import torch

TYPE_CODES = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}
METAL_TYPES = {0: "float", 1: "half", 2: "bfloat"}
ROLES = {
    "X": "X",
    "Dt": "DT",
    "A": "A",
    "B": "B",
    "C": "C",
    "D": "D",
    "Z": "Z",
    "Bias": "BIAS",
    "State": "STATE",
    "StateIn": "STATE",
    "StateOut": "STATE",
    "VarlenStates": "VARLEN_STATE",
    "DY": "X",
    "Y": "X",
    "DX": "X",
    "DDt": "DT",
    "DB": "B",
    "DC": "C",
    "DZ": "Z",
}
INT_BUFFERS = {"Seq", "BatchIdx", "CuSeqlens", "NumSeqs"}

VIEWS = """
template<typename T> struct SSDRead {
    device const T* p;
    float operator[](uint i) const { return float(p[i]); }
};
template<> struct SSDRead<bfloat> {
    device const bfloat* p;
    float operator[](uint i) const {
        uint bits=uint(reinterpret_cast<device const ushort*>(p)[i])<<16;
        return as_type<float>(bits);
    }
};
template<typename T> struct SSDRef {
    device T* p;
    void operator=(float v) { *p=T(v); }
};
template<> struct SSDRef<bfloat> {
    device bfloat* p;
    void operator=(float v) {
        uint bits=as_type<uint>(v);
        uint rounded=(bits&0x7fffffffu)>0x7f800000u ? (bits>>16)|0x0040u
            : (bits+0x7fffu+((bits>>16)&1u))>>16;
        *reinterpret_cast<device ushort*>(p)=ushort(rounded);
    }
};
template<typename T> struct SSDWrite {
    device T* p;
    SSDRef<T> operator[](uint i) const { return {p+i}; }
};
"""


def buffer_arguments(config, inputs, outputs, *, atomic_outputs=False):
    arguments, bindings = [], []
    for i, name in enumerate((*inputs, *outputs)):
        output = i >= len(inputs)
        code = config.get("TYPE_" + ROLES[name], 0) if name in ROLES else 0
        kind = "int" if name in INT_BUFFERS else METAL_TYPES[code]
        if output and atomic_outputs:
            kind, code = "atomic_float", 0
        argument = name + "_data" if code else name
        arguments.append(f"device {'' if output else 'const '}{kind}* {argument} [[buffer({i})]]")
        if code:
            bindings.append(f"SSD{'Write' if output else 'Read'}<{kind}> {name}{{{argument}}};")
    return VIEWS if bindings else "", arguments, "\n".join(bindings)

