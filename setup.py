from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="online-softmax-topk",
    version="0.1.0",
    packages=["online_softmax_topk"],
    ext_modules=[
        CUDAExtension(
            "online_softmax_topk._cuda",
            ["csrc/binding.cpp", "csrc/kernels.cu"],
            extra_compile_args={"cxx": ["-O2"], "nvcc": ["-O3", "-lineinfo"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
