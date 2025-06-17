# jaxkdcuda

This package contains CUDA extensions for [JAX *k*-D](https://github.com/dodgebc/jaxkd). It requires JAX, CMake, and a CUDA compiler (nvcc) to build. It is intended to be installed as an optional dependency to JAX *k*-D and used as an add-on like so:

`python -m pip install jaxkd[cuda]`

Note that the [cudaKDTree](https://github.com/ingowald/cudaKDTree) library is more powerful and flexible, and can be bound to JAX using the foreign function interface. This extension reimplements just one version of the underlying algorithms [[1](https://arxiv.org/abs/2211.00120), [2](https://arxiv.org/abs/2210.12859)] for added control and to guarantee consistency with the pure-JAX implementation in JAX *k*-D. If you want to use other cudaKDTree functionality, you could use the same bindings and simply replace the function calls with whichever cudaKDTree operations you need. [JaxKDTree](https://github.com/EiffL/JaxKDTree) also has an example, though it is no longer working with the current JAX API.