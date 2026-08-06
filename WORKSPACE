load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")
load("@bazel_tools//tools/build_defs/repo:git.bzl", "new_git_repository")

# TensorFlow, providing TFLite for the speech-mode lattice quality mapper.
#
# TF 2.20 pins its own modern dependency versions (abseil LTS 20250127.1,
# protobuf v28.3, googletest, XNNPACK, ...), which build with modern GCC.
# Earlier revisions of this file had to pre-import newer pybind11/protobuf
# versions before calling TF's workspace functions, because TF 2.11's pins
# conflicted with pybind11_protobuf (used by the Python bindings). The Python
# bindings are no longer built, so that workaround is gone and we simply use
# TF's own pins.
http_archive(
    name = "org_tensorflow",
    sha256 = "a640d1f97be316a09301dfc9347e3d929ad4d9a2336e3ca23c32c93b0ff7e5d0",
    strip_prefix = "tensorflow-2.20.0",
    urls = ["https://github.com/tensorflow/tensorflow/archive/refs/tags/v2.20.0.tar.gz"],
)

# TF's workspace setup is split into cascading functions because load()
# statements must be at the top of .bzl files. The sequence below mirrors
# TF 2.20's own WORKSPACE (in the same order), with these deliberate
# omissions, which nothing in the TFLite dependency graph needs:
#   - tf_workspace1()/tf_workspace0(): grpc, android, apple, sample models.
#   - python_init_pip()/install_deps(): the @pypi wheel farm (requires TF's
#     requirements_lock_*.txt files; we build no Python targets).
#   - NCCL/NVSHMEM configure and the hermetic LLVM CC toolchain: we build
#     CPU-only with the system compiler.
# Repositories are fetched lazily, so only what the TFLite targets reference
# is actually downloaded and built.

# Pinned from the top of TF 2.20's WORKSPACE.
http_archive(
    name = "rules_shell",
    sha256 = "bc61ef94facc78e20a645726f64756e5e285a045037c7a61f65af2941f4c25e1",
    strip_prefix = "rules_shell-0.4.1",
    url = "https://github.com/bazelbuild/rules_shell/releases/download/v0.4.1/rules_shell-v0.4.1.tar.gz",
)

load("@rules_shell//shell:repositories.bzl", "rules_shell_dependencies", "rules_shell_toolchains")

rules_shell_dependencies()

rules_shell_toolchains()

# Pinned from TF 2.20's workspace0.bzl. Provides the hermetic CUDA configure
# rules used below.
http_archive(
    name = "rules_ml_toolchain",
    sha256 = "de3b14418657eeacd8afc2aa89608be6ec8d66cd6a5de81c4f693e77bc41bee1",
    strip_prefix = "rules_ml_toolchain-5653e5a0ca87c1272069b4b24864e55ce7f129a1",
    urls = ["https://github.com/google-ml-infra/rules_ml_toolchain/archive/5653e5a0ca87c1272069b4b24864e55ce7f129a1.tar.gz"],
)

load("@org_tensorflow//tensorflow:workspace3.bzl", "tf_workspace3")

tf_workspace3()

# Hermetic-Python repository setup, as in TF 2.20's WORKSPACE. This creates
# @python_version_repo and @python (whose defs.bzl several TF .bzl files
# load) and registers a Python toolchain. The interpreter itself is fetched
# lazily and never downloaded: nothing we build contains Python targets.
load("@local_xla//third_party/py:python_init_rules.bzl", "python_init_rules")

python_init_rules()

load("@local_xla//third_party/py:python_init_repositories.bzl", "python_init_repositories")

# The placeholder lock file is only consumed by the skipped pip stage; see
# the comment in the file itself.
python_init_repositories(
    requirements = {"3.11": "//:requirements_lock_3_11.txt"},
)

load("@local_xla//third_party/py:python_init_toolchains.bzl", "python_init_toolchains")

python_init_toolchains()

load("@org_tensorflow//tensorflow:workspace2.bzl", "tf_workspace2")

tf_workspace2()

# Loaded by TF's tf_version.default.bzl (via tensorflow.bzl). In TF's own
# WORKSPACE this is called after tf_workspace0().
load("@local_xla//third_party/py:python_wheel.bzl", "python_wheel_version_suffix_repository")

python_wheel_version_suffix_repository(name = "tf_wheel_version_suffix")

# Creates @llvm-project from @llvm-raw (pinned in tf_workspace2()). TF 2.20
# calls this in workspace1(); TFLite's //tensorflow/compiler/mlir/lite
# packages need it.
load("@local_xla//third_party/llvm:setup.bzl", "llvm_setup")

llvm_setup(name = "llvm-project")

# CUDA configuration via TF 2.20's own hermetic CUDA configure rules. With
# TF_NEED_CUDA (and friends) unset, these only generate stub BUILD/bzl files
# locally; nothing is downloaded. Set the usual TF_NEED_CUDA=1 /
# HERMETIC_CUDA_VERSION env vars to build with CUDA support.
load(
    "@rules_ml_toolchain//third_party/gpus/cuda/hermetic:cuda_json_init_repository.bzl",
    "cuda_json_init_repository",
)

cuda_json_init_repository()

load(
    "@cuda_redist_json//:distributions.bzl",
    "CUDA_REDISTRIBUTIONS",
    "CUDNN_REDISTRIBUTIONS",
)
load(
    "@rules_ml_toolchain//third_party/gpus/cuda/hermetic:cuda_redist_init_repositories.bzl",
    "cuda_redist_init_repositories",
    "cudnn_redist_init_repository",
)

cuda_redist_init_repositories(
    cuda_redistributions = CUDA_REDISTRIBUTIONS,
)

cudnn_redist_init_repository(
    cudnn_redistributions = CUDNN_REDISTRIBUTIONS,
)

load(
    "@rules_ml_toolchain//third_party/gpus/cuda/hermetic:cuda_configure.bzl",
    "cuda_configure",
)

cuda_configure(name = "local_config_cuda")

# LIBSVM
http_archive(
    name = "svm_lib",
    build_file_content = """
cc_library(
    name = "libsvm",
    srcs = glob(["svm.cpp"]),
    hdrs = glob(["svm.h"]),
    visibility = ["//visibility:public"],
)
""",
    sha256 = "401a60bd828bce8870b9eebf5023602028c7751b0db928a6a3bc351560b8b618",
    strip_prefix = "libsvm-324",
    # Depending on a recent stable version.
    urls = ["https://github.com/cjlin1/libsvm/archive/v324.zip"],
)

# Armadillo Headers
http_archive(
    name = "armadillo_headers",
    build_file_content = """
cc_library(
    name = "armadillo_header",
    hdrs = glob(["include/armadillo", "include/armadillo_bits/*.hpp"]),
    includes = ["include/"],
    visibility = ["//visibility:public"],
)
""",
    sha256 = "fc70c3089a8d2bb7f2510588597d4b35b4323f6d4be5db5c17c6dba20ab4a9cc",
    strip_prefix = "armadillo-14.2.3",
    urls = ["http://sourceforge.net/projects/arma/files/armadillo-14.2.3.tar.xz"],
)

# PFFFT
new_git_repository(
    name = "pffft_lib",
    commit = "7c3b5a7dc510a0f513b9c5b6dc5b56f7aeeda422",
    shallow_since = "1644946905 +0000",
    build_file_content = """
cc_library(
    name = "pffft_lib",
    srcs = glob(["pffft.c"]),
    hdrs = glob(["pffft.h"]),
    copts = select({
    "@bazel_tools//src/conditions:windows": [
        "/D_USE_MATH_DEFINES",
        "/W0",
    ],
    "//conditions:default": [
    ]}),
    visibility = ["//visibility:public"],
)
""",
    remote = "https://bitbucket.org/jpommier/pffft.git",
)
