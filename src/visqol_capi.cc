// Copyright 2026 The audioeval-rs authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Pure-C ABI wrapper around Visqol::VisqolManager, used only by the audioeval-rs
// project's `visqol-cpp` crate to benchmark and parity-check the Rust ViSQOL
// port against this C++ original.
//
// Build (produces bazel-bin/libvisqol_capi.so):
//   bazel build //:visqol_capi
//
// The wrapper drives VisqolManager directly (rather than VisqolApi) so that
// no protobuf messages cross the ABI: signals go in as plain double buffers
// and results come out as a plain struct.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>

#include "audio_signal.h"
#include "src/proto/similarity_result.pb.h"
#include "visqol_manager.h"

namespace {

char* DupString(absl::string_view s) {
  char* out = static_cast<char*>(std::malloc(s.size() + 1));
  if (out != nullptr) {
    std::memcpy(out, s.data(), s.size());
    out[s.size()] = '\0';
  }
  return out;
}

Visqol::AudioSignal MakeSignal(const double* samples, size_t len,
                               size_t sample_rate) {
  Visqol::AudioSignal signal;
  signal.data_matrix = Visqol::AMatrix<double>(len, 1);
  std::copy_n(samples, len, signal.data_matrix.mutData());
  signal.sample_rate = sample_rate;
  return signal;
}

}  // namespace

extern "C" {

// Mirrors the options of VisqolManager::Init. Bools are int32_t (0 = false).
typedef struct VisqolCppOptions {
  int32_t use_speech_mode;
  int32_t use_unscaled_speech_mos_mapping;
  int32_t use_lattice_model;
  int32_t search_window_radius;
  int32_t disable_global_alignment;
  int32_t disable_realignment;
} VisqolCppOptions;

typedef struct VisqolCppResult {
  double moslqo;
  double vnsim;
} VisqolCppResult;

// Opaque handle to a Visqol::VisqolManager.
typedef struct VisqolCpp VisqolCpp;

// Creates and initializes a ViSQOL instance around the given
// similarity-to-quality mapper model file (e.g. model/libsvm_nu_svr_model.txt
// for audio mode). Returns nullptr on failure; if error_out is non-null it
// then receives a heap-allocated error message to be released with
// visqol_cpp_free_string.
VisqolCpp* visqol_cpp_create(const char* model_path, VisqolCppOptions options,
                             char** error_out) {
  auto* manager = new (std::nothrow) Visqol::VisqolManager();
  if (manager == nullptr) {
    if (error_out != nullptr) *error_out = DupString("out of memory");
    return nullptr;
  }
  const absl::Status status = manager->Init(
      Visqol::FilePath(model_path), options.use_speech_mode != 0,
      options.use_unscaled_speech_mos_mapping != 0,
      options.search_window_radius, options.use_lattice_model != 0,
      options.disable_global_alignment != 0,
      options.disable_realignment != 0);
  if (!status.ok()) {
    if (error_out != nullptr) *error_out = DupString(status.message());
    delete manager;
    return nullptr;
  }
  return reinterpret_cast<VisqolCpp*>(manager);
}

// Runs a comparison over mono PCM signals (samples nominally in [-1, 1]).
// Returns 0 on success, -1 on failure (error_out as in visqol_cpp_create).
int32_t visqol_cpp_run(VisqolCpp* visqol, const double* ref_samples,
                       size_t ref_len, const double* deg_samples,
                       size_t deg_len, size_t sample_rate,
                       VisqolCppResult* result_out, char** error_out) {
  auto* manager = reinterpret_cast<Visqol::VisqolManager*>(visqol);
  Visqol::AudioSignal ref_signal =
      MakeSignal(ref_samples, ref_len, sample_rate);
  Visqol::AudioSignal deg_signal =
      MakeSignal(deg_samples, deg_len, sample_rate);

  auto status_or = manager->Run(ref_signal, deg_signal);
  if (!status_or.ok()) {
    if (error_out != nullptr) *error_out = DupString(status_or.status().message());
    return -1;
  }
  result_out->moslqo = status_or->moslqo();
  result_out->vnsim = status_or->vnsim();
  return 0;
}

void visqol_cpp_destroy(VisqolCpp* visqol) {
  delete reinterpret_cast<Visqol::VisqolManager*>(visqol);
}

void visqol_cpp_free_string(char* s) { std::free(s); }

}  // extern "C"
