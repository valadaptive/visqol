// Copyright 2019 Google LLC, Andrew Hines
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

#include "gammatone_filterbank.h"

#include <cmath>
#include <vector>

#include "amatrix.h"

namespace Visqol {

namespace {
constexpr size_t kNumStages = 4;
}

GammatoneFilterBank::GammatoneFilterBank(const size_t num_bands,
                                         const double min_freq)
    : num_bands_(num_bands), min_freq_(min_freq), bands_(num_bands) {}

size_t GammatoneFilterBank::GetNumBands() const { return num_bands_; }

double GammatoneFilterBank::GetMinFreq() const { return min_freq_; }

void GammatoneFilterBank::SetFilterCoefficients(
    const AMatrix<double>& filter_coeffs) {
  // One row per band: [A0, A11, A12, A13, A14, A2, B0, B1, B2, gain].
  for (size_t band = 0; band < num_bands_; ++band) {
    const double a0 = filter_coeffs(band, 0);
    const double gain = filter_coeffs(band, 9);
    BandCoeffs coeffs;
    for (size_t stage = 0; stage < kNumStages; ++stage) {
      // The gain divides the first section's numerator, which cancels in the
      // normalized tap ratio.
      coeffs.q[stage] = filter_coeffs(band, 1 + stage) / a0;
    }
    coeffs.neg_d1 = -filter_coeffs(band, 7);
    coeffs.neg_d2 = -filter_coeffs(band, 8);
    const double output_scale = (a0 / gain) * a0 * a0 * a0;
    coeffs.output_scale_sq = output_scale * output_scale;
    bands_[band] = coeffs;
  }
}

void GammatoneFilterBank::ComputeBandRms(const std::vector<double>& frame,
                                         double* out) const {
  const double mean_scale = 1.0 / static_cast<double>(frame.size());
  for (size_t band = 0; band < num_bands_; ++band) {
    const BandCoeffs& coeffs = bands_[band];
    double z0[kNumStages] = {};
    double z1[kNumStages] = {};
    double sum_sq = 0.0;
    for (const double x : frame) {
      double sig = x;
      for (size_t stage = 0; stage < kNumStages; ++stage) {
        const double y = sig + z0[stage];
        z0[stage] = coeffs.q[stage] * sig + z1[stage] + coeffs.neg_d1 * y;
        z1[stage] = coeffs.neg_d2 * y;
        sig = y;
      }
      sum_sq += sig * sig;
    }
    out[band] = std::sqrt(sum_sq * coeffs.output_scale_sq * mean_scale);
  }
}
}  // namespace Visqol
